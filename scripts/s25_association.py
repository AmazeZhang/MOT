#!/usr/bin/env python3
"""Shared single-pass DEIM/MOTIP inference with the frozen BASE and VDA adapters."""

from collections import deque
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from s25_assets import RUN, SPEC, read, write
from s25_detector import FrameDetector, device_for, seeds
from torchvision.ops import box_iou


BASE = 'E2E_BASE'
OURS = 'E2E_OUR'
ARMS = (BASE, OURS)
FEATURE = 256
SLOTS = 50
AGE = 29
HISTORY = 4
INITIAL_GATE = .2


def id_decoder():
    checkout = Path(SPEC['upstream']['motip_local_checkout'])
    sys.path.insert(0,str(checkout))
    # Load the decoder source without importing MOTIP's separate CUDA DETR backbone.
    name='s25_upstream_motip_id_decoder'
    if name not in sys.modules:
        spec=spec_from_file_location(name,checkout/'models/motip/id_decoder.py')
        module=module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name]=module
    return sys.modules[name].IDDecoder(feature_dim=FEATURE,id_dim=256,ffn_dim_ratio=2,num_layers=6,head_dim=32,
        num_id_vocabulary=SLOTS,rel_pe_length=30,use_aux_loss=False,use_shared_aux_head=True)


class Association(nn.Module):
    def __init__(self, condition):
        super().__init__()
        self.condition=condition
        self.roi_projection=nn.Linear(FEATURE,FEATURE)
        self.fusion=nn.LayerNorm(FEATURE)
        self.id_decoder=id_decoder()
        if condition==OURS:
            self.context=nn.MultiheadAttention(FEATURE,8,batch_first=True)
            self.geometry=nn.Sequential(nn.Linear(4,64),nn.GELU(),nn.Linear(64,FEATURE))
            self.spatial_norm=nn.LayerNorm(FEATURE)
            self.visible=nn.Linear(FEATURE,1)

    def encode(self, roi, queries, boxes):
        patches=roi.flatten(2).transpose(1,2)
        if self.condition==BASE or not len(roi):
            pool=patches.mean(dim=1)
            return self.fusion(queries+self.roi_projection(pool)), pool.new_ones(len(roi)), None, patches

        own=F.adaptive_avg_pool2d(roi,2).flatten(2).transpose(1,2)
        compatible=box_iou(boxes,boxes)
        compatible.fill_diagonal_(0)
        overlaps,indices=compatible.topk(min(3,len(boxes)),dim=1)
        size=(boxes[:,2:]-boxes[:,:2]).clamp_min(1.)
        centers=(boxes[:,2:]+boxes[:,:2])*.5
        relative=(centers[indices]-centers[:,None])/size[:,None]
        ratio=(size[indices]/size[:,None]).log()
        pos=self.geometry(torch.cat((relative,ratio),dim=-1).clamp(-4,4))
        other=(own[indices]+pos[:,:,None,:]).flatten(1,2)
        keys=torch.cat((own,other),dim=1)
        masked=(overlaps<=0)[:,:,None].expand(-1,-1,4).flatten(1)
        padding=F.pad(masked,(4,0),value=False)
        value,_=self.context(patches,keys,keys,key_padding_mask=padding,need_weights=False)
        spatial=self.spatial_norm(patches+value)
        logits=self.visible(spatial).squeeze(-1)
        visibility=logits.sigmoid()
        pooled=(visibility[:,:,None]*spatial).sum(1)/visibility.sum(1,keepdim=True).clamp_min(1e-5)
        return self.fusion(queries+self.roi_projection(pooled)), visibility.mean(1), logits, spatial

    def decode(self, unknown, memory, labels, ages, quality):
        if self.condition==OURS:
            memory=memory*quality.clamp_min(.1)[:,None]
        source=dict(trajectory_features=memory[None,None,None], unknown_features=unknown[None,None,None],
                    trajectory_id_labels=labels[None,None,None], trajectory_times=(AGE-ages)[None,None,None],
                    unknown_times=torch.full((1,1,1,len(unknown)),AGE,device=unknown.device,dtype=torch.long),
                    trajectory_masks=(ages<1)[None,None,None],
                    unknown_masks=torch.zeros((1,1,1,len(unknown)),device=unknown.device,dtype=torch.bool))
        out,_,_=self.id_decoder(source,use_decoder_checkpoint=False)
        return out[0,0,0]


@dataclass
class Track:
    identity: int
    last: int
    history: deque


class Online:
    def __init__(self, model, threshold):
        self.model=model
        self.threshold=threshold
        self.active={}
        self.identity=0

    def step(self, frame, records, roi, query):
        self.active={slot:track for slot,track in self.active.items() if frame-track.last<=AGE}
        matched={}
        if not len(records):
            return matched, {}
        device=query.device
        boxes=torch.as_tensor(records[:,:4],device=device)
        feature,quality,_,_=self.model.encode(roi,query,boxes)
        preferred=sorted(self.active)
        if preferred:
            history=[(s,t,v,q) for s in preferred for t,v,q in self.active[s].history if 1<=frame-t<=AGE]
            logs=self.model.decode(feature,torch.stack([v for s,t,v,q in history]),
                torch.tensor([s for s,t,v,q in history],device=device),torch.tensor([frame-t for s,t,v,q in history],device=device),
                torch.stack([q for s,t,v,q in history])).float().softmax(dim=-1)
            probs=logs[:,preferred].cpu().numpy()
            ok=(probs>=self.threshold) & (probs>=logs[:,SLOTS,None].cpu().numpy())
            det,slot=linear_sum_assignment(np.where(ok,-probs,2.))
            matched={int(d):preferred[s] for d,s in zip(det,slot) if ok[d,s]}
        active_hits=set(matched.values())
        free=deque(slot for slot in range(SLOTS) if slot not in self.active)
        retire=deque(sorted((s for s in preferred if s not in active_hits),key=lambda s:(self.active[s].last,s)))
        out={}
        transitions={}
        for index in range(len(boxes)):
            slot=matched.get(index)
            before=self.active[slot].identity if slot is not None else None
            if slot is None:
                if free:
                    slot=free.popleft()
                elif retire:
                    slot=retire.popleft()
                else:
                    # Keep a separate output identity for a box beyond the decoder vocabulary.
                    self.identity+=1
                    out[index]=self.identity
                    transitions[index]=dict(id=self.identity, kind='birth_overflow')
                    continue
                self.identity+=1
                self.active[slot]=Track(self.identity,frame,deque(maxlen=HISTORY))
            track=self.active[slot]
            track.last=frame
            track.history.append((frame,feature[index],quality[index]))
            out[index]=track.identity
            transitions[index]=dict(id=track.identity,kind='birth' if before is None else 'matched')
        return out,transitions


def labels_for(params):
    return sum(p.numel() for p in params if p.requires_grad)


def mot_row(frame, identity, box):
    x,y,xx,yy=map(float,box[:4])
    return f'{frame},{identity},{x:.8f},{y:.8f},{xx-x:.8f},{yy-y:.8f},1,-1,-1,-1\n'


@torch.inference_mode()
def roll(detector,model,threshold,object_gate,paths,trace=False,profile=False):
    import cv2
    tracker=Online(model,threshold)
    rows=[]
    events={}
    times=[]
    hashes=[]
    import hashlib
    for index,path in enumerate(paths,1):
        image=cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f'missing validation JPEG {path}')
        if profile:
            torch.cuda.synchronize(detector.device)
            start=time.perf_counter()
        boxes,roi,query=detector(image,object_gate)
        if profile:
            torch.cuda.synchronize(detector.device)
            detector_end=time.perf_counter()
        selected,evidence=tracker.step(index,boxes,roi,query)
        rows.extend(mot_row(index,tid,boxes[j]) for j,tid in sorted(selected.items()))
        if profile:
            torch.cuda.synchronize(detector.device)
            if index>20:
                times.append([detector_end-start,time.perf_counter()-detector_end])
        hashes.append(hashlib.sha256(boxes.tobytes()).hexdigest())
        if trace:
            events[index]=evidence
    return rows,events,hashes,times


def engineering(physical):
    import cv2
    cv2.setNumThreads(1)
    dev=device_for((physical,))
    detector=FrameDetector(dev,features=True)
    scope=read(RUN/'input_inventory.json')['sequences']['val']
    first=sorted(scope)[0]
    if first!='dancetrack0004' or scope[first]['frames']<=200:
        raise RuntimeError('wrong S25 causal engineering sequence')
    image_root=Path(scope[first]['image_dir'])
    paths=[image_root/f'{frame:08d}.jpg' for frame in range(1,221)]
    records={}
    counts={}
    for arm in ARMS:
        seeds()
        model=Association(arm).to(dev).eval()
        counts[arm]=labels_for(model.parameters())
        rows,_,hashes,_=roll(detector,model,INITIAL_GATE,.45,paths)
        shortened,_,comparison,_=roll(detector,model,INITIAL_GATE,.45,paths[:200])
        expected=[line for line in rows if int(line.split(',')[0])<=200]
        if expected!=shortened or hashes[:200]!=comparison:
            raise RuntimeError(f'{arm} S25 preflight prefix changed under truncation')
        records[arm]=dict(prefix_frames=200,full_engineering_frames=len(paths),prefix_rows=len(shortened),
                          gt_read=False,association_parameters=counts[arm])
    difference=abs(counts[BASE]-counts[OURS])/counts[BASE]
    if difference>.05:
        raise RuntimeError(f'BASE and OUR effective parameter counts out of bounds: {counts}')
    write(RUN/'stage_a_association.json',dict(status='PASS',cases=records,sequence=first,
         parameter_gap=difference,detector='official COCO person projection',research_metric=False))


if __name__=='__main__':
    if sys.argv[1]=='engineering':
        engineering(int(sys.argv[2]))
    else:
        raise RuntimeError('unknown S25 association action')
