#!/usr/bin/env python3
"""Frame-ordered S22 tracker and prefix acceptance on physically truncated feature inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from s22_assets import CONDITIONS, GRID, RUN, json_dump, read, require_gpu, sequence_data, sha256_file
from s22_model import HISTORY, MAX_AGE, VisibilityAssociation, correction, numpy_iou
from s22_train import one_to_one
import run_s20

HIGH = .60
LOW = .10
SHARED_INFERENCE = {
    "high_threshold_strict":HIGH,"low_threshold_strict":LOW,"low_can_birth":False,
    "max_age":MAX_AGE,"min_hits":3,"first_three_frame_output_grace":True,
    "learned_appearance_mix":.65,"high_min_score":.43,"low_min_score":.40,
    "high_legal_center_or_iou":[1.25,.05],"low_legal_iou":.30,
    "comparative_geometry":"Kalman state; visibility shift applies to matching and update, original detection box is exported",
    "track_anchor_write":"0.30 uniform in B1; 0.30 * visible_ratio^2 in B2/X",
}


class TrackState:
    def __init__(self,det,feature,quality,frame,kalman):
        self.native = kalman(det,delta_t=3)
        self.identity = self.native.id+1
        self.total_hits = 1
        self.record = []
        self.anchor = feature
        self.append(feature,quality,frame)
        self.track_box = det[:4].copy()
        self.last = frame

    def append(self,feature,quality,frame):
        entry = (feature,quality,frame)
        self.record = [*self.record[-HISTORY+1:],entry]

    def update(self,det,feature,quality,frame,weighted):
        self.native.update(det)
        self.last = frame
        self.total_hits += 1
        self.append(feature,quality,frame)
        rate = .30*(quality**2 if weighted else 1.0)
        self.anchor = F.normalize(self.anchor*(1-rate)+feature*rate,dim=0)


class Tracker:
    def __init__(self,model,weight):
        sys.path.insert(0,str(run_s20.UPSTREAM))
        from trackers.ocsort_tracker.ocsort import KalmanBoxTracker

        KalmanBoxTracker.count = 0
        self.kalman = KalmanBoxTracker
        self.model = model
        self.static_weight = weight
        self.entries = []

    def prediction(self,frame):
        retained,predicted = [],[]
        for track in self.entries:
            if frame-track.last>MAX_AGE:
                continue
            box = track.native.predict().reshape(-1)[:4]
            if np.isfinite(box).all() and box[2]>box[0] and box[3]>box[1]:
                retained.append(track)
                predicted.append(box)
        self.entries = retained
        return np.asarray(predicted,dtype=np.float32).reshape(-1,4)

    def temporal_representation(self,state,frame,device):
        anchors = torch.stack([item.anchor for item in state])
        if self.model is None:
            return anchors
        rep = anchors.new_zeros((len(state),HISTORY,anchors.shape[-1]))
        quality = anchors.new_zeros((len(state),HISTORY))
        valid = torch.zeros((len(state),HISTORY),device=device,dtype=torch.bool)
        ages = anchors.new_zeros((len(state),HISTORY))
        for i,track in enumerate(state):
            for j,(feature,vis,observed_at) in enumerate(track.record):
                if not observed_at<frame:
                    raise RuntimeError("history is not strictly earlier than the current frame")
                rep[i,j],quality[i,j],ages[i,j],valid[i,j] = feature,vis,frame-observed_at,True
        estimated = self.model.combine(rep,valid,ages,quality)
        return F.normalize(.70*estimated+.30*anchors,dim=-1)

    def step(self,frame,raw,tokens):
        predicted = self.prediction(frame)
        device = tokens.device
        box = torch.as_tensor(raw[:,:4],device=device)
        score = torch.as_tensor(raw[:,4],device=device)
        if self.model is None:
            feature = F.normalize(tokens.float().mean(1),dim=-1)
            vis = tokens.new_ones((len(raw),GRID*GRID),dtype=torch.float32)
            shifted = box
        else:
            feature,logits,shift = self.model.encode(tokens,box,torch.zeros(len(raw),dtype=torch.int64,device=device))
            vis = logits.sigmoid() if self.model.has_mask else torch.ones_like(logits)
            shifted = correction(box,shift)
        quality = vis.mean(1)
        shifted_np = shifted.cpu().numpy()
        geo = numpy_iou(shifted_np,predicted)
        n = len(self.entries)
        high = np.flatnonzero(raw[:,4]>HIGH)
        low = np.flatnonzero((raw[:,4]>LOW)&(raw[:,4]<HIGH))
        unmatched = list(range(n))
        candidates = {}
        if n and len(raw):
            temporal = self.temporal_representation(self.entries,frame,device)
            if self.model is None:
                cosine = ((feature@temporal.T+1)/2).clamp(0,1).cpu().numpy()
                scores = (1-self.static_weight)*geo+self.static_weight*cosine
            else:
                age = torch.tensor([frame-t.last for t in self.entries],device=device)
                projected = torch.as_tensor(predicted,device=device)
                scores_model = self.model.logits(feature,temporal,shifted,projected,score,quality,age)
                bias = .5*(self.model.row_null+self.model.col_null)
                scores = (.65*(scores_model-bias).sigmoid()).cpu().numpy()+.35*geo
            scale = np.maximum(1,predicted[:,2:]-predicted[:,:2])
            center_delta = ((shifted_np[:,:2]+shifted_np[:,2:])[:,None]-(predicted[:,:2]+predicted[:,2:])[None])*.5
            distance = np.linalg.norm(center_delta/scale[None],axis=-1)
            for rows,legal,minimum,tag in (
                (high,(geo>=.05)|(distance<=1.25),.35 if self.model is None else .43,"high"),
                (low,geo>=.30,.35 if self.model is None else .40,"low"),
            ):
                if not len(rows) or not unmatched:
                    continue
                sub = np.ix_(rows,unmatched)
                matched = one_to_one(np.where(legal[sub],scores[sub],-1),minimum)
                occupied = set()
                for i,j in matched:
                    det_idx,track_index = int(rows[i]),unmatched[j]
                    candidates[det_idx] = (track_index,float(scores[det_idx,track_index]),tag)
                    occupied.add(track_index)
                unmatched = [idx for idx in unmatched if idx not in occupied]
        output,edges = [],[]
        for idx,(j,s,stage) in sorted(candidates.items()):
            track = self.entries[j]
            box_for_motion = np.append(shifted_np[idx],raw[idx,4])
            track.update(box_for_motion,feature[idx],float(quality[idx]),frame,
                         self.model is not None and self.model.has_mask)
            output.append((idx,track))
            edges.append([int(idx),track.identity,s,stage])
        for idx in unmatched:
            self.entries[idx].native.update(None)
        for idx in high:
            if idx in candidates:
                continue
            box_for_motion = np.append(shifted_np[idx],raw[idx,4])
            track = TrackState(box_for_motion,feature[idx],float(quality[idx]),frame,self.kalman)
            self.entries.append(track)
            output.append((int(idx),track))
            edges.append([int(idx),track.identity,None,"birth"])
        lines = []
        for idx,track in sorted(output):
            if track.total_hits<3 and frame>3:
                continue
            x1,y1,x2,y2 = raw[idx,:4]
            lines.append(f"{frame},{track.identity},{x1:.9g},{y1:.9g},{x2-x1:.9g},{y2-y1:.9g},1,-1,-1,-1\n")
        return lines,edges,vis.cpu().numpy()


@torch.inference_mode()
def rollout(condition,model,weight,boxes,offsets,tokens,limit=None,debug=False):
    tracks = Tracker(model,weight)
    lines = []
    debug_edges = []
    detections = []
    length = len(offsets)-1 if limit is None else min(limit,len(offsets)-1)
    for f in range(1,length+1):
        start,stop = offsets[f-1:f+1]
        frame = np.array(tokens[start:stop],copy=True)
        gpu = torch.from_numpy(frame).cuda()
        out,events,masks = tracks.step(f,boxes[start:stop],gpu)
        lines.extend(out)
        if debug:
            debug_edges.append(events)
            detections.append(masks.astype("float16"))
    return lines,debug_edges,detections


def prefix_rows(rows):
    return [row for row in rows if int(row.split(",",1)[0])<=200]


def test_prefix(condition,model,weight,boxes,offsets,tokens,complete):
    stop = offsets[200]
    if len(offsets)<=201:
        raise RuntimeError("prefix source must extend after frame 200")
    clipped,_edges,_vis = rollout(condition,model,weight,boxes[:stop].copy(),offsets[:201].copy(),tokens[:stop].copy())
    original = prefix_rows(complete)
    if clipped!=original:
        raise RuntimeError("physical prefix truncation changed frame 1..200 track outputs")
    return dict(frames=200,rows=len(clipped),sha256=hashlib.sha256("".join(clipped).encode()).hexdigest(),
                suffix_removed_frames=len(offsets)-201)


def run(condition,run_id,physical,smoke):
    require_gpu(physical)
    torch.manual_seed(13)
    model = None
    weight = .40
    lock = None if smoke else read(RUN/"runtime_lock.json")
    if not smoke:
        if (lock["inference"]!=SHARED_INFERENCE or lock["evaluation"][condition]["run_id"]!=run_id):
            raise RuntimeError("S22 dev8 rollout differs from locked plan")
        weight = read(RUN/f"{lock['calibration_run_id']}.json")["selected_weight"]
    if condition!=CONDITIONS[0]:
        model = VisibilityAssociation(condition).cuda().eval()
        if not smoke:
            training = lock["training"][condition]["run_id"]
            summary = read(RUN/"train"/training/"summary.json")
            path = Path(summary["checkpoint"])
            if sha256_file(path)!=summary["checkpoint_sha256"]:
                raise RuntimeError("changed trained head")
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    source=read(RUN/"source_audit.json")
    sequences = ["dancetrack0001"] if smoke else sorted(source["sequences"]["dev"])
    out=RUN/("prefix_smoke" if smoke else "rollouts")/run_id
    out.mkdir(parents=True)
    if not smoke:
        (RUN/"trackers"/condition).mkdir(parents=True)
    record={}
    began=time.monotonic()
    for seq in sequences:
        boxes,offsets,tokens = sequence_data(seq)
        frames=len(offsets)-1
        lines,edges,masks = rollout(condition,model,weight,boxes,offsets,tokens,debug=not smoke)
        check=test_prefix(condition,model,weight,boxes,offsets,tokens,lines)
        record[seq]=dict(frames=frames,track_rows=len(lines),prefix=check,gt_read=False)
        if not smoke:
            path=RUN/"trackers"/condition/f"{seq}.txt"
            path.write_text("".join(lines))
            with (out/f"{seq}.jsonl").open("x") as handle:
                for f,edge in enumerate(edges,1):
                    handle.write(json.dumps({"frame":f,"associations":edge},allow_nan=False)+"\n")
            np.save(out/f"{seq}_visibility.npy",np.concatenate(masks),allow_pickle=False)
            record[seq].update(output_sha256=sha256_file(path))
        print(condition,seq,record[seq],flush=True)
    json_dump(out/"summary.json",dict(status="COMPLETED",condition=condition,run_id=run_id,sequence_results=record,
              model="fresh_for_prefix_test" if smoke else "fixed_final_or_calibrated_static",
              elapsed_seconds=time.monotonic()-began,gt_read=False,physical_gpu=physical))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("condition",choices=CONDITIONS)
    parser.add_argument("run_id")
    parser.add_argument("physical",type=int)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    run(args.condition,args.run_id,args.physical,args.smoke)
