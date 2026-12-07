#!/usr/bin/env python3
"""Fit the three S22 model variants using only causal train32 examples."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from s22_assets import CONDITIONS, GRID, RUN, json_dump, read, require_gpu, sequence_data, sha256_file
from s22_model import HISTORY, VisibilityAssociation, box_centers, box_sizes, correction, numpy_iou

SEED = 13
PAST = (-12,-6,-3,-1)
FRAME_STRIDE = 2
BATCH = 3
EPOCHS = 6
LR = 3e-4
LOSS_WEIGHTS = {"assoc":1.0,"id":.5,"visibility":.35,"shift":.5,"separation":.1}


def one_to_one(score,min_iou):
    if score.size==0:
        return []
    rows,cols = linear_sum_assignment(np.where(score>=min_iou,-score,100.0))
    return [(r,c) for r,c in zip(rows,cols) if score[r,c]>=min_iou]


def gts(path):
    by_frame = {}
    with path.open() as handle:
        for row in csv.reader(handle):
            if int(row[6])!=1 or int(row[7])!=1:
                continue
            x,y,w,h = map(float,row[2:6])
            by_frame.setdefault(int(row[0]),[]).append((int(row[1]),x,y,x+w,y+h))
    return {frame:np.asarray(rows,dtype=np.float32) for frame,rows in by_frame.items()}


class TrainSequences:
    def __init__(self,only=None):
        raw = read(RUN/"source_audit.json")["sequences"]["train"]
        if only is not None and only not in raw:
            raise RuntimeError("training input must be in train32")
        self.data = {}
        self.fit = []
        self.calibrate = []
        held = set(sorted(raw)[::8])
        for seq in sorted(raw if only is None else (only,)):
            box,offset,feature = sequence_data(seq)
            path = Path(raw[seq]["image"]["path"])/"gt/gt.txt"
            if sha256_file(path)!=raw[seq]["image"]["gt_sha256"]:
                raise RuntimeError("train GT changed")
            annotation = gts(path)
            self.data[seq] = (box,offset,feature,annotation)
            past_fit_end = len(offset)-1-(128 if seq in held else 0)
            for frame in range(13,past_fit_end+1,FRAME_STRIDE):
                if offset[frame]>offset[frame-1]:
                    self.fit.append((seq,frame))
            if seq in held:
                self.calibrate.extend((seq,f) for f in range(past_fit_end+13,len(offset),4) if offset[f]>offset[f-1])

    def sample(self,seq,target):
        boxes,offset,tokens,gt = self.data[seq]
        frames = [target+i for i in PAST]+[target]
        slices = [np.arange(offset[i-1],offset[i]) for i in frames]
        selected = np.concatenate(slices)
        features = np.array(tokens[selected],copy=True)
        dets = boxes[selected]
        starts = np.append(0,np.cumsum([len(x) for x in slices]))
        groups = np.repeat(np.arange(len(frames)),np.diff(starts))
        labels = np.full(len(dets),-1,dtype=np.int64)
        histories = []
        pseudo = np.ones((len(slices[-1]),GRID*GRID),dtype=np.float32)
        geom = (np.arange(GRID,dtype=np.float32)+.5)/GRID
        xx,yy = np.meshgrid(geom,geom)
        for i,frame in enumerate(frames):
            current = np.arange(starts[i],starts[i+1])
            truth = gt.get(frame,np.empty((0,5),dtype=np.float32))
            for j,k in one_to_one(numpy_iou(dets[current,:4],truth[:,1:]),.50):
                index = current[j]
                gt_id = int(truth[k,0])
                labels[index] = gt_id
                if frame==target:
                    x1,y1,x2,y2 = dets[index,:4]
                    px,py = x1+(x2-x1)*xx,y1+(y2-y1)*yy
                    front = truth[truth[:,4]>truth[k,4]]
                    blocked = ((px[...,None]>=front[:,1])&(px[...,None]<front[:,3])&
                               (py[...,None]>=front[:,2])&(py[...,None]<front[:,4])).any(-1)
                    pseudo[j] = (~blocked).reshape(-1)
            if frame==target:
                break
            previous = [h[-1][0] for h in histories]
            pairs = one_to_one(numpy_iou(dets[current,:4],dets[previous,:4]),.25)
            claimed = set()
            for j,k in pairs:
                idx = current[j]
                histories[k].append((idx,frame))
                claimed.add(idx)
            histories.extend([(int(idx),frame)] for idx in current if idx not in claimed)
        count = len(histories)
        ids = np.zeros((count,HISTORY),dtype=np.int64)
        ages = np.zeros((count,HISTORY),dtype=np.float32)
        valid = np.zeros((count,HISTORY),dtype=bool)
        last = np.empty(count,dtype=np.int64)
        for i,history in enumerate(histories):
            tail = history[-HISTORY:]
            last[i] = tail[-1][0]
            for j,(idx,frame) in enumerate(tail):
                ids[i,j],ages[i,j],valid[i,j] = idx,target-frame,True
        # Ground truth chooses loss labels only. Historical inputs were built above from
        # earlier detector geometry, independently of any identity label.
        q_ids = labels[starts[-2]:]
        h_ids = labels[last]
        positives = (q_ids[:,None]==h_ids[None,:])&(q_ids[:,None]>=0)
        row_y = np.full(len(q_ids),count,dtype=np.int64)
        col_y = np.full(count,len(q_ids),dtype=np.int64)
        for j,k in one_to_one(positives.astype(np.float32),1):
            row_y[j],col_y[k] = k,j
        return dict(tokens=features,dets=dets,groups=groups,ids=ids,age=ages,valid=valid,
                    last=last,pseudo=pseudo,start=starts[-2],labels=q_ids,positives=positives,
                    row_target=row_y,col_target=col_y)


def tensor_sample(example):
    return {k:torch.from_numpy(v).cuda() if isinstance(v,np.ndarray) else v for k,v in example.items()}


def synthesize(tokens,boxes,mask,supervised,generator):
    n = len(boxes)
    selected = supervised.nonzero().flatten()[:4]
    start = tokens.reshape(n,GRID,GRID,-1).clone()
    backup = boxes.clone()
    full = box_centers(boxes)
    target = mask.reshape(n,GRID,GRID).clone()
    shift = boxes.new_zeros((n,2))
    for index in selected.tolist():
        side = generator.randrange(4)
        size = box_sizes(boxes[index])
        frac = generator.uniform(.14,.24)
        axis = side//2
        amount = max(1,round(frac*GRID))
        if side==0:
            start[index,:,:amount] = 0
            target[index,:,:amount] = 0
        elif side==1:
            start[index,:,-amount:] = 0
            target[index,:,-amount:] = 0
        elif side==2:
            start[index,:amount] = 0
            target[index,:amount] = 0
        else:
            start[index,-amount:] = 0
            target[index,-amount:] = 0
        endpoint = axis if side%2==0 else axis+2
        direction = 1 if side%2==0 else -1
        backup[index,endpoint] += direction*frac*size[axis]
        shift[index] = (full[index]-box_centers(backup[index]))/box_sizes(backup[index])
    return start.flatten(1,2),backup,target.flatten(1),shift,selected


def objective(model,raw,generator):
    ex = tensor_sample(raw)
    dets = ex["dets"]
    boxes = dets[:,:4]
    feature,visibility,shift = model.encode(ex["tokens"],boxes,ex["groups"])
    quality = visibility.sigmoid().mean(1) if model.has_mask else torch.ones(len(boxes),device=boxes.device)
    q = slice(ex["start"],None)
    ids = ex["ids"]
    memory = model.combine(feature[ids],ex["valid"],ex["age"],quality[ids])
    valid = ex["valid"]
    ages = ex["age"]
    age = torch.where(valid,ages,100).amin(1) if len(memory) else ages.new_empty((0,))
    prediction = correction(boxes[ex["last"]],shift[ex["last"]])
    current_box = correction(boxes[q],shift[q])
    logits = model.logits(feature[q],memory,current_box,prediction,dets[q,4],quality[q],age)
    zero = feature.sum()*0
    pieces = dict(assoc=zero,id=zero,visibility=zero,shift=zero,separation=zero)
    if len(memory) and len(logits):
        row_logits = torch.cat((logits,model.row_null.expand(len(logits),1)),1)
        col_logits = torch.cat((logits.T,model.col_null.expand(len(memory),1)),1)
        pieces["assoc"] = .5*(F.cross_entropy(row_logits,ex["row_target"])+F.cross_entropy(col_logits,ex["col_target"]))
        positives = ex["positives"]
        q_has = positives.any(1)
        similarity = (feature[q]@memory.T)/.12
        if q_has.any():
            chosen = similarity[q_has]
            pieces["id"] = (torch.logsumexp(chosen,dim=1)-
                            torch.logsumexp(chosen.masked_fill(~positives[q_has],-torch.inf),dim=1)).mean()
    if model.has_mask:
        supervised = ex["labels"]>=0
        if supervised.any():
            pieces["visibility"] = F.binary_cross_entropy_with_logits(visibility[q][supervised],ex["pseudo"][supervised])
            from s22_model import box_iou
            overlaps = box_iou(boxes[q],boxes[q])>=.30
            disjoint = (ex["labels"][:,None]!=ex["labels"][None,:])&supervised[:,None]&supervised[None,:]&overlaps
            similarity = feature[q]@feature[q].T
            if disjoint.any():
                pieces["separation"] = F.relu(similarity[disjoint]-.30).mean()
            augmented,bboxes,mask,offset,selected = synthesize(ex["tokens"][q],boxes[q],ex["pseudo"],supervised,generator)
            _,synthetic,synthetic_shift = model.encode(augmented,bboxes,ex["groups"][q])
            pieces["visibility"] = .5*(pieces["visibility"]+
                F.binary_cross_entropy_with_logits(synthetic[selected],mask[selected]))
            if model.has_shift:
                pieces["shift"] = F.smooth_l1_loss(synthetic_shift[selected],offset[selected],beta=.05)
    total = sum(LOSS_WEIGHTS[key]*value for key,value in pieces.items())
    return total,pieces


def calibrate(run_id,physical):
    require_gpu(physical)
    data = TrainSequences()
    if not data.calibrate:
        raise RuntimeError("missing train-only calibration data")
    candidates = [0.25,0.40,0.55]
    errors = dict.fromkeys(candidates,0)
    used = 0
    for seq,frame in data.calibrate:
        ex = data.sample(seq,frame)
        if not len(ex["last"]):
            continue
        truth = ex["row_target"]
        detections = ex["dets"]
        q = slice(ex["start"],None)
        features = ex["tokens"].astype(np.float32).mean(1)
        features /= np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-6)
        compare = np.clip((features[q]@features[ex["last"]].T+1)/2,0,1)
        metric = numpy_iou(detections[q,:4],detections[ex["last"],:4])
        used += len(truth)
        for k in candidates:
            scores = (1-k)*metric+k*compare
            found = np.full(len(truth),len(ex["last"]))
            for a,b in one_to_one(scores,.35):
                found[a] = b
            errors[k] += int(np.sum(found!=truth))
    if not used:
        raise RuntimeError("empty train-only calibration denominator")
    selected = min(candidates,key=lambda k:(errors[k],k))
    json_dump(RUN/f"{run_id}.json",dict(run_id=run_id,selected_weight=selected,errors=errors,
              attempts=len(data.calibrate),query_denominator=used,split="held-back train32 suffixes only",
              held_sequences=sorted({seq for seq,_ in data.calibrate})))


def train(condition,run_id,physical,smoke):
    require_gpu(physical)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    trial = RUN/"train"/run_id
    trial.mkdir(parents=True)
    if not smoke:
        recipe = read(RUN/"runtime_lock.json")
        if recipe["training"][condition]["run_id"]!=run_id:
            raise RuntimeError("training run differs from resolved lock")
    data = TrainSequences()
    model = VisibilityAssociation(condition).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    epochs = 1 if smoke else EPOCHS
    total_steps = smoke or (math.ceil(len(data.fit)/BATCH)*epochs)
    generator = random.Random(SEED+19)
    begun = time.monotonic()
    order = list(data.fit)
    counters = {"step":0,"samples":0}
    with (trial/"steps.jsonl").open("x",buffering=1) as history:
        for epoch in range(1,epochs+1):
            random.Random(SEED+epoch).shuffle(order)
            for start in range(0,len(order),BATCH):
                batch = order[start:start+BATCH]
                optimizer.zero_grad(set_to_none=True)
                pieces = []
                for seq,frame in batch:
                    total,losses = objective(model,data.sample(seq,frame),generator)
                    if not torch.isfinite(total).item():
                        raise RuntimeError("nonfinite S22 training loss")
                    (total/len(batch)).backward()
                    pieces.append({"loss":float(total.detach()),**{k:float(v.detach()) for k,v in losses.items()}})
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0,error_if_nonfinite=True))
                optimizer.step()
                counters["step"] += 1
                counters["samples"] += len(batch)
                lr = LR*(.10+.90*.5*(1+math.cos(math.pi*counters["step"]/total_steps)))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                row = dict(epoch=epoch,step=counters["step"],samples=counters["samples"],lr=lr,grad_norm=norm,
                           elapsed=time.monotonic()-begun,**{k:sum(x[k] for x in pieces)/len(batch) for k in pieces[0]})
                history.write(json.dumps(row,allow_nan=False)+"\n")
                if counters["step"]%100==0:
                    print(condition,row,flush=True)
                if smoke and counters["step"]==smoke:
                    break
    if counters["step"]!=total_steps:
        raise RuntimeError("training update coverage mismatch")
    payload = dict(condition=condition,epochs=epochs,steps=total_steps,samples=counters["samples"],
                   full_train_items_per_epoch=len(data.fit) if not smoke else None,
                   elapsed_seconds=time.monotonic()-begun,max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   parameters=sum(p.numel() for p in model.parameters()))
    if not smoke:
        path = trial/"final.pt"
        model = model.cpu()
        torch.save(model.state_dict(),path)
        reload = VisibilityAssociation(condition)
        reload.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        if any(not torch.equal(value,reload.state_dict()[key]) for key,value in model.state_dict().items()):
            raise RuntimeError("CPU checkpoint reload mismatch")
        payload.update(checkpoint=str(path),checkpoint_sha256=sha256_file(path),cpu_reload_difference=0.0)
    json_dump(trial/"summary.json",payload)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    cmd=parser.add_subparsers(dest="action",required=True)
    c=cmd.add_parser("calibrate")
    c.add_argument("run_id")
    c.add_argument("physical",type=int)
    t=cmd.add_parser("train")
    t.add_argument("condition",choices=CONDITIONS[1:])
    t.add_argument("run_id")
    t.add_argument("physical",type=int)
    t.add_argument("--smoke",type=int,default=0)
    args=parser.parse_args()
    if args.action=="calibrate":
        calibrate(args.run_id,args.physical)
    else:
        train(args.condition,args.run_id,args.physical,args.smoke)
