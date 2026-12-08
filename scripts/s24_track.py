#!/usr/bin/env python3
"""S24 frozen inference, penalized train-only calibration, and causal rollouts."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from s22_model import numpy_iou
from s22_train import gts, one_to_one
from s22b_track import identity_proxy
from s23_model import Association
from s23_track import Tracker, encode_frame, native_rollout
from s24_assets import B0, B0M, B1, B2, BASE, EXT_ARMS, RECAL, RUN, STATIC, STRICT, key, metadata, read, require_gpu, sequence_data, sha256_file

WEIGHTS = (.25, .40, .55)
HIGH = (.35, .43, .51, .58)
LOW = (.30, .38, .46)
OLD = (.25, .35, .30)
DEFAULT_MOTION = (0., .35, .30)


class PolicyTracker(Tracker):
    def __init__(self, model, calibration, strict):
        super().__init__(model, calibration)
        self.strict = strict

    def step(self, frame, raw, encoded, collect):
        rows, events, obs = super().step(frame, raw, encoded, collect or self.strict)
        if self.strict:
            high_ids = {identity for det, identity, _, _ in events if raw[det, 4] > .60}
            emitted = [(row, point) for row, point in zip(rows, obs) if point[0] in high_ids]
            rows = [row for row, _ in emitted]
            obs = [point for _, point in emitted]
        return rows, events if collect else [], obs


def encode(condition, model, raw, feature, device="cuda"):
    if condition == B0M:
        boxes = torch.as_tensor(raw[:, :4],device=device)
        return boxes, boxes.new_zeros((len(raw),1)), boxes.new_ones(len(raw))
    return encode_frame(model,raw,torch.from_numpy(np.array(feature,copy=True)).to(device))


def load_model(condition, seed, jurisdiction):
    if condition not in (B1,B2):
        return None,None
    name=key(condition,seed)
    if jurisdiction=="sports":
        info=read(RUN/"sports_training"/name/"summary.json")
        path,digest=Path(info["checkpoint"]),info["checkpoint_sha256"]
    else:
        info=read(RUN/"source_audit.json")["checkpoints"][name]
        path,digest=Path(info["path"]),info["sha256"]
    if sha256_file(path)!=digest:
        raise RuntimeError("frozen or sports checkpoint SHA mismatch")
    model=Association(condition).cuda().eval()
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
    return model,digest


def get_calibration(condition, seed, preset, jurisdiction):
    if condition==B0:
        return None
    arm=key(condition,seed)
    if preset!=BASE or jurisdiction=="sports":
        name="sports_calibration" if jurisdiction=="sports" else "calibration"
        row=read(RUN/name/arm/"summary.json")
        if row["condition"]!=condition or row["seed"]!=seed:
            raise RuntimeError("calibration artifact differs from requested policy")
        return tuple(row["selected"])
    if condition==B0M:
        return DEFAULT_MOTION
    if condition==STATIC:
        return OLD
    return tuple(read(RUN/"source_audit.json")["checkpoints"][arm]["calibration"])


@torch.inference_mode()
def calibrate(condition,seed,physical,jurisdiction,detector):
    require_gpu(physical)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    scope, stride=("sports_train",9) if jurisdiction=="sports" else ("train",8)
    directory=RUN/("sports_calibration" if scope=="sports_train" else "calibration")/key(condition,seed)
    directory.mkdir(parents=True)
    model,digest=load_model(condition,seed,jurisdiction)
    all_rows=metadata(scope)
    suffixes=sorted(all_rows)[::stride]
    grid={t:Counter() for t in product((0.,) if condition==B0M else WEIGHTS,HIGH,LOW) if t[2]<=t[1]}
    ranges={}
    start=time.monotonic()
    for seq in suffixes:
        info=all_rows[seq]
        boxes,offsets,tokens=sequence_data(scope,seq,detector)
        final=len(offsets)-1
        first=final-127
        if first<=1:
            raise RuntimeError("train suffix shorter than 128 frames plus fit")
        gt=Path(info["path"])/"gt/gt.txt"
        if sha256_file(gt)!=info["gt_sha256"]:
            raise RuntimeError("train calibration GT SHA differs")
        labels=gts(gt)
        ranges[seq]=[first,final]
        cache=[]
        for f in range(first,final+1):
            a,b=offsets[f-1:f+1]
            raw=boxes[a:b]
            cache.append((raw,encode(condition,model,raw,None if condition==B0M else tokens[a:b])))
        for config,score in grid.items():
            tracker=PolicyTracker(model,config,False)
            pairs,previous=Counter(),{}
            for i,(raw,encoded) in enumerate(cache,1):
                _,_,out=tracker.step(i,raw,encoded,False)
                truth=labels.get(first+i-1,np.empty((0,5),dtype=np.float32))
                prediction=np.asarray(out,dtype=np.float32).reshape(-1,5)
                score.update(frames=1,gt=len(truth),pred=len(prediction))
                for x,y in one_to_one(numpy_iou(truth[:,1:],prediction[:,1:]),.50):
                    ident,track=int(truth[x,0]),int(prediction[y,0])
                    pairs[(ident,track)]+=1
                    score["switches_proxy"]+=int(ident in previous and previous[ident]!=track)
                    previous[ident]=track
            score["idtp_proxy"]+=identity_proxy(pairs)
        print(key(condition,seed),scope,seq,first,final,flush=True)
    trials=[]
    for config,tally in grid.items():
        proxy=200*tally["idtp_proxy"]/(tally["gt"]+tally["pred"])
        penalty=5*max(0,tally["pred"]-tally["gt"])/max(1,tally["gt"])
        value=proxy-.15*tally["switches_proxy"]-penalty
        trials.append(dict(parameters=list(config),matched_idf1_proxy=proxy,objective=value,excess_prediction_penalty=penalty,
                           switches_proxy=tally["switches_proxy"],gt=tally["gt"],pred=tally["pred"],
                           idtp_proxy=tally["idtp_proxy"],frames=tally["frames"]))
    chosen=min(trials,key=lambda x:(-x["objective"],x["switches_proxy"],-x["parameters"][1],
                                   -x["parameters"][2],x["parameters"][0]))
    (directory/"summary.json").write_text(json.dumps(dict(condition=condition,seed=seed,scope=scope,
        suffixes=ranges,selected=chosen["parameters"],chosen=chosen,candidates=trials,weight_sha256=digest,
        dev_val_test_read=False,elapsed_seconds=time.monotonic()-start),indent=2)+"\n")


@torch.inference_mode()
def rollout(condition, model, config, strict, boxes, offsets, tokens, item, collect, stop=None):
    if stop is not None:
        boxes,offsets=boxes[:offsets[stop]].copy(),offsets[:stop+1].copy()
        if condition not in (B0,B0M):
            tokens=tokens[:len(boxes)].copy()
    if condition==B0:
        return native_rollout(boxes,offsets,item)
    tracker=PolicyTracker(model,config,strict)
    timeline, events=[],[]
    for f,(a,b) in enumerate(zip(offsets,offsets[1:]),1):
        raw=boxes[a:b]
        encoded=encode(condition, model, raw, None if condition==B0M else tokens[a:b])
        rows,log,_=tracker.step(f,raw,encoded,collect)
        timeline.extend(rows)
        if collect:
            events.append(dict(frame=f,associations=log))
    return timeline,events


def run(condition, seed, scope, preset, jurisdiction, detector, attempt, physical):
    if condition==B0:
        if physical!=-1:
            raise RuntimeError("native baseline requires CPU controller")
    else:
        require_gpu(physical)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    model,digest=load_model(condition,seed,jurisdiction)
    config=get_calibration(condition,seed,preset,jurisdiction)
    source=metadata(scope)
    evidence=RUN/"rollouts"/attempt
    evidence.mkdir(parents=True)
    folder=RUN/"trackers"/scope/attempt
    folder.mkdir(parents=True)
    verdict={}
    start=time.monotonic()
    for seq,item in sorted(source.items()):
        boxes,offsets,tokens=sequence_data(scope,seq,detector)
        lines,logs=rollout(condition,model,config,preset==STRICT,boxes,offsets,tokens,item,True)
        if len(offsets)!=item["frames"]+1:
            raise RuntimeError("rollout frame count differs")
        prefix=None
        if seq==min(source):
            prefix,_=rollout(condition,model,config,preset==STRICT,boxes,offsets,tokens,item,False,200)
            expected=[line for line in lines if int(line.split(",",1)[0])<=200]
            if prefix!=expected or len(offsets)<=201:
                raise RuntimeError("first 200-frame trajectory prefix differs")
            prefix=dict(frames=200,rows=len(prefix),sha256=hashlib.sha256("".join(prefix).encode()).hexdigest())
        path=folder/f"{seq}.txt"
        path.write_text("".join(lines))
        counts=Counter()
        if logs:
            with (evidence/f"{seq}.jsonl").open("x") as stream:
                for row in logs:
                    for _,_,_,stage in row["associations"]:
                        counts[stage]+=1
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
        verdict[seq]=dict(frames=item["frames"],rows=len(lines),sha256=sha256_file(path),prefix=prefix,
                          assignments=dict(counts),gt_read=False)
        print(attempt,seq,item["frames"],len(lines),flush=True)
    out=dict(status="COMPLETE",condition=condition,seed=seed,preset=preset,jurisdiction=jurisdiction,scope=scope,
             detector=detector,calibration=config,checkpoint_sha256=digest,gt_read=False,sequences=verdict,
             elapsed_seconds=time.monotonic()-start,trackers=str(folder))
    (evidence/"summary.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","calibrate"))
    parser.add_argument("condition",choices=tuple(sorted({arm for arm,seed in EXT_ARMS})))
    parser.add_argument("seed",type=int)
    parser.add_argument("physical",type=int)
    parser.add_argument("jurisdiction",choices=("dance","sports"))
    parser.add_argument("detector",choices=("s21","coco"))
    parser.add_argument("--scope")
    parser.add_argument("--preset",choices=(BASE,RECAL,STRICT))
    parser.add_argument("--attempt")
    args=parser.parse_args()
    if args.action=="calibrate":
        calibrate(args.condition,args.seed,args.physical,args.jurisdiction,args.detector)
    else:
        run(args.condition,args.seed,args.scope,args.preset,args.jurisdiction,args.detector,args.attempt,args.physical)
