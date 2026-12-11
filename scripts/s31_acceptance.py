"""S31 analytic/causal gates, distinct from research metrics."""
import argparse
import copy
import hashlib
import numpy as np
import torch
import s26_trackers as native
from s31_common import *
from s31_hybrid import HybridTracker,hmiou
from s31_runtime import load_frozen,bind_reader


def cpu_tests():
    a=np.array([[0,0,10,10],[0,0,10,20]],np.float32)
    h=hmiou(a,a)
    assert np.allclose(h.diagonal(),1) and np.allclose(h,h.T) and np.all(h>=0) and np.all(h<=1)
    # Exercise real missing-observation ORU, shared by predecessor and new front-end.
    tracker=HybridTracker(None,(0.,.35,.30),True)
    identity=None;frozen_observed=False
    for frame in range(1,8):
        raw=np.empty((0,5),np.float32) if frame in (4,5) else np.array([[frame,0,frame+20,40,.95]],np.float32)
        box=torch.from_numpy(raw[:,:4]);encoded=(box,torch.ones((len(raw),1)),torch.ones(len(raw)))
        _,events,_=tracker.step(frame,raw,encoded,True)
        if events:
            if identity is None:identity=events[0][1]
            assert events[0][1]==identity
        if frame==5:frozen_observed=tracker.entries[0].native.kf.attr_saved is not None
    assert frozen_observed and tracker.stats['oru_gap_reconnections']>=1
    assert np.isfinite(tracker.entries[0].native.kf.x).all()
    write(RUN/'hybrid_cpu_acceptance.json',dict(status='PASS',at=now(),analytic=['HMIoU identity/symmetry/bounds'],
          actual_gap_recovery=tracker.stats,oru_frozen_state_seen=frozen_observed,
          oru_implementation='shared unmodified OC-SORT KalmanFilterNew freeze/unfreeze; no second ORU',
          ocm='official angular-normalized direction:0.20*(0.5-acos(cos)/pi)*confidence',
          baseline_note='S27 already calls native.update(None), so already benefits from ORU; not an ORU ablation'))


@torch.inference_mode()
def rollout(model,cfg,reader,frames,device):
    tracker=HybridTracker(model,cfg,True);rows=[]
    for f in range(1,frames+1):
        sel=reader.slice_indices(f,f);raw=reader.get_boxes(sel)
        if model is None:
            box=torch.from_numpy(raw[:,:4]).to(device);encoded=(box,box.new_zeros((len(raw),1)),box.new_ones(len(raw)))
        else:encoded=native.encode_pair_frame(model,raw,reader.get_tokens(sel),device)
        out,_,_=tracker.step(f,raw,encoded,False);rows.extend(out)
    return rows,tracker.stats


def truncate(reader,frames):
    r=copy.copy(reader);n=int(reader.offsets[frames]);r.boxes=np.array(reader.boxes[:n],copy=True)
    r.roi=np.array(reader.roi[:n],copy=True) if reader.roi is not None else None
    r.offsets=reader.offsets[:frames+1].copy();r.frames=frames;r.keep=None;return r


def prefix(physical):
    dev=worker_device(physical);bind_reader('dance');pre=read(RUN/'preflight.json');seq=min(pre['sequences']['dance_val']);records=[]
    for target,seed in [('B0',0)]+[(t,s) for t in ('B1','Y2') for s in (13,37,73)]:
        reader=native.FeatureReader('val',seq,kind=None if target=='B0' else 'pafpn')
        model,digest=(None,None) if target=='B0' else load_frozen('dance',target,seed,dev)
        full,stats=rollout(model,(0.,.35,.30) if model is None else (.4,.43,.30),truncate(reader,220),220,dev)
        short,_=rollout(model,(0.,.35,.30) if model is None else (.4,.43,.30),truncate(reader,200),200,dev)
        if short!=[r for r in full if int(r.split(',')[0])<=200]:raise RuntimeError('Hybrid physical prefix mismatch')
        records.append(dict(target=target,seed=seed,frames=200,sha256=hashlib.sha256(''.join(short).encode()).hexdigest(),stats=stats,weight_sha256=digest))
    write(RUN/'hybrid_prefix_gate.json',dict(status='PASS',at=now(),physical_gpu=physical,gt_read=False,sequence=seq,records=records,
          meaning='engineering prefix equality at fixed non-selected calibration; no tracking research score'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cpu','prefix']);p.add_argument('--physical',type=int,default=1);a=p.parse_args()
    if a.action=='cpu':cpu_tests()
    else:prefix(a.physical)
