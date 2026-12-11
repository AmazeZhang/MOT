"""Train-only Hybrid-OC calibration, causal full rollouts and GPU1 online profile."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
import s26_trackers as native
import s26_detector as detector
from s31_common import *
from s31_runtime import load_frozen,bind_reader
from s31_hybrid import HybridTracker
from s31_acceptance import rollout,truncate


def identity(target):return {'B0':'B0_HYBRID_MOTION','B1':'B1_HYBRID_PAFPN_RT','Y2':'B2_HYBRID_PAFPN_RT','OCC':'B2_HYBRID_SAM2_OCC_ONLY'}[target]
def root_for(domain,target,seed):return RUN/'hybrid'/domain/target/f'seed{seed}'


def configure(domain,target,seed,device,create=False):
    pre=read(RUN/'preflight.json');scope='dance' if domain=='dance' else 'sports'
    meta=pre['sequences'][scope+'_train'];val=pre['sequences'][scope+'_val'];root=root_for(domain,target,seed)
    if create:
        root.mkdir(parents=True,exist_ok=False)
        held=sorted(meta)[::8 if domain=='dance' else 9]
        write(root/'input_inventory.json',dict(sequences={'train':meta,'val':val},train40_calibration_suffixes={s:[meta[s]['frames']-127,meta[s]['frames']] for s in held}))
    native.RUN=root;native.SEED=seed;detector.SEED=seed;bind_reader(domain)
    model,digest=(None,None) if target=='B0' else load_frozen(domain,target,seed,device)
    return model,digest,root,val


def calibrate(domain,target,seed,device,physical):
    model,digest,root,val=configure(domain,target,seed,device,create=True)
    if model is None:
        cfg=[0.,.35,.30];write(root/'calibration.json',dict(selected=cfg,scope='fixed_motion_control',fit=False,ocr_min=.25))
    else:
        native.load_trained_model=lambda arm,dev,allow_untrained=False:(model,digest)
        class StrictHybrid(HybridTracker):
            def __init__(self,model,calibration,strict):super().__init__(model,calibration,True)
        native.PolicyTracker=StrictHybrid
        arm='B1_PAFPN_RT' if target=='B1' else 'B2_PAFPN_RT'
        native.calibrate(arm,physical)
        rec=read(root/'calibration'/arm/'summary.json');cfg=rec['selected'];rec['policy']='STRICT_HIGH_EMIT';rec['domain']=domain;rec['head_retrained']=False
        write(root/'calibration.json',rec)
    return model,digest,root,val,cfg


@torch.inference_mode()
def run(domain,target,seed,physical):
    dev=worker_device(physical);model,digest,root,val,cfg=calibrate(domain,target,seed,dev,physical)
    dest=root/'trackers';dest.mkdir();records={}
    for seq,meta in sorted(val.items()):
        reader=native.FeatureReader('val',seq,kind=None if model is None else 'pafpn')
        lines,stats=rollout(model,cfg,reader,meta['frames'],dev)
        prefix=None
        if seq==min(val):
            short,_=rollout(model,cfg,truncate(reader,200),200,dev)
            if short!=[r for r in lines if int(r.split(',')[0])<=200]:raise RuntimeError('Hybrid calibrated physical prefix failed')
            prefix=dict(status='PASS',frames=200,sha256=hashlib.sha256(''.join(short).encode()).hexdigest())
        path=dest/f'{seq}.txt';path.write_text(''.join(lines));records[seq]=dict(frames=meta['frames'],rows=len(lines),sha256=sha(path),stats=stats,prefix=prefix)
        print('HYBRID_DONE',domain,target,seed,seq,flush=True)
    write(root/'receipt.json',dict(status='COMPLETED',domain=domain,condition=identity(target),seed=seed,sequences=records,calibration=cfg,checkpoint_sha256=digest,
          gt_read=False,sam2_calls=0,detector_retrained=False,head_retrained=False,physical_gpu=physical))


@torch.inference_mode()
def profile(target,seed,physical):
    import cv2,time
    if physical!=1:raise RuntimeError('Online profiles only physical GPU1')
    dev=worker_device(physical);cv2.setNumThreads(1)
    model,digest,root,val=configure('dance',target,seed,dev)
    cfg=read(root/'calibration.json')['selected'];seq=min(val);meta=val[seq]
    from s26_detector import StageBDetector,final_checkpoint
    live=StageBDetector(dev,final_checkpoint(),extract_roi=model is not None);tracker=HybridTracker(model,cfg,True)
    reader=native.FeatureReader('val',seq,kind=None);times=[];torch.cuda.reset_peak_memory_stats(dev)
    for frame in range(1,meta['frames']+1):
        img=cv2.imread(str(Path(meta['path'])/'img1'/f'{frame:08d}.jpg'))
        boxes,roi,(td,tr)=live(img,profile=True)
        cached=reader.get_boxes(reader.slice_indices(frame,frame))
        if boxes.shape!=cached.shape or not np.allclose(boxes,cached,atol=1e-4,rtol=1e-4):raise RuntimeError('Online detection differs from exact frozen cache')
        torch.cuda.synchronize(dev);start=time.perf_counter();b=torch.as_tensor(boxes[:,:4],device=dev)
        if model is None:encoded=(b,b.new_zeros((len(boxes),1)),b.new_ones(len(boxes)))
        elif len(boxes):
            feat,logits,_=model.encode(roi.flatten(2).transpose(1,2),b,torch.zeros(len(boxes),dtype=torch.long,device=dev));encoded=(b,feat,model.quality(logits))
        else:encoded=(b,b.new_empty((0,128)),b.new_ones(0))
        tracker.step(frame,boxes,encoded,False);torch.cuda.synchronize(dev);ta=time.perf_counter()-start
        if frame>20:times.append((td,tr,ta))
    array=np.array(times);mean=array.mean(0)*1000;total=float(mean.sum())
    write(RUN/'efficiency'/f'{identity(target)}_s{seed}.json',dict(condition=identity(target),seed=seed,sequence=seq,physical_gpu=1,measured_frames=len(times),warmup_frames=20,
          detector_ms=float(mean[0]),feature_ms=float(mean[1]),association_ms=float(mean[2]),ms_per_frame=total,fps=1000/total,peak_vram_gib=torch.cuda.max_memory_allocated(dev)/2**30,
          gt_read=False,checkpoint_sha256=digest,definition='same S26 online frozenYOLOX+ROI+head+association; decode excluded; batched1',stats=tracker.stats))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','profile']);p.add_argument('--domain',choices=['dance','sports'],default='dance');p.add_argument('--target',choices=['B0','B1','Y2','OCC'],required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--physical',type=int,required=True)
    a=p.parse_args()
    if a.action=='run':run(a.domain,a.target,a.seed,a.physical)
    else:profile(a.target,a.seed,a.physical)
