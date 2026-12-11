"""MOT17 half-split frozen-detector features and matched native/Hybrid head evaluation."""
import argparse
import copy
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
import s26_trackers as native
import s26_detector as detector
from s24_track import PolicyTracker
from s30_v2_student import NATIVE_DATASET
from s31_common import *
from s31_hybrid import HybridTracker
from s31_acceptance import truncate,rollout as hybrid_rollout
from s31_runtime import load_frozen

ALIASES={}

class MotDataset(NATIVE_DATASET):
    def __init__(self,kind):
        self.kind=kind;inv=read(native.RUN/'input_inventory.json');self.data={};self.fit=[];self.calibration=inv['train40_calibration_suffixes']
        for seq,meta in sorted(inv['sequences']['train'].items()):
            path=Path(meta['path'])/'gt/gt.txt'
            if sha(path)!=meta['gt_sha256']:raise RuntimeError('MOT17 train-half GT changed')
            reader=native.FeatureReader('train',seq,kind=kind);self.data[seq]=(reader,native.gts(path))
            end=self.calibration[seq][0]-1
            self.fit.extend((seq,f) for f in range(13,end+1,2) if reader.offsets[f]>reader.offsets[f-1])
        if len(self.calibration)!=7 or len(self.data)!=7 or not self.fit:raise RuntimeError('MOT17 half-split sampler coverage invalid')


def feature_extract(split,names,physical):
    dev=worker_device(physical);cv2.setNumThreads(1)
    lock=read(RUN/'mot17_runtime_lock.json');weight=lock['detector']
    if sha(weight['path'])!=weight['sha256']:raise RuntimeError('MOT17 approved detector checksum differs')
    if weight.get('num_classes',1)==80:
        original_factory=detector.experiment
        def coco_experiment():
            exp=original_factory();exp.num_classes=80;return exp
        detector.experiment=coco_experiment
        try:model=detector.StageBDetector(dev,Path(weight['path']),extract_roi=True)
        finally:detector.experiment=original_factory
        original_postprocess=model.postprocess
        def person_only(outputs,unused_num_classes,*args,**kwargs):
            results=original_postprocess(outputs,80,*args,**kwargs)
            return [r[r[:,6]==0] if r is not None else None for r in results]
        model.postprocess=person_only
    else:model=detector.StageBDetector(dev,Path(weight['path']),extract_roi=True)
    for seq in names:
        meta=lock['sequences'][split][seq];dest=RUN/'mot17_features'/split/seq;dest.mkdir(parents=True,exist_ok=False);counts=[]
        with (dest/'boxes.bin').open('xb') as b,(dest/'roi.bin').open('xb') as r:
            for frame in range(1,meta['frames']+1):
                img=cv2.imread(str(Path(meta['path'])/'img1'/f'{frame:06d}.jpg'))
                if img is None:raise RuntimeError('MOT17 missing image')
                box,roi=model(img,conf_min=.10)
                if not np.isfinite(roi).all():raise RuntimeError('MOT17 nonfinite ROI')
                box.tofile(b);roi.tofile(r);counts.append(len(box))
        np.savez(dest/'index.npz',offsets=np.r_[0,np.cumsum(counts,dtype=np.int64)])
        write(dest/'summary.json',dict(frames=meta['frames'],boxes=sum(counts),gt_read=False,conf_min=.10,nms_iou=.70,roi_dtype='float16',roi_shape=[256,7,7],physical_gpu=physical,
              detector_sha256=weight['sha256'],sha256={n:sha(dest/n) for n in ('boxes.bin','roi.bin','index.npz')}))
        print('MOT17_FEATURE',split,seq,flush=True)


def bind(root,seed,create=False):
    global ALIASES
    lock=read(RUN/'mot17_runtime_lock.json');train=lock['sequences']['train'];val=lock['sequences']['val']
    ALIASES={f'mot17_{i:04d}':seq for i,seq in enumerate(sorted(train))}
    inv=dict(sequences={'train':{a:train[s] for a,s in ALIASES.items()},'val':val},train40_calibration_suffixes={a:[max(14,int(train[s]['frames']*.85)+1),train[s]['frames']] for a,s in ALIASES.items()})
    if create:root.mkdir(parents=True,exist_ok=False);write(root/'input_inventory.json',inv)
    native.RUN=root;native.SEED=seed;detector.SEED=seed;native.PairTrainDataset=MotDataset
    native.feature_folder=lambda split,seq:RUN/'mot17_features'/split/(ALIASES[seq] if split=='train' else seq)
    return inv


@torch.inference_mode()
def evaluate(model,digest,root,target,mode,seed,physical):
    dev=torch.device('cuda:0');inv=bind(root,seed,create=True);arm='B1_PAFPN_RT' if target=='B1' else 'B2_PAFPN_RT'
    native.load_trained_model=lambda arm,dev,allow_untrained=False:(model,digest)
    base=HybridTracker if mode=='hybrid' else PolicyTracker
    class Strict(base):
        def __init__(self,model,calibration,strict):super().__init__(model,calibration,True)
    native.PolicyTracker=Strict
    native.calibrate(arm,physical)
    rec=read(root/'calibration'/arm/'summary.json');rec.update(scope='MOT17_train_half_last15percent_all7',actual_frames=sum(b-a+1 for a,b in inv['train40_calibration_suffixes'].values()),target_domain_calibration_GT=True)
    write(root/'calibration'/arm/'summary.json',rec)
    native.eval_val(arm,physical,sorted(inv['sequences']['val']))
    seq=min(inv['sequences']['val']);reader=truncate(native.FeatureReader('val',seq),200)
    if mode=='hybrid':short,_=hybrid_rollout(model,rec['selected'],reader,200,dev)
    else:short,_=native.rollout_sequence(arm,model,rec['selected'],reader,dict(frames=200),dev,collect=False)
    expected=[r for r in (root/'val_trackers'/arm/f'{seq}.txt').read_text().splitlines(keepends=True) if int(r.split(',')[0])<=200]
    if short!=expected:raise RuntimeError('MOT17 physical prefix mismatch')
    write(root/'receipt.json',dict(status='COMPLETED',target=target,seed=seed,mode=mode,checkpoint_sha256=digest,gt_read=False,target_domain_train_tail_calibration=True,
          sequences={s:read(root/'val_trackers'/arm/f'{s}.json') for s in inv['sequences']['val']},
          prefix=dict(status='PASS',frames=200,sha256=hashlib.sha256(''.join(short).encode()).hexdigest())))


def head(lane,target,seed,physical):
    dev=worker_device(physical);root=RUN/'mot17_heads'/lane/target/f'seed{seed}'
    arm='B1_PAFPN_RT' if target=='B1' else 'B2_PAFPN_RT'
    if lane=='indomain':
        fitroot=root/'fit';bind(fitroot,seed,create=True);native.train_pair(arm,physical)
        model,digest=native.load_trained_model(arm,dev)
    else:model,digest=load_frozen('dance',target,seed,dev)
    for mode in ('plain','hybrid'):evaluate(model,digest,root/mode,target,mode,seed,physical)


@torch.inference_mode()
def controls(physical):
    dev=worker_device(physical);root=RUN/'mot17_controls';root.mkdir();meta=read(RUN/'mot17_runtime_lock.json')['sequences']['val']
    native.feature_folder=lambda split,seq:RUN/'mot17_features'/split/seq
    for condition in ('B0_OCSORT_USEBYTE','B0_HYBRID_MOTION'):
        dest=root/condition;dest.mkdir();records={}
        for seq,item in sorted(meta.items()):
            reader=native.FeatureReader('val',seq,kind=None)
            if condition=='B0_OCSORT_USEBYTE':lines,_=native.native_rollout(reader.boxes,reader.offsets,item)
            else:lines,_=hybrid_rollout(None,(0.,.35,.30),reader,item['frames'],dev)
            path=dest/f'{seq}.txt';path.write_text(''.join(lines));records[seq]=dict(frames=item['frames'],sha256=sha(path),rows=len(lines))
        write(dest/'receipt.json',dict(status='COMPLETED',condition=condition,seed=0,gt_read=False,sequences=records))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['extract','head','controls']);p.add_argument('--split');p.add_argument('--sequences');p.add_argument('--lane',choices=['transfer','indomain']);p.add_argument('--target',choices=['B1','Y2']);p.add_argument('--seed',type=int);p.add_argument('--physical',type=int,required=True);a=p.parse_args()
    if a.action=='extract':feature_extract(a.split,a.sequences.split(','),a.physical)
    elif a.action=='head':head(a.lane,a.target,a.seed,a.physical)
    else:controls(a.physical)
