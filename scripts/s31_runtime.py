"""Bind the unchanged native student recipe and frozen heads to S31 output paths."""
import argparse
from pathlib import Path
import numpy as np
import torch
import s26_trackers as native
import s30_v2_student as old
from s31_common import *
from s31_hybrid import HybridTracker
from s24_track import PolicyTracker


class OccDataset(old.NATIVE_DATASET):
    def __init__(self,kind):
        super().__init__(kind);self.teacher={}
        scope='dance_train' if old.DOMAIN=='dance' else 'sports_train'
        for alias in self.data:
            path=RUN/'occ_targets'/scope/old.ALIASES[alias]/'targets.npz'
            record=read(path.with_name('summary.json'))
            if sha(path)!=record['target_sha256']:raise RuntimeError('OCC target hash changed')
            with np.load(path,allow_pickle=False) as a:rows=a['det_targets']
            self.teacher[alias]={int(r[1]):(int(r[0]),int(r[2]),r[3:].copy()) for r in rows}
    def sample(self,seq,frame,epoch):
        sample=super().sample(seq,frame,epoch);reader,_=self.data[seq]
        for j,g in enumerate(sample['labels']):
            if g<0:continue
            f,ident,target=self.teacher[seq][int(reader.offsets[frame-1])+j]
            if f!=frame or ident!=g:raise RuntimeError('OCC target matching differs from native sample')
            sample['visibility'][j]=target
        return sample


def bind(domain,target,seed,create=False):
    old.RUN=RUN;old.worker_device=worker_device;old.DistillDataset=OccDataset
    return old.bind(domain,target,seed,create)


def load_frozen(domain,target,seed,device):
    if target=='OCC':
        root=RUN/'students'/domain/'OCC'/f'seed{seed}'
        fit=read(root/'pair_fit/B2_PAFPN_RT/summary.json')
    else:fit=read(RUN/'preflight.json')['reused_weights'][f'{domain}_{target}_s{seed}']['fit']
    if sha(fit['checkpoint'])!=fit['checkpoint_sha256']:raise RuntimeError('Frozen head checkpoint changed')
    arm='B1_PAFPN_RT' if target=='B1' else 'B2_PAFPN_RT'
    model=native.build_pair_model(arm).to(device).eval()
    model.load_state_dict(torch.load(fit['checkpoint'],map_location='cpu',weights_only=True),strict=True)
    return model,fit['checkpoint_sha256']


def bind_reader(domain):
    def folder(split,seq):
        if domain=='dance':return S26/'detector_features'/split/seq
        if domain=='sports':return RUN/'sports_features'/('sports_train' if split=='train' else 'sports_val')/seq
        return RUN/'mot17_features'/split/seq
    native.feature_folder=folder


def fit_eval(domain,seed,physical):
    worker_device(physical);old.RUN=RUN;old.worker_device=worker_device;old.DistillDataset=OccDataset
    # Descriptive same-input quality measurement; only OCC drives the single tracking rollout.
    # No SAM2 inference, no additional tracking condition, and no GT labels in this measurement.
    native.eval_val=eval_with_quality
    old.train_and_eval(domain,'OCC',seed,physical)


@torch.inference_mode()
def eval_with_quality(arm,physical,names,allow_untrained=False):
    if allow_untrained:raise RuntimeError('S31 OCC evaluation requires final fitted weights')
    dev=torch.device('cuda:0');model,digest=native.load_trained_model(arm,dev)
    domain=old.DOMAIN;seed=native.SEED
    refs={target:load_frozen(domain,target,seed,dev) for target in ('SAM2','Y2')}
    cfg=read(native.RUN/'calibration'/arm/'summary.json')['selected'];meta=read(native.RUN/'input_inventory.json')['sequences']['val']
    dest=native.RUN/'val_trackers'/arm;dest.mkdir(parents=True,exist_ok=False);quality_by_video={}
    for seq in names:
        reader=native.FeatureReader('val',seq);tracker=PolicyTracker(model,cfg,True);lines=[]
        sums={'OCC':0.,'SAM2':0.,'Y2':0.};count=0
        for frame in range(1,meta[seq]['frames']+1):
            sel=reader.slice_indices(frame,frame);raw=reader.get_boxes(sel);tok=reader.get_tokens(sel)
            encoded=native.encode_pair_frame(model,raw,tok,dev)
            if not torch.isfinite(encoded[2]).all():raise RuntimeError('Nonfinite OCC quality')
            sums['OCC']+=float(encoded[2].sum());count+=len(raw)
            for target,(reference,_) in refs.items():
                enc=native.encode_pair_frame(reference,raw,tok,dev)
                if not torch.isfinite(enc[2]).all():raise RuntimeError('Nonfinite reference quality')
                sums[target]+=float(enc[2].sum())
            rows,_,_=tracker.step(frame,raw,encoded,False);lines.extend(rows)
        path=dest/f'{seq}.txt';path.write_text(''.join(lines))
        write(dest/f'{seq}.json',dict(arm=arm,sequence=seq,frames=meta[seq]['frames'],rows=len(lines),sha256=sha(path),prefix=None,
             calibration=cfg,checkpoint_sha256=digest,gt_read=False,physical_gpu=physical))
        quality_by_video[seq]=dict(detections=count,sums=sums,means={k:v/count if count else None for k,v in sums.items()})
        print('OCC_EVAL_DONE',domain,seed,seq,flush=True)
    total=sum(v['detections'] for v in quality_by_video.values())
    write(native.RUN/'quality_same_inputs.json',dict(status='COMPLETED',domain=domain,seed=seed,scope='all current frozen-detector proposals conf>=.10 on full val, no GT matching',
          detections=total,means={target:sum(v['sums'][target] for v in quality_by_video.values())/total for target in sums},
          per_sequence=quality_by_video,gt_read=False,sam2_calls=0,reference_weight_hashes={target:value[1] for target,value in refs.items()},
          comparison='same image ROIs and proposal boxes, independent fixed head outputs; only OCC produces trajectories',causal_mediator_proof=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['dance','sports'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--physical',type=int,required=True)
    a=p.parse_args();fit_eval(a.domain,a.seed,a.physical)
