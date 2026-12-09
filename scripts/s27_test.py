#!/usr/bin/env python3
"""No-GT official test35 extraction, seven causal rollouts, and submission validation."""

import argparse
import configparser
import hashlib
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from s27_common import RUN, S26, SPEC, B0, PART1, key, read, sha, write
from s27_prepare import DATASET
from s27_pair import load, truncated
from s26_detector import StageBDetector, final_checkpoint, device_for, seeds
from s26_trackers import FeatureReader, rollout_sequence
from s23_track import native_rollout

SUBMISSIONS = Path(SPEC['model_and_training_policy']['part1_pafpn_rt_multiseed']['test35_submissions_dir'])
CONDITIONS = [B0]+[key(arm,seed) for arm in PART1 for seed in (13,37,73)]


def inventory():
    frozen=read(RUN/'preflight_v3.json')['test_inventory']['sequences']
    result={}
    for seq,row in sorted(frozen.items()):
        path=DATASET/'test'/seq
        if sha(path/'seqinfo.ini')!=row['seqinfo_sha256']:
            raise RuntimeError('test35 seqinfo changed after preflight')
        config=configparser.ConfigParser()
        config.read(path/'seqinfo.ini')
        section=config['Sequence']
        meta=dict(frames=section.getint('seqLength'),height=section.getint('imHeight'),
                  width=section.getint('imWidth'),image_dir=str(path/section['imDir']),
                  seqinfo_sha256=row['seqinfo_sha256'])
        if meta['frames']!=row['frames']:
            raise RuntimeError('test35 frame count changed')
        result[seq]=meta
    if len(result)!=35 or sum(m['frames'] for m in result.values())!=38551:
        raise RuntimeError('official test35 coverage differs from authorized amendment')
    return result


def folder(seq):
    return RUN/'test_features'/seq


def reader(seq, features=True):
    path=folder(seq)
    record=read(path/'summary.json')
    n=record['boxes']
    with np.load(path/'index.npz',allow_pickle=False) as idx:
        offsets=idx['offsets']
    result=object.__new__(FeatureReader)
    result.boxes=np.memmap(path/'boxes.bin',np.float32,mode='r',shape=(n,5)) if n else np.empty((0,5),np.float32)
    result.roi=(np.memmap(path/'roi.bin',np.float16,mode='r',shape=(n,256,7,7))
                if n else np.empty((0,256,7,7),np.float16)) if features else None
    result.frames=len(offsets)-1
    result.keep=result.tokens=None
    result.kind='pafpn' if features else None
    result.offsets=offsets
    if record['gt_read'] or offsets[-1]!=n or (np.diff(offsets)<0).any():
        raise RuntimeError('test35 cache invalid')
    return result


def extract(physical,names):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seeds()
    device=device_for((physical,))
    detector=StageBDetector(device,final_checkpoint(),extract_roi=True)
    metas=inventory()
    for seq in names:
        tick=time.monotonic()
        meta=metas[seq]
        dest=folder(seq)
        dest.mkdir(parents=True)
        counts=[]
        with (dest/'boxes.bin').open('xb') as fb,(dest/'roi.bin').open('xb') as fr:
            for f in range(1,meta['frames']+1):
                img=cv2.imread(str(Path(meta['image_dir'])/f'{f:08d}.jpg'))
                if img is None or img.shape[:2]!=(meta['height'],meta['width']):
                    raise RuntimeError('test35 image absent or wrong dimensions')
                boxes,roi=detector(img)
                boxes.tofile(fb)
                roi.tofile(fr)
                counts.append(len(boxes))
        offsets=np.r_[0,np.cumsum(counts,dtype=np.int64)]
        np.savez(dest/'index.npz',offsets=offsets)
        write(dest/'summary.json',dict(split='test',sequence=seq,frames=meta['frames'],boxes=int(offsets[-1]),
            empty_frames=counts.count(0),conf_min=.10,nms_iou=.70,roi_shape=[256,7,7],roi_dtype='float16',
            gt_read=False,physical_gpu=physical,elapsed_seconds=time.monotonic()-tick,
            detector_sha256=sha(final_checkpoint()),sha256={name:sha(dest/name) for name in ('boxes.bin','roi.bin','index.npz')}))
        print('test extract',seq,meta['frames'],'frames',int(offsets[-1]),'boxes',flush=True)


def verify_features():
    meta=inventory()
    records={}
    for seq,m in meta.items():
        record=read(folder(seq)/'summary.json')
        if record['frames']!=m['frames'] or record['gt_read']:
            raise RuntimeError('test extraction coverage/GT flag wrong')
        for name,digest in record['sha256'].items():
            if sha(folder(seq)/name)!=digest:
                raise RuntimeError('test cache changed')
        r=reader(seq)
        if len(r.boxes)!=record['boxes'] or not np.isfinite(r.boxes).all() or not np.isfinite(r.roi).all():
            raise RuntimeError('test cache contains nonfinite features')
        records[seq]=record
    write(RUN/'stage_c_feature_gate.json',dict(status='PASS',sequences=records,frames=38551,gt_read=False))


@torch.inference_mode()
def rollout(arm,seed,physical):
    native=arm==B0
    if native:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            raise RuntimeError('native test tracker requires CPU')
        name=B0
        model=cfg=digest=device=None
    else:
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        device=device_for((physical,))
        model,cfg,digest=load(arm,seed,device)
        name=key(arm,seed)
    root=RUN/'test_trackers'/name
    root.mkdir(parents=True)
    metas=inventory()
    records={}
    for seq,meta in metas.items():
        r=reader(seq,features=not native)
        if native:
            lines,_=native_rollout(np.asarray(r.boxes),r.offsets,meta)
        else:
            lines,_=rollout_sequence(arm,model,cfg,r,meta,device,collect=False)
        prefix=None
        if seq==min(metas):
            short=truncated(r,200)
            if native:
                front,_=native_rollout(short.boxes,short.offsets,dict(meta,frames=200))
            else:
                front,_=rollout_sequence(arm,model,cfg,short,dict(meta,frames=200),device,collect=False)
            if front!=[row for row in lines if int(row.split(',',1)[0])<=200]:
                raise RuntimeError('physically truncated test35 prefix differs')
            prefix=dict(status='PASS',frames=200,rows=len(front),sha256=hashlib.sha256(''.join(front).encode()).hexdigest())
        target=root/f'{seq}.txt'
        with target.open('x') as stream:
            stream.writelines(lines)
        records[seq]=dict(frames=meta['frames'],rows=len(lines),sha256=sha(target),prefix=prefix)
        print('test rollout',name,seq,'rows',len(lines),flush=True)
    write(root/'receipt.json',dict(condition=name,seed=seed,gt_read=False,calibration=cfg,
        checkpoint_sha256=digest,sequences=records,source_detector=str(S26/'stage_b_detector_gate.json')))


def validate_text(payload,meta):
    lines=payload.decode('utf8').splitlines()
    if not lines:
        raise RuntimeError('empty MOT submission file')
    data=np.asarray([[float(v) for v in row.split(',')] for row in lines],dtype=np.float64)
    if data.ndim!=2 or data.shape[1]!=10 or not np.isfinite(data).all():
        raise RuntimeError('MOT submission must contain ten finite columns')
    if ((data[:,0]<1)|(data[:,0]>meta['frames'])|(data[:,1]<1)).any() or (np.diff(data[:,0])<0).any():
        raise RuntimeError('MOT frame/identity order/range invalid')
    if (data[:,:2]!=np.floor(data[:,:2])).any() or (data[:,4:6]<=0).any():
        raise RuntimeError('MOT identity/frame integer or positive-box constraint failed')
    if len(np.unique(data[:,:2],axis=0))!=len(data):
        raise RuntimeError('duplicate MOT frame/identity')
    return len(lines)


def package():
    SUBMISSIONS.mkdir(parents=True,exist_ok=True)
    metas=inventory()
    bundles={}
    for name in CONDITIONS:
        root=RUN/'test_trackers'/name
        receipt=read(root/'receipt.json')
        if receipt['gt_read'] or set(receipt['sequences'])!=set(metas):
            raise RuntimeError('test rollout coverage incomplete')
        path=SUBMISSIONS/f'{name}.zip'
        records={}
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for seq,meta in metas.items():
                source=root/f'{seq}.txt'
                payload=source.read_bytes()
                if sha(source)!=receipt['sequences'][seq]['sha256']:
                    raise RuntimeError('test trajectories changed before packaging')
                rows=validate_text(payload,meta)
                archive.writestr(zipfile.ZipInfo(f'{seq}.txt',date_time=(1980,1,1,0,0,0)),payload,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
                records[seq]=dict(rows=rows,frames=meta['frames'],sha256=hashlib.sha256(payload).hexdigest())
        with zipfile.ZipFile(path) as archive:
            if sorted(archive.namelist())!=[f'{s}.txt' for s in sorted(metas)] or archive.testzip() is not None:
                raise RuntimeError('test ZIP coverage/CRC failed')
            for seq,meta in metas.items():
                payload=archive.read(f'{seq}.txt')
                validate_text(payload,meta)
                if hashlib.sha256(payload).hexdigest()!=records[seq]['sha256']:
                    raise RuntimeError('test ZIP contents differ from frozen trajectories')
            front=b''.join(r for r in archive.read(f'{min(metas)}.txt').splitlines(keepends=True) if int(r.split(b',',1)[0])<=200)
            if hashlib.sha256(front).hexdigest()!=receipt['sequences'][min(metas)]['prefix']['sha256']:
                raise RuntimeError('test ZIP causal prefix differs from rollout gate')
        bundles[name]=dict(status='READY_NOT_SUBMITTED',path=str(path),bytes=path.stat().st_size,sha256=sha(path),
            files=records,frames=38551,sequences=35,prefix=receipt['sequences'][min(metas)]['prefix'],gt_read=False)
    sums=''.join(f"{row['sha256']}  {name}.zip\n" for name,row in bundles.items())
    with (SUBMISSIONS/'SHA256SUMS.txt').open('x') as stream:
        stream.write(sums)
    write(RUN/'test35_submissions.json',dict(status='READY_NOT_SUBMITTED',bundles=bundles,
        official_frame_amendment=dict(previous=38448,executed=38551,authorized_by='user'),online_scores=None,
        checksums=str(SUBMISSIONS/'SHA256SUMS.txt'),extra_zip_bytes=sum(x['bytes'] for x in bundles.values())))
    print('7/7 ZIPs verified; READY_NOT_SUBMITTED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('extract','verify','rollout','package'))
    parser.add_argument('--physical',type=int,default=-1)
    parser.add_argument('--sequences',nargs='+')
    parser.add_argument('--arm',choices=(B0,*PART1))
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    if args.action=='extract': extract(args.physical,args.sequences)
    elif args.action=='verify': verify_features()
    elif args.action=='rollout': rollout(args.arm,args.seed,args.physical)
    else: package()
