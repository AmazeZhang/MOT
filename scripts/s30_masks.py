"""Offline SAM2 multi-object visibility extraction (GT allowed only here)."""
import argparse
import csv
import gc
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np
import torch

from s30_common import *


def truth(meta):
    path = Path(meta['path'])/'gt/gt.txt'
    if sha(path) != meta['gt_sha256']: raise RuntimeError('GT hash changed')
    frames = {}
    with path.open() as stream:
        for r in csv.reader(stream):
            if int(r[6]) != 1 or int(r[7]) != 1: continue
            x,y,w,h=map(float,r[2:6])
            frames.setdefault(int(r[0]),[]).append((int(r[1]),x,y,x+w,y+h))
    return {f:np.array(sorted(rows),np.float32) for f,rows in frames.items()}


def iou(a,b):
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(-1)
    return inter/np.maximum(np.maximum(a[:,2:]-a[:,:2],0).prod(-1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(-1)[None,:]-inter,1e-8)


def crowd(gt):
    if len(gt)<2:return np.zeros(len(gt),np.float32)
    ov=iou(gt[:,1:],gt[:,1:]);np.fill_diagonal(ov,0)
    return ov.max(1)


def area_grid(mask,box,size=7):
    """Exact integral of piecewise-constant image pixels on a continuous box grid."""
    h,w=mask.shape
    x1,y1,x2,y2=map(float,box)
    xs=np.clip(np.linspace(x1,x2,size+1),0,w);ys=np.clip(np.linspace(y1,y2,size+1),0,h)
    integral=np.pad(mask.astype(np.float64).cumsum(0).cumsum(1),((1,0),(1,0)))
    # Bilinear interpolation of the integral at pixel boundaries is exact for pixel areas.
    xx,yy=np.meshgrid(xs,ys);ix=np.floor(xx).astype(int);iy=np.floor(yy).astype(int)
    jx=np.minimum(ix+1,w);jy=np.minimum(iy+1,h);dx=xx-ix;dy=yy-iy
    v=(1-dx)*(1-dy)*integral[iy,ix]+dx*(1-dy)*integral[iy,jx]+(1-dx)*dy*integral[jy,ix]+dx*dy*integral[jy,jx]
    cells=v[1:,1:]-v[:-1,1:]-v[1:,:-1]+v[:-1,:-1]
    # Out-of-image area is background; divide by the original un-clipped cell area.
    return np.clip(cells/max((x2-x1)*(y2-y1)/(size*size),1e-8),0,1).astype(np.float32)


def predictor():
    from sam2.build_sam import build_sam2_video_predictor
    model=build_sam2_video_predictor(CONFIG,str(WEIGHT),device='cuda')
    model.fill_hole_area=0  # Optional CUDA connected-components extension was not built.
    return model


def image_predictor():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(CONFIG,str(WEIGHT),device='cuda'))


def image_path(meta,frame): return Path(meta['path'])/'img1'/f"{frame:0{meta['digits']}d}.jpg"


def prompts_for(annotation,first,last):
    best={}
    for frame in range(first,last+1):
        gt=annotation.get(frame,np.empty((0,5),np.float32));oc=crowd(gt)
        for row,overlap in zip(gt,oc):
            ident=int(row[0]);key=(float(overlap),frame)
            if ident not in best or key<best[ident][0]:best[ident]=(key,row[1:].copy())
    return {ident:dict(frame=key[1],max_iou=key[0],box=box.tolist()) for ident,(key,box) in sorted(best.items())}


def chunk(model,meta,annotation,first,last,work,smoke=False):
    """Use forward results after each object's own prompt and reverse results before it."""
    work.mkdir(parents=True,exist_ok=False)
    for index,frame in enumerate(range(first,last+1)):
        (work/f'{index:06d}.jpg').symlink_to(image_path(meta,frame))
    prompts=prompts_for(annotation,first,last)
    if not prompts:return {},dict(prompts={},propagated=0)
    state=model.init_state(str(work),offload_video_to_cpu=True,offload_state_to_cpu=True)
    for ident,p in prompts.items():
        model.add_new_points_or_box(state,frame_idx=p['frame']-first,obj_id=ident,box=np.array(p['box'],np.float32))
    # CPU holds finite full logits only for odd supervised frames within one chunk.
    logits_by_frame={}
    total=0
    for reverse,start in ((False,0),(True,last-first)):
        for index,ids,logits in model.propagate_in_video(state,start_frame_idx=start,reverse=reverse):
            frame=first+index;total+=1
            if not torch.isfinite(logits).all():raise RuntimeError('Nonfinite SAM2 mask')
            if frame%2==0 and not smoke:continue
            arr=logits[:,0].float().cpu().numpy()
            if frame not in logits_by_frame:logits_by_frame[frame]=np.empty_like(arr)
            for j,ident in enumerate(ids):
                if (frame<prompts[ident]['frame'])==reverse:
                    logits_by_frame[frame][j]=arr[j]
    del state
    return {f:(tuple(prompts),a) for f,a in logits_by_frame.items()},dict(prompts=prompts,propagated=total)


def detection_boxes(scope,seq,meta):
    if scope.startswith('dance_'):
        split='train' if scope=='dance_train' else 'val'
        folder=S26/'detector_features'/split/seq
    else:folder=RUN/'sports_features'/scope/seq
    if not (folder/'summary.json').is_file():return None
    summary=read(folder/'summary.json');n=summary['boxes']
    with np.load(folder/'index.npz',allow_pickle=False) as idx:offsets=idx['offsets']
    return np.memmap(folder/'boxes.bin',np.float32,'r',shape=(n,5)),offsets


def extract(scope,seq,physical,output_group='masks',stop=0):
    worker_device(physical);cv2.setNumThreads(1)
    meta=read(RUN/'preflight.json')['sequences'][scope][seq]
    annotation=truth(meta);frames=min(stop or meta['frames'],meta['frames'])
    dest=RUN/output_group/scope/seq
    dest.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();model=predictor();fallback=None
    gt_rows=[];crop_rows=[];det_rows=[];coverage=[];disagreement=[];fallback_count=0;chunk_info=[];completed=set()
    boxes=detection_boxes(scope,seq,meta)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for first in range(1,frames+1,134):
            last=min(first+149,frames)
            with tempfile.TemporaryDirectory(prefix='frames_',dir=dest) as temporary:
                work=Path(temporary)/'video'
                masks,receipt=chunk(model,meta,annotation,first,last,work,smoke=bool(stop))
            # Overlap ownership: first chunk that contains a supervised frame is authoritative.
            for frame,(ids,logits) in sorted(masks.items()):
                if frame in completed:continue
                gt=annotation.get(frame,np.empty((0,5),np.float32));oc=crowd(gt)
                active={int(r[0]) for r in gt}
                for j,ident in enumerate(ids):
                    if ident not in active:logits[j].fill(-1024)
                ids_array=np.array(ids);winner=logits.argmax(0);positive=logits.max(0)>0
                # Image fallback replaces that object's video logits before exclusive recompetition.
                changed=False
                for row,overlap in zip(gt,oc):
                    ident=int(row[0]);j=ids.index(ident)
                    own=(winner==j)&positive
                    cov=float(area_grid(own,row[1:],1)[0,0])
                    if overlap<.05 and cov<.02:
                        if fallback is None:fallback=image_predictor()
                        img=cv2.cvtColor(cv2.imread(str(image_path(meta,frame))),cv2.COLOR_BGR2RGB)
                        fallback.set_image(img)
                        # predictor.predict's first result already has original image resolution logits.
                        full,_,_=fallback.predict(box=row[1:],multimask_output=False,return_logits=True)
                        logits[j]=full[0];fallback_count+=1;changed=True
                if changed:winner=logits.argmax(0);positive=logits.max(0)>0
                for row,overlap in zip(gt,oc):
                    ident=int(row[0]);j=ids.index(ident);own=(winner==j)&positive
                    cov=float(area_grid(own,row[1:],1)[0,0])
                    target=area_grid(own,row[1:],7)
                    # y2 comparator uses the same 7x7 centers as the native B2 recipe.
                    centers=(np.arange(7)+.5)/7;xx,yy=np.meshgrid(centers,centers)
                    xx=row[1]+(row[3]-row[1])*xx;yy=row[2]+(row[4]-row[2])*yy
                    front=gt[gt[:,4]>row[4]]
                    blocked=((xx[...,None]>=front[:,1])&(xx[...,None]<front[:,3])&(yy[...,None]>=front[:,2])&(yy[...,None]<front[:,4])).any(-1)
                    disagreement.append(float(np.abs(target-(~blocked)).mean()))
                    gt_rows.append((frame,ident,*row[1:],float(overlap),cov))
                    crop_rows.append(np.rint(area_grid(own,row[1:],28)*255).astype(np.uint8))
                    coverage.append((float(overlap),cov))
                    if boxes is not None:
                        b,offset=boxes;raw=np.asarray(b[offset[frame-1]:offset[frame]])
                        from scipy.optimize import linear_sum_assignment
                        if len(raw) and len(gt):
                            sim=iou(raw[:,:4],gt[:,1:]);ii,jj=linear_sum_assignment(np.where(sim>=.5,-sim,100))
                            for di,gi in zip(ii,jj):
                                if gi==np.where(gt[:,0]==ident)[0][0] and sim[di,gi]>=.5:
                                    det_rows.append((frame,int(offset[frame-1])+int(di),ident,*area_grid(own,raw[di,:4],7).ravel()))
                completed.add(frame)
                del logits
            del masks
            receipt.update(first=first,last=last)
            chunk_info.append(receipt)
            write(dest/'progress.json',dict(at=now(),last_chunk=last,total_frames=frames,supervised_frames=len(completed),elapsed_seconds=time.monotonic()-start))
            print(scope,seq,'chunk',first,last,'of',frames,'seconds',round(time.monotonic()-start,2),flush=True)
            gc.collect();torch.cuda.empty_cache()
            if last==frames:break
    expected=set(range(1,frames+1,1 if stop else 2))
    if completed!=expected:raise RuntimeError(f'Supervision coverage mismatch {len(completed)}/{len(expected)}')
    np.savez_compressed(dest/'masks.npz',gt=np.array(gt_rows,np.float32).reshape(-1,8),
                        crops=np.array(crop_rows,np.uint8).reshape(-1,28,28),
                        det_targets=np.array(det_rows,np.float32).reshape(-1,52))
    cover=np.array(coverage,np.float64).reshape(-1,2)
    groups={label:dict(count=int(sel.sum()),mean_coverage=float(cover[sel,1].mean()) if sel.any() else None)
            for label,sel in [('unoccluded',cover[:,0]<.05),('high_occlusion',cover[:,0]>=.30)]}
    out=dict(status='COMPLETED',scope=scope,sequence=seq,frames=frames,supervised_frames=len(completed),objects=len(gt_rows),
             groups=groups,mean_y2_l1_disagreement=float(np.mean(disagreement)),fallback_count=fallback_count,
             elapsed_seconds=time.monotonic()-start,peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
             physical_gpu=physical,gt_usage='offline training/diagnostic teacher only; forbidden in online tracker',
             chunk_length=150,overlap=16,supervision_parity='odd; native PairTrainDataset queries 13,15,...',
             direction='per object forward at/after own prompt, reverse before own prompt',
             tie_rule='lowest sorted GT id on exact equal logits',chunk_records=chunk_info,
             mask_sha256=sha(dest/'masks.npz'),det_target_pooling='exact full-resolution pixel-area fraction; GT28x28 crop is compact diagnostic only')
    write(dest/'summary.json',out);print('MASK_DONE',scope,seq,groups,flush=True)


def smoke(physical):
    pre=read(RUN/'preflight.json');scope,seq=pre['diagnostic_train'][0]
    extract(scope,seq,physical,'smoke_a0',10)
    summary=read(RUN/'smoke_a0'/scope/seq/'summary.json')
    if summary['frames']!=10 or summary['peak_vram_gib']>18:raise RuntimeError('SAM2 smoke gate failed')
    write(RUN/'stage_a0_smoke.json',dict(status='PASS',at=now(),summary=summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['smoke','extract'])
    parser.add_argument('--physical',type=int,required=True);parser.add_argument('--scope');parser.add_argument('--sequence')
    parser.add_argument('--group',default='masks');args=parser.parse_args()
    if args.action=='smoke':smoke(args.physical)
    else:extract(args.scope,args.sequence,args.physical,args.group)
