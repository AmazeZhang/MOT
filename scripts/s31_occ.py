"""Project archived exclusive 28x28 masks into background-preserving occlusion targets."""
import argparse
import time
import numpy as np
from s31_common import *


def project(crop,source_box,target_box,size=7):
    """Area-exact integral of the quantized, piecewise constant source crop; outside is0."""
    n=crop.shape[0];sx1,sy1,sx2,sy2=map(float,source_box);x1,y1,x2,y2=map(float,target_box)
    if sx2<=sx1 or sy2<=sy1 or x2<=x1 or y2<=y1:raise RuntimeError('Invalid target/source box')
    xs=(np.linspace(x1,x2,size+1)-sx1)*n/(sx2-sx1);ys=(np.linspace(y1,y2,size+1)-sy1)*n/(sy2-sy1)
    width=(x2-x1)*n/(sx2-sx1)/size;height=(y2-y1)*n/(sy2-sy1)/size
    xx,yy=np.meshgrid(xs.clip(0,n),ys.clip(0,n));ix=np.floor(xx).astype(int);iy=np.floor(yy).astype(int)
    jx=np.minimum(ix+1,n);jy=np.minimum(iy+1,n);dx=xx-ix;dy=yy-iy
    integral=np.pad(crop.astype(np.float64).cumsum(0).cumsum(1),((1,0),(1,0)))
    v=(1-dx)*(1-dy)*integral[iy,ix]+dx*(1-dy)*integral[iy,jx]+(1-dx)*dy*integral[jy,ix]+dx*dy*integral[jy,jx]
    return np.clip((v[1:,1:]-v[:-1,1:]-v[1:,:-1]+v[:-1,:-1])/(width*height),0,1).astype(np.float32)


def occ_target(gt,crops,own,det):
    occlusion=np.zeros((7,7),np.float32)
    for row,crop in zip(gt,crops):
        if int(row[1])==own:continue
        box=row[2:6]
        if box[0]>=det[2] or box[2]<=det[0] or box[1]>=det[3] or box[3]<=det[1]:continue
        occlusion=np.maximum(occlusion,project(crop.astype(np.float32)/255.,box,det))
    return np.clip(1-occlusion,0,1)


def source_boxes(scope,seq):
    folder=S26/'detector_features'/('train' if scope=='dance_train' else 'val')/seq if scope.startswith('dance') else S30/'sports_features'/scope/seq
    summary=read(folder/'summary.json')
    if summary['gt_read'] or sha(folder/'boxes.bin')!=summary['sha256']['boxes.bin']:raise RuntimeError('Frozen detection source changed')
    return np.memmap(folder/'boxes.bin',np.float32,'r',shape=(summary['boxes'],5)),summary


def build(scope,seq,dest_group='occ_targets'):
    start=time.monotonic();source=S30/'masks'/scope/seq/'masks.npz';rec=read(source.with_name('summary.json'))
    if sha(source)!=rec['mask_sha256']:raise RuntimeError('Archived SAM2 source changed')
    with np.load(source,allow_pickle=False) as a:gt=a['gt'];crops=a['crops'];matches=a['det_targets']
    if crops.shape[1:]!=(28,28) or gt.shape[0]!=crops.shape[0]:raise RuntimeError('Archived SAM2 crop contract changed')
    boxes,detrec=source_boxes(scope,seq);out=[];stats={k:[] for k in ('all','unoccluded','high_occlusion')}
    for frame in np.unique(matches[:,0]):
        select=gt[:,0]==frame;truth=gt[select];cm=crops[select]
        for row in matches[matches[:,0]==frame]:
            _,index,ident=row[:3];index=int(index);ident=int(ident)
            own=truth[truth[:,1]==ident]
            if len(own)!=1:raise RuntimeError('SAM2 matching identity absent/duplicated')
            target=occ_target(truth,cm,ident,boxes[index,:4]);mean=float(target.mean())
            if not np.isfinite(target).all():raise RuntimeError('Nonfinite occlusion-only target')
            out.append((frame,index,ident,*target.ravel()))
            stats['all'].append(mean)
            if own[0,6]<.05:stats['unoccluded'].append(mean)
            if own[0,6]>=.30:stats['high_occlusion'].append(mean)
    dest=RUN/dest_group/scope/seq;dest.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dest/'targets.npz',det_targets=np.array(out,np.float32).reshape(-1,52))
    record=dict(status='COMPLETED',scope=scope,sequence=seq,source=str(source),source_sha256=sha(source),
                boxes_source_sha256=detrec['sha256']['boxes.bin'],target_sha256=sha(dest/'targets.npz'),elapsed_seconds=time.monotonic()-start,
                groups={k:dict(count=len(v),mean=float(np.mean(v)) if v else None) for k,v in stats.items()},
                definition='clip(1-max(other GT-exclusive quantized mask fractions),0,1); self excluded; background retained',
                reference='SAM2 archived model pseudo-labels, not human occlusion/depth annotations',
                precision='area integral on28x28 uint8 crop/255 piecewise-constant approximation, outsideGT crop=0; not full-resolution reconstruction',
                supervision='archived matched detection indices and GT identity labels, odd physical frames',sam2_calls=0)
    write(dest/'summary.json',record);print('OCC_TARGET',scope,seq,record['groups'],flush=True);return record


def acceptance():
    full=np.ones((28,28),np.float32);box=np.array([0,0,28,28],np.float32)
    assert np.allclose(project(full,box,box),1)
    assert np.allclose(project(full,box,[28,0,56,28]),0)
    assert np.allclose(project(full,box,[-28,0,28,28]).mean(),.5)
    g=np.array([[1,5,0,0,28,28,0,1]],np.float32);c=np.full((1,28,28),255,np.uint8)
    assert np.allclose(occ_target(g,c,5,box),1)
    other=np.r_[g,[np.array([1,6,0,0,28,28,1,1],np.float32)]]
    assert np.allclose(occ_target(other,np.r_[c,c],5,box),0)
    write(RUN/'occ_pooling_acceptance.json',dict(status='PASS',at=now(),tests=['identity area','disjoint','half coverage fractional boundary','self exclusion','complete other occluder'],sam2_calls=0))


def audit():
    acceptance();pre=read(S30/'preflight.json');summaries=[]
    for scope,seq in pre['diagnostic_train']:summaries.append(build(scope,seq,'a_occ_audit'))
    pooled={}
    for group in ('all','unoccluded','high_occlusion'):
        n=sum(r['groups'][group]['count'] for r in summaries)
        pooled[group]=dict(count=n,mean=sum((r['groups'][group]['mean'] or 0)*r['groups'][group]['count'] for r in summaries)/n if n else None)
    a=pooled['unoccluded']['mean'];b=pooled['high_occlusion']['mean']
    gates=dict(unoccluded_ge_090=a is not None and .9<=a<=1,high_occlusion_le_085=b is not None and b<=.85,high_strictly_lower=a is not None and b is not None and b<a,finite=True)
    result=dict(status='PASS' if all(gates.values()) else 'FAIL',at=now(),gates=gates,groups=pooled,sequences=summaries,
                sam2_calls=0,interpretation='engineering label construction gate only; not MOT accuracy or proof of occlusion/depth causality')
    write(RUN/'occ_only_target_audit.json',result);print('OCC_AUDIT',result['status'],pooled,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','build']);p.add_argument('--scope');p.add_argument('--sequence');a=p.parse_args()
    if a.action=='audit':audit()
    else:build(a.scope,a.sequence)
