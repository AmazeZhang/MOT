#!/usr/bin/env python3
"""Train the paired MOTIP heads and evaluate causally with the single-pass detector."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from s25_assets import RUN, SPEC, read, sha, write
from s25_association import ARMS, FEATURE, OURS, SLOTS, Association, Online, labels_for, roll
from s25_detector import FrameDetector, device_for, final_path, finite_all, seeds
from s25_guard import GPU, SCORER, command, cpu, launch, now, resources
from s25_pipeline import extraction, source_lock, verify_locked

from s22_model import numpy_iou
from s22_train import gts, one_to_one
from s22b_track import identity_proxy
from s22b_train import cut_paste


HISTORY_OFFSETS = (-8, -4, -2, -1)
STRIDE = 6
EPOCHS = 12
CAL_GRID = (.10,.20,.30,.40,.50)
LOSS = dict(identity=1., visibility=.35, separation=.1)


def layout():
    source=read(RUN/'input_inventory.json')
    train=source['sequences']['train']
    suffixes=source['train40_calibration_suffixes']
    plan={}
    for name,meta in train.items():
        last=suffixes[name][0]-1 if name in suffixes else meta['frames']
        targets=list(range(1-HISTORY_OFFSETS[0],last+1,STRIDE))
        past={frame+delta for frame in targets for delta in HISTORY_OFFSETS}
        cal=list(range(suffixes[name][0],suffixes[name][1]+1)) if name in suffixes else []
        plan[name]=dict(targets=targets,calibration=cal,extract=sorted(set(targets)|past|set(cal)))
    return plan


def folder_for(seq):
    return RUN/'association_features'/seq


def extract(physical,names):
    import cv2
    cv2.setNumThreads(1)
    seeds()
    dev=device_for((physical,))
    detector=FrameDetector(dev,final_path(),features=True)
    plan=read(RUN/'stage_c_fit_plan.json')['plan']
    expected=read(RUN/'input_inventory.json')['sequences']['train']
    threshold=read(RUN/'stage_b_detector_gate.json')['threshold']
    for seq in names:
        folder=folder_for(seq)
        folder.mkdir(parents=True)
        frame_counts=[]
        image_root=Path(expected[seq]['image_dir'])
        files=[folder/f'{name}.bin' for name in ('boxes','roi','queries')]
        with files[0].open('xb') as b, files[1].open('xb') as r, files[2].open('xb') as q:
            for frame in plan[seq]['extract']:
                img=cv2.imread(str(image_root/f'{frame:08d}.jpg'))
                if img is None:
                    raise RuntimeError(f'missing train40 image {seq}/{frame}')
                boxes,roi,queries=detector(img,threshold)
                ro=roi.cpu().numpy().astype(np.float16)
                qu=queries.cpu().numpy().astype(np.float16)
                if not np.isfinite(ro).all() or not np.isfinite(qu).all():
                    raise RuntimeError('nonfinite frozen ROI or query feature')
                boxes.tofile(b)
                ro.tofile(r)
                qu.tofile(q)
                frame_counts.append(len(boxes))
        np.savez(folder/'index.npz',frames=plan[seq]['extract'],offsets=np.r_[0,np.cumsum(frame_counts,dtype=np.int64)])
        write(folder/'summary.json',dict(sequence=seq,frames=len(frame_counts),detections=sum(frame_counts),
          roi_shape=[FEATURE,7,7],roi_dtype='float16',threshold=threshold,gt_read=False,
          features={p.name:sha(p) for p in (*files,folder/'index.npz')}))
        print(seq,len(frame_counts),sum(frame_counts),flush=True)


class Bank:
    def __init__(self,seq):
        path=folder_for(seq)
        record=read(path/'summary.json')
        n=record['detections']
        with np.load(path/'index.npz',allow_pickle=False) as idx:
            frames,offset=idx['frames'],idx['offsets']
        self.lookup={int(frame):slice(int(start),int(stop)) for frame,start,stop in zip(frames,offset,offset[1:])}
        if record['gt_read'] or offset[-1]!=n:
            raise RuntimeError(f'frozen training feature contract differs for {seq}')
        arrays=[]
        for name,dtype,shape in (('boxes','float32',(n,5)),('roi','float16',(n,FEATURE,7,7)),('queries','float16',(n,FEATURE))):
            arrays.append(np.memmap(path/f'{name}.bin',dtype,mode='r',shape=shape) if n else np.empty(shape,dtype))
        self.arrays=arrays

    def frame(self,frame):
        indexes=self.lookup[frame]
        return tuple(np.array(a[indexes],copy=True) for a in self.arrays)


def assign(boxes,truth):
    labels=np.full(len(boxes),-1,np.int64)
    mask=np.ones((len(boxes),49),np.float32)
    coord=(np.arange(7,dtype=np.float32)+.5)/7
    xx,yy=np.meshgrid(coord,coord)
    for i,j in one_to_one(numpy_iou(boxes[:,:4],truth[:,1:]),.50):
        labels[i]=int(truth[j,0])
        x,y,w,h=boxes[i,:4]
        gx,gy=x+(w-x)*xx,y+(h-y)*yy
        front=truth[truth[:,4]>truth[j,4]]
        overlap=((gx[...,None]>=front[:,1])&(gx[...,None]<front[:,3])&
            (gy[...,None]>=front[:,2])&(gy[...,None]<front[:,4])).any(-1)
        mask[i]=(~overlap).reshape(-1)
    return labels,mask


def truth_for(meta):
    path=Path(meta['path'])/'gt/gt.txt'
    if sha(path)!=meta['gt_sha256']:
        raise RuntimeError('train40 GT changed before supervision')
    return gts(path)


EMPTY_GT=np.empty((0,5),np.float32)


class Fits(torch.utils.data.Dataset):
    def __init__(self):
        raw=read(RUN/'stage_c_fit_plan.json')['plan']
        train=read(RUN/'input_inventory.json')['sequences']['train']
        self.cache={s:Bank(s) for s in train}
        self.truth={s:truth_for(m) for s,m in train.items()}
        self.samples=[(s,t) for s,x in raw.items() for t in x['targets']]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        seq,frame=self.samples[index]
        targets=self.truth[seq]
        frames=[]
        for when in (*HISTORY_OFFSETS,0):
            boxes,roi,query=self.cache[seq].frame(frame+when)
            labels,mask=assign(boxes,targets.get(frame+when,EMPTY_GT))
            frames.append((boxes,roi,query,labels,mask))
        return index,frames


class Objective(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.model=Association(arm)

    def forward(self,frames,index,epoch):
        device=next(self.parameters()).device
        rng=random.Random(13+epoch*100000+index)
        persistent=sorted({int(t) for frame in frames[:-1] for t in frame[3] if t>=0})
        slots=dict(zip(persistent,rng.sample(range(SLOTS),SLOTS)))
        prior,quality,words,ages=[],[],[],[]
        for time_offset,data in zip(HISTORY_OFFSETS,frames[:-1]):
            boxes,roi,query,labels,_=data
            index_list=[i for i,t in enumerate(labels) if t in slots]
            if index_list:
                z,q,_,_=self.model.encode(torch.from_numpy(roi).to(device,dtype=torch.float32),
                    torch.from_numpy(query).to(device,dtype=torch.float32),torch.from_numpy(boxes[:,:4]).to(device))
                prior.append(z[index_list]); quality.append(q[index_list])
                words.extend(slots[labels[j]] for j in index_list)
                ages.extend([-time_offset]*len(index_list))
        viewport,patches,queries,ids,masks=frames[-1]
        boxes,roi,query,labels,mask=(torch.from_numpy(a).to(device) for a in (viewport[:,:4],patches,queries,ids,masks))
        feature,_,logits,_=self.model.encode(roi.float(),query.float(),boxes)
        zero=self.model.fusion.weight.sum()*0
        losses=dict.fromkeys(LOSS,zero)
        valid=labels>=0
        if valid.any():
            history=torch.cat(prior) if prior else feature.new_zeros((1,FEATURE))
            reliability=torch.cat(quality) if quality else feature.new_zeros(1)
            out=self.model.decode(feature,history,torch.tensor(words or [0],device=device),
                  torch.tensor(ages or [0],device=device),reliability)
            target=torch.tensor([slots.get(int(t),SLOTS) for t in ids],device=device)
            losses['identity']=F.cross_entropy(out[valid],target[valid])
            if self.model.condition==OURS:
                losses['visibility']=F.binary_cross_entropy_with_logits(logits[valid],mask[valid])
                overlap=torch.as_tensor(numpy_iou(viewport[:,:4],viewport[:,:4]),device=device)
                hard=(overlap>=.30)&(labels[:,None]!=labels[None,:])&valid[:,None]&valid[None,:]
                if hard.any():
                    norm=F.normalize(feature,dim=-1)
                    losses['separation']=F.relu((norm@norm.T)[hard]-.30).mean()
                pasted,partial,vis,_,chosen=cut_paste(roi.float().flatten(2).transpose(1,2),boxes,mask,labels,rng)
                if chosen:
                    _,_,altered,_=self.model.encode(pasted.transpose(1,2).reshape(-1,FEATURE,7,7),query.float(),partial)
                    losses['visibility']=.5*(losses['visibility']+F.binary_cross_entropy_with_logits(altered[chosen],vis[chosen]))
        return sum(LOSS[key]*value for key,value in losses.items()),{k:v.detach() for k,v in losses.items()}, int(valid.sum())


def train(arm,smoke):
    dev=device_for(GPU)
    torch.distributed.init_process_group('nccl')
    rank=torch.distributed.get_rank()
    seeds()
    helper=Objective(arm).to(dev)
    engine=DistributedDataParallel(helper,device_ids=[dev.index],find_unused_parameters=True)
    data=Fits()
    sampler=torch.utils.data.DistributedSampler(data,shuffle=True,seed=13,drop_last=False)
    total=smoke or len(sampler)*EPOCHS
    optim=torch.optim.AdamW(engine.parameters(),lr=3e-4,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,total,eta_min=3e-5)
    now_step=0
    state=RUN/('association_smoke' if smoke else 'association_fit')/arm
    state.mkdir(parents=True,exist_ok=True)
    tick=time.monotonic()
    with (state/f'rank{rank}.jsonl').open('x',buffering=1) as handle:
        for epoch in range(1 if smoke else EPOCHS):
            sampler.set_epoch(epoch)
            for index in sampler:
                index,frames=data[index]
                optim.zero_grad(set_to_none=True)
                total_loss,losses,valid=engine(frames,index,epoch)
                finite_all(total_loss,dev)
                total_loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(engine.parameters(),2.,error_if_nonfinite=True)
                optim.step()
                schedule.step()
                now_step+=1
                handle.write(json.dumps(dict(step=now_step,epoch=epoch+1,identity_targets=valid,
                  lr=optim.param_groups[0]['lr'],loss=float(total_loss.detach()),norm=float(norm),
                  elapsed_seconds=time.monotonic()-tick,**{n:float(v) for n,v in losses.items()}),allow_nan=False)+'\n')
                if now_step%100==0 and rank==0:
                    print(arm,'epoch',epoch+1,'step',now_step,'/',total,flush=True)
                if smoke and now_step==smoke:
                    break
    if now_step!=total:
        raise RuntimeError('S25 association optimizer coverage differs')
    write(state/f'rank{rank}_summary.json',dict(steps=now_step,examples=now_step,frame_slots=now_step*5,
        elapsed_seconds=time.monotonic()-tick,rank=rank,parameters=labels_for(helper.model.parameters()),
        peak_bytes=torch.cuda.max_memory_allocated(dev),epochs=None if smoke else EPOCHS))
    torch.distributed.barrier()
    if not smoke and rank==0:
        cp=state/'final.pt'
        torch.save(helper.model.state_dict(),cp)
        recovered=torch.load(cp,weights_only=True,map_location='cpu')
        current=helper.model.state_dict()
        if any(not torch.equal(t.cpu(), recovered[n]) for n,t in current.items()):
            raise RuntimeError('association checkpoint changed on CPU reload')
        write(state/'final.json',dict(checkpoint=str(cp),sha256=sha(cp),epoch=EPOCHS,steps_per_rank=now_step,
              samples_per_rank=now_step,capacity=labels_for(helper.model.parameters()),reload='EXACT'))
    torch.distributed.destroy_process_group()


def model_for(arm,dev):
    final=read(RUN/'association_fit'/arm/'final.json')
    path=Path(final['checkpoint'])
    if sha(path)!=final['sha256']:
        raise RuntimeError('association final checkpoint checksum disagrees')
    model=Association(arm)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    return model.to(dev).eval()


@torch.inference_mode()
def calibrate(arm,physical):
    dev=device_for((physical,))
    seeds()
    model=model_for(arm,dev)
    train=read(RUN/'input_inventory.json')['sequences']['train']
    cal={s:r['calibration'] for s,r in read(RUN/'stage_c_fit_plan.json')['plan'].items() if r['calibration']}
    if len(cal)!=5 or sum(map(len,cal.values()))!=640:
        raise RuntimeError('train40 holdout does not match frozen protocol')
    grid={v:Counter() for v in CAL_GRID}
    for seq,frames in sorted(cal.items()):
        bank,labels=Bank(seq),truth_for(train[seq])
        for value,tally in grid.items():
            online=Online(model,value)
            pairs=Counter()
            for frame_id,frame in enumerate(frames,1):
                boxes,roi,query=bank.frame(frame)
                roi=torch.from_numpy(roi).to(dev,dtype=torch.float32)
                query=torch.from_numpy(query).to(dev,dtype=torch.float32)
                prediction,_=online.step(frame_id,boxes,roi,query)
                truth=labels.get(frame,EMPTY_GT)
                tally.update(frames=1,gt=len(truth),pred=len(prediction))
                for i,j in one_to_one(numpy_iou(boxes[:,:4],truth[:,1:]),.5):
                    pairs[(int(truth[j,0]),prediction[i])]+=1
            tally['idtp_proxy']+=identity_proxy(pairs)
    values={value:dict(tally,proxy=200*tally['idtp_proxy']/max(1,tally['gt']+tally['pred'])) for value,tally in grid.items()}
    select=max(CAL_GRID,key=lambda val:(values[val]['proxy'],val))
    write(RUN/f'{arm}_calibration.json',dict(selected=select,candidates=values,scope='train40 held-out tails',
          frames=640,seen_validation_labels=False,objective='matched identity F1 proxy; ties prefer higher threshold'))


def sequences(arm,physical,scope,names):
    import cv2
    cv2.setNumThreads(1)
    dev=device_for((physical,))
    seeds()
    detector=FrameDetector(dev,final_path(),features=True)
    model=model_for(arm,dev)
    cutoff=read(RUN/f'{arm}_calibration.json')['selected']
    detection_cutoff=read(RUN/'stage_b_detector_gate.json')['threshold']
    val=read(RUN/'input_inventory.json')['sequences']['val']
    folder=RUN/'val_trackers'/arm
    folder.mkdir(parents=True,exist_ok=True)
    for name in names:
        item=val[name]
        paths=[Path(item['image_dir'])/f'{n:08d}.jpg' for n in range(1,item['frames']+1)]
        torch.cuda.reset_peak_memory_stats(dev)
        lines,events,hashes,times=roll(detector,model,cutoff,detection_cutoff,paths,scope=='eval',scope=='profile')
        if scope=='profile':
            detected,assoc=np.asarray(times).sum(0)
            write(RUN/f'{arm}_fps_gpu1.json',dict(sequence=name,physical=physical,total_frames=item['frames'],
                measured_frames=len(times),warmup=20,detector_ms=1000*detected/len(times),association_ms=1000*assoc/len(times),
                ms_per_frame=1000*(detected+assoc)/len(times),fps=len(times)/(detected+assoc),
                peak_gib=torch.cuda.max_memory_allocated(dev)/1024**3,gt_read=False))
            continue
        from s25_scoring import cache,restrict
        offsets,boxes=restrict(*cache(name),detection_cutoff)
        expected=[hashlib.sha256(boxes[a:b].tobytes()).hexdigest() for a,b in zip(offsets,offsets[1:])]
        if hashes!=expected:
            raise RuntimeError(f'closed-loop detector boxes differ from frozen Stage B for {arm}/{name}')
        prefix=None
        if name==min(val):
            short,_,short_hash,_=roll(detector,model,cutoff,detection_cutoff,paths[:200])
            if short_hash!=hashes[:200] or short!=[line for line in lines if int(line.split(',',1)[0])<=200]:
                raise RuntimeError('full-sequence trajectory prefix changed under physical truncation')
            prefix=dict(frames=200,rows=len(short),sha256=hashlib.sha256(''.join(short).encode()).hexdigest())
        file=folder/f'{name}.txt'
        with file.open('x') as out:
            out.writelines(lines)
        with (folder/f'{name}.decisions.jsonl').open('x') as out:
            for frame,event in events.items():
                out.write(json.dumps(dict(frame=frame,track=event))+'\n')
        write(folder/f'{name}.json',dict(rows=len(lines),frames=len(paths),prefix=prefix,sha256=sha(file),
                 detection_hashes_equal_to_stage_b=True,gt_read=False,threshold=cutoff,physical=physical))
        print(arm,name,len(lines),flush=True)


def stage_c(lock):
    verify_locked(lock)
    prereg = read(RUN/'stage_c_predeclared.json')
    if sha(Path(__file__))!=prereg['stage_c_source_sha256']:
        raise RuntimeError('Stage C implementation changed after its pre-result lock')
    path=RUN/'stage_c_fit_plan.json'
    plan=layout()
    write(path,dict(plan=plan,fit_steps_per_epoch=math.ceil(sum(len(x['targets']) for x in plan.values())/len(GPU)),
        clips=sum(len(x['targets']) for x in plan.values()),epochs=EPOCHS,clip_offsets=HISTORY_OFFSETS,
        stride=STRIDE,loss_weights=LOSS,train_only_calibration_grid=CAL_GRID,seed=13,
        frozen_detector_sha256=sha(final_path()),sources=source_lock(('s25_stage_c',),'c'),created_at=now()))
    meta=read(RUN/'input_inventory.json')['sequences']['train']
    extraction('stage_c_features',meta,'s25_stage_c',lambda gpu,names:('extract',gpu,*names))
    for seq,item in plan.items():
        folder=folder_for(seq)
        receipt=read(folder/'summary.json')
        if receipt['frames']!=len(item['extract']) or receipt['gt_read'] or any(
            sha(folder/name)!=digest for name,digest in receipt['features'].items()):
            raise RuntimeError(f'Stage C feature cache verification failed for {seq}')
    for arm in ARMS:
        launch(f's25_c_{arm.lower()}_smoke_v1',GPU,command('s25_stage_c','train',arm,'--smoke',50,ddp=6))
    smoke=[read(RUN/'association_smoke'/arm/f'rank{rank}_summary.json') for arm in ARMS for rank in range(6)]
    if any(row['steps']!=50 for row in smoke):
        raise RuntimeError('Stage C finite smoke missed optimizer steps')
    projection=sum(max(row['elapsed_seconds'] for row in smoke[index:index+6]) for index in (0,6))
    training_h=projection/50*EPOCHS*read(path)['fit_steps_per_epoch']*1.4/3600
    usage=resources()
    write(RUN/'stage_c_projection.json',dict(spent=usage,estimated_training_wall_h=training_h,
          projected_wall_h=usage['wall_hours']+training_h,projected_gpu_h=usage['gpu_hours']+6*training_h))
    if (usage['gpu_hours']+6*training_h+4>SPEC['budgets']['hard_stop_gpu_hours'] or
        usage['wall_hours']+training_h+1>SPEC['budgets']['hard_stop_wall_hours']):
        raise RuntimeError('remaining hard budget cannot fit both frozen Stage C training arms')
    for arm in ARMS:
        launch(f's25_c_{arm.lower()}_fit_v1',GPU,command('s25_stage_c','train',arm,ddp=6))
    fit_receipts=[[read(RUN/'association_fit'/arm/f'rank{rank}_summary.json') for rank in range(6)] for arm in ARMS]
    if any((a['steps'],a['examples'])!=(b['steps'],b['examples']) for a,b in zip(*fit_receipts)):
        raise RuntimeError('Stage C arms received different optimizer steps or clips')
    for arm in ARMS:
        launch(f's25_c_{arm.lower()}_cal_v1',(1,),command('s25_stage_c','calibrate',arm,1))
        val=read(RUN/'input_inventory.json')['sequences']['val']
        extraction(f'stage_c_eval_{arm.lower()}',val,'s25_stage_c',lambda gpu,names:('eval',arm,gpu,*names))
        root=RUN/'val_trackers'/arm
        write(RUN/f'{arm}_val_receipt.json',dict(gt_read=False,sequences={seq:read(root/f'{seq}.json') for seq in val},
              calibration=read(RUN/f'{arm}_calibration.json')))
        launch(f's25_c_{arm.lower()}_profile_v1',(1,),command('s25_stage_c','profile',arm,1,'dancetrack0004'))
    cpu('stage_c_official',command('s25_scoring','paired',python=SCORER))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    modes=p.add_subparsers(dest='action',required=True)
    assets=modes.add_parser('extract')
    assets.add_argument('physical',type=int)
    assets.add_argument('names',nargs='+')
    fit=modes.add_parser('train')
    fit.add_argument('arm',choices=ARMS)
    fit.add_argument('--smoke',type=int,default=0)
    cal=modes.add_parser('calibrate')
    cal.add_argument('arm',choices=ARMS)
    cal.add_argument('physical',type=int)
    for mode in ('eval','profile'):
        worker=modes.add_parser(mode)
        worker.add_argument('arm',choices=ARMS)
        worker.add_argument('physical',type=int)
        worker.add_argument('names',nargs='+')
    args=p.parse_args()
    if args.action=='extract':
        extract(args.physical,args.names)
    elif args.action=='train':
        train(args.arm,args.smoke)
    elif args.action=='calibrate':
        calibrate(args.arm,args.physical)
    else:
        sequences(args.arm,args.physical,args.action,args.names)
