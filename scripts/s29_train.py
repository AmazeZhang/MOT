#!/usr/bin/env python3
"""Native MOTIP joint objective, six-rank BF16 DDP, matched samples and per-rank finite evidence."""

import argparse
import hashlib
import json
import math
import os
import time

import torch

from s29_common import RUN, GPU, UUID, OURS, ARMS, config, read, sha, write, now
from s29_adapter import build_model, AuxiliaryLoss


def sampler_for(cfg):
    from data import build_dataset
    from data.naive_sampler import NaiveSampler
    class AnchorSampler(NaiveSampler):
        def prepare_for_epoch(self,epoch):
            super().prepare_for_epoch(epoch)
            self.sample_infos=[item for item in self.sample_infos if item['frame_idxs'][0]%4==0]
    dataset=build_dataset(cfg)
    # Preserve the native sampler's seed1025; global augmentation/optimization seed is13.
    sampler=AnchorSampler(dataset,cfg['SAMPLE_STEPS'],cfg['SAMPLE_LENGTHS'],cfg['SAMPLE_INTERVALS'],cfg['LENGTH_PER_ITERATION'])
    sampler.prepare_for_epoch(0)
    return dataset,sampler


def clip_sha(sampler):
    return hashlib.sha256(json.dumps(sampler.sample_infos,separators=(',',':'),sort_keys=True).encode()).hexdigest()


class NativeCriterion:
    def __init__(self,native):
        self.native=native
        self.weight=native.weight
        self.record={}
    def __call__(self,id_logits,id_labels,id_masks):
        result=self.native(id_logits,id_labels,id_masks)
        self.record=dict(native_id_loss=float(result.detach()))
        return result


class Recorder:
    def __init__(self,accelerator,folder,model,criterion,optimizer,total_steps,smoke):
        self.accelerator,self.model,self.criterion=accelerator,model,criterion
        self.total_steps,self.smoke,self.step,self.epoch=total_steps,smoke,0,0
        self.tick=time.monotonic()
        self.stream=(folder/f'rank{accelerator.process_index}.jsonl').open('x',buffering=1)
        self.norms=[]
        self.loss=None
        self.native_backward,self.native_clip=accelerator.backward,accelerator.clip_grad_norm_
        self.groups=['detr.backbone','detr.transformer.encoder','detr.transformer.decoder','trajectory_modeling','id_decoder']
        if hasattr(model,'vda_adapter'):
            self.groups+=['vda_adapter.context','vda_adapter.visibility','vda_adapter.out_proj']
        self.gradients={name:0. for name in self.groups}
        self.group_params={name:[p for n,p in model.named_parameters() if n.startswith(name+'.') and p.requires_grad] for name in self.groups}
        accelerator.backward=self.backward
        accelerator.clip_grad_norm_=self.clip
        optimizer.register_step_pre_hook(self.before_step)

    def finite(self,tensor,label):
        ok=torch.isfinite(tensor.detach()).all().int()
        torch.distributed.all_reduce(ok,op=torch.distributed.ReduceOp.MIN)
        if not ok.item(): raise RuntimeError(f'nonfinite {label}; rank{self.accelerator.process_index}; step{self.step}')

    def backward(self,loss,**kw):
        self.finite(loss,'loss')
        self.loss=float(loss.detach())
        return self.native_backward(loss,**kw)

    def clip(self,parameters,*args,**kw):
        value=self.native_clip(parameters,*args,**kw)
        self.finite(value,'gradient norm')
        self.norms.append(float(value))
        return value

    def before_step(self,optimizer,*args,**kw):
        if len(self.norms)!=2: raise RuntimeError('native DETR and association gradient clips not both observed')
        step=self.step+1
        warmup=max(1,math.ceil(self.total_steps*.05))
        scale=step/warmup if step<=warmup else .1+.9*(1+math.cos(math.pi*(step-warmup)/max(1,self.total_steps-warmup)))/2
        for group in optimizer.param_groups: group['lr']=group['s29_peak_lr']*scale
        row=dict(step=step,epoch=self.epoch+1,loss=self.loss,detr_grad_norm=self.norms[0],
            tracking_grad_norm=self.norms[1],seconds=time.monotonic()-self.tick,
            lr_groups=[g['lr'] for g in optimizer.param_groups],**self.criterion.record)
        if self.smoke or step%100==0:
            grad={}
            for name,parameters in self.group_params.items():
                values=[p.grad.detach().float().abs().sum() for p in parameters if p.grad is not None]
                value=torch.stack(values).sum() if values else torch.zeros((),device=self.accelerator.device)
                self.finite(value,name)
                grad[name]=float(value)
                self.gradients[name]=max(self.gradients[name],grad[name])
            row['module_grad_l1']=grad
        self.stream.write(json.dumps(row,allow_nan=False)+'\n')
        if step%10==0 and self.accelerator.is_main_process:
            print('step',step,'loss',round(self.loss,5),'seconds',round(row['seconds'],1),flush=True)
        self.step=step
        self.norms=[]


class QuietLogger:
    def metrics(self,**kwargs): pass


def run(arm,run_id,smoke):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from data.util import collate_fn
    from models.motip.id_criterion import build as id_criterion
    from torch.utils.data import DataLoader
    from utils.misc import set_seed
    import train as upstream
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=','.join(UUID[i] for i in GPU):
        raise RuntimeError('six physical UUIDs required for joint training')
    accelerator=Accelerator(mixed_precision='bf16',kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)])
    if accelerator.num_processes!=6: raise RuntimeError('S29 requires six ranks')
    folder=RUN/'attempts'/run_id
    if accelerator.is_main_process: folder.mkdir(parents=True,exist_ok=False)
    accelerator.wait_for_everyone()
    set_seed(13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.multiprocessing.set_sharing_strategy('file_system')
    cfg=config(folder)
    dataset,sampler=sampler_for(cfg)
    full_count=len(sampler)
    epochs=4 if smoke else int(read(RUN/'runtime_lock.json')['choices']['epochs'])
    cfg['EPOCHS']=epochs
    steps_per_epoch=math.ceil(full_count/6)
    schedule=None if smoke else read(RUN/'runtime_lock.json')['choices']['epoch_schedule']
    total_steps=epochs*steps_per_epoch if smoke else sum(row['steps_per_rank'] for row in schedule)
    if smoke: sampler.sample_infos=sampler.sample_infos[:300]
    loader=DataLoader(dataset,sampler=sampler,batch_size=1,collate_fn=collate_fn,num_workers=2,
        prefetch_factor=2,pin_memory=True)
    model,detr_criterion=build_model(arm)
    native=id_criterion(cfg)
    criterion=AuxiliaryLoss(model,upstream.prepare_for_motip,native,accelerator.process_index) if arm==OURS else NativeCriterion(native)
    if arm==OURS: upstream.prepare_for_motip=criterion.prepare
    groups=[]
    for name,rate in (('backbone',1e-5),('pretrained',3e-5),('adapter',2e-4)):
        params=[p for n,p in model.named_parameters() if p.requires_grad and
            (name=='adapter' if n.startswith('vda_adapter.') else name=='backbone' if n.startswith('detr.backbone.') else name=='pretrained')]
        if params: groups.append(dict(params=params,lr=rate,s29_peak_lr=rate,s29_name=name))
    if sum(len(g['params']) for g in groups)!=sum(p.requires_grad for p in model.parameters()):
        raise RuntimeError('optimizer did not cover every native trainable parameter exactly once')
    optimizer=torch.optim.AdamW(groups,weight_decay=.0005)
    recorder=Recorder(accelerator,folder,model,criterion,optimizer,total_steps,smoke)
    if accelerator.is_main_process:
        write(folder/'launch_config.json',dict(config=cfg,arm=arm,run_id=run_id,smoke=smoke,seed=13,
            sample_count_unsharded=full_count,steps_per_epoch=steps_per_epoch,full_epochs=epochs,
            optimizer_groups=[dict(name=g['s29_name'],lr=g['lr'],parameters=sum(p.numel() for p in g['params'])) for g in groups],
            shared_initialization='exact official checkpoint; forked adapter initialization',
            sampler_seed=1025,anchor_stride=4,native_clip_length=30,
            bf16_compatibility='compiled MSDA bridge explicitly casts value, locations, attention_weights toFP32 in both arms'))
    model,optimizer,loader=accelerator.prepare(model,optimizer,loader)
    states=dict(start_epoch=0,global_step=0)
    epoch_rows=[]
    for epoch in range(1 if smoke else epochs):
        sampler.prepare_for_epoch(epoch)
        digest=clip_sha(sampler)
        if not smoke and (len(sampler)!=schedule[epoch]['clips'] or digest!=schedule[epoch]['sampler_sha256']):
            raise RuntimeError('actual clip schedule differs from prospective epoch lock')
        if smoke: sampler.sample_infos=sampler.sample_infos[:300]
        if len(loader)!=(50 if smoke else steps_per_epoch): raise RuntimeError('sharded clip exposure mismatch')
        recorder.epoch=epoch
        accelerator.wait_for_everyone()
        torch.cuda.reset_peak_memory_stats()
        tick=time.monotonic()
        upstream.train_one_epoch(accelerator,QuietLogger(),states,epoch,loader,model,detr_criterion,
            criterion,optimizer,False,0,3e-5,4,cfg['DETR_NUM_CHECKPOINT_FRAMES'],
            cfg['DETR_CRITERION_BATCH_LEN'],cfg['USE_DECODER_CHECKPOINT'],accumulate_steps=1,
            separate_clip_norm=True,max_clip_norm=.1,use_accelerate_clip_norm=True)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-tick
        gathered=accelerator.gather(torch.tensor([[elapsed,torch.cuda.max_memory_allocated()/2**30]],device=accelerator.device)).cpu().tolist()
        epoch_rows.append(dict(epoch=epoch+1,sampler_sha256=digest,steps=recorder.step,resources_per_rank=gathered,
            clip_exposures_including_ddp_padding=(50 if smoke else steps_per_epoch)*6))
        if accelerator.is_main_process:
            print('epoch completed',json.dumps(epoch_rows[-1]),flush=True)
            if not smoke:
                original=accelerator.unwrap_model(model)
                state={name:tensor.detach().cpu() for name,tensor in original.state_dict().items()}
                checkpoint=folder/f'epoch{epoch+1}.pth'
                torch.save(dict(model=state,epoch=epoch+1,steps=recorder.step,arm=arm),checkpoint)
                loaded=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
                if any(not torch.equal(value,loaded[name]) for name,value in state.items()):
                    raise RuntimeError('CPU checkpoint reload differs')
                write(folder/f'epoch{epoch+1}.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),cpu_reload_exact=True))
        accelerator.wait_for_everyone()
    if recorder.step!=(50 if smoke else total_steps): raise RuntimeError('update count mismatch')
    recorder.stream.close()
    write(folder/f'rank{accelerator.process_index}_summary.json',dict(status='COMPLETED',steps=recorder.step,
        gradients=recorder.gradients,epochs=epoch_rows,rank=accelerator.process_index,smoke=smoke,
        elapsed_seconds=time.monotonic()-recorder.tick))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write(folder/'summary.json',dict(status='COMPLETED',arm=arm,smoke=smoke,steps=recorder.step,
            epochs=epoch_rows,ended_at=now(),checkpoint=None if smoke else str(folder/f'epoch{epochs}.pth')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('run_id')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.arm,args.run_id,args.smoke)
