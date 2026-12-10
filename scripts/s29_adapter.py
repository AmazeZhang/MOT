#!/usr/bin/env python3
"""Single-pass encoder RoIs, zero-init appearance residual, and training-only auxiliary labels."""

import random
import time
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import MultiScaleRoIAlign, box_convert, box_iou

from s29_common import OURS, WEIGHT, config


def bf16_bridge():
    """The stock BF16 branch forgets to cast attention_weights for the FP32-only CUDA op."""
    import models.ops.modules.ms_deform_attn as module
    if getattr(module,'s29_bridge_installed',False): return
    original=module.MSDeformAttnFunction
    class FloatKernel:
        @staticmethod
        def apply(value,shapes,starts,locations,weights,step):
            return original.apply(value.float(),shapes,starts,locations.float(),weights.float(),step)
    module.MSDeformAttnFunction=FloatKernel
    module.s29_bridge_installed=True


class VDAAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.MultiheadAttention(256,8,batch_first=True,dropout=0.)
        self.geometry=nn.Sequential(nn.Linear(4,64),nn.GELU(),nn.Linear(64,256))
        self.spatial_norm=nn.LayerNorm(256)
        self.visibility=nn.Linear(256,1)
        self.appearance=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.GELU(),nn.Linear(256,256))
        self.out_proj=nn.Linear(256,256)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.pooler=MultiScaleRoIAlign(['0','1','2','3'],7,2)

    def spatial(self,roi,boxes):
        n=len(boxes)
        patches=roi.flatten(2).transpose(1,2)
        if not n: return patches,patches.new_empty((0,49))
        own=F.adaptive_avg_pool2d(roi,2).flatten(2).transpose(1,2)
        pair=box_iou(boxes.float(),boxes.float())
        pair.fill_diagonal_(0.)
        overlap,index=pair.topk(min(n,3),dim=1)
        extent=(boxes[:,2:]-boxes[:,:2]).clamp_min(1e-5)
        center=(boxes[:,:2]+boxes[:,2:])/2
        geometry=torch.cat(((center[index]-center[:,None])/extent[:,None],
            (extent[index]/extent[:,None]).log()),-1).clamp(-4,4)
        other=(own[index]+self.geometry(geometry)[:,:,None]).flatten(1,2)
        keys=torch.cat((own,other),1)
        padding=F.pad((overlap<=0)[:,:,None].expand(-1,-1,4).flatten(1),(4,0),value=False)
        context,_=self.context(patches,keys,keys,key_padding_mask=padding,need_weights=False)
        spatial=self.spatial_norm(patches+context)
        return spatial,self.visibility(spatial).squeeze(-1)

    def forward(self,maps,normalized_boxes,embeds,size):
        xyxy=box_convert(normalized_boxes.detach().float(),'cxcywh','xyxy')
        height,width=size
        pixel=xyxy*xyxy.new_tensor([width,height,width,height])
        pixel[:,0::2].clamp_(0,width)
        pixel[:,1::2].clamp_(0,height)
        with torch.autocast(device_type=embeds.device.type,enabled=False):
            roi=self.pooler({k:v.float() for k,v in maps.items()},[pixel],[(height,width)])
        spatial,logits=self.spatial(roi,xyxy)
        mask=logits.sigmoid()
        pooled=(spatial*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1e-6)
        delta=self.out_proj(self.appearance(pooled)).to(embeds.dtype)
        return embeds+delta,dict(logits=logits,roi=roi,xyxy=xyxy,delta=delta,original=embeds)


class EncoderTap:
    def __init__(self,model):
        self.model=model
        self.captured=None
        model.detr.transformer.encoder.register_forward_hook(self.capture)
        native=model.detr.forward
        tap=self
        def forward(detr,samples):
            profiling=getattr(model,'s29_profile',False)
            if profiling:
                torch.cuda.synchronize()
                began=time.perf_counter()
            out=native(samples)
            if profiling:
                torch.cuda.synchronize()
                native_end=time.perf_counter()
            memory,shapes=tap.captured
            tap.captured=None
            maps={}
            start=0
            for level,(height,width) in enumerate(shapes):
                end=start+height*width
                maps[str(level)]=memory[:,start:end].transpose(1,2).reshape(len(memory),256,height,width)
                start=end
            sizes=torch.stack(((~samples.mask[:,:,0]).sum(1),(~samples.mask[:,0,:]).sum(1)),1)
            if model.training:
                out.update({f's29_map{k}':v for k,v in maps.items()})
                out['s29_sizes']=sizes
            else:
                updated=out['outputs'].clone()
                for b in range(len(updated)):
                    threshold=getattr(model,'s29_detection_threshold',.50)
                    index=(out['pred_logits'][b].sigmoid().amax(-1)>threshold).nonzero().flatten()
                    if len(index):
                        height,width=map(int,sizes[b].tolist())
                        value,_=model.vda_adapter({k:v[b:b+1] for k,v in maps.items()},
                            out['pred_boxes'][b,index],out['outputs'][b,index],(height,width))
                        updated[b,index]=value
                out['outputs']=updated
            if profiling:
                torch.cuda.synchronize()
                model.s29_last_timing=(native_end-began,time.perf_counter()-native_end)
            return out
        model.detr.forward=MethodType(forward,model.detr)

    def capture(self,module,args,output):
        self.captured=(output,args[1].detach().cpu().tolist())


def build_model(arm):
    from models.motip import build
    bf16_bridge()
    model,criterion=build(config())
    saved=torch.load(WEIGHT,map_location='cpu',weights_only=False)['model']
    model.load_state_dict(saved,strict=True)
    if arm==OURS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(290013)
            model.vda_adapter=VDAAdapter()
        model.s29_tap=EncoderTap(model)
    return model,criterion


def visibility_targets(predicted,truth):
    """Geometry-derived proxy: lower GT bottom edge is treated as front occluder."""
    box=box_convert(predicted.detach().float(),'cxcywh','xyxy')
    gt=box_convert(truth.detach().float(),'cxcywh','xyxy')
    grid=(torch.arange(7,device=box.device,dtype=torch.float32)+.5)/7
    yy,xx=torch.meshgrid(grid,grid,indexing='ij')
    point=box[:,:2,None,None]+(box[:,2:]-box[:,:2])[:,:,None,None]*torch.stack((xx,yy))[None]
    inside=((point[:,0,:,:,None]>=gt[None,None,None,:,0]) & (point[:,0,:,:,None]<gt[None,None,None,:,2]) &
            (point[:,1,:,:,None]>=gt[None,None,None,:,1]) & (point[:,1,:,:,None]<gt[None,None,None,:,3]))
    front=gt[None,:,3]>gt[:,None,3]
    return (~(inside & front[:,None,None,:]).any(-1)).flatten(1).float()


class AuxiliaryLoss:
    def __init__(self,model,native_prepare,native_id,rank):
        self.model,self.native_prepare,self.native_id=model,native_prepare,native_id
        self.weight=native_id.weight
        self.rank,self.step=rank,0
        self.loss=None
        self.record={}

    def prepare(self,detr_outputs,annotations,detr_indices):
        updated=detr_outputs['outputs'].clone()
        vis,sep=[],[]
        pixel_targets=hard_pairs=cut_paste_pairs=0
        delta_sq=original_sq=0.
        for b,clip in enumerate(annotations):
            for t,annotation in enumerate(clip):
                f=b*len(clip)+t
                query,target=detr_indices[f]
                if not len(query): continue
                height,width=map(int,detr_outputs['s29_sizes'][f].tolist())
                maps={str(k):detr_outputs[f's29_map{k}'][f:f+1] for k in range(4)}
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    feature,aux=self.model.vda_adapter(maps,detr_outputs['pred_boxes'][f,query],
                        detr_outputs['outputs'][f,query],(height,width))
                updated[f,query]=feature
                truth=annotation['bbox'].to(feature.device)[target]
                labels=annotation['id'].to(feature.device)[target]
                expected=visibility_targets(detr_outputs['pred_boxes'][f,query],truth)
                vis.append(F.binary_cross_entropy_with_logits(aux['logits'].float(),expected))
                pixel_targets+=expected.numel()
                overlap=box_iou(aux['xyxy'],aux['xyxy'])
                hard=(overlap>=.30)&(labels[:,None]!=labels[None,:])
                if hard.any():
                    normalized=F.normalize(feature.float(),dim=-1)
                    sep.append(F.relu((normalized@normalized.T)[hard]-.30).mean())
                    hard_pairs+=int(hard.sum())
                if t==len(clip)//2 and len(query)>1:
                    candidates=overlap.clone();candidates.fill_diagonal_(0.)
                    neighbor=candidates.argmax(1)
                    valid=(candidates.amax(1)>0).nonzero().flatten()
                    if len(valid):
                        generator=random.Random(290013+self.step*100+self.rank*10000+f)
                        width_cols=generator.randint(1,3)
                        left=generator.choice((True,False))
                        roi=aux['roi'].clone()
                        target_vis=expected.reshape(-1,7,7).clone()
                        columns=slice(0,width_cols) if left else slice(7-width_cols,7)
                        roi[valid,:,:,columns]=aux['roi'][neighbor[valid],:,:,columns]
                        target_vis[valid,:,columns]=0.
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            _,logits=self.model.vda_adapter.spatial(roi,aux['xyxy'])
                        vis.append(F.binary_cross_entropy_with_logits(logits[valid].float(),target_vis[valid].flatten(1)))
                        cut_paste_pairs+=len(valid)
                delta_sq+=float(aux['delta'].detach().float().square().sum())
                original_sq+=float(aux['original'].detach().float().square().sum())
        zero=sum(p.reshape(-1)[0]*0 for p in self.model.vda_adapter.parameters())
        v=torch.stack(vis).mean() if vis else zero
        s=torch.stack(sep).mean() if sep else zero
        self.loss=.35*v+.10*s+zero
        self.record=dict(visibility=float(v.detach()),separation=float(s.detach()),visibility_pixels=pixel_targets,
            hard_pair_directions=hard_pairs,cut_paste_pairs=cut_paste_pairs,
            residual_ratio=(delta_sq/max(original_sq,1e-20))**.5,
            out_proj_norm=float(self.model.vda_adapter.out_proj.weight.detach().norm()))
        modified=dict(detr_outputs,outputs=updated)
        # Matching and ID-slot augmentation are exactly upstream; labels are training-only.
        return self.native_prepare(modified,annotations,detr_indices)

    def __call__(self,id_logits,id_labels,id_masks):
        native=self.native_id(id_logits,id_labels,id_masks)
        self.record['native_id_loss']=float(native.detach())
        self.step+=1
        return native+self.loss
