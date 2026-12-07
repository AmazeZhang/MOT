"""Capacity-matched spatial adapters and causal temporal association for S22."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from s22_assets import DIM, GRID

WIDTH = 128
HISTORY = 4
NEIGHBORS = 3
MAX_AGE = 30


def box_sizes(boxes):
    return (boxes[...,2:]-boxes[...,:2]).clamp_min(1.0)


def box_centers(boxes):
    return (boxes[...,:2]+boxes[...,2:])*0.5


def box_iou(first,second):
    left = torch.maximum(first[:,None,:2],second[None,:,:2])
    right = torch.minimum(first[:,None,2:],second[None,:,2:])
    overlap = (right-left).clamp_min(0).prod(-1)
    area = box_sizes(first).prod(-1)[:,None]+box_sizes(second).prod(-1)[None,:]
    return overlap/(area-overlap).clamp_min(1e-6)


def numpy_iou(first,second):
    left = np.maximum(first[:,None,:2],second[None,:,:2])
    right = np.minimum(first[:,None,2:],second[None,:,2:])
    overlap = np.maximum(0,right-left).prod(-1)
    area = (first[:,2:]-first[:,:2]).prod(-1)[:,None]+(second[:,2:]-second[:,:2]).prod(-1)[None,:]
    return overlap/np.maximum(area-overlap,1e-6)


def pooled_quadrants(tokens):
    n,_,d = tokens.shape
    image = tokens.reshape(n,GRID,GRID,d).permute(0,3,1,2)
    return F.adaptive_avg_pool2d(image,(2,2)).flatten(2).transpose(1,2)


class VisibilityAssociation(nn.Module):
    def __init__(self,condition):
        super().__init__()
        self.has_mask = condition!="B1_WHOLEBOX_VIT"
        self.has_shift = condition=="X_OUR_FULL"
        self.project = nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,WIDTH))
        self.position = nn.Parameter(torch.empty(GRID*GRID,WIDTH))
        nn.init.normal_(self.position,std=.02)
        self.context_geometry = nn.Sequential(nn.Linear(4,WIDTH),nn.GELU(),nn.Linear(WIDTH,WIDTH))
        self.spatial_attention = nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.spatial_norm = nn.LayerNorm(WIDTH)
        self.spatial_mlp = nn.Sequential(nn.Linear(WIDTH,2*WIDTH),nn.GELU(),nn.Linear(2*WIDTH,WIDTH))
        self.output_norm = nn.LayerNorm(WIDTH)
        if self.has_mask:
            self.visibility = nn.Linear(WIDTH,1)
        if self.has_shift:
            self.shift_head = nn.Sequential(nn.Linear(WIDTH,32),nn.GELU(),nn.Linear(32,2))
            nn.init.zeros_(self.shift_head[-1].weight)
            nn.init.zeros_(self.shift_head[-1].bias)
        self.time_embedding = nn.Sequential(nn.Linear(2,WIDTH),nn.GELU(),nn.Linear(WIDTH,WIDTH))
        self.temporal = nn.TransformerEncoderLayer(WIDTH,4,2*WIDTH,dropout=0.0,batch_first=True,norm_first=True)
        self.pair = nn.Sequential(nn.Linear(WIDTH+8,WIDTH),nn.GELU(),nn.Linear(WIDTH,1))
        self.row_null = nn.Parameter(torch.zeros(()))
        self.col_null = nn.Parameter(torch.zeros(()))

    def encode(self,tokens,boxes,group):
        count = len(tokens)
        if count==0:
            return (tokens.new_empty((0,WIDTH)),tokens.new_empty((0,GRID*GRID)),
                    tokens.new_empty((0,2)))
        projected = self.project(tokens.float())+self.position
        quadrants = pooled_quadrants(projected)
        local = boxes.new_tensor([[-.25,-.25,.5,.5],[-.25,.25,.5,.5],[.25,-.25,.5,.5],[.25,.25,.5,.5]])
        own = quadrants+self.context_geometry(local)[None]
        keys = own
        pad = None
        if self.has_mask:
            centers = box_centers(boxes)
            sizes = box_sizes(boxes)
            scores = box_iou(boxes,boxes)
            compatible = group[:,None]==group[None,:]
            compatible.fill_diagonal_(False)
            scores = scores.masked_fill(~compatible,-1)
            k = min(count,NEIGHBORS)
            values,index = scores.topk(k,dim=1,sorted=True)
            relative = (centers[index]-centers[:,None])/sizes[:,None]
            ratios = (sizes[index]/sizes[:,None]).log()
            geometry = torch.cat((relative,ratios),dim=-1).clamp(-4,4)
            neighbors = own[index]+self.context_geometry(geometry)[:,:,None]
            keys = torch.cat((own,neighbors.flatten(1,2)),dim=1)
            pad = torch.cat((torch.zeros((count,4),device=tokens.device,dtype=torch.bool),
                             (values<=0)[:,:,None].expand(-1,-1,4).flatten(1,2)),dim=1)
        context,_ = self.spatial_attention(projected,keys,keys,key_padding_mask=pad,need_weights=False)
        spatial = self.spatial_norm(projected+context)
        spatial = self.output_norm(spatial+self.spatial_mlp(spatial))
        mask_logits = self.visibility(spatial).squeeze(-1) if self.has_mask else spatial.new_zeros((count,GRID*GRID))
        mask = mask_logits.sigmoid() if self.has_mask else torch.ones_like(mask_logits)
        pooled = (spatial*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1e-5)
        shift = .25*self.shift_head(pooled).tanh() if self.has_shift else pooled.new_zeros((count,2))
        return F.normalize(pooled,dim=-1),mask_logits,shift

    def combine(self,history,valid,ages,quality):
        if len(history)==0:
            return history.new_empty((0,WIDTH))
        stamp = torch.stack((ages.float()/MAX_AGE,quality),dim=-1)
        values = self.temporal(history+self.time_embedding(stamp),src_key_padding_mask=~valid)
        weights = valid.float()*quality.clamp_min(.1)/(1+ages.float()*.1)
        return F.normalize((values*weights[...,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(.1),dim=-1)

    def logits(self,current,history,boxes,predicted,confidence,det_quality,age):
        diff = (current[:,None]-history[None]).abs()
        cosine = current@history.T
        scale = box_sizes(predicted)
        delta = (box_centers(boxes)[:,None]-box_centers(predicted)[None])/scale[None]
        ratio = (box_sizes(boxes)[:,None]/scale[None]).log()
        iou = box_iou(boxes,predicted)
        evidence = torch.cat((delta.clamp(-4,4),ratio.clamp(-4,4),cosine[...,None],iou[...,None],
                              (confidence*det_quality)[:,None,None].expand_as(iou[...,None]),
                              age[None,:,None].expand_as(iou[...,None])/MAX_AGE),dim=-1)
        return self.pair(torch.cat((diff,evidence),dim=-1)).squeeze(-1)


def correction(boxes,shift):
    delta = shift*box_sizes(boxes)
    return boxes+torch.cat((delta,delta),dim=-1)


def parameter_counts(conditions):
    return {name:sum(p.numel() for p in VisibilityAssociation(name).parameters()) for name in conditions}
