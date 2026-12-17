"""Batched writer ownership, with writer-order ties and row-major MATCH ties."""
from __future__ import annotations

import torch
from s49_ownership import POLICIES, pixel, deletions


def winner_stays(value, rival, rival_idx, own_idx):
    return (value>0) & ((value>rival) | ((value==rival) & (own_idx<rival_idx)))


def masks(on: torch.Tensor, off: torch.Tensor):
    """on/off are writer × flattened pixels. Return ON owner and four 1-D masks."""
    if on.ndim != 2 or on.shape != off.shape:
        raise ValueError('Logits must be aligned writer-by-pixel matrices')
    n,p=on.shape
    if n==0 or p==0:
        idx=torch.zeros(p,dtype=torch.long,device=on.device)
        flags=torch.zeros(p,dtype=torch.bool,device=on.device)
        return idx,flags,{k:flags for k in POLICIES},on.new_zeros(p,dtype=torch.float32)
    a,b=on.float(),off.float()
    assert bool(torch.isfinite(a).all() & torch.isfinite(b).all()), 'nonfinite writer logits'
    a_val,owner=a.max(dim=0)
    f=a_val>0
    own=owner.unsqueeze(0)
    b_own=b.gather(0,own)[0]
    b_max,b_i=b.max(dim=0)
    joint=f & ((b_i!=owner) | (b_max<=0))
    rivals=a.clone()
    rivals.scatter_(0,own,float('-inf'))
    a_rival,a_i=rivals.max(dim=0)
    own_only=f & ~winner_stays(b_own,a_rival,a_i,owner)
    margin=a_val-a_rival.clamp_min(0)
    torch.maximum(a,b,out=rivals)
    rivals.scatter_(0,own,float('-inf'))
    worst,w_i=rivals.max(dim=0)
    robust=f & ~winner_stays(torch.minimum(a_val,b_own),worst,w_i,owner)
    assert not bool(((joint|own_only)&~robust).any())
    quota=torch.bincount(owner[robust & ~joint],minlength=n)
    matched=joint.clone()
    if bool(quota.any()):
        idx=torch.where(f & ~joint & (quota[owner]>0))[0]
        idx=idx[torch.argsort(margin[idx],stable=True)]
        idx=idx[torch.argsort(owner[idx],stable=True)]
        counts=torch.bincount(owner[idx],minlength=n)
        assert bool((counts>=quota).all())
        offsets=counts.cumsum(0)-counts
        selected=torch.arange(len(idx),device=idx.device)-offsets[owner[idx]]<quota[owner[idx]]
        matched[idx[selected]]=True
    return owner,f,{'ROBUST':robust,'JOINT':joint,'SELF':own_only,'MATCH':matched},margin


def audit_frame(on,off,owner,foreground,variants,margin):
    n,p=on.shape
    if n==0 or not p:
        assert not bool(foreground.any())
        return 0
    number=min(p,64)
    idx={i*p//number for i in range(number)}
    # All pairwise symmetric differences, including each directional first pixel.
    for first,a in variants.items():
        for second,b in variants.items():
            if first!=second:
                d=torch.where(a&~b)[0]
                if len(d): idx.add(int(d[0]))
    idx=sorted(idx)
    sample_on=on[:,idx].T.float().tolist()
    sample_off=off[:,idx].T.float().tolist()
    ix=owner[idx].tolist()
    fg=foreground[idx].tolist()
    observed={k:v[idx].tolist() for k,v in variants.items()}
    for j,(a,b) in enumerate(zip(sample_on,sample_off)):
        own,joint,self_only,robust,_=pixel(a,b)
        assert (ix[j] if fg[j] else None)==own
        assert [observed[key][j] for key in ('JOINT','SELF','ROBUST')]==[joint,self_only,robust]
    eligible=foreground & ~variants['JOINT']
    assert not bool((variants['JOINT'] & ~variants['MATCH']).any())
    assert not bool((variants['MATCH'] & ~foreground).any())
    for i in range(n):
        wrote=owner==i
        assert int((variants['MATCH']&wrote).sum())==int((variants['ROBUST']&wrote).sum())
        kept=torch.where(eligible & wrote & ~variants['MATCH'])[0]
        removed=torch.where(eligible & wrote & variants['MATCH'])[0]
        if len(kept) and len(removed):
            a=margin[removed].max(); b=margin[kept].min()
            assert bool((a<b)|((a==b)&(removed[margin[removed]==a].max()<kept[margin[kept]==b].min())))
    return len(idx)


def fixtures():
    rng=torch.Generator().manual_seed(73)
    examples=[]
    for n in [0,1,2,6,16,17,40]:
        a=torch.randint(-3,5,(n,97),generator=rng).float()
        b=torch.randint(-3,5,(n,97),generator=rng).float()
        examples.extend([(a,b),(a,a)])
    examples.extend([(torch.tensor([[5.,4.],[4.,3.5]]),torch.tensor([[9.,4.],[8.,3.5]])),
                     (torch.ones(1,5),-torch.ones(1,5))])
    for on,off in examples:
        idx,fg,dec,margin=masks(on,off)
        ref=deletions(on.T.tolist(),off.T.tolist())
        for k,flag in dec.items():
            assert {(int(p),int(idx[p])) for p in torch.where(flag)[0]}==ref[k]
        audit_frame(on,off,idx,fg,dec,margin)
    return {'fixtures':len(examples),'tested_17_writers':True,'tested_ties_background_empty_and_clear':True}
