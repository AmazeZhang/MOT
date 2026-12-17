"""Instrument the pinned S47 S4 engine at propagation and memory write only."""
from __future__ import annotations

from collections import Counter
from copy import copy
import inspect
from pathlib import Path

import torch
import s47r_engine as engine
from s47r_common import write_json
from s47v2_serialization import dump
from s49_ownership import POLICIES
from s49_vector import audit_frame, masks


def at_once(source, marker, text):
    assert source.count(marker)==1, marker
    return source.replace(marker,text,1)


def execution_sources():
    propagation=inspect.getsource(engine._batched_propagate_tracks_s47)
    marker='    return results, read_meta\n'
    propagation=at_once(propagation,marker,'    _s49.observe(cur_t, groups, cond_cache)\n'+marker)
    rollout=inspect.getsource(engine.run_s47r_sequence)
    marker='        non_lost_tids = [tid for tid in live_tids if tracks[tid].state != "LOST"]\n'
    rollout=at_once(rollout,marker,
       '        _s49.shadow(sam, tracks, live_tids, vision_feats, vision_pos_embeds, feat_sizes, t, causal_num_frames, prop_outs, read_meta)\n'+marker)
    marker='                if len(to_encode_s0) > 1:\n'
    rollout=at_once(rollout,marker,'                unexclusive_s49 = hr_all_e\n'+marker)
    marker='                sc_all_e = torch.cat([prop_outs[tid]["object_score_logits"] for tid in to_encode_s0], dim=0)\n'
    rollout=at_once(rollout,marker,marker+'                hr_all_e = _s49.edit(sam, to_encode_s0, unexclusive_s49, hr_all_e, '
        'reprompted_tids, recovered_lost_tids, vision_feats, feat_sizes, sc_all_e)\n                del unexclusive_s49\n')
    marker='        prop_outs.clear()\n'
    rollout=at_once(rollout,marker,'        _s49.finish_write(encoded_s0_tids)\n'+marker)
    marker='                    "wrote_fifo_tids": sorted(encoded_s0_tids),\n'
    rollout=at_once(rollout,marker,marker+'                    "ownership": _s49.finish_frame(promoted_tids),\n')
    marker='            json.dump({"seq": seq, "arm": arm, "counters": counters, "write_events": write_events, "frames": frame_logs}, gf, allow_nan=False)\n'
    rollout=at_once(rollout,marker,marker.replace('json.dump','_s49_dump').replace('"arm": arm','"arm": _s49.policy'))
    return propagation,rollout


def bind(context, source_dir: Path):
    expected=execution_sources()
    propagation,rollout=( (source_dir/name).read_text() for name in ('instrumented_propagation.py','instrumented_rollout.py') )
    assert (propagation,rollout)==expected
    namespace={**engine.__dict__,'_s49':context,'_s49_dump':dump}
    exec(compile(propagation,str(source_dir/'instrumented_propagation.py'),'exec'),namespace)
    exec(compile(rollout,str(source_dir/'instrumented_rollout.py'),'exec'),namespace)
    context.propagate=namespace['_batched_propagate_tracks_s47']
    return namespace['run_s47r_sequence']


def track_state(track):
    return (track.state,vars(track.motion).copy(),track.last_score,track.unmatched_det_frames,
            id(track.cond_anchor),tuple((k,id(v)) for k,v in track.fifo_slots.items()),
            tuple((t,id(v)) for t,v in track.acm_mature_extras),tuple((t,id(v)) for t,v in track.acm_pending))


def isolated(track):
    duplicate=copy(track)
    duplicate.fifo_slots=track.fifo_slots.copy()
    duplicate.acm_mature_extras=list(track.acm_mature_extras)
    duplicate.acm_pending=list(track.acm_pending)
    return duplicate


class Ownership:
    def __init__(self, policy, is_a1=False, heartbeat=None):
        self.policy=policy
        self.is_a1=is_a1
        self.heartbeat=heartbeat
        self.groups=[]
        self.shadow_phase=False
        self.first_edit=None
        self.first_read={}
        self.edited=set()
        self.qualifying_frames=set()
        self.exposure_reads=[]
        self.multi_anchor_frames=0
        self.tests={'sampled_pixels':0,'shadow_noop':None,'encoder_probe':None,'k1_reuse_writers':0}
        self.read_meta={}
        self.frame={}
        self.off={}
        self.propagate=None

    def observe(self,t,groups,cond_cache):
        """The frozen propagation has returned successfully after using these spatial slots."""
        items=[(sig,list(tids)) for sig,tids in groups.items()]
        if self.shadow_phase:
            self.shadow_groups=items
            return
        self.groups=items
        spatial={}
        for sig,tids in items:
            if sig[1]==0:
                assert not any((t-rel,tid) in self.edited for tid in tids for rel in sig[2]), 'untracked K0 spatial exposure'
                continue
            for tid in tids:
                cond=[f for f,_ in cond_cache[tid]]
                fifo=[t-rel for rel in sig[2]]
                spatial[str(tid)]={'cond':cond,'fifo':fifo}
                for kind, frames in [('cond',cond),('fifo',fifo)]:
                    for f in frames:
                        key=(f,tid)
                        if key in self.edited and key not in self.first_read:
                            event={'write_frame':f,'tid':tid,'read_frame':t,'spatial_source':kind}
                            self.first_read[key]=event
                            if f in self.qualifying_frames: self.exposure_reads.append(event)
        self.spatial=spatial

    def shadow(self,sam,tracks,live,vision,pos,sizes,t,num_frames,primary,read_meta):
        if self.heartbeat is not None:
            self.heartbeat(t)
        self.read_meta=read_meta
        self.off={}
        self.frame={'frame':t,'active':sum(tracks[tid].state!='LOST' for tid in live),'writers':[],
            'spatial_sources':self.spatial if live else {},'edited':{},'fully_erased':[],
            'on_positive':0,'candidate_counts':{key:0 for key in POLICIES},'robust_not_joint':0,
            'robust_not_self':0,'robust_match_symdiff':0,'sets_all_distinct_from_robust':False}
        self.frame['K_active']=dict(Counter(read_meta[tid]['k'] for tid in live if tracks[tid].state!='LOST'))
        groups=[(sig,tids) for sig,tids in self.groups if sig[1]>=2] if live else []
        if not groups:
            return
        self.multi_anchor_frames+=1
        self.shadow_phase=True
        try:
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),torch.random.fork_rng(devices=[0]):
                for sig,tids in groups:
                    for offset in range(0,len(tids),16):
                        part=tids[offset:offset+16]
                        observed={tid:track_state(tracks[tid]) for tid in part} if self.is_a1 else None
                        duplicated={tid:isolated(tracks[tid]) for tid in part}
                        args=(sam,duplicated,part,vision,pos,sizes,t,num_frames)
                        if self.is_a1 and self.tests['shadow_noop'] is None:
                            repeated,repeated_k=self.propagate(*args,acm_enabled=True)
                            assert self.shadow_groups==[(sig,part)]
                            assert repeated_k=={i:read_meta[i] for i in part}
                            diffs=[]
                            for i in part:
                                old=primary[i]['pred_masks_high_res']; new=repeated[i]['pred_masks_high_res']
                                assert torch.equal(old>0,new>0) and torch.equal(old,new), 'same-group no-op replay mismatch'
                                diffs.append(float((old-new).abs().max()))
                            self.tests['shadow_noop']={'frame':t,'K':sig[1],'batch':len(part),'max_abs_diff':max(diffs)}
                            del repeated
                        shadow,off_meta=self.propagate(*args,acm_enabled=False)
                        assert len(self.shadow_groups)==1 and self.shadow_groups[0][1]==part
                        new_sig=self.shadow_groups[0][0]
                        assert new_sig[1]==1 and new_sig[2:]==sig[2:]
                        assert all(off_meta[i]['cond_frames']==read_meta[i]['cond_frames'][:1] for i in part)
                        assert all(off_meta[i]['k']==1 for i in part)
                        for i in part:
                            if tracks[i].state!='LOST':
                                self.off[i]=shadow[i]['pred_masks_high_res']
                        if observed is not None:
                            assert observed=={tid:track_state(tracks[tid]) for tid in part}
                        del shadow
        finally:
            self.shadow_phase=False

    def edit(self,sam,writers,on,exclusive,reprompted,recovered,vision,sizes,object_logits):
        t=self.frame['frame']
        a=on.flatten(1)
        alt=[None if tid in reprompted or tid in recovered else self.off.get(tid) for tid in writers]
        for tid,alternate in zip(writers,alt):
            if alternate is None and tid not in reprompted and tid not in recovered:
                assert self.read_meta[tid]['k']<=1
        self.tests['k1_reuse_writers']+=sum(self.read_meta.get(tid,{}).get('k',0)<=1 for tid in writers)
        self.frame['writers']=writers.copy()
        self.frame['writer_K']={str(tid):self.read_meta.get(tid,{}).get('k',0) for tid in writers}
        if not any(v is not None for v in alt) and not self.is_a1:
            assert bool(torch.isfinite(a).all()), 'nonfinite ON writer logits'
            self.frame['on_positive']=int((a>0).any(dim=0).sum())
            return exclusive
        b=torch.cat([x if x is not None else on[i:i+1] for i,x in enumerate(alt)]).flatten(1)
        owner,foreground,choices,margin=masks(a,b)
        chosen=choices[self.policy] if not self.is_a1 else choices['ROBUST']
        counts=torch.stack([foreground.sum(),*(choices[k].sum() for k in POLICIES),
                            (choices['ROBUST']&~choices['JOINT']).sum(),(choices['ROBUST']&~choices['SELF']).sum(),
                            (choices['ROBUST']^choices['MATCH']).sum()]).tolist()
        self.frame.update(on_positive=counts[0],candidate_counts=dict(zip(POLICIES,counts[1:5])),
                          robust_not_joint=counts[5],robust_not_self=counts[6],robust_match_symdiff=counts[7],
                          sets_all_distinct_from_robust=all(counts[5:]))
        if self.is_a1:
            self.tests['sampled_pixels']+=audit_frame(a,b,owner,foreground,choices,margin)
            if not any(v is not None for v in alt):
                assert not any(counts[1:])
        if not bool(chosen.any()): return exclusive
        z=exclusive.clone()
        p=torch.where(chosen)[0]
        ix=owner[p]
        w=torch.bincount(ix,minlength=len(writers)).tolist()
        fg=torch.bincount(owner[foreground],minlength=len(writers)).tolist()
        assert bool((z.flatten(1)[ix,p]>0).all())
        z.flatten(1)[ix,p]=-10
        if self.is_a1:
            if self.tests['encoder_probe'] is None:
                offset=(int(ix[0])//16)*16
                subset=min(len(writers)-offset,16)
                assert torch.equal(z.flatten(1)[ix,p],torch.full_like(z.flatten(1)[ix,p],-10))
                assert int((z!=exclusive).sum())==len(p)
                init_rng=torch.cuda.get_rng_state(0)
                with torch.random.fork_rng(devices=[0]):
                    out,_=sam._encode_new_memory(current_vision_feats=[vision[-1].expand(-1,subset,-1)],feat_sizes=sizes[-1:],
                        pred_masks_high_res=z[offset:offset+subset],object_score_logits=object_logits[offset:offset+subset],is_mask_from_pts=False)
                assert bool(torch.isfinite(out).all()) and torch.equal(init_rng,torch.cuda.get_rng_state(0))
                self.tests['encoder_probe']={'frame':t,'finite':True,'chunk_start':offset,'tested_writer_chunk':subset,'changed_only_selected':True}
            return exclusive
        self.frame['edited']={str(tid):count for tid,count in zip(writers,w) if count>0}
        self.frame['fully_erased']=[tid for tid,count,n in zip(writers,w,fg) if n>0 and count==n]
        return z

    def finish_write(self,encoded):
        self.off.clear()
        assert set(self.frame['writers'])==set(encoded)
        self.frame['encoded']=sorted(encoded)
        t=self.frame['frame']
        if self.frame['edited']:
            if self.first_edit is None: self.first_edit=t
            self.edited.update((t,int(i)) for i in self.frame['edited'])
            if self.frame['sets_all_distinct_from_robust']:
                self.qualifying_frames.add(t)

    def finish_frame(self,promoted):
        self.frame['promoted']=list(promoted)
        return self.frame

    def summary(self):
        if self.is_a1:
            assert self.multi_anchor_frames>0 and self.tests['shadow_noop'] and self.tests['encoder_probe']
            assert self.tests['k1_reuse_writers']>0 and self.tests['sampled_pixels']>0
            assert self.first_edit is None
        return {'policy':self.policy,'shadow_frames':self.multi_anchor_frames,'edited_slots':len(self.edited),
            'first_edit':self.first_edit,'qualifying_write_frames':sorted(self.qualifying_frames),
            'first_spatial_reads_of_edits':list(self.first_read.values()),'qualifying_reads':self.exposure_reads,
            'acceptance_tests':self.tests if self.is_a1 else None}
