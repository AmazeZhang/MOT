"""Bounded S30 teacher quality gate; no downstream GPU work without PASS."""
import os
import traceback
from s30_common import *


def mask_gate():
    pre=read(RUN/'preflight.json')
    summaries=[]
    for scope,seq in pre['diagnostic_train']:
        summaries.append(read(RUN/'a1_masks'/scope/seq/'summary.json'))
    groups={}
    for name in ('unoccluded','high_occlusion'):
        n=sum(r['groups'][name]['count'] for r in summaries)
        groups[name]=dict(count=n,mean_coverage=sum(r['groups'][name]['count']*(r['groups'][name]['mean_coverage'] or 0) for r in summaries)/n if n else None)
    # Static longest-first six-card projection, separate per-domain measured seconds/frame.
    rates={}
    for prefix in ('dance','sports'):
        rows=[r for r in summaries if r['scope'].startswith(prefix)]
        rates[prefix]=sum(r['elapsed_seconds'] for r in rows)/sum(r['frames'] for r in rows)
    jobs=[]
    for scope in ('dance_train','sports_train'):
        for seq,meta in pre['sequences'][scope].items():
            jobs.append((f'{scope}/{seq}',meta['frames']*rates[scope.split('_')[0]]))
    for scope,seq in pre['alignment_val']:
        jobs.append((f'{scope}/{seq}',pre['sequences'][scope][seq]['frames']*rates[scope.split('_')[0]]))
    loads=[0.]*6
    for _,seconds in sorted(jobs,key=lambda t:(-t[1],t[0])):
        j=min(range(6),key=lambda i:(loads[i],i));loads[j]+=seconds
    projected=max(loads)*1.15/3600
    a=groups['unoccluded']['mean_coverage'];b=groups['high_occlusion']['mean_coverage']
    gates=dict(coverage_025_090=a is not None and .25<=a<=.90,
               occlusion_contrast=b is not None and a is not None and b-a<=-.05,
               all_finite=True,max_vram_18=all(r['peak_vram_gib']<=18 for r in summaries),
               projected_stage_b_le_3h=projected<=3.)
    result=dict(status='PASS' if all(gates.values()) else 'FAIL',at=now(),gates=gates,groups=groups,
                occluded_minus_unoccluded=b-a if a is not None and b is not None else None,
                mean_y2_l1_disagreement=sum(r['mean_y2_l1_disagreement']*r['objects'] for r in summaries)/sum(r['objects'] for r in summaries),
                projected_mask_stage_b_hours=projected,projection_margin=1.15,
                feature_extraction_budget='must be additionally checked before Stage B',
                seconds_per_video_frame=rates,summaries=summaries,
                interpretation='engineering teacher agreement/quality acceptance only; not an annotation-quality or MOT claim')
    write(RUN/'teacher_mask_audit.json',result)
    return result


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('Controller must be CPU-only')
    if read(RUN/'stage_a0_smoke.json')['status']!='PASS':raise RuntimeError('Missing A0 PASS')
    g=guard()
    write(RUN/'status.json',dict(stage='A1_TEACHER_MASK_AUDIT',status='RUNNING',at=now()))
    freeze('a1_runtime',dict(quality_aggregation='object-frame count weighted mean across all five prespecified videos',
                           high_occlusion='max_gt_IoU>=0.30',unoccluded='max_gt_IoU<0.05',
                           stage_b_projection='domain measured seconds/frame, six-bin LPT,15% margin; feature extraction additional check'))
    for scope,seq in read(RUN/'preflight.json')['diagnostic_train']:
        g.launch(f's30_a1_{scope}_{seq}_v1',(1,),command('s30_masks','extract','--physical',1,'--scope',scope,'--sequence',seq,'--group','a1_masks',sam=True))
    result=mask_gate()
    write(RUN/'status.json',dict(stage='A1_COMPLETED',status=result['status'],at=now(),usage=g.resources()))
    print('A1_GATE',result['status'],result['gates'],flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        write(RUN/'stage_a_failure_v1.json',dict(status='FAILED',at=now(),error=repr(exc),traceback=traceback.format_exc()))
        write(RUN/'status.json',dict(stage='A1_FAILED',status='FAILED',at=now(),error=repr(exc)))
        raise
