"""S49 CPU-only pre-GT barrier, one official evaluation and frozen decisions."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from s47r_common import DANCE_TRAIN_ROOT, METRICS_9, now, read_json, sha256_file, write_csv, write_json
from s47r_residuals import build_uniform_det_gt_maps
from s42_score_helper import score_conditions
from s49_runtime import OLD, ROOT, RUN, config, read_gzip, rehash


def decisions(scores,refs,checks):
    spec=config()
    leader=scores['ROBUST_MIX']
    rows=[]
    for kind,names,thresholds in [('historical',spec['decision']['historical_each'],spec['decision']['historical_gates']),
                                  ('mechanism',spec['decision']['mechanism_each'],spec['decision']['mechanism_gates'])]:
        for name in names:
            baseline=(refs if kind=='historical' else scores)[name]
            for key,threshold in thresholds.items():
                metric=key.split('_')[0]
                if key=='strictly_better_HOTA_videos_min':
                    delta=sum(v['HOTA']>baseline['per_sequence'][s]['HOTA'] for s,v in leader['per_sequence'].items())
                else:
                    delta=leader['COMBINED_SEQ'][metric]-baseline['COMBINED_SEQ'][metric]
                maximum=key=='IDSW_max_delta'
                rows.append({'group':kind,'comparator':name,'metric':key,'value':delta,'threshold':threshold,
                             'passed':delta<=threshold if maximum else delta>=threshold})
    exposed=sorted(c['seq'] for c in checks if c['policy']=='ROBUST' and c['qualifying_reads']>0)
    rows.append({'group':'mechanism','comparator':'same_state_edits_subsequently_read','metric':'exposed_videos',
                 'value':len(exposed),'threshold':4,'passed':len(exposed)>=4})
    assert len(rows)==34
    return rows,exposed,('REVIEW_ONLY' if all(r['passed'] for r in rows) else 'STOP')


@lru_cache(maxsize=4)
def output_map(path):
    with np.load(path,allow_pickle=False) as ar:
        frames,tids,ids,conf=(ar[k].tolist() for k in ('frames','tids','det_ids','det_conf'))
    detections={(frame,did):(tid,float(score)) for frame,tid,did,score in zip(frames,tids,ids,conf) if did>=0}
    assert len(detections)==sum(d>=0 for d in ids)
    return detections


@lru_cache(maxsize=2)
def ledger_frames(path):
    return {row['t']:row for row in read_gzip(path)['frames']}


def sample_cases(scores,refs,outputs,uniform):
    out={}; listing=[]; comparison=[]
    for condition in scores:
        arm=condition.removesuffix('_MIX')
        by_stratum=defaultdict(list)
        worst=sorted(config()['data']['frame_counts'],key=lambda seq:(scores[condition]['per_sequence'][seq]['HOTA']-refs['S4_MIX']['per_sequence'][seq]['HOTA'],list(config()['data']['frame_counts']).index(seq)))[:2]
        earliest={}
        for seq,u in uniform.items():
            parent=output_map(str(OLD/f'stage_b/caches/S4/{seq}.npz'))
            ours=output_map(str(outputs[arm,seq]/'cache.npz'))
            by_gt=defaultdict(list)
            for key in sorted(parent.keys()&ours.keys()):
                g=u['det_to_gt_1to1'].get(key)
                if g is not None: by_gt[g].append(key)
            counts=defaultdict(int)
            for gt,keys in by_gt.items():
                for a,b in zip(keys,keys[1:]):
                    if not 1<=b[0]-a[0]<=30: continue
                    left=parent[a][0]==parent[b][0]
                    right=ours[a][0]==ours[b][0]
                    stratum={(False,True):'corrected',(True,False):'harmed',(True,True):'both_correct',(False,False):'both_wrong'}[left,right]
                    digest=hashlib.sha256(f'{73}|{arm}|{seq}|{gt}|{a[0]}|{b[0]}'.encode()).hexdigest()
                    entry=(digest,seq,gt,a,b,stratum,left,right)
                    counts[stratum]+=1
                    by_stratum[stratum].append(entry)
                    if seq in worst and stratum=='harmed':
                        key=(a[0],b[0],gt,a[1],b[1]); prev=earliest.get(seq)
                        if prev is None or key<prev[0]: earliest[seq]=(key,entry)
            comparison.append({'condition':condition,'sequence':seq,'common_detected_rows':len(parent.keys()&ours.keys()),
               's4_only':len(parent.keys()-ours.keys()),'arm_only':len(ours.keys()-parent.keys()),'eligible_pairs':sum(counts.values()),
               **{k:counts[k] for k in ('corrected','harmed','both_correct','both_wrong')}})
        selected={}
        for label in ('corrected','harmed','both_correct','both_wrong'):
            items=sorted(by_stratum[label])[:3]
            assert len(items)==min(3,len(by_stratum[label]))
            listing.append({'arm':arm,'stratum':label,'eligible':len(by_stratum[label]),'selected':[x[0] for x in items]})
            for entry in items: selected[entry[0]]=(entry,['sha_first_three'])
        for seq in worst:
            if seq in earliest:
                entry=earliest[seq][1]; selected.setdefault(entry[0],(entry,[]))[1].append('worst_video_first_harmed')
            listing.append({'arm':arm,'worst_sequence':seq,'selected':earliest[seq][1][0] if seq in earliest else None})
        for _,(entry,tags) in selected.items():
            key,seq,g,a,b,stratum,left,right=entry
            parent=output_map(str(OLD/f'stage_b/caches/S4/{seq}.npz'))
            ours=output_map(str(outputs[arm,seq]/'cache.npz'))
            f1,f2=a[0],b[0]; u=uniform[seq]
            other1=u['gt_by_f'].get(f1,([],None))[0]
            other2=u['gt_by_f'].get(f2,([],None))[0]
            other=[]
            for peer in sorted(set(map(int,other1)) | set(map(int,other2)) - {g}):
                if peer==g: continue
                d=[u['gt_to_det_1to1'].get((f,peer)) for f in (f1,f2)]
                x=[parent.get((f,did),[None])[0] for f,did in zip((f1,f2),d)]
                y=[ours.get((f,did),[None])[0] for f,did in zip((f1,f2),d)]
                both=all(v is not None for v in (d[0],d[1],*x,*y))
                other.append({'gt_id':peer,'detection_ids':d,'s4_local_tids':x,'arm_local_tids':y,
                    'pair_eligible':both,'arm_minus_s4_continuity':int(y[0]==y[1])-int(x[0]==x[1]) if both else None})
            new_ledger=ledger_frames(str(outputs[arm,seq]/'ledger.json.gz'))
            old_ledger=ledger_frames(str(OLD/f'stage_b/ledgers/S4/{seq}_ledger.json.gz'))
            tids=[ours[a][0],ours[b][0]]; old_ids=[parent[a][0],parent[b][0]]
            timeline=[]
            for f in sorted(set(range(max(1,f1-15),f1+1))|set(range(max(1,f2-15),f2+1))):
                nr=new_ledger[f]; hr=old_ledger[f]; own=nr['ownership']
                timeline.append({'frame':f,'arm_edited':{str(t):own['edited'][str(t)] for t in tids if str(t) in own['edited']},
                    'arm_encoded':[t for t in tids if t in own['encoded']],
                    'arm_spatial_reads':{str(t):own['spatial_sources'].get(str(t)) for t in tids},
                    'arm_match':{str(t):nr['match_passes'].get(str(t)) for t in tids},
                    's4_match':{str(t):hr['match_passes'].get(str(t)) for t in old_ids}})
            out[arm,key]={'case_id':arm+'_'+key,'arm':arm,'sequence':seq,'gt_id':g,'frames':[f1,f2],'det_keys':[a[1],b[1]],
                's4':{'tids':old_ids,'det_scores':[parent[a][1],parent[b][1]],'continuous':left},
                'arm_observation':{'tids':tids,'det_scores':[ours[a][1],ours[b][1]],'continuous':right},
                'stratum':stratum,'sampling':tags,'collateral':other,'timeline':timeline}
    return list(out.values()),listing,comparison


def main(output):
    stage=RUN/'stage_b'; cfg=config()
    lock=read_json(stage/'prediction_lock.json')
    assert rehash(RUN,lock['inventory'])==160 and not lock['gt_read']
    checks=read_json(stage/'prefix_and_output_checks.json')
    sequences=list(cfg['data']['frame_counts'])
    conditions=[arm+'_MIX' for arm in cfg['methods']['order']]
    assert len(checks)==32
    source=output/'scores.json'
    assert not source.exists() and not (output/'official').exists()
    write_json(output/'gt_boundary.json',{'at':now(),'lock_sha256':sha256_file(stage/'prediction_lock.json'),
        'files_rehashed':160,'official_calls_planned':1,'scope':sequences})
    score_conditions(stage/'predictions',conditions,sequences,output/'official',source)
    got=read_json(source)
    assert got['conditions']==conditions and got['seqs']==sequences
    scores=got['scores']
    assert set(scores)==set(conditions)
    assert all(set(x['per_sequence'])==set(sequences) for x in scores.values())
    assert all(np.isfinite(r[m]) for x in scores.values() for r in [x['COMBINED_SEQ'],*x['per_sequence'].values()] for m in METRICS_9)
    refs=read_json(RUN/'stage_a0/input_lock.json')['reference_scores']
    gates,exposed,decision=decisions(scores,refs,checks)
    write_csv(output/'gates.csv',list(gates[0]),gates)
    verified=read_json(RUN.parent/'s48_identity_diagnostics_v1_20261217/attempts/a_r0/summary.json')['gt']
    gt=OLD/'stage_c/dev8_gt.npz'
    assert sha256_file(gt)==verified['source_sha256']
    for s,h in verified['gt_sha256'].items(): assert sha256_file(DANCE_TRAIN_ROOT/s/'gt/gt.txt')==h
    with np.load(gt,allow_pickle=False) as data:
        uniform=build_uniform_det_gt_maps(data,sequences)
    outputs={}
    for p in lock['inventory']:
        candidate=Path(p)
        if candidate.name=='cache.npz':
            arm,seq=candidate.parent.name.split('__')
            outputs[arm,seq]=RUN/candidate.parent
    cases,plan,comparisons=sample_cases(scores,refs,outputs,uniform)
    with (output/'cases.jsonl').open('x',encoding='utf-8') as stream:
        for case in cases: stream.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+'\n')
    write_json(output/'case_plan.json',plan)
    write_csv(output/'common_detection.csv',list(comparisons[0]),comparisons)
    write_json(output/'summary.json',{'status':'PASS','decision':decision,'official_evaluations':1,'reference_evaluations':0,
        'aggregate_rows':4,'per_video_rows':32,'passed_gates':sum(row['passed'] for row in gates),'gates':len(gates),
        'exposure_videos':exposed,'cases':len(cases),'at':now()})
    print(read_json(output/'summary.json'),flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]))
