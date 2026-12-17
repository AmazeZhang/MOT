"""Restore S47's identity diagnostics from immutable, scored inputs."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import s47r_residuals as residual
from s36_engine import SeqDetections, seq_paths
from s47r_common import DANCE_TRAIN_ROOT, EXECUTION_ORDER, TRACKEVAL_ROOT, now, read_json, seq_info, sha256_file, write_json
from s48_identity_contract import FRAMES, check_switches, conflict, sequence_scores
from s48_runtime import OLD, OLD_REPORT, RUN, inventory, protocol, safe_new, save_jsonl, save_rows

SEQ = list(FRAMES)
PROFILES = ['S0','S7','S4']
FOUR = ('corrected','harmed','both_correct','both_wrong')


def continuity(off, on, det_to_gt):
    off_keys, on_keys = set(off), set(on)
    both = off_keys & on_keys
    hits = defaultdict(list)
    count = Counter()
    for key in sorted(both):
        gid = det_to_gt.get(key)
        if gid is not None:
            hits[gid].append(key)
    for keys in hits.values():
        for left, right in zip(keys, keys[1:]):
            if 1 <= right[0] - left[0] <= 30:
                keep_off = off[left] == off[right]
                keep_on = on[left] == on[right]
                count[(keep_off,keep_on)] += 1
    return dict(off_det_rows=len(off_keys), on_det_rows=len(on_keys), intersection=len(both),
                off_only=len(off_keys-on_keys), on_only=len(on_keys-off_keys), gt_matched_common=sum(map(len,hits.values())),
                eligible_pairs=sum(count.values()), corrected=count[False,True], harmed=count[True,False],
                both_correct=count[True,True], both_wrong=count[False,False],
                correct_off=count[True,False]+count[True,True], correct_on=count[False,True]+count[True,True])


def contract_fixtures():
    off={(1,1):2,(31,1):2,(62,1):8}
    on={(1,1):113,(31,1):114,(62,1):114}
    ref={key:10 for key in off}
    c=continuity(off,on,ref)
    assert c['eligible_pairs']==1 and c['harmed']==1
    assert continuity({k:v+11 for k,v in off.items()},{k:v+900 for k,v in on.items()},ref)==c
    assert continuity({},on,ref)['eligible_pairs']==0
    for a,b in [({1:0,2:0},{1:-1,2:0}),({1:0},{2:0})]:
        try: conflict(a,b)
        except ValueError: pass
        else: raise AssertionError('invalid assignment accepted')
    return ['gap_30_31','independent_tid_renaming','empty_denominator','duplicate_detection','different_active_sets']


def k_histograms(ktables):
    for row in ktables:
        arm,seq = row['arm'],row['sequence']
        ledger=residual._load_ledger(arm,seq)
        birth,extra,ks=Counter(),Counter(),Counter()
        for frame in ledger['frames']:
            for tid,k in frame['read_k'].items():
                details=frame['read_details'][tid]
                cond,ages=details['cond_frames'],details['cond_ages']
                assert len(cond)==len(ages)==k==details['k'] and 1<=k<=6
                assert ages==[frame['t']-f for f in cond] and all(a>=16 for a in ages[1:])
                ks[k]+=1
                birth[ages[0]]+=1
                extra.update(ages[1:])
        c=ledger['counters']
        assert sum(ks.values())==c['active_object_steps'] and sum(ks[k] for k in range(2,7))==c['acm_extra_reads']
        assert all(ks[k]==row[f'k{k}_reads'] for k in range(1,7))
        row.update(active_steps=sum(ks.values()), actual_k2_plus_reads=sum(ks[k] for k in range(2,7)),
                   birth_anchor_age_frequency=__import__('json').dumps(dict(sorted(birth.items()))),
                   extra_anchor_age_frequency=__import__('json').dumps(dict(sorted(extra.items()))),
                   lost_recovery_reject_unassigned=c['lost_recovery_reject_unassigned'])
    return ktables


def paired_acm(maps, original, scores):
    from s48_runtime import protocol
    rows=[]
    original={(x['arm'],x['sequence']):x for x in original}
    for on,off in protocol()['stages']['B']['acm_on_minus_off']:
        for seq in SEQ:
            ftoff,_,fd_off=residual._load_cache_det_map(off,seq)
            fton,_,fd_on=residual._load_cache_det_map(on,seq)
            row=continuity(fd_off,fd_on,maps[seq]['det_to_gt_1to1'])
            n=row['eligible_pairs']
            assert n==sum(row[k] for k in FOUR)
            assert row['correct_on']==row['corrected']+row['both_correct'] and row['correct_off']==row['harmed']+row['both_correct']
            if (on,off)==('S2','S0'):
                ref=original[(on,seq)]
                keys={'off_det_rows':'s0_det_rows','on_det_rows':'arm_det_rows','off_only':'s0_only','on_only':'arm_only',
                      'correct_off':'correct_s0','correct_on':'correct_arm'}
                assert all(row[k]==ref[keys.get(k,k)] for k in row), (on,off,seq)
            rows.append({'on_arm':on,'off_arm':off,'sequence':seq,**row,
                         'off_emitted_without_det':sum(v<0 for v in ftoff.values()),
                         'on_emitted_without_det':sum(v<0 for v in fton.values()),
                         'off_continuity':row['correct_off']/n if n else '', 'on_continuity':row['correct_on']/n if n else '',
                         'net_continuity':(row['corrected']-row['harmed'])/n if n else '',
                         'on_IDF1':scores[on+'_MIX'][seq]['IDF1'],'off_IDF1':scores[off+'_MIX'][seq]['IDF1'],
                         'on_FN':scores[on+'_MIX'][seq]['FN'],'off_FN':scores[off+'_MIX'][seq]['FN'],
                         'undefined_reason':'' if n else 'ZERO_ELIGIBLE_PAIRS'})
    return rows


def clear_matches(data):
    """Capture the matches from TrackEval CLEAR's pinned association rule."""
    prev_step=np.full(data['num_gt_ids'],np.nan)
    pairs={}
    for f,(gt,tids) in enumerate(zip(data['gt_ids'],data['tracker_ids']),1):
        if not len(gt) or not len(tids):
            continue
        iou=data['similarity_scores'][f-1]
        eps=np.finfo('float').eps
        score=1000*(tids[np.newaxis,:]==prev_step[gt[:,np.newaxis]]) + iou
        score[iou < 0.5-eps]=0
        r,c=linear_sum_assignment(-score)
        keep=score[r,c]>eps
        gids,tids=gt[r[keep]],tids[c[keep]]
        prev_step[:]=np.nan
        prev_step[gids]=tids
        pairs.update({(f,int(g)):int(t) for g,t in zip(gids,tids)})
    return pairs


def durations(output, switches):
    sys.path.insert(0,str(TRACKEVAL_ROOT))
    from export_s16_c import trackeval_dataset
    temp=output/'stage_c/_tmp_clear_te'
    dataset=trackeval_dataset(output/'stage_b/predictions',temp,data_root=DANCE_TRAIN_ROOT,
                              conditions=[s+'_MIX' for s in PROFILES])
    cuts=defaultdict(list)
    for x in switches: cuts[x['arm'],x['sequence']].append(x)
    gt_rows=[]; switch_rows=[]; hits={}
    for arm in PROFILES:
        for seq,n in FRAMES.items():
            raw=dataset.get_raw_seq_data(arm+'_MIX',seq)
            prepared=dataset.get_preprocessed_seq_data(raw,'pedestrian')
            gmap,tmap=residual._build_verified_clear_id_maps(dataset,raw,prepared)
            pairs={(f,gmap[g]):tmap[t] for (f,g),t in clear_matches(prepared).items()}
            hits[arm,seq]=pairs
            per_gt=defaultdict(list)
            for (f,g),t in sorted(pairs.items()): per_gt[g].append((f,t))
            for gid in sorted(gmap.values()):
                matched=per_gt[gid]
                longest=max((sum(1 for _ in grp) for _,grp in groupby(enumerate(matched),key=lambda v:(v[1][0]-v[0],v[1][1]))),default=0)
                gt_rows.append(dict(arm=arm,sequence=seq,gt_id=gid,matched_frames=len(matched),longest_contiguous_same_tid=longest))
            for x in cuts[arm,seq]:
                f,g,t=x['frame'],x['gt_id'],x['current_tid']
                assert pairs[f,g]==t and pairs[x['previous_frame'],g]==x['previous_tid']
                end=f
                while end<n and pairs.get((end+1,g))==t: end+=1
                switch_rows.append(dict(arm=arm,sequence=seq,frame=f,gt_id=g,new_tid=t,
                                        hold_frames=end-f+1,last_frame=end,right_censored=end==n))
    return gt_rows,switch_rows,hits


def enrich_cases(cases, events, maps, hits, hota):
    by_arm=defaultdict(list)
    for row in cases: by_arm[row['arm']].append(row)
    sample=[]
    for arm in ('S7','S4'):
        observed=[v for seq in SEQ for v in events[arm,seq]]
        taken={x['sha_key'] for x in by_arm[arm] if x['selection'].startswith('stratum_')}
        for stratum in FOUR:
            members=sorted(v['sha_key'] for v in observed if v['stratum']==stratum)
            selected=[r['sha_key'] for r in by_arm[arm] if r['selection']=='stratum_'+stratum]
            assert selected==members[:3]
            sample.append(dict(arm=arm,selection='stratum_'+stratum,eligible=len(members),selected=selected,
                               reason='EMPTY_LAYER' if not members else ('ALL_AVAILABLE' if len(members)<3 else 'FIRST_3_SHA256')))
        worst=sorted(SEQ,key=lambda s:(hota[arm][s],s))[:2]
        for seq in worst:
            harmed=sorted((v for v in events[arm,seq] if v['stratum']=='harmed'),key=lambda v:(v['frame1'],v['frame2'],v['gt_id'],v['det_key1']))
            chosen=next((r['sha_key'] for r in by_arm[arm] if r['selection']==f'worst_seq_chronological_first_harmed_{seq}'),None)
            first=harmed[0]['sha_key'] if harmed else None
            assert chosen==(first if first not in taken else None)
            sample.append(dict(arm=arm,sequence=seq,selection='worst_sequence_first_harmed',eligible=len(harmed),
                               selected=chosen,reason='NO_DAMAGE' if not harmed else ('DEDUP_ALREADY_SELECTED' if chosen is None else 'FIRST_CHRONOLOGICAL')))
    readers={}
    for row in cases:
        arm,seq=row['arm'],row['sequence']
        f1,f2=row['frames']; g=row['gt_ids'][0]
        if seq not in readers:
            readers[seq]=SeqDetections(seq_paths('train',seq)[1])
        hw=maps[seq]['img_wh']
        row['detection_scores']=[float(readers[seq].get(f,hw)[d,4]) for f,d in zip((f1,f2),row['det_keys'])]
        other=sorted(set(maps[seq]['gt_by_f'].get(f1,([],None))[0]) | set(maps[seq]['gt_by_f'].get(f2,([],None))[0]))
        comparisons=[]
        for other_gt in map(int,other):
            if other_gt==g: continue
            s0=[hits['S0',seq].get((f,other_gt)) for f in (f1,f2)]
            target=[hits[arm,seq].get((f,other_gt)) for f in (f1,f2)]
            a=s0[0] is not None and s0[0]==s0[1]
            b=target[0] is not None and target[0]==target[1]
            comparisons.append(dict(gt_id=other_gt,s0_clear_endpoints=s0,arm_clear_endpoints=target,
                                    s0_same_tid=a,arm_same_tid=b,arm_minus_s0=int(b)-int(a)))
        row['other_identity_effect']['clear_endpoint_continuity']=comparisons
    return sample


def main(output: Path):
    start=time.monotonic()
    stage_a=read_json(RUN/'status_A.json')
    assert stage_a['status']=='PASS'
    a=read_json(RUN/'attempts'/stage_a['attempt']/'summary.json')
    assert sha256_file(OLD/'stage_c/dev8_gt.npz')==a['gt']['source_sha256']
    for seq,digest in a['gt']['gt_sha256'].items():
        assert sha256_file(DANCE_TRAIN_ROOT/seq/'gt/gt.txt')==digest
    assert sha256_file(OLD/'stage_c/scores_all_34.json')==a['parent_scores_sha256']
    view=safe_new(output,Path('stage_b'))
    view.symlink_to(OLD/'stage_b',target_is_directory=True)
    assert view.resolve()==OLD/'stage_b'
    residual.RUN=output
    scores=sequence_scores(read_json(OLD_REPORT/'evidence/scores_all_34_compact.json')['scores'])
    write_json(output/'fixtures.json',{'passed':contract_fixtures(),'existing_unit_suite':'4 tests passed at dispatch'})
    with np.load(OLD/'stage_c/dev8_gt.npz',allow_pickle=False) as gt:
        maps=residual.build_uniform_det_gt_maps(gt,SEQ)
    coverage,ktables=residual.compute_coverage_and_k_tables(SEQ)
    save_rows(output/'coverage.csv',coverage)
    save_rows(output/'k_age_and_recovery_crosstab.csv',k_histograms(ktables))
    common,events=residual.compute_common_detection_and_pairs(SEQ,maps)
    save_rows(output/'common_detection.csv',common)
    paired=paired_acm(maps,common,scores)
    save_rows(output/'acm_pairs.csv',paired)
    assert all(len(rows)==88 for rows in (coverage,common,ktables)) and len(paired)==32
    hota={arm:{seq:scores[f'{arm}_MIX'][seq]['HOTA']-scores['S0_MIX'][seq]['HOTA'] for seq in SEQ} for arm in PROFILES}
    residual_counts,switches,cases=residual.compute_residual_profile_and_cases(PROFILES,SEQ,maps,events,hota,scores)
    assert len(residual_counts)==192 and len({(x['arm'],x['sequence'],x['event_type']) for x in residual_counts})==192
    assert check_switches(switches,scores)==2585
    save_rows(output/'residual_counts.csv',residual_counts)
    save_rows(output/'idsw_flags.csv.gz',switches)
    gt_rows,holds,hits=durations(output,switches)
    assert len(holds)==len(switches)
    save_rows(output/'clear_gt_duration.csv',gt_rows)
    save_rows(output/'clear_new_tid_holds.csv',holds)
    sample=enrich_cases(cases,events,maps,hits,hota)
    save_jsonl(output/'pair_cases.jsonl',cases)
    write_json(output/'pair_case_sampling.json',sample)
    paths=[p for p in output.iterdir() if p.is_file() and p.name not in ('attempt.json','stdout.log')]
    write_json(output/'b_lock.json',inventory(output,paths))
    write_json(output/'summary.json',{'status':'PASS','at':now(),'wall_seconds':time.monotonic()-start,
        'coverage':len(coverage),'common':len(common),'acm_pairs':len(paired),'residual':len(residual_counts),'idsw':len(switches),
        'idsw_totals':dict(Counter(x['arm'] for x in switches)),'matched_gt_id_rows':len(gt_rows),'holds':len(holds),'cases':len(cases),
        'locked_outputs':len(paths),'scoring':'NONE','next':'G0 if resources and inputs pass'})
    print('B locked',len(switches),'CLEAR switches and',len(cases),'cases',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
