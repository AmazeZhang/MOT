"""Read-only checks of the completed S48 B report and reused score anchors."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from s47r_common import EXECUTION_ORDER, read_csv_dicts, read_json, sha256_file
from s48_b_completion import ADDENDUM_REPORT
from s48_identity_contract import FRAMES, PROFILE_IDSW, check_switches, sequence_scores
from s48_replay import check_tables
from s48_runtime import OLD_REPORT, ROOT, check_inventory, protocol


def indexed(rows, fields):
    keyed={tuple(r[f] for f in fields):r for r in rows}
    assert len(keyed)==len(rows)
    return keyed


def common_counts(row, names):
    n, corrected, harmed, both, neither = (int(row[k]) for k in ('eligible_pairs','corrected','harmed','both_correct','both_wrong'))
    left,right=(int(row[k]) for k in names)
    assert min(n,corrected,harmed,both,neither)>=0
    assert n==corrected+harmed+both+neither and left==harmed+both and right==corrected+both
    assert int(row['gt_matched_common'])<=int(row['intersection'])
    return n,corrected,harmed,both,neither,left,right


def validate_pairs(evidence, scores):
    common=indexed(read_csv_dicts(evidence/'common_detection.csv'),('arm','sequence'))
    assert set(common)=={(a,s) for a in EXECUTION_ORDER for s in FRAMES}
    for row in common.values(): common_counts(row,('correct_s0','correct_arm'))
    pairs=indexed(read_csv_dicts(evidence/'acm_pairs.csv'),('on_arm','off_arm','sequence'))
    expected=[tuple(x) for x in protocol()['stages']['B']['acm_on_minus_off']]
    assert set(pairs)=={(on,off,s) for on,off in expected for s in FRAMES}
    by_pair=defaultdict(Counter)
    for (on,off,seq),row in pairs.items():
        n,corrected,harmed,both,neither,left,right=common_counts(row,('correct_off','correct_on'))
        assert int(row['off_det_rows'])==int(row['off_only'])+int(row['intersection'])
        assert int(row['on_det_rows'])==int(row['on_only'])+int(row['intersection'])
        expected_ratios=(left/n,right/n,(corrected-harmed)/n) if n else ('','','')
        assert tuple(float(row[k]) if row[k] else '' for k in ('off_continuity','on_continuity','net_continuity'))==expected_ratios
        for arm,label in [(on,'on'),(off,'off')]:
            assert float(row[f'{label}_IDF1'])==scores[arm+'_MIX'][seq]['IDF1']
            assert int(row[f'{label}_FN'])==scores[arm+'_MIX'][seq]['FN']
        if on=='S2' and off=='S0':
            ref=common['S2',seq]
            assert (n,corrected,harmed,both,neither,left,right)==common_counts(ref,('correct_s0','correct_arm'))
        by_pair[f'{on}-{off}'].update(eligible=n,corrected=corrected,harmed=harmed,both_correct=both,both_wrong=neither,
                                      sequence_positive=int(corrected>harmed),sequence_negative=int(corrected<harmed))
    return {label:{**totals,'net':totals['corrected']-totals['harmed'],
                   'net_rate':(totals['corrected']-totals['harmed'])/totals['eligible'] if totals['eligible'] else None}
            for label,totals in by_pair.items()}


def validate_residuals(evidence, scores):
    with gzip.open(evidence/'idsw_flags.csv.gz','rt',encoding='utf-8',newline='') as f:
        switches=list(csv.DictReader(f))
    assert check_switches(switches,scores)==2585
    sw=indexed(switches,('arm','sequence','frame','gt_id'))
    holds=indexed(read_csv_dicts(evidence/'clear_new_tid_holds.csv'),('arm','sequence','frame','gt_id'))
    assert sw.keys()==holds.keys()
    hold_hist=defaultdict(list)
    flags=defaultdict(Counter)
    for key,row in holds.items():
        start=int(row['frame']); end=int(row['last_frame']); length=int(row['hold_frames'])
        assert int(row['new_tid'])==int(sw[key]['current_tid']) and length==end-start+1
        assert start<=end<=FRAMES[row['sequence']]
        assert (row['right_censored']=='True')==(end==FRAMES[row['sequence']])
        hold_hist[row['arm']].append(length)
        flag=sw[key]
        flags[row['arm']].update({name:int(flag[name]=='True') for name in ('raw_collision','reciprocal_swap','prior_write_disagreement','unclassified')})
        flags[row['arm']]['no_candidate']+=int(flag['candidate_available']=='False')
        flags[row['arm']]['gap_ge_16']+=int(int(flag['gap'])>=16)
    schema=read_json(ROOT/protocol()['stages']['B']['schema'])
    residual=indexed(read_csv_dicts(evidence/'residual_counts.csv'),('arm','sequence','event_type'))
    assert set(residual)=={(a,s,e) for a in PROFILE_IDSW for s in FRAMES for e in schema['event_types']}
    for row in residual.values():
        n,den=int(row['numerator']),int(row['denominator']); assert n>=0 and den>=n
        if den: assert float(row['rate'])==n/den
        else: assert row['rate']=='' and row['missing_reason']
    gt_rows=indexed(read_csv_dicts(evidence/'clear_gt_duration.csv'),('arm','sequence','gt_id'))
    assert {(r['arm'],r['sequence']) for r in gt_rows.values()}=={(a,s) for a in PROFILE_IDSW for s in FRAMES}
    assert all(0<=int(r['longest_contiguous_same_tid'])<=int(r['matched_frames'])<=FRAMES[r['sequence']] for r in gt_rows.values())
    return {'idsw_totals':dict(Counter(r['arm'] for r in switches)), 'residual_rows':len(residual),
            'clear_gt_rows':len(gt_rows),'hold_rows':len(holds),'flag_totals':dict(flags),
            'hold_by_arm':{a:{'median':statistics.median(values),'max':max(values)} for a,values in hold_hist.items()}}


def validate_cases(evidence):
    cases=[json.loads(line) for line in (evidence/'pair_cases.jsonl').read_text().splitlines()]
    assert len({r['case_id'] for r in cases})==len(cases)
    for row in cases:
        first,second=row['frames']
        digest=hashlib.sha256(f"73|{row['arm']}|{row['sequence']}|{row['gt_ids'][0]}|{first}|{second}".encode()).hexdigest()
        assert digest==row['sha_key'] and 1<=second-first<=30
        assert len(row['detection_scores'])==2 and all(0<=c<=1 for c in row['detection_scores'])
        for x in row['other_identity_effect']['clear_endpoint_continuity']:
            assert x['arm_minus_s0']==int(x['arm_same_tid'])-int(x['s0_same_tid'])
    sample=read_json(evidence/'pair_case_sampling.json')
    assert len(sample)==12
    expected=[]
    for s in sample:
        selected=s['selected']
        if selected is None: continue
        for digest in (selected if isinstance(selected,list) else [selected]): expected.append((s['arm'],digest))
    assert Counter(expected)==Counter((r['arm'],r['sha_key']) for r in cases)
    return len(cases)


def check_evidence(evidence):
    scores=sequence_scores(read_json(OLD_REPORT/'evidence/scores_all_34_compact.json')['scores'])
    prior=check_tables(evidence)
    return {'coverage_rows':prior['coverage_rows'],'anchor_age_rows':prior['k_age_rows'],
           'acm_pairs':validate_pairs(evidence,scores),**validate_residuals(evidence,scores),
           'pair_cases':validate_cases(evidence)}


def validate_id_maps_and_distributions(evidence):
    maps=read_json(evidence/'clear_id_maps.json')
    assert set(maps)=={f'{a}/{s}' for a in PROFILE_IDSW for s in FRAMES}
    for profiles in maps.values():
        for relation in profiles.values():
            forward=relation['internal_to_original']
            assert {str(v):int(k) for k,v in forward.items()}==relation['original_to_internal']
    with gzip.open(evidence/'idsw_flags.csv.gz','rt',encoding='utf-8',newline='') as f:
        for event in csv.DictReader(f):
            group=maps[f"{event['arm']}/{event['sequence']}"]
            assert event['gt_id'] in group['gt']['original_to_internal']
            assert all(event[k] in group['tracker']['original_to_internal'] for k in ('previous_tid','current_tid'))
    holds=read_csv_dicts(evidence/'clear_new_tid_holds.csv')
    observed=Counter((r['arm'],r['sequence'],r['right_censored']=='True',int(r['hold_frames'])) for r in holds)
    distribution=read_json(evidence/'clear_hold_distribution.json')
    exported={(r['arm'],r['sequence'],r['right_censored'],r['hold_frames']):r['count'] for r in distribution}
    assert len(exported)==len(distribution) and observed==exported
    return len(maps)


def replay(report):
    evidence=report/'evidence'
    entries=read_json(report/'artifacts.json')['files']
    indexed_files={item['path']:item for item in entries}
    assert len(entries)==len(indexed_files)
    assert set(indexed_files)=={str(p.relative_to(report)) for p in report.rglob('*') if p.is_file() and p!=report/'artifacts.json'}
    assert check_inventory(report,indexed_files)==len(entries)
    summary=check_evidence(evidence)
    assert summary==read_json(evidence/'recomputed_summary.json')
    return {'report_files':len(entries),'id_mappings':validate_id_maps_and_distributions(evidence),**summary}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',type=Path,default=ADDENDUM_REPORT)
    print(json.dumps(replay(parser.parse_args().report),ensure_ascii=False,indent=2))
