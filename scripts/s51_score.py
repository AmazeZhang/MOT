"""Score the sealed S51 predictions once and validate official full-precision sources."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import os
import sys
import time
import traceback

if __name__ == '__main__':
    scripts = str(Path(__file__).resolve().parent)
    if os.environ.get('PYTHONPATH') != scripts:
        # The mot-det SciPy binding is a CPython 3.10 wheel. Use the pinned
        # scoring interpreter's own packages, as in S27/S34.
        os.execve(sys.executable, [sys.executable, '-B', *sys.argv], dict(os.environ, PYTHONPATH=scripts))

import numpy as np

from s51_common import ANCHORS_27, ANCHORS_34, BUNDLE, ROOT, S26, S27, S34, TRACKEVAL_ROOT, git, now, read_json, sha, validate_attempt, write_json


METRICS = ('HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','Frag')


def detailed_scores(path):
    with path.open(newline='') as stream:
        rows = {row['seq']:row for row in csv.DictReader(stream)}
    def parse(row):
        counts = {key:Decimal(row[column]) for key,column in [('IDSW','IDSW'),('FP','CLR_FP'),('FN','CLR_FN'),('Frag','Frag')]}
        assert all(value.is_finite() and value==value.to_integral_value() for value in counts.values())
        return {**{key:float(np.float32(row[f'{key}___AUC']))*100.0 for key in ('HOTA','DetA','AssA')},
                **{key:float(row[key])*100.0 for key in ('IDF1','MOTA')},
                **{key:int(value) for key,value in counts.items()}}
    return dict(COMBINED_SEQ=parse(rows.pop('COMBINED')),per_sequence={seq:parse(row) for seq,row in rows.items()})


def score_replay(expected,path):
    actual=detailed_scores(path)
    if actual!=expected:
        rows=[('COMBINED_SEQ',expected['COMBINED_SEQ'],actual['COMBINED_SEQ'])]
        rows.extend((seq,v,actual['per_sequence'][seq]) for seq,v in expected['per_sequence'].items())
        raise AssertionError((str(path),[(seq,k,v[k],a[k]) for seq,v,a in rows for k in v if v[k]!=a[k]][:12]))
    return dict(path=str(path),sha256=sha(path),tested_values=9*(1+len(actual['per_sequence'])),maximum_error=0.0)


def historical_anchors(input_lock):
    anchors={}
    for root, names in ((S27,ANCHORS_27),(S34,ANCHORS_34)):
        path=root/BUNDLE
        assert sha(path)==input_lock['bundles'][root.name]
        bundle=read_json(path)
        for name in names:
            score=bundle['scores'][name]
            clear=bundle['clear'][name]
            ref = root/'official/stage_b/official'/name/'pedestrian_detailed.csv'
            if name=='B0_OCSORT_USEBYTE':
                reused=bundle['reused'][name]
                raw=Path(reused['source'])
                assert sha(raw)==reused['sha256'] and score==read_json(raw)['scores'][name]
                ref=S26/'official/stage_c/official'/name/'pedestrian_detailed.csv'
            cleared = all(int(clear['per_sequence'][seq]['idsw'])==value['IDSW'] for seq,value in score['per_sequence'].items())
            assert cleared and int(clear['combined']['idsw'])==score['COMBINED_SEQ']['IDSW']
            anchors[name]=dict(scores=score,clear=clear,check=score_replay(score,ref),bundle=str(path),bundle_sha256=sha(path))
    return anchors


def clear_matches_for_frames(data, wanted):
    """Capture official CLEAR matching context around the sampled GT events."""
    from scipy.optimize import linear_sum_assignment

    previous=np.full(int(data['num_gt_ids']),np.nan)
    rows_by_frame={}
    threshold=.5-np.finfo(float).eps
    for frame,(gt_ids,tracker_ids) in enumerate(zip(data['gt_ids'],data['tracker_ids']),1):
        if frame>max(wanted):
            break
        matches={}
        if len(gt_ids) and len(tracker_ids):
            iou=data['similarity_scores'][frame-1]
            values=1000*(tracker_ids[None,:]==previous[gt_ids[:,None]])+iou
            values[iou<threshold]=0
            rows,cols=linear_sum_assignment(-values)
            keep=values[rows,cols]>np.finfo(float).eps
            rows,cols=rows[keep],cols[keep]
            previous[:]=np.nan
            previous[gt_ids[rows]]=tracker_ids[cols]
            matches={int(gt_ids[i]):dict(tracker_internal_id=int(tracker_ids[j]),iou=float(iou[i,j]),
                tracker_box_xywh=data['tracker_dets'][frame-1][j].tolist()) for i,j in zip(rows,cols)}
        if frame in wanted:
            rows_by_frame[frame]={int(gt):dict(box_xywh=data['gt_dets'][frame-1][i].tolist(),match=matches.get(int(gt)))
                                  for i,gt in enumerate(gt_ids)}
    return rows_by_frame


def matched_case_evidence(out, tracks, result_dir, data_root, signatures, clear, trackeval_dataset):
    comparator_root=out/'case_inputs'
    comparator_root.mkdir()
    strata=defaultdict(list)
    candidate_counts=Counter()
    label_to_location={}
    events_by_video={}
    for seed in (13,37,73):
        origin=S34 if seed==13 else S27
        old_label=f'B2_PAFPN_RT_s{seed}'+('_STRICT' if seed==13 else '')
        new_label=f'PAFPN_B2_K0_s{seed}'
        records=read_json(origin/BUNDLE)['receipts'][old_label]
        files=origin/'official/stage_b'
        hist_sig=read_json(files/'gt_alignment.json')['signatures'][old_label]
        assert hist_sig==signatures
        hist_events=read_json(files/('clear_events.json' if seed==13 else 'new_clear_events.json'))[old_label]
        for label,path in ((old_label,Path(records['trackers'])),(new_label,tracks/new_label)):
            (comparator_root/label).symlink_to(path,target_is_directory=True)
            label_to_location[label]=str(path)
        for seq in sorted(signatures):
            base_events=hist_events[seq]['idsw_events']
            other_events=read_json(out/'clear_events'/new_label/f'{seq}.json')
            assert len(other_events)==clear[new_label]['per_sequence'][seq]['idsw']
            k3={(e['frame'],e['gt_internal_id']):e for e in base_events}
            k0={(e['frame'],e['gt_internal_id']):e for e in other_events}
            assert len(k3)==len(base_events) and len(k0)==len(other_events)
            events_by_video[seed,seq]=(k0,k3)
            for frame,key in k0.keys()|k3.keys():
                kind='both' if (frame,key) in k0 and (frame,key) in k3 else ('k0_only' if (frame,key) in k0 else 'k3_only')
                order=hashlib.sha256(f'51:{kind}:{seed}:{seq}:{frame}:{key}'.encode()).hexdigest()
                candidate_counts[kind]+=1
                strata[kind].append((order,seed,seq,frame,key,new_label,old_label))
    selected=[(kind,item) for kind, records in sorted(strata.items()) for item in sorted(records)[:3]]
    wanted=defaultdict(set)
    for _,(_,_,seq,frame,_,left,right) in selected:
        for label in (left,right):
            wanted[label,seq].update(range(max(1,frame-2),frame+3))
    dataset=trackeval_dataset(comparator_root,result_dir,data_root=data_root,conditions=sorted(label_to_location))
    match_evidence={}
    for (label,seq), frames in wanted.items():
        pre=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(label,seq),'pedestrian')
        match_evidence[label,seq]=clear_matches_for_frames(pre,frames)
    rows=[]
    for kind,(order,seed,seq,frame,gt,k0_label,k3_label) in selected:
        k0,k3=events_by_video[seed,seq]
        contexts={}
        for label,episodes in ((k0_label,k0),(k3_label,k3)):
            target=match_evidence[label,seq]
            focal={str(f):ids.get(gt) for f,ids in target.items()}
            bystander=[e for (f,i),e in episodes.items() if i!=gt and abs(f-frame)<=2]
            contexts[label]=dict(idsw_event=episodes.get((frame,gt)),target_matches=focal,
                                 other_idswitches=sorted(bystander,key=lambda e:(e['frame'],e['gt_internal_id'])))
            if (frame,gt) in episodes:
                match=focal[str(frame)]['match']
                assert match['tracker_internal_id']==episodes[frame,gt]['tracker_internal_id']
                assert match['iou']==episodes[frame,gt]['match_iou']
        rows.append(dict(case_id=order[:16],rank_hash=order,category=kind,seed=seed,sequence=seq,gt_internal_id=gt,
                         frame=frame,frame_window=[max(1,frame-2),max(int(f) for f in contexts[k0_label]['target_matches'])],
                         comparison='independent rollouts, aligned GT',source_conditions=dict(k0=k0_label,k3=k3_label),
                         gt_alignment_sha256=signatures[seq],offline_clear=contexts))
    with (out/'cases.jsonl').open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    write_json(out/'case_sampling.json',dict(candidates=dict(candidate_counts),picked=len(rows),selected_per_class=3,
        cases_by_class=dict(Counter(row['category'] for row in rows)),same_state=False,
        selection='Within each class choose smallest SHA-256(51:class:seed:video:frame:GT internal ID)',
        evidence_type='Offline CLEAR IoU, GT-aligned matching and bystander switches. Online association scores were not retained.'))


def score(attempt):
    validate_attempt(attempt)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Official scoring requires CPU-only CUDA visibility')
    began=time.monotonic()
    out=attempt/'stage_d'
    out.mkdir(exist_ok=False)
    tracks=out/'trackers'
    tracks.mkdir()
    a0=read_json(attempt/'stage_a0/asset_locks.json')
    blind_path=attempt/'stage_c/blind_lock_all.json'
    lock_digest=sha(blind_path)
    blind=read_json(blind_path)
    assert blind['gt_read'] is False and blind['total_predictions']==225 and len(blind['conditions'])==9
    inventory=read_json(S26/'input_inventory.json')['sequences']['val']
    sequences=sorted(inventory)
    names=sorted(blind['conditions'])
    assert len(sequences)==25 and sum(inventory[seq]['frames'] for seq in sequences)==25508
    assert git('rev-parse','HEAD:TrackEval',cwd=TRACKEVAL_ROOT.parent)==a0['trackeval_tree']
    assert not git('diff','HEAD','--','TrackEval',cwd=TRACKEVAL_ROOT.parent)
    for name, rec in blind['conditions'].items():
        root=Path(rec['trackers'])
        assert set(rec['sequences'])==set(sequences) and rec['gt_read'] is False and rec['prefix']['status']=='PASS'
        dest=tracks/name
        dest.mkdir()
        for seq in sequences:
            path=root/f'{seq}.txt'
            row=rec['sequences'][seq]
            assert row['frames']==inventory[seq]['frames'] and row['gt_read'] is False and sha(path)==row['sha256']
            (dest/path.name).symlink_to(path)
    anchors=historical_anchors(a0)
    assert len(anchors)==11
    write_json(out/'anchors.json',anchors)
    # This immutable marker precedes the first validation-label read and the sole official evaluation.
    write_json(out/'gt_open_authorization.json',dict(at=now(),scope='val25 D only',blind_lock_sha256=lock_digest,
        checked_predictions=225,anchor_checks=len(anchors),cuda_visible_devices='',evaluation_calls_planned=1))
    for seq, meta in inventory.items():
        assert sha(Path(meta['path'])/'gt/gt.txt')==meta['gt_sha256'], seq
    data_root=Path(inventory[sequences[0]]['path']).parent
    from run_s15_motip import evaluate_trackers
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    result_dir=out/'evaluation'
    scores=evaluate_trackers(tracks,names,sequences,result_dir,data_root=data_root)
    audit={name:score_replay(v,result_dir/'official'/name/'pedestrian_detailed.csv') for name,v in scores.items()}
    write_json(out/'scores.json',scores)
    write_json(out/'score_source_replay.json',audit)
    dataset=trackeval_dataset(tracks,result_dir,data_root=data_root,conditions=names)
    clear={}
    signatures={}
    diag=out/'clear_events'
    diag.mkdir()
    for name in names:
        per={}
        total=Counter()
        condition_path=diag/name
        condition_path.mkdir()
        for seq in sequences:
            pre=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,seq),'pedestrian')
            marker=json.dumps([(ids.tolist(),boxes.tolist()) for ids,boxes in zip(pre['gt_ids'],pre['gt_dets'])],separators=(',',':'))
            signature=hashlib.sha256(marker.encode()).hexdigest()
            assert signatures.setdefault(seq,signature)==signature
            events=clear_event_trace(pre)['idsw_events']
            assert len(events)==scores[name]['per_sequence'][seq]['IDSW']
            for event in events:
                frame=event['frame']-1
                keys=pre['gt_ids'][frame]
                position=np.flatnonzero(keys==event['gt_internal_id'])
                assert len(position)==1
                event['gt_box_xywh']=pre['gt_dets'][frame][position[0]].tolist()
            row=dict(idsw=len(events),high_overlap=sum(event['heavy_gt_overlap_iou030'] for event in events),
                     after_gap=sum(event['gap_unmatched_frames']>0 for event in events),
                     high_overlap_after_gap=sum(event['heavy_gt_overlap_iou030'] and event['gap_unmatched_frames']>0 for event in events))
            per[seq]=row
            total.update(row)
            write_json(condition_path/f'{seq}.json',events)
        assert total['idsw']==scores[name]['COMBINED_SEQ']['IDSW']
        clear[name]=dict(per_sequence=per,combined=dict(total))
    write_json(out/'clear_summary.json',clear)
    write_json(out/'gt_signatures.json',signatures)
    assert sha(blind_path)==lock_digest
    import scipy
    write_json(out/'score_acceptance.json',dict(status='PASS',at=now(),official_evaluations=1,aggregate_count=len(scores),
        per_sequence_count=sum(len(x['per_sequence']) for x in scores.values()),raw_metric_values=sum(x['tested_values'] for x in audit.values()),
        anchor_metric_values=sum(a['check']['tested_values'] for a in anchors.values()),raw_score_max_error=0.,anchor_max_error=0.,
        gt_sha256_verified=len(sequences),clear_counts_exact=True,gt_opened_after_blind_lock=True,wall_seconds=time.monotonic()-began,
        scoring_environment=dict(executable=sys.executable,pythonpath=os.environ.get('PYTHONPATH'),scipy=scipy.__version__,numpy=np.__version__)))
    try:
        matched_case_evidence(out,tracks,result_dir,data_root,signatures,clear,trackeval_dataset)
    except Exception:
        # Preserve the accepted official score even if report-only sampling fails.
        write_json(out/'case_sampling_failure.json',dict(at=now(),status='FAILED',traceback=traceback.format_exc()))
    print('S51 official TrackEval, CLEAR, and raw anchor comparisons passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt',type=Path)
    score(parser.parse_args().attempt)
