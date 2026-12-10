#!/usr/bin/env python3
"""CPU official TrackEval/CLEAR exports with exact trajectory, GT, and condition coverage."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from s29_common import RUN, DATASET, ZERO, ARMS, read, sha, write

POLICIES=('hungarian_030','objectmax_020')


def name(arm,policy): return f'{arm}_{policy}'


def score(stage):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise RuntimeError('scoring must hide CUDA')
    from run_s15_motip import evaluate_trackers
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace
    arms=(ZERO,) if stage=='baseline' else ARMS
    conditions=[name(arm,p) for arm in arms for p in POLICIES]
    val=read(RUN/'input_inventory.json')['sequences']['val']
    for seq,meta in val.items():
        if sha(Path(meta['path'])/'gt/gt.txt')!=meta['gt_sha256']:
            raise RuntimeError('val25 GT differs from preflight')
    receipts={}
    for condition in conditions:
        receipt=read(RUN/'eval_receipts'/f'{condition}.json')
        if receipt['gt_read'] or receipt['frames']!=25508 or set(receipt['sequences'])!=set(val):
            raise RuntimeError('val25 trajectory coverage/GT boundary mismatch')
        for seq,item in receipt['sequences'].items():
            if sha(RUN/'val_trackers'/condition/f'{seq}.txt')!=item['sha256']:
                raise RuntimeError('raw trajectory changed before scoring')
        receipts[condition]=receipt
    dest=RUN/'official'/stage
    scores=evaluate_trackers(RUN/'val_trackers',conditions,sorted(val),dest,data_root=DATASET/'val')
    dataset=trackeval_dataset(RUN/'val_trackers',dest,data_root=DATASET/'val',conditions=conditions)
    clear,events,signatures={},{},{}
    for condition in conditions:
        items={}
        events[condition],signatures[condition]={},{}
        for seq in sorted(val):
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(condition,seq),'pedestrian')
            signatures[condition][seq]=hashlib.sha256(json.dumps(
                [(ids.tolist(),boxes.tolist()) for ids,boxes in zip(data['gt_ids'],data['gt_dets'])],
                separators=(',',':')).encode()).hexdigest()
            trace=clear_event_trace(data)
            rows=trace['idsw_events']
            if len(rows)!=scores[condition]['per_sequence'][seq]['IDSW']:
                raise RuntimeError('offline CLEAR events differ from official switch count')
            for event in rows:
                frame=event['frame']-1
                index=list(data['gt_ids'][frame]).index(event['gt_internal_id'])
                event['gt_box_xywh']=data['gt_dets'][frame][index].tolist()
            events[condition][seq]=trace
            items[seq]=dict(idsw=len(rows),high_overlap=sum(r['heavy_gt_overlap_iou030'] for r in rows),
                after_gap=sum(r['gap_unmatched_frames']>0 for r in rows))
        clear[condition]=dict(per_sequence=items,combined={k:sum(v[k] for v in items.values()) for k in ('idsw','high_overlap','after_gap')})
    if stage=='final':
        old=read(RUN/'official/baseline/bundle.json')
        scores.update(old['scores']);clear.update(old['clear']);receipts.update(old['receipts']);signatures.update(old['gt_signatures'])
    first=next(iter(signatures.values()))
    if any(v!=first for v in signatures.values()): raise RuntimeError('preprocessed GT identity/box signatures differ across arms')
    write(dest/'clear_events.json',events)
    write(dest/'bundle.json',dict(scores=scores,clear=clear,receipts=receipts,gt_signatures=signatures,
        frames=25508,sequences=sorted(val),conditions=sorted(scores),gt_role='offline official evaluation and diagnostics only',
        baseline_source=None if stage=='baseline' else dict(path=str(RUN/'official/baseline/bundle.json'),sha256=sha(RUN/'official/baseline/bundle.json'))))
    print(stage,'official scores', {k:v['COMBINED_SEQ'] for k,v in scores.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('baseline','final'))
    score(parser.parse_args().stage)
