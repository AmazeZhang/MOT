#!/usr/bin/env python3
"""CPU-only official val25 scores with explicit reused S26 results and CLEAR events."""

import os
import hashlib
import json
from pathlib import Path

from s27_common import RUN, S26, PART1, B0, MOTION, key, condition_root, read, sha, write


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('official scoring requires CPU-only environment')
    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace
    val = read(S26/'input_inventory.json')['sequences']['val']
    for seq,meta in val.items():
        if sha(Path(meta['path'])/'gt/gt.txt') != meta['gt_sha256']:
            raise RuntimeError('val25 GT changed')
    root = RUN/'val_trackers'
    root.mkdir()
    receipts={MOTION:read(RUN/'motion'/MOTION/'receipt.json')}
    locations={MOTION:RUN/'motion'/MOTION}
    for seed in (37,73):
        for arm in PART1:
            name=key(arm,seed)
            receipts[name]=read(condition_root(seed)/f'{arm}_val_receipt.json')
            locations[name]=condition_root(seed)/'val_trackers'/arm
    for name,folder in locations.items():
        if receipts[name]['gt_read'] or set(receipts[name]['sequences'])!=set(val):
            raise RuntimeError('val25 rollout coverage or GT-boundary mismatch')
        for seq,row in receipts[name]['sequences'].items():
            if sha(folder/f'{seq}.txt')!=row['sha256']:
                raise RuntimeError('val25 trajectory changed')
        (root/name).symlink_to(folder,target_is_directory=True)
    dest=RUN/'official/stage_b'
    scores=evaluate_trackers(root,sorted(locations),sorted(val),dest,data_root=Path(next(iter(val.values()))['path']).parent)
    dataset=trackeval_dataset(root,dest,data_root=Path(next(iter(val.values()))['path']).parent,conditions=sorted(locations))
    clear={}
    events={}
    gt_signatures={}
    for name in sorted(locations):
        items={}
        events[name]={}
        gt_signatures[name]={}
        for seq in sorted(val):
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,seq),'pedestrian')
            gt_signatures[name][seq]=hashlib.sha256(json.dumps(
                [(ids.tolist(),boxes.tolist()) for ids,boxes in zip(data['gt_ids'],data['gt_dets'])],
                separators=(',',':')).encode()).hexdigest()
            trace=clear_event_trace(data)
            rows=trace['idsw_events']
            for event in rows:
                frame=event['frame']-1
                at=list(data['gt_ids'][frame]).index(event['gt_internal_id'])
                event['gt_box_xywh']=data['gt_dets'][frame][at].tolist()
            if len(rows)!=scores[name]['per_sequence'][seq]['IDSW']:
                raise RuntimeError('CLEAR event reconstruction differs from official IDSW')
            events[name][seq]=trace
            items[seq]=dict(idsw=len(rows),high_overlap=sum(r['heavy_gt_overlap_iou030'] for r in rows),
                after_gap=sum(r['gap_unmatched_frames']>0 for r in rows))
        clear[name]=dict(per_sequence=items,combined={k:sum(r[k] for r in items.values()) for k in ('idsw','high_overlap','after_gap')})
    old=read(S26/'official/stage_c/bundle.json')
    reused={}
    for arm in (B0,*PART1):
        name=arm if arm==B0 else key(arm,13)
        scores[name]=old['scores'][arm]
        clear[name]=old['clear'][arm]
        receipts[name]=old['receipts'][arm]
        reused[name]=dict(reused=True,source=str(S26/'official/stage_c/bundle.json'),
            sha256=sha(S26/'official/stage_c/bundle.json'),locator=f'scores/{arm}')
    write(dest/'new_clear_events.json',events)
    if any(signatures!=next(iter(gt_signatures.values())) for signatures in gt_signatures.values()):
        raise RuntimeError('offline CLEAR GT identities differ across new arms')
    write(dest/'gt_alignment.json',dict(status='PASS',signatures=gt_signatures,
        meaning='identical per-frame preprocessed GT IDs and boxes; no cross-rollout tracker-ID alignment assumed'))
    write(dest/'bundle.json',dict(scores=scores,clear=clear,receipts=receipts,reused=reused,
        frames=sum(m['frames'] for m in val.values()),sequences=sorted(val)))
    print('S27 val25 scoring completed', {k:v['COMBINED_SEQ']['HOTA'] for k,v in scores.items()},flush=True)


if __name__=='__main__':
    main()
