#!/usr/bin/env python3
"""S25 CPU TrackEval and CLEAR reconciliation on the declared official val25 split."""

import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np

from s25_assets import DATASET, RUN, read, sha, write


THRESHOLDS = (.30,.45,.60)
MOTION = 'DEIM_OCSORT_BYTE'
ARMS = (MOTION, 'E2E_BASE', 'E2E_OUR')
TRACKERS = RUN/'val_trackers'


def frozen_val():
    root=read(RUN/'input_inventory.json')['sequences']['val']
    for name,row in root.items():
        if sha(Path(row['path'])/'gt/gt.txt')!=row['gt_sha256']:
            raise RuntimeError(f'frozen val25 GT changed: {name}')
    return root


def cache(name):
    file=RUN/'val_detections'/f'{name}.npz'
    meta=read(file.with_suffix('.json'))
    if meta['gt_read'] or sha(file)!=meta['sha256']:
        raise RuntimeError(f'S25 val inference cache differs: {name}')
    with np.load(file,allow_pickle=False) as handle:
        offsets, boxes=handle['offsets'],handle['boxes']
    if offsets.shape!=(meta['frames']+1,) or offsets[-1]!=len(boxes) or not np.isfinite(boxes).all():
        raise RuntimeError(f'S25 val inference cache has missing frames: {name}')
    return offsets,boxes


def restrict(offsets,boxes,threshold):
    keep=boxes[:,4]>=threshold
    prefix=np.r_[0,keep.cumsum(dtype=np.int64)]
    return prefix[offsets],boxes[keep]


def detector():
    from export_s17 import extract,frame_metrics
    from run_s16_stage_a import MOTIP_ROOT
    sys.path.insert(0,str(MOTIP_ROOT/'TrackEval'))
    import trackeval
    val=frozen_val()
    dest=RUN/'detector_probe'
    data={seq:cache(seq) for seq in val}
    scores={}
    for threshold in THRESHOLDS:
        label=f'person_{threshold:.2f}'
        tracker=dest/label
        tracker.mkdir(parents=True)
        for name,(all_offsets,all_boxes) in data.items():
            offsets,boxes=restrict(all_offsets,all_boxes,threshold)
            with (tracker/f'{name}.txt').open('x',newline='') as handle:
                writer=csv.writer(handle,lineterminator='\n')
                for i,(first,last) in enumerate(zip(offsets,offsets[1:]),1):
                    for det,(x,y,xx,yy,score) in enumerate(boxes[first:last],first+1):
                        writer.writerow([i,det,float(x),float(y),float(xx-x),float(yy-y),float(score),-1,-1,-1])
        dataset=trackeval.datasets.MotChallenge2DBox(dict(GT_FOLDER=str(DATASET/'val'), TRACKERS_FOLDER=str(dest),
          TRACKERS_TO_EVAL=[label],TRACKER_SUB_FOLDER='',BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,
          SEQ_INFO={key:row['frames'] for key,row in val.items()},DO_PREPROC=True,PRINT_CONFIG=False))
        metric=trackeval.metrics.HOTA(dict(PRINT_CONFIG=False))
        distinct={}
        for seq in val:
            sample=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(label,seq),'pedestrian')
            values=sample['similarity_scores']
            if len(values)!=val[seq]['frames']:
                raise RuntimeError('detector evaluation lost video frames')
            distinct[seq]=metric.combine_sequences({idx:frame_metrics(metric,x) for idx,x in enumerate(values)})
        combined=metric.combine_sequences(distinct)
        rows={seq:extract(metric,sc,val[seq]['frames'],0.,None) for seq,sc in distinct.items()}
        overall=extract(metric,combined,25508,0.,None)
        for metricrow in (*rows.values(), overall):
            metricrow.pop('trainable_params')
            metricrow.pop('ms_per_frame')
        scores[str(threshold)]=dict(overall=overall,per_sequence=rows)
    picked=max(THRESHOLDS,key=lambda value:(scores[str(value)]['overall']['DetA'],value))
    deta=scores[str(picked)]['overall']['DetA']
    state='DETECTOR_GATE_NOT_MET' if deta<79.5 else 'WARN' if deta<80.5 else 'PASS'
    write(RUN/'stage_b_detector_gate.json',dict(status=state,threshold=picked,deta=deta,target=80.5,hard_stop=79.5,
       values=scores,frames=25508,gt_role='offline static detection threshold comparison and detector gate',
       evaluation_type='framewise TrackEval HOTA detection components'))
    print(state,'DetA',deta,'fixed shared box cutoff',picked,flush=True)


def native():
    from s23_track import native_rollout
    val=read(RUN/'input_inventory.json')['sequences']['val']
    threshold=read(RUN/'stage_b_detector_gate.json')['threshold']
    folder=TRACKERS/MOTION
    folder.mkdir(parents=True)
    details={}
    for seq,meta in val.items():
        offsets,boxes=restrict(*cache(seq),threshold)
        output,_=native_rollout(boxes,offsets,meta)
        sample=None
        if seq==min(val):
            front,_=native_rollout(boxes[:offsets[200]].copy(),offsets[:201].copy(),meta)
            if front != [row for row in output if int(row.split(',',1)[0])<=200]:
                raise RuntimeError('motion reference changed its physically truncated output prefix')
            sample=dict(frames=200,rows=len(front))
        path=folder/f'{seq}.txt'
        path.write_text(''.join(output))
        details[seq]=dict(rows=len(output),sha256=sha(path),prefix=sample)
        print(seq,'native tracker rows',len(output),flush=True)
    write(RUN/'native_receipt.json',dict(status='COMPLETED',threshold=threshold,sequences=details,gt_read=False))


def official(label, conditions):
    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace
    val=frozen_val()
    receipts={MOTION:read(RUN/'native_receipt.json')}
    for arm in conditions:
        if arm!=MOTION:
            receipts[arm]=read(RUN/f'{arm}_val_receipt.json')
        receipt=receipts[arm]
        if receipt['gt_read'] or set(receipt['sequences'])!=set(val):
            raise RuntimeError(f'val25 rollout coverage/GT mismatch for {arm}')
        for seq,row in receipt['sequences'].items():
            if sha(TRACKERS/arm/f'{seq}.txt')!=row['sha256']:
                raise RuntimeError(f'trajectory bytes changed for {arm}/{seq}')
    output=RUN/'official'/label
    values=evaluate_trackers(TRACKERS,list(conditions),sorted(val),output,data_root=DATASET/'val')
    dataset=trackeval_dataset(TRACKERS,output,data_root=DATASET/'val',conditions=list(conditions))
    clear={}
    for condition in conditions:
        items={}
        for seq in sorted(val):
            sample=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(condition,seq),'pedestrian')
            rows=clear_event_trace(sample)['idsw_events']
            if len(rows)!=values[condition]['per_sequence'][seq]['IDSW']:
                raise RuntimeError(f'CLEAR event denominator differs for {condition}/{seq}')
            items[seq]=dict(idsw=len(rows),high_overlap=sum(r['heavy_gt_overlap_iou030'] for r in rows),
                            after_gap=sum(r['gap_unmatched_frames']>0 for r in rows))
        clear[condition]=dict(per_sequence=items,combined={field:sum(r[field] for r in items.values())
                                                          for field in ('idsw','high_overlap','after_gap')})
    write(output/'bundle.json',dict(scores=values,clear=clear,receipts=receipts,frames=25508,sequences=sorted(val)))


def final_gate():
    data=read(RUN/'official/stage_c/bundle.json')
    base,our='E2E_BASE','E2E_OUR'
    b,u=(data['scores'][arm]['COMBINED_SEQ'] for arm in (base,our))
    gate=read(RUN/f'{our}_fps_gpu1.json')
    left,right=(data['scores'][arm]['per_sequence'] for arm in (base,our))
    wins=sum(right[seq]['HOTA']>left[seq]['HOTA'] for seq in left)
    idsw=[data['clear'][arm]['combined']['high_overlap'] for arm in (base,our)]
    checks=dict(base_hota=b['HOTA']>=65.,hota_gain=u['HOTA']-b['HOTA']>=1.5,assa_gain=u['AssA']-b['AssA']>=2.,
        per_sequence_wins=wins>=17,high_overlap_reduction=idsw[1]<idsw[0],deta_drop=b['DetA']-u['DetA']<=.5,fps=gate['fps']>=15.)
    write(RUN/'stage_d_gate.json',dict(status='PROMOTION_GATE_MET' if all(checks.values()) else 'PROMOTION_GATE_NOT_MET',
        checks=checks,sequence_wins=wins,mean_diff={k:u[k]-b[k] for k in b},high_overlap_idsw=idsw,our_fps=gate['fps']))


if __name__=='__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('S25 official scoring is CPU-only')
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('detector','native','motion','paired','gate'))
    mode=parser.parse_args().action
    handlers={'detector':detector,'native':native,'motion':lambda:official('stage_b_motion',(MOTION,)),
              'paired':lambda:official('stage_c',ARMS),'gate':final_gate}
    handlers[mode]()
