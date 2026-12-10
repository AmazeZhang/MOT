#!/usr/bin/env python3
"""Reconcile S29 official metrics, planned coverage, immutable receipts, and report-file hashes."""

import csv
import math
from pathlib import Path

from s29_common import ROOT, RUN, REPORT, ZERO, ARMS, GPU, UUID, read, sha, write, now
from s29_report import METRICS, artifacts
from s29_scoring import POLICIES, name


def verify_hashes():
    files=read(REPORT/'artifacts.json')['files']
    for item in files:
        path=ROOT/item['path'] if item['location']=='git' else Path(item['path'])
        if not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise RuntimeError(f'artifact size/hash mismatch: {path}')
    return len(files)


def main():
    bundle=read(RUN/'official/final/bundle.json')
    expected={name(a,p) for a in (ZERO,*ARMS) for p in POLICIES}
    if set(bundle['scores'])!=expected or len(bundle['sequences'])!=25 or bundle['frames']!=25508:
        raise RuntimeError('official score bundle coverage incomplete')
    cells=0
    with (REPORT/'aggregate_metrics.csv').open() as stream:aggregate=list(csv.DictReader(stream))
    with (REPORT/'per_sequence_metrics.csv').open() as stream:per_seq=list(csv.DictReader(stream))
    if len(aggregate)!=6 or len(per_seq)!=150: raise RuntimeError('expected6aggregate/150sequence rows')
    for rows in (aggregate,per_seq):
        keys=[(r['run_id'],r['condition'],r['seed'],r['scope_id'],r['sequence']) for r in rows]
        if len(keys)!=len(set(keys)):raise RuntimeError('duplicate metric key')
        for r in rows:
            if r['run_id'] not in expected or r['status']!='COMPLETED' or r['missing_reason']:
                raise RuntimeError('unexpected incomplete or missing metric row')
            data=bundle['scores'][r['run_id']]
            source=data['COMBINED_SEQ'] if r['sequence']=='COMBINED_SEQ' else data['per_sequence'][r['sequence']]
            for metric in METRICS:
                if not math.isfinite(float(r[metric])) or float(r[metric])!=float(source[metric]):
                    raise RuntimeError(f'exact official metric mismatch {r["run_id"]}/{r["sequence"]}/{metric}')
                cells+=1
            clear=bundle['clear'][r['run_id']]['combined'] if r['sequence']=='COMBINED_SEQ' else bundle['clear'][r['run_id']]['per_sequence'][r['sequence']]
            if int(r['high_overlap_idsw'])!=clear['high_overlap'] or int(r['after_gap_idsw'])!=clear['after_gap']:
                raise RuntimeError('CLEAR descriptive count export mismatch')
    for condition in expected:
        if {r['sequence'] for r in per_seq if r['run_id']==condition}!=set(bundle['sequences']):
            raise RuntimeError('per-condition sequence coverage incomplete')
        receipt=bundle['receipts'][condition]
        if receipt['thresholds']['det_thresh']!=.50 or receipt['thresholds']['newborn_thresh']!=.50:
            raise RuntimeError('condition does not use authorized .50/.50 operating point')
        if receipt['sequences']['dancetrack0004']['prefix']['status']!='PASS':raise RuntimeError('physical prefix missing')
        for seq,row in receipt['sequences'].items():
            if sha(RUN/'val_trackers'/condition/f'{seq}.txt')!=row['sha256']:
                raise RuntimeError('post-evaluation raw trajectory checksum mismatch')
    decision=read(REPORT/'decision.json')
    zero=bundle['scores'][name(ZERO,'hungarian_030')]['COMBINED_SEQ']['HOTA']
    if decision['official_reference']['hota']!=zero or decision['historical_s16']['used_as_reference']:
        raise RuntimeError('same-policy baseline reference differs from raw official score')
    lock=read(RUN/'runtime_lock.json')['choices']
    step_count=0
    for arm in ARMS:
        final=read(RUN/'full_fit'/f'{arm}.json')
        if final['steps']!=lock['steps_per_arm'] or final['epoch']!=lock['epochs'] or not final['cpu_reload_exact']:
            raise RuntimeError('fixed final checkpoint or exact update selection differs')
        folder=RUN/'attempts'/final['run_id']
        for rank in range(6):
            summary=read(folder/f'rank{rank}_summary.json')
            if summary['steps']!=lock['steps_per_arm']:raise RuntimeError('rank update count differs')
            if [r['sampler_sha256'] for r in summary['epochs']]!=[r['sampler_sha256'] for r in lock['epoch_schedule']]:
                raise RuntimeError('rank clip sequence differs from prospective lock')
            with (folder/f'rank{rank}.jsonl').open() as stream:
                import json
                rows=[json.loads(line) for line in stream if line]
            if [r['step'] for r in rows]!=list(range(1,lock['steps_per_arm']+1)):
                raise RuntimeError('rank step log missing or duplicated')
            if any(not all(math.isfinite(r[k]) for k in ('loss','detr_grad_norm','tracking_grad_norm')) for r in rows):
                raise RuntimeError('nonfinite source loss/gradient in completed training')
            step_count+=len(rows)
    for path in (RUN/'guards').glob('*/launch.json'):
        launch=read(path)
        physical=launch['physical']
        if not set(physical)<=set(GPU) or launch['CUDA_VISIBLE_DEVICES']!=','.join(UUID[i] for i in physical):
            raise RuntimeError('GPU whitelist mapping violation in archived launch')
        result=read(path.with_name('result.json'))
        if result['status']!='COMPLETED' and path.parent.name!='s29_a_50_E2E_MOTIP_BASE_FT_v1':
            raise RuntimeError('unreconciled failed GPU attempt')
    before=verify_hashes()
    result=dict(status='PASS',at=now(),metric_cells_checked=cells,aggregate_rows=6,per_sequence_rows=150,
        native_rank_steps_checked=step_count,initial_artifact_size_hash_checks=before,
        trajectories_checked=150,policy='.50/.50 for all conditions',same_policy_official_reference_hota=zero,
        independent_experiment_reproduction=False,scope='existing raw-result reconciliation; no new training/inference/evaluation')
    write(RUN/'report_verification.json',result)
    write(REPORT/'report_verification.json',result)
    checks=read(REPORT/'checks.json')
    for item in checks['checks']:
        if item['name'].startswith('metric export/source equality'):
            item.update(status='PASS',evidence='report_verification.json')
    write(REPORT/'checks.json',checks)
    artifacts()
    after=verify_hashes()
    print('PASS: exact',cells,'official metric cells,6x25 complete,',step_count,
        'finite logged rank updates,150 trajectory hashes and',after,'artifact hashes. No independent reproduction.',flush=True)


if __name__=='__main__':main()
