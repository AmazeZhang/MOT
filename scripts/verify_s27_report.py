#!/usr/bin/env python3
"""Reconcile S27 exports against raw official results, complete coverage, and file hashes."""

import csv
from pathlib import Path

from s27_common import ROOT, RUN, REPORT, PART1, PART2, B0, MOTION, key, read, sha
from s27_report import METRICS
from s27_test import CONDITIONS, SUBMISSIONS


def verify():
    bundle=read(RUN/'official/stage_b/bundle.json')
    expected={B0,MOTION,*[key(a,s) for a in PART1 for s in (13,37,73)]}
    with (REPORT/'aggregate_metrics.csv').open() as stream: agg=list(csv.DictReader(stream))
    with (REPORT/'per_sequence_metrics.csv').open() as stream: seq=list(csv.DictReader(stream))
    for rows in (agg,seq):
        keys=[(r['run_id'],r['condition'],r['seed'],r['scope_id'],r['sequence']) for r in rows]
        if len(set(keys))!=len(keys): raise RuntimeError('duplicate exported metric key')
        for row in rows:
            if row['status']=='NOT_RUN':
                if row['condition'] not in PART2 or not row['missing_reason'] or any(row[k] for k in METRICS):
                    raise RuntimeError('gated-off result was not represented as missing')
                continue
            if row['run_id'] not in expected or row['status']!='COMPLETED':
                raise RuntimeError('unexpected metric condition or status')
            group=bundle['scores'][row['run_id']]
            source=group['COMBINED_SEQ'] if row['sequence']=='COMBINED_SEQ' else group['per_sequence'][row['sequence']]
            for metric in METRICS:
                if float(row[metric])!=float(source[metric]):
                    raise RuntimeError(f'raw official result mismatch {row["run_id"]}/{row["sequence"]}/{metric}')
            if (row['reused']=='True')!=(row['run_id'] in bundle['reused']):
                raise RuntimeError('reuse tag differs from source lineage')
    if len(agg)!=10 or len(seq)!=250 or sum(r['status']=='COMPLETED' for r in seq)!=200:
        raise RuntimeError('expected8x25completed+2x25gated-off coverage mismatch')
    for name in expected:
        if {r['sequence'] for r in seq if r['run_id']==name}!=set(bundle['sequences']):
            raise RuntimeError('per-sequence coverage differs from frozen val25')
    submissions=read(REPORT/'test35_submissions.json')
    if set(submissions['bundles'])!=set(CONDITIONS): raise RuntimeError('test35 bundle coverage mismatch')
    for name,row in submissions['bundles'].items():
        if sha(SUBMISSIONS/f'{name}.zip')!=row['sha256'] or row['frames']!=38551 or len(row['files'])!=35:
            raise RuntimeError('test35 ZIP content/coverage receipt mismatch')
    records=read(REPORT/'artifacts.json')['files']
    for item in records:
        path=ROOT/item['path'] if item['location']=='git' else Path(item['path'])
        if not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise RuntimeError(f'artifact changed {path}')
    print('PASS: exact fullprecision metrics, 8x25 complete +2x25 gated off,7 ZIPs,',len(records),'artifact size/hash checks. No independent rerun.',flush=True)


if __name__=='__main__': verify()
