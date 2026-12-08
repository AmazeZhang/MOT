#!/usr/bin/env python3
"""Reconcile S25's final reports against raw receipts without rerunning CUDA or scoring."""

import csv
import json
import math
from pathlib import Path

from s25_assets import PROTOCOL, ROOT, RUN, SPEC, read, sha


REPORT = ROOT/SPEC['report_directory']
FIELDS = dict(HOTA='HOTA___AUC',DetA='DetA___AUC',AssA='AssA___AUC',IDF1='IDF1',MOTA='MOTA',
              IDSW='IDSW',FP='CLR_FP',FN='CLR_FN',Frag='Frag')
GIB = 2**30


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify_artifacts():
    values=read(REPORT/'artifacts.json')['files']
    assert len(values)==len({row['artifact_id'] for row in values})
    tracked=set()
    for row in values:
        path=REPORT/row['path'] if row['location']=='git' else Path(row['path'])
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],row['artifact_id']
        if row['location']=='git':
            tracked.add(path.name)
    assert tracked=={path.name for path in REPORT.iterdir() if path.is_file() and path.name!='artifacts.json'}
    return len(values)


def verify_metrics():
    count=0
    official_count=0
    sources={}
    raw={}
    for filename in ('aggregate_metrics.csv','per_sequence_metrics.csv'):
        path=REPORT/filename
        if not path.is_file():
            continue
        rows=table(path)
        seen=set()
        for row in rows:
            condition,seq=row['condition'],row['sequence']
            join=(condition,row['seed'],row['scope_id'],seq)
            assert join not in seen
            seen.add(join)
            source=RUN/row['source_artifact_id']
            if source not in sources:
                sources[source]=read(source)
            result=sources[source]['scores'][condition]
            clear=sources[source]['clear'][condition]
            if seq=='COMBINED_SEQ':
                values,cl=result[seq],clear['combined']
            else:
                values,cl=result['per_sequence'][seq],clear['per_sequence'][seq]
            for metric,v in values.items():
                assert float(row[metric])==v
                count+=1
            assert int(row['high_overlap_idsw'])==cl['high_overlap']
            assert int(row['after_gap_idsw'])==cl['after_gap']
            file=source.parent/'official'/condition/'pedestrian_detailed.csv'
            if file not in raw:
                raw[file]={record['seq']:record for record in table(file)}
            original=raw[file]['COMBINED' if seq=='COMBINED_SEQ' else seq]
            for index,(metric, key) in enumerate(FIELDS.items()):
                scale=100 if index<5 else 1
                assert math.isclose(float(original[key])*scale,values[metric],rel_tol=0,abs_tol=1.1e-5 if scale>1 else 0)
                official_count+=1
        if filename.startswith('per_sequence'):
            for condition in {row['condition'] for row in rows}:
                assert len({s for c,_,_,s in seen if c==condition})==25
    return count,official_count


def verify_training():
    result={}
    for label,relative in (('detector','detector_training/s25_stage_b_v1'),('base','association_fit/E2E_BASE'),
                           ('our','association_fit/E2E_OUR')):
        directory=RUN/relative
        if not (directory/'final.json').is_file():
            continue
        rows=read(directory/'final.json')
        assert sha(Path(rows['checkpoint']))==rows['sha256']
        fit=[]
        for rank in range(6):
            summary=read(directory/f'rank{rank}_summary.json')
            steps=0
            with (directory/f'rank{rank}.jsonl').open() as stream:
                for steps,line in enumerate(stream,1):
                    content=json.loads(line)
                    assert content['step']==steps and all(math.isfinite(x) for x in content.values())
            assert steps==summary['steps']
            fit.append(steps)
        assert len(set(fit))==1
        result[label]=sum(fit)
    return result


def verify():
    assert sha(REPORT/'protocol_snapshot.yaml')==sha(PROTOCOL)
    end=read(RUN/'terminal.json')
    manifest=read(REPORT/'run_manifest.json')
    assert end==manifest['terminal'] and end['stop_after']=='E'
    limits=SPEC['budgets']
    assert end['resources']['wall_hours']<limits['hard_stop_wall_hours'] and end['resources']['gpu_hours']<limits['hard_stop_gpu_hours']
    for name,r in manifest['gpu_jobs'].items():
        assert set(r['physical'])<=set(SPEC['gpu_safety']['physical_gpu_allowed'])
        if r['status']=='COMPLETED':
            guard=RUN/'guards'/name
            assert read(guard/'postflight.json')['status']=='PASS'
            raw=read(guard/'launch.json')
            assert raw['CUDA_VISIBLE_DEVICES']==','.join(SPEC['gpu_safety']['six_gpu_uuids'][p] for p in r['physical'])
    gate=manifest['runtime']
    if gate:
        for name,digest in gate['sources'].items():
            assert sha(RUN/'sources/a_b'/name)==sha(ROOT/name)==digest
        assert sha(RUN/'train40_coco.json')==gate['coco_training_json']
    metrics=verify_metrics()
    training=verify_training()
    artifacts=verify_artifacts()
    print('S25 archive verified',dict(exact_export_fields=metrics[0],official_csv_fields=metrics[1],
        finite_optimizer_steps_by_arm=training,artifact_hashes=artifacts,terminal=end['status']))


if __name__=='__main__':
    verify()
