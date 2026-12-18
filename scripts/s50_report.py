"""Build and replay the Git-readable S50 runtime and results bundle."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from s47r_common import INT_METRICS, METRICS_9
from s50_runtime import REPORT, ROOT, RUN, ID, PROTOCOL, SPEC_SHA, inventory, now, read_json, rehash, sha256_file, spec, write_csv, write_json


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def metric_rows(scores, reason, group):
    config = spec()
    for arm in config['model']['evaluate']:
        selected = scores.get(arm)
        frames = config['data']['dev']
        for seq in ('COMBINED_SEQ',) if group == 'aggregate' else frames:
            row = (selected['COMBINED_SEQ'] if seq == 'COMBINED_SEQ' else selected['per_sequence'].get(seq)) if selected else None
            yield {'run_id': ID, 'condition': arm, 'seed': 73, 'scope_id': 'motion_dev8', 'sequence': seq,
                'status': 'COMPLETED' if row else 'NOT_RUN', 'num_frames': sum(frames.values()) if seq == 'COMBINED_SEQ' else frames[seq],
                **{m:row[m] if row else '' for m in METRICS_9},
                'source_artifact_id': 'evidence/scores.json' if row else '',
                'source_locator': (f'scores.{arm}.COMBINED_SEQ' if seq == 'COMBINED_SEQ' else f'scores.{arm}.per_sequence.{seq}') if row else '',
                'missing_reason': '' if row else reason}


def verify(folder=REPORT):
    artifact = read_json(folder / 'artifacts.json')
    files = artifact['files']
    assert set(files) == {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p.name != 'artifacts.json'}
    count = rehash(folder, files)
    source = folder / 'evidence/scores.json'
    scores = read_json(source)['scores'] if source.exists() else {}
    m = read_json(folder / 'run_manifest.json')
    for group, num in [('aggregate',8), ('per_sequence',64)]:
        rows = read_csv(folder / f'{group}_metrics.csv')
        assert len(rows) == num
        assert rows == [{k:str(v) for k,v in r.items()} for r in metric_rows(scores, m['missing_reason'], group)]
    coverage = read_csv(folder / 'evidence/coverage.csv')
    assert len(coverage) == 64
    assert {(r['arm'],r['sequence']) for r in coverage} == {
        (a,s) for a in spec()['model']['evaluate'] for s in spec()['data']['dev']}
    if scores and (folder / 'evidence/gates.csv').exists():
        from s50_diagnose import decisions
        wanted, outcome = decisions(scores)
        assert read_csv(folder / 'evidence/gates.csv') == [{k:str(v) for k,v in r.items()} for r in wanted]
        if m['status'] == 'COMPLETED':
            assert outcome['decision'] == m['outcome']
    return {'artifacts_verified':count, 'completed_official_arms':len(scores), 'formal_slots':72,
            'closed_loops':m['coverage']['rollouts'], 'decision':m['outcome']}


def index(folder, attempt):
    files = inventory(folder, sorted(p for p in folder.rglob('*') if p.is_file() and p.name != 'artifacts.json'))
    for p,row in files.items():
        row.update(location='git', path=p, role='S50 diagnostic/official report', artifact_id=p)
    server_refs = {}
    for name in ('stage_a0/input_lock.json','stage_a0/execution_source_lock.json','stage_b/fit_lock.json','stage_c/blind_lock.json',
                 'stage_d/scores.json','run_result.json'):
        p = attempt/name
        if p.is_file():
            server_refs[name] = {'location':'server','path':str(p),'sha256':sha256_file(p),'bytes':p.stat().st_size}
    write_json(folder/'artifacts.json', {'schema_version':'mot-report-v1','files':files,'server_only':server_refs})


def export(attempt, result, stage_started):
    config = spec()
    a0 = attempt/'stage_a0'
    calibration = attempt/'stage_c/calibration'
    rollouts = attempt/'stage_c/rollouts'
    with TemporaryDirectory(prefix='.s50_report_', dir=REPORT.parent) as staging:
        folder = Path(staging)/REPORT.name
        folder.mkdir()
        evidence = folder/'evidence'
        evidence.mkdir()
        for label, source_paths in {
            'A0': ['dispatch.json','input_lock.json','repo_intake.json','cpu_unit_tests.json','initialization.json',
                   'execution_source_lock.json','tracked_source.diff','checks.json','s50_pair_objective_effective.py'],
            'A1': ['smoke.json','prefix_parity.json','forecast.json'],
            'B': ['fit_lock.json'],
            'C': ['blind_lock.json','profile_error.json','seal_row_checks.json'],
            'D': ['scores.json','gt_boundary.json','gates.csv','paired_video_summary.csv','same_state.csv',
                  'subgroups.csv','common_detection.csv','summary.json'],
        }.items():
            child = attempt/f'stage_{label.lower()}'
            for name in source_paths:
                p=child/name
                if p.is_file():
                    shutil.copyfile(p,evidence/(f'{label}_'+name if name=='checks.json' else name))
        for child in sorted((attempt/'preflight').glob('*.json')):
            (evidence/'gpu_preflight').mkdir(exist_ok=True)
            shutil.copyfile(child,evidence/'gpu_preflight'/child.name)
        receipts = evidence/'attempts'
        receipts.mkdir()
        for p in sorted((attempt/'processes').glob('*/receipt.json')):
            shutil.copyfile(p,receipts/f'{p.parent.name}.json')
        for p in sorted((attempt/'device_receipts').glob('*.json')):
            shutil.copyfile(p,receipts/p.name)
        d=attempt/'stage_d'
        for name in ('compatibility_repairs.json','repair_source.diff','r0_failure.json','r0_export_failure.json'):
            if (attempt/name).is_file():
                shutil.copyfile(attempt/name,evidence/name)
        if (d/'cases.jsonl').exists():
            shutil.copyfile(d/'cases.jsonl',folder/'cases.jsonl')
        if (d/'diagnostics.json').exists():
            shutil.copyfile(d/'diagnostics.json',folder/'diagnostics.json')

        all_curves, fits, trials, rates = [], [], [], []
        for arm in config['model']['train']:
            p=attempt/'stage_b/fits'/arm/'summary.json'
            if p.exists():
                h=read_json(p)
                fits.append({k:h[k] for k in ('arm','status','fit_items','epochs','steps','samples','parameters',
                    'parameters_with_changed_values','training_seconds','peak_vram_allocated_bytes','peak_vram_reserved_bytes',
                    'checkpoint_sha256','selection','reload_exact')})
                all_curves.extend({'arm':arm,'seed':73,**row} for row in h['curves'])
            else:
                for f in sorted((attempt/'stage_b/fits'/arm).glob('epoch_*.json')):
                    all_curves.append({'arm':arm,'seed':73,**read_json(f)})
        for arm in config['model']['calibrate']:
            p=calibration/arm/'receipt.json'
            if p.exists():
                trials.extend(read_json(p)['trials'])
        for arm in ('B2','FULL'):
            p=attempt/'stage_c'/f'profile_{arm}.json'
            if p.exists():
                shutil.copyfile(p,evidence/p.name)
                row=read_json(p)
                rates.append({**{k:row[k] for k in ('arm','sequence','warmup_frames','measured_frames','fps','peak_vram_allocated_bytes')},**row['mean']})
        for path,rows in [(folder/'learning_curves.csv',all_curves),(evidence/'fit.csv',fits),
                          (evidence/'calibration.csv',trials),(evidence/'efficiency.csv',rates)]:
            if rows:
                write_csv(path,list(dict.fromkeys(k for row in rows for k in row)),rows)
        scores=read_json(d/'scores.json')['scores'] if (d/'scores.json').exists() else {}
        coverage=[]
        for arm in config['model']['evaluate']:
            r=rollouts/arm/'receipt.json'
            scope=read_json(r)['scope'] if r.is_file() else {}
            for seq, frames in config['data']['dev'].items():
                done=scope.get(seq)
                coverage.append({'arm':arm,'sequence':seq,'seed':73,'planned_frames':frames,'executed_frames':done['frames'] if done else '',
                                 'status':'COMPLETED' if done else 'NOT_RUN','prediction_rows':done['rows'] if done else ''})
        write_csv(evidence/'coverage.csv',list(coverage[0]),coverage)
        reason=result.get('reason') or 'official evaluation unavailable'
        for group in ('aggregate','per_sequence'):
            rows=list(metric_rows(scores,reason,group))
            write_csv(folder/f'{group}_metrics.csv',list(rows[0]),rows)
        status='COMPLETED' if result['last_success']=='D' else 'PARTIAL'
        dsum=read_json(d/'summary.json') if (d/'summary.json').is_file() else {}
        decision=dsum.get('decision','INCONCLUSIVE') if status=='COMPLETED' else 'INCONCLUSIVE'
        classification={'REVIEW_PAIRED':'CONTINUE','REVIEW_SYSTEM':'CONTINUE','EXPLORATORY_ONLY':'STOP_CURRENT_METHOD',
                        'STOP':'STOP_CURRENT_METHOD','INCONCLUSIVE':'INCONCLUSIVE'}[decision]
        start=read_json(a0/'dispatch.json')
        manifest=read_json(ROOT/'docs/templates/report_bundle/run_manifest.json')
        manifest.update(experiment_id=ID, stage='R', status=status, outcome=decision, decision=classification,
            missing_reason=reason, decision_reason=result.get('reason') or 'frozen system and mechanism gates',
            created_at=now(), start=start, attempt_id=attempt.name, phase_statuses=result['stages'],
            attempts=result['processes'], stop_stage=result['stop_stage'],
            protocol={'path':str(PROTOCOL.relative_to(ROOT)), 'sha256':SPEC_SHA,'frozen_at':start['freeze_timestamp_from_handoff_commit'],
                      'known_results_at_freeze':config['prior'],'deviations':result.get('repairs',[])},
            code={'commit':start['git_head'],'dirty':True,'source_lock':'evidence/execution_source_lock.json'},
            conditions=config['model']['evaluate'], scopes=[{'id':'motion_dev8','frames':config['data']['dev']}],
            data=config['data'], sources={'backend':'S49 TrackEval settings, official GT read only at D', 'GT_role':config['data']['gt']},
            coverage={'fits':len(fits),'calibration_trials':len(trials),'rollouts':sum(r['status']=='COMPLETED' for r in coverage),
                      'official_arms':len(scores),'official_sequence_rows':sum(len(x['per_sequence']) for x in scores.values()),
                      'profiles':len(rates)}, results=dsum,
            resources={'gpu_seconds':result['gpu_seconds'],'GPUh':result['gpu_seconds']/3600,
                       'wall_seconds_through_R_export':time.monotonic()-start['monotonic'],
                       'R_export_s':time.monotonic()-stage_started},
            authoritative_evaluations=[{'artifact_id':'evidence/scores.json','id':attempt.name+'/D'}] if scores else [],
            omissions=[] if status=='COMPLETED' and len(rates)==2 else [{'reason':reason if status!='COMPLETED' else 'profile coverage incomplete'}],
            next_action='Research-side review and archive. Follow the frozen outcome boundary.')
        write_json(folder/'run_manifest.json',manifest)
        write_json(folder/'checks.json', {'phase_statuses':result['stages'],'score_export':'PASS' if scores else 'NOT_RUN',
            'full_independent_reproduction':'NOT_RUN','same_state_and_common_det':'PASS' if (d/'diagnostics.json').exists() else 'NOT_RUN'})
        report=[f'# S50 局部身份来源监督 v1','',f'**{status} / {decision}**。执行至 R。','',
                f"完成 {len(fits)}/6 次全量拟合、{len(trials)}/189 次标定、{manifest['coverage']['rollouts']}/64 个闭环。",
                f"官方总体 {len(scores)}/8，逐段 {manifest['coverage']['official_sequence_rows']}/64。卡时 {manifest['resources']['GPUh']:.4f} GPUh。",
                f"截至报告导出墙钟 {manifest['resources']['wall_seconds_through_R_export']:.1f} 秒。",'']
        if result.get('reason'):
            report.extend([f"实际停止阶段为 {result['stop_stage']}。{reason}",''])
        if scores:
            report.extend(['| 条件 | HOTA | AssA | IDF1 | DetA | IDSW | FP | FN |','|---|---:|---:|---:|---:|---:|---:|---:|'])
            for arm,x in scores.items():
                row=x['COMBINED_SEQ']
                report.append(f"| {arm} | {row['HOTA']:.5f} | {row['AssA']:.5f} | {row['IDF1']:.5f} | {row['DetA']:.5f} | {row['IDSW']} | {row['FP']} | {row['FN']} |")
            report.append('')
        report.extend(['所有分数来自重复使用的 motion_dev8，固定检测器的训练覆盖 dev8。单种子 73 用于开发阶段。',
                       '研究端下一步按冻结裁决归档或审阅。','',
                       '[任务书](../../../docs/a2a/S50_SOURCE_TASK.md) · [核验](checks.json) · [覆盖](evidence/coverage.csv) · [完整总体](aggregate_metrics.csv) · [完整逐视频](per_sequence_metrics.csv)',''])
        (folder/'README.md').write_text('\n'.join(report),encoding='utf-8')
        index(folder,attempt)
        checked=verify(folder)
        assert not REPORT.exists()
        folder.rename(REPORT)
    return checked


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--report',type=Path,default=REPORT)
    print(json.dumps(verify(ap.parse_args().report),ensure_ascii=False))
