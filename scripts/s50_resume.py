"""Re-enter S50 at C sealing from byte-verified r0 artifacts."""
from __future__ import annotations

from difflib import unified_diff
import os
from pathlib import Path
import shutil

from s50_run import Dispatch
from s50_runtime import ROOT, RUN, REPORT, cpu_summary, inventory, now, read_json, rehash, sha256_file, spec, write_json


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    base=RUN/'attempts/r0'
    new=RUN/'attempts/r1'
    assert not new.exists() and not REPORT.exists()
    assert not list((base/'stage_d').iterdir()) and not (base/'stage_c/blind_lock.json').exists()
    config=spec()
    prior=read_json(base/'run_result.json')
    failure=read_json(base/'failure.json')
    assert prior['last_success']=='B' and prior['stop_stage']=='C'
    assert failure['hardware_fault'] is None and 'assert observed==' in failure['traceback']
    assert config['execution']['budget']['compatible_repairs']==2
    old_lock=read_json(base/'stage_a0/execution_source_lock.json')
    stored=old_lock['source_files']
    src=base/'stage_a0/source_snapshot'
    assert rehash(src,stored)==len(stored)
    assert rehash(base/'stage_a0',old_lock['runtime_files'])==len(old_lock['runtime_files'])
    assert sha256_file(base/'stage_a0/input_lock.json')==old_lock['input_lock_sha256']
    input_lock=read_json(base/'stage_a0/input_lock.json')
    assert cpu_summary()==input_lock['train_env']
    altered={'scripts/s50_run.py','scripts/s50_report.py'}
    assert {rel for rel,meta in stored.items() if sha256_file(ROOT/rel)!=meta['sha256']}==altered
    train=read_json(base/'stage_b/fit_lock.json')
    assert rehash(base,train['files'])==len(train['files'])
    for arm in config['model']['evaluate']:
        output=base/'stage_c/rollouts'/arm
        receipt=read_json(output/'receipt.json')
        assert rehash(output,receipt['files'])==17 and not receipt['gt_read']
        assert receipt['scope']['dancetrack0012']['prefix']['status']=='PASS'
    assert all(x['status']=='COMPLETED' for x in prior['processes'])
    files=[]
    for stage in ('stage_a1','stage_b','stage_c','preflight'):
        files.extend(p for p in (base/stage).rglob('*') if p.is_file())
    original=inventory(base,sorted(files))
    new.mkdir(parents=True)
    for stage in ('stage_a0','stage_a1','stage_b','stage_c','preflight'):
        shutil.copytree(base/stage,new/stage)
    assert rehash(new,original)==len(original)
    a0=new/'stage_a0'
    for rel in altered|{'scripts/s50_resume.py'}:
        dest=a0/'source_snapshot'/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes((ROOT/rel).read_bytes())
    effective_paths=sorted(set(stored)|{'scripts/s50_resume.py'})
    repair_lock={**old_lock,'at':now(),'parent_execution_source_lock_sha256':sha256_file(base/'stage_a0/execution_source_lock.json'),
                 'source_files':inventory(ROOT,[ROOT/p for p in effective_paths]),
                 'D_command':[old_lock['D_command'][0],'-B','scripts/s50_diagnose.py',str(new/'stage_d'),str(new)],
                 'resume_command':__import__('sys').orig_argv}
    write_json(a0/'execution_source_lock.json',repair_lock)
    diff=[]
    for rel in sorted(altered):
        diff.extend(unified_diff((src/rel).read_text().splitlines(keepends=True),
                                 (ROOT/rel).read_text().splitlines(keepends=True),f'r0/{rel}',f'r1/{rel}'))
    (new/'repair_source.diff').write_text(''.join(diff),encoding='utf-8')
    write_json(new/'r0_failure.json',failure)
    write_json(new/'r0_export_failure.json',{'source':'r0 console observed before retry',
        'error':'ValueError: dict contains fields not in fieldnames: additive_abs, paired_mse, source_ce_weighted',
        'location':'scripts/s50_report.py r0 CSV serialization of per-arm loss components'})
    write_json(new/'compatibility_repairs.json',{'at':now(),'parent_attempt':str(base),'attempt':'r1',
        'budget_used':2,'budget_limit':2,'source_diff_sha256':sha256_file(new/'repair_source.diff'),
        'parent_run_result_sha256':sha256_file(base/'run_result.json'),'parent_gpu_seconds':prior['gpu_seconds'],
        'timing_origin_reused':True,'gt_or_official_scores_seen_before_repair':False,
        'description':['C sealing identifies unchanged row content by frame, original detection and local track ID',
                       'R schema unions loss columns across arms and leaves uncomputed fields empty'],
        'reuse_validation':'Exact input, environment, source lineage, fit and prediction hashes, no rerun of fit/calibration/tracking',
        'reused_files':original,'different_code':list(sorted(altered)),'scientific_changes':[]})
    Dispatch(new).run()


if __name__=='__main__':
    main()
