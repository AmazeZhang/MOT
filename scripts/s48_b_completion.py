"""Finish the CPU evidence from S48 without reopening the earlier attempt."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import yaml

import s47r_residuals as residual
from s47r_common import DANCE_TRAIN_ROOT, SCORE_PY, now, read_json, sha256_file, write_json
from s47v2_report import verify_b_lock
from s47v2_runtime import host_memory_gib, stop_workers
from s48_identity_contract import check_switches, sequence_scores
from s48_replay import check_tables, replay as replay_parent
from s48_run import Attempt
from s48_runtime import GIB, OLD, OLD_REPORT, REPORT, ROOT, RUN, bytes_in, check_inventory, cpu_env, inventory, safe_new, save_jsonl, save_rows, source_snapshot
from s48_stage_b import PROFILES, SEQ, contract_fixtures, durations, enrich_cases, paired_acm

ID = 's48_identity_diagnostics_b_completion_20261217'
AMENDMENT = ROOT / f'manifests/protocols/{ID}.yaml'
ADDENDUM_TASK = ROOT / 'docs/a2a/S48_B_COMPLETION_TASK.md'
ADDENDUM_REPORT = ROOT / 'reports/diagnostics' / ID
INPUT_TABLES = ('coverage.csv', 'k_age_and_recovery_crosstab.csv')


def config():
    return yaml.safe_load(AMENDMENT.read_text())


def verified_sources(output):
    spec = config()
    assert sha256_file(ROOT/spec['parent_protocol']) == spec['parent_protocol_sha256']
    assert sha256_file(REPORT/'artifacts.json') == spec['parent_report_manifest_sha256']
    assert replay_parent(REPORT)['coverage_rows'] == 88
    old_evidence = OLD_REPORT/'evidence'
    verified = verify_b_lock(OLD/'stage_b',read_json(old_evidence/'prediction_lock.json'))
    accepted = read_json(RUN/'attempts/a_r0/summary.json')
    assert read_json(RUN/'status_A.json')['status']=='PASS'
    assert sha256_file(OLD/'stage_c/dev8_gt.npz')==accepted['gt']['source_sha256']
    assert sha256_file(OLD/'stage_c/scores_all_34.json')==accepted['parent_scores_sha256']
    for seq,digest in accepted['gt']['gt_sha256'].items():
        assert sha256_file(DANCE_TRAIN_ROOT/seq/'gt/gt.txt')==digest
    original_sources = read_json(RUN/'locks/b_r0/source_lock.json')['sources']
    assert check_inventory(ROOT, original_sources) == len(original_sources)
    for name in INPUT_TABLES:
        src=REPORT/'evidence'/name
        assert sha256_file(src)==sha256_file(RUN/'attempts/b_r0'/name)
        shutil.copyfile(src,safe_new(output,Path(name)))
    check_tables(output)
    write_json(output/'input_verification.json',{'at':now(),'historical_artifacts':verified,
        'gt_source_sha256':accepted['gt']['source_sha256'],'reused_tables':inventory(output,[output/p for p in INPUT_TABLES]),
        'parent_report_sha256':spec['parent_report_manifest_sha256'],'fixtures':contract_fixtures()})


def execute(output: Path):
    assert __debug__
    start=time.monotonic()
    verified_sources(output)
    safe_new(output,Path('stage_b')).symlink_to(OLD/'stage_b',target_is_directory=True)
    residual.RUN=output
    scores=sequence_scores(read_json(OLD_REPORT/'evidence/scores_all_34_compact.json')['scores'])
    with np.load(OLD/'stage_c/dev8_gt.npz',allow_pickle=False) as gt:
        maps=residual.build_uniform_det_gt_maps(gt,SEQ)
    common,events=residual.compute_common_detection_and_pairs(SEQ,maps)
    assert len(common)==88
    save_rows(output/'common_detection.csv',common)
    paired=paired_acm(maps,common,scores)
    assert len(paired)==32
    save_rows(output/'acm_pairs.csv',paired)
    print('Common-detection and ACM tables published',flush=True)
    hota={arm:{seq:scores[arm+'_MIX'][seq]['HOTA']-scores['S0_MIX'][seq]['HOTA'] for seq in SEQ} for arm in PROFILES}
    rows,switches,cases=residual.compute_residual_profile_and_cases(PROFILES,SEQ,maps,events,hota,scores)
    assert len(rows)==len({(r['arm'],r['sequence'],r['event_type']) for r in rows})==192
    assert check_switches(switches,scores)==2585
    save_rows(output/'residual_counts.csv',rows)
    save_rows(output/'idsw_flags.csv.gz',switches)
    print('Verified and published 2,585 CLEAR switches',flush=True)
    gt_rows,holds,hits=durations(output,switches)
    assert len(holds)==2585
    save_rows(output/'clear_gt_duration.csv',gt_rows)
    save_rows(output/'clear_new_tid_holds.csv',holds)
    sample=enrich_cases(cases,events,maps,hits,hota)
    save_jsonl(output/'pair_cases.jsonl',cases)
    write_json(output/'pair_case_sampling.json',sample)
    files=[p for p in output.iterdir() if p.is_file() and p.name not in ('attempt.json','stdout.log')]
    write_json(output/'b_lock.json',inventory(output,files))
    write_json(output/'summary.json',{'status':'PASS','at':now(),'wall_s':time.monotonic()-start,'gpu_s':0,
        'idsw':len(switches),'idsw_totals':dict(Counter(x['arm'] for x in switches)),
        'clear_gt_rows':len(gt_rows),'hold_rows':len(holds),'pair_cases':len(cases),'combined_stage_files':len(files)})
    print(read_json(output/'summary.json'),flush=True)


def supervise(name: str, started_at: str, start_mono: float):
    spec=config()
    cap=spec['resources']
    assert name in spec['attempts'] and 0<=time.monotonic()-start_mono<cap['wall_s']
    lock_dir=RUN/'locks'/name
    lock_dir.mkdir(exist_ok=False)
    output=RUN/'attempts'/name
    cmd=[str(SCORE_PY),'-B','scripts/s48_b_completion.py','worker',str(output)]
    locked=source_snapshot(lock_dir, ['s48_b_completion.py','s48_stage_b.py','s48_identity_contract.py','s48_runtime.py','s48_run.py','s47r_residuals.py'],{'B_completion':cmd})
    write_json(lock_dir/'amendment_lock.json',{'started_at':started_at,'start_monotonic':start_mono,
        'protocol_sha256':sha256_file(AMENDMENT),'task_sha256':sha256_file(ADDENDUM_TASK),
        'parent_attempt':spec['parent_attempt'],'at':now(),'resource_limits':cap})
    disk_before=bytes_in(RUN)
    worker=Attempt('B_completion',name,cmd,cpu_env(8))
    peak=0.0
    try:
        while worker.poll() is None:
            if time.monotonic()-start_mono>=cap['wall_s']:
                raise TimeoutError('45-minute Stage B completion budget exhausted')
            peak=max(peak,host_memory_gib([worker]))
            assert (bytes_in(RUN)-disk_before)/GIB <= cap['new_disk_gib']
            time.sleep(1)
        assert worker.poll()==0, f'{name} exited {worker.poll()}; {worker.log}'
        assert read_json(output/'summary.json')['status']=='PASS'
        check_inventory(output,read_json(output/'b_lock.json'))
        check_inventory(ROOT,locked['sources'])
    except BaseException as exc:
        stop_workers([worker])
        write_json(lock_dir/'failure.json',{'attempt':name,'reason':f'{type(exc).__name__}: {exc}','at':now(),
                   'elapsed_s':time.monotonic()-start_mono,'peak_host_rss_gib':peak})
        raise
    write_json(lock_dir/'acceptance.json',{'attempt':name,'status':'PASS','at':now(),'elapsed_s':time.monotonic()-start_mono,
       'peak_host_rss_gib':peak,'new_data_gib':(bytes_in(RUN)-disk_before)/GIB,'b_lock_sha256':sha256_file(output/'b_lock.json')})
    print(f'PASS {output}',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest='mode',required=True)
    w=sub.add_parser('worker'); w.add_argument('output',type=Path)
    s=sub.add_parser('run'); s.add_argument('attempt'); s.add_argument('started_at'); s.add_argument('start_mono',type=float)
    args=cli.parse_args()
    if args.mode=='worker': execute(args.output)
    else: supervise(args.attempt,args.started_at,args.start_mono)
