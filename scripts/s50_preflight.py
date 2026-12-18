"""CPU-only intake and frozen S26 verification before S50 integration."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

from s50_check_handoff import train_inventory
from s50_runtime import (DATA, DANCE_TRAIN_ROOT, DET_PY, ID, PROTOCOL, ROOT, RUN, SCORE_PY, SOURCE, TRACKEVAL_ROOT,
                         cpu_env, cpu_summary, now, read_json, sha256_file, spec, write_json)


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def checked(p, h):
    got = sha256_file(p)
    if got != h:
        raise RuntimeError(f'{p} SHA-256 differs, expected {h}, actual {got}')
    return got


def intake(folder):
    for label, args in (
        ('repo_intake', ['scripts/s50_check_handoff.py']),
        ('cpu_unit_tests', ['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_s50_source.py', '-v']),
    ):
        cmd = [str(DET_PY), '-B', *args]
        p = subprocess.run(cmd, cwd=ROOT, env=cpu_env(1), text=True, capture_output=True)
        write_json(folder / f'{label}.json', {'command': cmd, 'CUDA_VISIBLE_DEVICES': '', 'exit_code': p.returncode,
                                              'stdout': p.stdout, 'stderr': p.stderr, 'at': now()})
        if p.returncode:
            raise RuntimeError(f'{label} failed: {p.stderr}')
    print('22 repository locks and 6 CPU unit tests passed', flush=True)


def validate(folder):
    cfg = spec()
    sc = cfg['data']
    inventory_doc = read_json(ROOT / sc['inventory'])
    train = train_inventory(cfg, yaml.safe_load((ROOT / sc['split']).read_text()), inventory_doc)
    archived = train['sequences']['train']
    all_meta = inventory_doc['train']
    s27 = yaml.safe_load((ROOT / 'manifests/protocols/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209.yaml').read_text())
    prior = s27['predecessors']
    s26_runtime = SOURCE / 'runtime_lock.json'
    runtime_sha = checked(s26_runtime, prior['s26_runtime_lock_sha256'])
    s26_doc = SOURCE / 'input_inventory.json'
    inventory_sha = checked(s26_doc, read_json(s26_runtime)['input_inventory_sha256'])
    s26 = read_json(s26_doc)
    if s26['sequences']['train'] != all_meta:
        raise RuntimeError('Frozen S26 train metadata differs from the S27 locked snapshot')
    if {seq: s26['train40_calibration_suffixes'][seq] for seq in archived if seq in s26['train40_calibration_suffixes']} != sc['calibration']:
        raise RuntimeError('S26 and S50 calibration metadata conflict')
    det_path = SOURCE / 'detector_training/s26_stage_b_v1/final.pth'
    det_sha = checked(det_path, sc['detector_sha256'])
    detector = read_json(det_path.with_name('final.json'))
    assert Path(detector['checkpoint']) == det_path and detector['sha256'] == det_sha
    projector = s26['pafpn_proj']
    checked(Path(projector['path']), projector['sha256'])
    assert git('rev-parse', 'HEAD', cwd=TRACKEVAL_ROOT.parent) == sc['trackeval_parent']
    assert not git('diff', 'HEAD', '--', 'TrackEval', cwd=TRACKEVAL_ROOT.parent)
    assert all(p.endswith('.pyc') and '__pycache__/' in p for p in git(
        'ls-files', '--others', '--exclude-standard', '--', 'TrackEval', cwd=TRACKEVAL_ROOT.parent).splitlines())
    fit = []
    captures = {}
    for seq, meta in sorted(all_meta.items()):
        video = Path(meta['path'])
        if video != DANCE_TRAIN_ROOT / seq:
            raise RuntimeError(f'Unexpected dataset path {video}')
        checked(video / 'seqinfo.ini', meta['seqinfo_sha256'])
        cache = SOURCE / 'detector_features/train' / seq
        summary = cache / 'summary.json'
        record = read_json(summary)
        n = record['boxes']
        if (record['split'], record['sequence'], record['frames'], record['gt_read'], record['conf_min'],
            record['nms_iou'], record['roi_shape'], record['roi_dtype']) != (
                'train', seq, meta['frames'], False, .1, .7, [256, 7, 7], 'float16'):
            raise RuntimeError(f'Cache schema drift: {seq}')
        keys = {'boxes.bin', 'index.npz', 'roi.bin'}
        assert set(record['sha256']) == keys
        observed = {f: checked(cache / f, record['sha256'][f]) for f in sorted(keys)}
        assert (cache / 'roi.bin').stat().st_size == n * 256 * 49 * 2
        assert (cache / 'boxes.bin').stat().st_size == n * 5 * 4
        with np.load(cache / 'index.npz', allow_pickle=False) as arrays:
            offsets = arrays['offsets']
        assert len(offsets) == meta['frames'] + 1 and offsets[0] == 0 and offsets[-1] == n and (np.diff(offsets) >= 0).all()
        if seq in archived:
            checked(video / 'gt/gt.txt', meta['gt_sha256'])
            end = sc['calibration'][seq][0] - 1 if seq in sc['calibration'] else meta['frames']
            fit.extend([seq, f] for f in range(13, end + 1, 2) if offsets[f] > offsets[f - 1])
        captures[seq] = {'frames': meta['frames'], 'boxes': n, 'summary_sha256': sha256_file(summary),
                         'sha256': observed, 'seqinfo_sha256': meta['seqinfo_sha256'],
                         'gt_sha256_expected': meta['gt_sha256'], 'gt_read': seq in archived}
    output = folder / 'train_inventory.json'
    write_json(output, train)
    write_json(folder / 'dev_inventory.json', {seq: {k: v for k, v in all_meta[seq].items() if k != 'gt_sha256'}
                                              for seq in sc['dev']})
    write_json(folder / 'fit_index.json', fit)
    score_info = json.loads(subprocess.check_output([str(SCORE_PY), '-B', '-c',
        'from s50_runtime import cpu_summary; import json; print(json.dumps(cpu_summary()))'],
        env={**cpu_env(1), 'PYTHONPATH': str(ROOT / 'scripts')}, text=True, timeout=30))
    free = shutil.disk_usage(DATA).free
    if free < cfg['execution']['budget']['additional_GiB'] * 2**30:
        raise RuntimeError('Insufficient data disk for reserved S50 budget')
    write_json(folder / 'input_lock.json', {'at': now(), 'source': str(SOURCE),
        'protocol_sha256': sha256_file(PROTOCOL), 'runtime_lock_sha256': runtime_sha, 'input_inventory_sha256': inventory_sha,
        'detector_path': str(det_path), 'detector_sha256': det_sha, 'projector': projector,
        'cache_count': len(captures), 'cache_receipts': captures, 'fit_items': len(fit),
        'fit_index_sha256': sha256_file(folder / 'fit_index.json'), 'train_inventory_sha256': sha256_file(output),
        'dev_inventory_sha256': sha256_file(folder / 'dev_inventory.json'), 'calibration_fitting_frames_excluded': 512,
        'train_gt_opened': 32, 'dev_gt_opened': 0, 'val_test_opened': False, 'free_bytes_before_write': free,
        'train_env': cpu_summary(), 'score_env': score_info, 'trackeval_parent': sc['trackeval_parent']})
    print(f'40 caches verified, {len(fit)} fit queries and four 128-frame tails', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--started-at', required=True)
    parser.add_argument('--start-mono', required=True, type=float)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and Path(sys.executable) == DET_PY
    folder = RUN / 'attempts/r0/stage_a0'
    folder.mkdir(parents=True, exist_ok=False)
    dispatch = {'at': args.started_at, 'monotonic': args.start_mono, 'preflight_started_at': now(),
                'git_head': git('rev-parse','HEAD'), 'git_status': git('status','--short'), 'command': sys.orig_argv,
                'protocol_sha256': sha256_file(PROTOCOL), 'task_sha256': sha256_file(ROOT / spec()['task']),
                'check_script_sha256': sha256_file(ROOT / 'scripts/s50_check_handoff.py'),
                'freeze_timestamp_from_handoff_commit': git('show', '-s', '--format=%cI', 'HEAD')}
    write_json(folder / 'dispatch.json', dispatch)
    try:
        intake(folder)
        validate(folder)
    except Exception as e:
        write_json(folder / 'input_stop.json', {'at': now(), 'error': str(e), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
