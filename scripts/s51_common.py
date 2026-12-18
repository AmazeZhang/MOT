"""S51 immutable paths, CPU intake and predecessor verification."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

from s47r_common import ROOT, TRACKEVAL_ROOT, now, read_json, sha256_file as sha, write_json
from s47v2_runtime import cpu_env

from s51_preflight_inputs import count_fit_items
from s51_v12_check_handoff import ID, PROTOCOL, PROTOCOL_SHA, resolve

SPEC = resolve()
RUN, S26, S27, S34, DET_PY, SCORE_PY, OC = (Path(SPEC['paths'][x]) for x in (
    'run', 's26_run', 's27_run', 's34_run', 'python', 'score_python', 'oc_sort_repo'))
REPORT = ROOT / SPEC['paths']['report']
BUNDLE = 'official/stage_b/bundle.json'
ARM_CONFIG = {row['arm']: {key: row[key] for key in ('spatial_mask', 'quality_memory', 'neighbors')}
              for row in SPEC['models_and_matrix']['new_learned_runs']}
LEARNED = [(row['arm'], seed) for row in SPEC['models_and_matrix']['new_learned_runs'] for seed in row['seeds']]
PUBLIC = ('PUB_BYTETRACK', 'PUB_OCSORT_NATIVE')
B12 = ('B1_PAFPN_RT', 'B2_PAFPN_RT')
ANCHORS_27 = ['B0_OCSORT_USEBYTE', *(f'{arm}_s{seed}' for arm in B12 for seed in (37, 73))]
ANCHORS_34 = [*(f'{arm}_s13_STRICT' for arm in B12), *(f'{arm}_s73' for arm in (
    'PAFPN_QMEM_ONLY_K0', 'PAFPN_MASK_ONLY_K3', 'PAFPN_B2_K1', 'PAFPN_B2_K5'))]


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def digest(path, expected=None):
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f'Frozen asset mismatch: {path}: {actual} != {expected}')
    return actual


def capture(path, command, env):
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    write_json(path, dict(at=now(), command=command, CUDA_VISIBLE_DEVICES=env['CUDA_VISIBLE_DEVICES'],
                          exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr))
    result.check_returncode()
    return result.stdout


def gt_boundary(split=None, score=False):
    annotation_root = Path(SPEC['paths']['root']) / 'datasets/dancetrack'
    historical = (S27, S34, S26 / 'pair_fit', S26 / 'official')

    def enforce(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0]))
        if not score and path.is_relative_to(annotation_root) and path.name == 'gt.txt':
            if split is None or not path.is_relative_to(annotation_root / split):
                raise PermissionError(f'S51 GT boundary: {path}')
        if not score and any(path.is_relative_to(old) for old in historical):
            raise PermissionError(f'S51 historical model/score unavailable in blind rollout: {path}')
    sys.addaudithook(enforce)


def check_anchors(inventory):
    val = inventory['sequences']['val']
    receipts = {}
    a27, a34 = (read_json(root / BUNDLE) for root in (S27, S34))
    assert a27['scores'] == a34['s27_anchors'] and a27['clear'] == a34['s27_clear']
    reports = ROOT / 'reports/feasibility'
    report27 = read_json(reports / S27.name / 'artifacts.json')
    archived = next(x for x in report27['files'] if x['artifact_id'] == 'S27_official_stage_b_bundle')
    expected_bundles = {S27.name: digest(S27 / BUNDLE, archived['sha256']), S34.name: digest(S34 / BUNDLE)}
    for base, records, conditions in ((S27, a27, ANCHORS_27), (S34, a34, ANCHORS_34)):
        assert records['sequences'] == sorted(val) and records['frames'] == 25508
        for label in conditions:
            rec = records['receipts'][label]
            folder = Path(rec['trackers']) if 'trackers' in rec else S26 / 'val_trackers' / label
            assert rec['gt_read'] is False and set(rec['sequences']) == set(val)
            assert set(records['scores'][label]['per_sequence']) == set(val)
            traj = {seq: digest(folder / f'{seq}.txt', item['sha256']) for seq,item in rec['sequences'].items()}
            summary = None
            fit = None
            if label != 'B0_OCSORT_USEBYTE':
                arm = rec['arm']
                prior = S26 if label.endswith('_s13_STRICT') else folder.parents[1]
                fit = prior / 'pair_fit' / arm / 'summary.json'
                summary = read_json(fit)
                cp = Path(summary['checkpoint'])
                val_rows = list(rec['sequences'].values())
                assert all(row['checkpoint_sha256'] == summary['checkpoint_sha256'] for row in val_rows)
                cal = folder.parents[1] / 'calibration' / arm / 'summary.json'
                cfg = read_json(cal)
                assert all(row['calibration'] == cfg['selected'] for row in val_rows)
                assert cfg['checkpoint_sha256'] == digest(cp, summary['checkpoint_sha256'])
                assert cfg['suffixes'] == inventory['train40_calibration_suffixes']
                assert read_json(folder.parents[1] / 'input_inventory.json')['sequences'] == inventory['sequences']
                if base == S27:
                    policy = read_json(folder.parents[1] / f'{arm}_calibration_policy.json')
                    assert 'STRICT_HIGH_EMIT' in str(policy)
                else:
                    assert rec['calibration_policy'] == 'STRICT_HIGH_EMIT'
                assert summary['epochs'] == 6 and summary['seed'] == rec['seed']
            receipts[label] = dict(bundle_path=str(base / BUNDLE), bundle_sha256=expected_bundles[base.name],
                                   trajectories=traj, calibration=cfg['selected'] if summary else None,
                                   calibration_sha256=digest(cal) if summary else None,
                                   checkpoint_sha256=summary['checkpoint_sha256'] if summary else None,
                                   fit_summary_sha256=digest(fit) if summary else None)
    return receipts, expected_bundles


def validate_attempt(attempt):
    if attempt.parent != RUN / 'attempts' or attempt.name not in SPEC['budgets']['immutable_attempts']:
        raise ValueError(f'Invalid v1.2 attempt: {attempt}')
    if attempt.resolve() != attempt:
        raise ValueError(f'Attempt path must not alias a previous run: {attempt}')


def preflight(attempt):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
        raise RuntimeError('A0 requires CUDA_VISIBLE_DEVICES empty and Python assertions enabled')
    validate_attempt(attempt)
    began = time.monotonic()
    folder = attempt / 'stage_a0'
    folder.mkdir(parents=True, exist_ok=False)
    static = capture(folder / 'repo_check.json', [str(DET_PY), '-B', SPEC['handoff_checker']], cpu_env(2))
    write_json(folder / 'resolved_protocol.json', SPEC)
    split_doc = read_json(ROOT / SPEC['data']['inventory'])
    prior27 = yaml.safe_load((ROOT / 'manifests/protocols' / f'{S27.name}.yaml').read_text())
    lock26_path = S26 / 'runtime_lock.json'
    lock26_sha = digest(lock26_path, prior27['predecessors']['s26_runtime_lock_sha256'])
    inv_path = S26 / 'input_inventory.json'
    inv_sha = digest(inv_path, read_json(lock26_path)['input_inventory_sha256'])
    inv = read_json(inv_path)
    assert all(inv['sequences'][split] == split_doc[split] for split in ('train', 'val'))
    project = Path(inv['pafpn_proj']['path'])
    projector = digest(project, inv['pafpn_proj']['sha256'])
    validation = shutil.disk_usage(RUN).free
    assert validation >= SPEC['budgets']['minimum_remaining_free_gib'] * 2**30
    oc_commit = git('rev-parse', 'HEAD', cwd=OC)
    assert oc_commit == inv['ocsort_commit'] and not git('diff', 'HEAD', '--', 'trackers', 'utils/args.py', cwd=OC)
    trackeval_tree = git('rev-parse', 'HEAD:TrackEval', cwd=TRACKEVAL_ROOT.parent)
    assert trackeval_tree == inv['trackeval_tree'] and not git('diff', 'HEAD', '--', 'TrackEval', cwd=TRACKEVAL_ROOT.parent)
    packages = {name: version(name) for name in ('torch', 'torchvision', 'numpy', 'scipy', 'opencv-python', 'PyYAML', 'einops')}
    locked_packages = read_json(S27 / 'dependency_lock.json')['worker_packages']
    assert all(locked_packages[k] == v for k, v in packages.items()), (locked_packages, packages)
    anchors, bundles = check_anchors(inv)
    cache_lock = {}
    fit_count = 0
    for split, sequences in inv['sequences'].items():
        if split not in ('train', 'val'):
            continue
        for seq, meta in sorted(sequences.items()):
            seqpath = Path(meta['path'])
            digest(seqpath / 'seqinfo.ini', meta['seqinfo_sha256'])
            if split == 'train':
                digest(seqpath / 'gt/gt.txt', meta['gt_sha256'])
            cache = S26 / 'detector_features' / split / seq
            info = read_json(cache / 'summary.json')
            n = info['boxes']
            assert (info['split'], info['sequence'], info['frames'], info['gt_read'], info['conf_min'], info['nms_iou'],
                    info['roi_shape'], info['roi_dtype']) == (split, seq, meta['frames'], False, .1, .7, [256,7,7], 'float16')
            bank = {f: digest(cache / f, expected) for f, expected in info['sha256'].items()}
            assert {'roi.bin','boxes.bin','index.npz'} <= bank.keys()
            assert (cache/'roi.bin').stat().st_size == n * 256 * 49 * 2 and (cache/'boxes.bin').stat().st_size == n * 5 * 4
            with np.load(cache/'index.npz', allow_pickle=False) as packed:
                offsets = packed['offsets']
            assert offsets.shape == (info['frames']+1,) and offsets[0] == 0 and offsets[-1] == n and (np.diff(offsets) >= 0).all()
            if split == 'train':
                end = inv['train40_calibration_suffixes'].get(seq, [meta['frames']+1])[0] - 1
                fit_count += count_fit_items(offsets, end)
            cache_lock[f'{split}/{seq}'] = dict(files=bank, summary=digest(cache/'summary.json'), frames=info['frames'], boxes=n)
    assert len(cache_lock) == 65 and fit_count == 20355
    write_json(folder/'asset_locks.json', dict(s26_runtime_sha256=lock26_sha, inventory_sha256=inv_sha,
        projection_sha256=projector, cache=cache_lock, anchors=anchors, bundles=bundles, ocsort_commit=oc_commit,
        trackeval_tree=trackeval_tree, fit_items_per_epoch=fit_count, val_gt_opened=False,
        detector_checkpoint=read_json(S34/'runtime_lock.json')['detectors']['s26_train40_yolox_x']))
    # Recompute from disk first. Never promote the post-stop engineering receipt.
    exported = read_json(folder / 'asset_locks.json')
    reference = read_json(ROOT / SPEC['retry']['reference_assets'])
    if exported != reference:
        raise ValueError('A0 inputs differ from verified S51 export')
    write_json(folder/'preflight.json', dict(status='PASS_ASSET_LOCKS', at=now(), elapsed_seconds=time.monotonic()-began,
        asset_locks_sha256=sha(folder / 'asset_locks.json'),
        head=git('rev-parse','HEAD'), static_check=static.strip(), engine_packages=packages, free_bytes=validation,
        git_status=git('status','--porcelain'), protocol_sha256=PROTOCOL_SHA, physical_gpu_attempts=0,
        val_gt_opened=False, gpu_hours=0))
    print(f'A0 asset verification passed for {len(cache_lock)} caches and {len(anchors)} anchors',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=Path)
    preflight(parser.parse_args().attempt)
