"""Lock and verify the original S47 inputs without rerunning its evaluator."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from s47r_common import (DANCE_TRAIN_ROOT, SAM_PY, SAM2_REPO, SAM2_WEIGHTS, SCORE_PY,
                         S26_DET_CKPT, S26_DET_TRAIN, S36_CACHE_TRAIN, TRACKEVAL_ROOT,
                         EXECUTION_ORDER, METRICS_9, now, read_json, seq_info, sha256_file, write_json)
from s47v2_report import replay, verify_b_lock
from s47v2_worker import inspect_rollout
from s48_identity_contract import FRAMES, sequence_scores
from s48_runtime import OLD, OLD_REPORT, ROOT, check_inventory, cpu_env, lock_repo, protocol


def verify_old_sources() -> dict:
    old_evidence = OLD_REPORT / 'evidence'
    lock = read_json(old_evidence / 'runtime_lock.json')
    repair = read_json(old_evidence / 'repair_lock.json')
    src = lock['execution_source_hashes'].copy()
    for key, v in repair['changed_sources'].items():
        assert v['previous_sha256'] == src.get(key), key
        src[key] = v['repaired_sha256']
    for key, expected in src.items():
        assert sha256_file(ROOT / key) == expected, key
    assert sha256_file(old_evidence / 'serialization.patch') == repair['patch_sha256']
    return lock


def verify_ground_truth(output: Path) -> dict:
    from s42_score_helper import export_pedestrian_gt

    source = OLD / 'stage_c/dev8_gt.npz'
    new = output / 'verified_gt.npz'
    gt_paths = {seq: DANCE_TRAIN_ROOT / seq / 'gt' / 'gt.txt' for seq in FRAMES}
    hashes = {seq: sha256_file(p) for seq, p in gt_paths.items()}
    export_pedestrian_gt(list(FRAMES), new, output / 'gt_verify_temp')
    with np.load(source, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        assert set(a.files) == set(b.files) == {f'{s}__{k}' for s in FRAMES for k in ('frames', 'ids', 'boxes')}
        for key in a.files:
            assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key
        counts = {s: len(a[f'{s}__frames']) for s in FRAMES}
        assert sum(counts.values()) == 81099
    assert hashes == {s: sha256_file(p) for s, p in gt_paths.items()}
    return {'source': str(source), 'source_sha256': sha256_file(source), 'gt_sha256': hashes,
            'reexported_array_count': 24, 'pedestrian_frames_by_sequence': counts, 'pedestrian_frames': sum(counts.values())}


def check_gpu_inputs(lock: dict, parent: dict) -> dict:
    from s47r_stage_a0 import _env_package_versions
    sam_commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=SAM2_REPO, text=True).strip()
    sam_status = subprocess.check_output(['git','status','--porcelain'], cwd=SAM2_REPO, text=True)
    assert not sam_status.strip()
    assert sam_commit == lock['env_versions']['sam2_git']['head']
    assert sha256_file(SAM2_WEIGHTS) == parent['data']['sam_sha256']
    assert _env_package_versions(SAM_PY) == lock['env_versions']['sam2_env']
    for seq, expected in lock['per_seq_locks_8'].items():
        folder = DANCE_TRAIN_ROOT / seq
        rows = []
        for i, path in enumerate(sorted((folder/'img1').glob('*.jpg')),1):
            rows.append({'sequence':seq,'frame_idx':i,'relpath':f'{seq}/img1/{path.name}',
                         'bytes':path.stat().st_size,'sha256':sha256_file(path)})
        from s47r_common import sha256_bytes
        assert len(rows) == FRAMES[seq]
        assert sha256_bytes(json.dumps(rows,sort_keys=True).encode()) == expected['ordered_image_contents_sha256']
    return {'eligible': True, 'sam_commit': sam_commit, 'images_verified': sum(FRAMES.values()), 'env': lock['env_versions']['sam2_env']}


def main(output: Path) -> None:
    assert not __debug__ is False
    start = time.monotonic()
    write_json(output/'repo_locks.json', lock_repo())
    evidence = OLD_REPORT / 'evidence'
    files = read_json(OLD_REPORT/'artifacts.json')['files']
    assert check_inventory(OLD_REPORT,{r['path']:r for r in files}) == 99
    runtime = verify_old_sources()
    spec = protocol()
    parent_file = ROOT / 'manifests/protocols/s47_online_lifecycle_v2_20261217.yaml'
    import yaml
    parent = yaml.safe_load(parent_file.read_bytes())
    check = verify_b_lock(OLD / 'stage_b', read_json(evidence/'prediction_lock.json'))
    write_json(output/'pre_gt_lock_verification.json', check)
    count = 0
    for arm in EXECUTION_ORDER:
        for seq, frames in FRAMES.items():
            inspect_rollout(OLD/f'stage_b/caches/{arm}/{seq}.npz', OLD/f'stage_b/ledgers/{arm}/{seq}_ledger.json.gz',arm,seq,frames)
            count += 1
    assert count == 88
    reference = read_json(evidence/'scores_all_34_compact.json')['scores']
    source = OLD / 'stage_c/scores_all_34.json'
    existing = read_json(source)['scores']
    by_seq = sequence_scores(reference)
    assert set(existing) == set(reference)
    for c, rec in reference.items():
        for m in METRICS_9:
            assert rec['COMBINED_SEQ'][m] == existing[c]['COMBINED_SEQ'][m]
            assert all(by_seq[c][s][m] == existing[c]['per_sequence'][s][m] for s in FRAMES)
    report_replay = replay(OLD_REPORT)
    assert report_replay['decision'] == 'INCONCLUSIVE' and report_replay['winner_arm'] is None
    assert read_json(evidence/'score_only_replay.json')['mix_score_leader'] == 'S4_MIX'
    det_hash = sha256_file(S26_DET_CKPT)
    assert det_hash == parent['data']['detector_sha256']
    for seq, rec in runtime['per_seq_locks_8'].items():
        assert seq_info(seq)[2] == FRAMES[seq] == rec['seq_len']
        assert sha256_file(DANCE_TRAIN_ROOT/seq/'seqinfo.ini') == rec['seqinfo_sha256']
        assert read_json(S26_DET_TRAIN/seq/'summary.json')['gt_read'] is False
        for name, lock_key in [('summary.json','s26_summary_sha256'),('index.npz','s26_index_sha256'),('boxes.bin','s26_boxes_sha256')]:
            assert sha256_file(S26_DET_TRAIN/seq/name) == rec[lock_key], (seq,name)
        assert sha256_file(S36_CACHE_TRAIN/f'{seq}.npz') == rec['s36_cache_sha256']
    from s47r_stage_a0 import _env_package_versions
    score_env = _env_package_versions(SCORE_PY)
    te_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=TRACKEVAL_ROOT.parent,text=True).strip()
    assert score_env == runtime['env_versions']['score_env'] and te_commit == parent['data']['trackeval_parent']
    assert not subprocess.check_output(['git','diff','HEAD','--','TrackEval'],cwd=TRACKEVAL_ROOT.parent,text=True).strip()
    write_json(output/'gt_access.json', {'at':now(),'after_lock':True,'purpose':'verify old processed GT against dataset; no scoring'})
    gt = verify_ground_truth(output)
    try:
        g = check_gpu_inputs(runtime, parent)
    except (OSError,AssertionError,subprocess.SubprocessError) as exc:
        g = {'eligible':False, 'reason':f'{type(exc).__name__}: {exc}'}
    write_json(output/'summary.json', {'status':'PASS','at':now(),'wall_seconds':time.monotonic()-start,
        'manifest_files':99,'investigated_old_ledgers':count,'metric_values_equal':2754,'parent_scores_sha256':sha256_file(source),
        'predictions_caches_ledgers':check,'gt':gt,'score_env':score_env,'trackeval_commit':te_commit,
        'detector_ckpt_sha256':det_hash,'gpu_inputs':g,'next':'B'})


if __name__=='__main__':
    main(Path(sys.argv[1]))
