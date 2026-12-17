"""Run the frozen S49 CPU temporal audit on sealed historical predictions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from difflib import unified_diff
from fractions import Fraction
import gzip
from itertools import product
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

from s47r_common import DATA, DANCE_TRAIN_ROOT, ROOT, SCORE_PY, TRACKEVAL_ROOT, now, read_json, seq_info, sha256_file, write_csv, write_json
from s49_temporal import decomposition, temporal_counts
from s49_video_sensitivity import load_counts

ID = 's49_temporal_audit_v1_20261217'
RUN = DATA / 'runs' / ID
REPORT = ROOT / 'reports/diagnostics' / ID
PROTOCOL = ROOT / f'manifests/protocols/{ID}.yaml'
TASK = ROOT / 'docs/a2a/S49_TEMPORAL_AUDIT_DESIGN.md'
OLD = DATA / 'runs/s47_online_lifecycle_v2_20261217'
NEW = DATA / 'runs/s49_ownership_v1_20261217'
EVIDENCE = ROOT / 'reports/feasibility/s49_ownership_v1_20261217/evidence'
HOLDS = ROOT / 'reports/diagnostics/s48_identity_diagnostics_b_completion_20261217'
SPEC_SHA = '6235fdfe52152542455fa3f5c8d097224fc5afc4fe86981e88f2f69516571ac5'
TASK_SHA = '4dc3c77d83a60d3dd2ecc5be53f71f390d0edd881e8a458667e72f9fc1aa9b37'
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
HOLD_BUCKETS = ('1', '2–8', '9–32', '≥33')
HOLD_FIELDS = ('arm', 'sequence', 'frame', 'gt_id', 'new_tid', 'hold_frames', 'last_frame', 'right_censored')


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def solve(edges):
    """Maximum weight partial assignment, with zero weights for absent pairs."""
    if not edges:
        return 0
    gt, pred = (sorted(set(ids)) for ids in zip(*edges))
    gt_index = {value: index for index, value in enumerate(gt)}
    pred_index = {value: index for index, value in enumerate(pred)}
    weights = np.zeros((len(gt), len(pred)), dtype=np.int64)
    for (g, p), frequency in edges.items():
        weights[gt_index[g], pred_index[p]] = frequency
    i, j = linear_sum_assignment(weights, maximize=True)
    return int(weights[i, j].sum())


def phase_masses(frames, width):
    """Sum block optima for each fixed grid phase using one sliding counter."""
    totals = [0] * width
    edges = Counter()
    n = len(frames)
    prefix = [0]
    for frame in frames:
        prefix.append(prefix[-1] + len(frame))
    coverage = [0] * width
    for left in range(1 - width, n):
        enter = left + width - 1
        if 0 <= enter < n:
            edges.update(frames[enter])
        if left > 0:
            for pair in frames[left - 1]:
                edges[pair] -= 1
                if edges[pair] == 0:
                    del edges[pair]
        right = min(n, left + width)
        start = max(0, left)
        assert start < right
        phase = (-left) % width
        coverage[phase] += right - start
        assert (prefix[right] - prefix[start] == 0) == (not edges)
        totals[phase] += solve(edges)
    assert coverage == [n] * width
    return totals


def fixtures():
    tests = runpy.run_path(str(ROOT / 'tests/test_s49_temporal.py'))
    brute = tests['brute']
    files = ['python', '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_s49_temporal.py', '-v']
    files[0] = sys.executable
    execution = subprocess.run(files, cwd=ROOT, capture_output=True, text=True, check=True, timeout=45)
    checked = 0
    raw_examples = [[{(0, int(x))} for x in word] for word in product('01', repeat=8)]
    raw_examples += [
        [{(0, 0), (1, 0)}, set(), {(0, 1), (1, 1)}],
        [{(0, 0)}, set(), {(0, 1)}],
        [set()],
    ]
    for frames in raw_examples:
        widths = (1, 2, 4, 8, 32, 128) if len(frames) < 8 else (1, 2, 4)
        expected = temporal_counts(frames, brute, widths)
        assert solve(Counter(pair for frame in frames for pair in frame)) == expected['full']
        for width in widths:
            masses = phase_masses(frames, width)
            for offset, actual in enumerate(masses):
                answer = sum(brute(Counter(e for frame in frames[max(0, start):start + width] for e in frame))
                             for start in range(-offset, len(frames), width))
                assert actual == answer, (width, offset, frames)
            assert Fraction(sum(masses), width) == expected[width]
        checked += 1
    more_graphs = 0
    for weights in product(range(3), repeat=4):
        graph = Counter({edge: weight for edge, weight in zip(product(range(2), repeat=2), weights) if weight})
        assert solve(graph) == brute(graph)
        more_graphs += 1
    return {'reference_command': files, 'reference_tests': execution.stderr, 'compared_sequences': checked,
            'two_by_two_weight_graphs': more_graphs}


def stage_a(attempt, spec, invocation):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and all(os.environ.get(k) == '1' for k in THREAD_VARS)
    affinity = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, affinity[:spec['execution']['cpu_threads']])
    assert sha256_file(PROTOCOL) == SPEC_SHA and sha256_file(TASK) == TASK_SHA
    sources = (
        'scripts/s49_temporal_audit_run.py', 'scripts/s49_temporal_audit_export.py', 'scripts/s49_temporal.py',
        'scripts/s49_video_sensitivity.py', 'scripts/s47r_common.py', 'scripts/s47r_residuals.py',
        'scripts/s48_stage_b.py', 'tests/test_s49_temporal.py', str(PROTOCOL.relative_to(ROOT)), str(TASK.relative_to(ROOT)),
    )
    snapshot = attempt / 'source_snapshot'
    snapshot.mkdir()
    source_records = {}
    for name in sources:
        file = ROOT / name
        (snapshot / file.name).write_bytes(file.read_bytes())
        source_records[name] = sha256_file(file)
    (attempt / 'tracked_source.diff').write_text(git('diff', 'HEAD', '--', *sources), encoding='utf-8')
    write_json(attempt / 'resolved_commands.json', {
        'at': now(), 'git_head': git('rev-parse', 'HEAD'), 'argv': invocation, 'cwd': str(ROOT),
        'commands': {'A': 'stage_a', 'B': 'stage_b', 'R': 'export_report'},
        'seed': 73, 'method': spec['analysis'], 'conditions': spec['data']['conditions'],
        'frames': spec['data']['frames'], 'execution': spec['execution'], 'sources': source_records,
        'CUDA_VISIBLE_DEVICES': '', 'thread_environment': {k: os.environ[k] for k in THREAD_VARS},
        'PYTHONPATH': os.environ.get('PYTHONPATH'),
        'effective_cpu_affinity': sorted(os.sched_getaffinity(0)),
        'preprocess': {'dataset': 'MotChallenge2DBox', 'BENCHMARK': 'MOT17', 'SPLIT_TO_EVAL': 'train',
                       'SKIP_SPLIT_FOL': True, 'DO_PREPROC': True, 'CLASSES_TO_EVAL': ['pedestrian'],
                       'TRACKER_SUB_FOLDER': '', 'GT_LOC_FORMAT': '{gt_folder}/{seq}/gt/gt.txt',
                       'seqmap_file': str(attempt / 'seqmap.txt'), 'GT_FOLDER': str(DANCE_TRAIN_ROOT),
                       'TRACKERS_FOLDER': str(attempt / 'inputs')},
    })
    for rel, expected in spec['locks'].items():
        assert sha256_file(ROOT / rel) == expected, rel

    provenance = read_json(EVIDENCE / 'historical_input_locks.json')
    new_inventory = read_json(EVIDENCE / 'prediction_lock.json')['inventory']
    old_hashes = provenance['reference_prediction_hashes']
    old_holds = 'evidence/clear_new_tid_holds.csv'
    old_hold_entry = next(row for row in read_json(HOLDS / 'artifacts.json')['files'] if row['path'] == old_holds)
    assert sha256_file(HOLDS / old_holds) == old_hold_entry['sha256']
    p_hashes = []
    for arm in spec['data']['conditions']:
        for seq, last in spec['data']['frames'].items():
            key = f'{arm}/{seq}.txt'
            relative = f'stage_b/predictions/{key}'
            old = arm == 'S4_MIX'
            actual = (OLD if old else NEW) / relative
            expected = old_hashes[key] if old else new_inventory[relative]['sha256']
            assert sha256_file(actual) == expected, actual
            if not old:
                assert actual.stat().st_size == new_inventory[relative]['bytes'], actual
            p_hashes.append({'condition': arm, 'sequence': seq, 'frames': last, 'path': str(actual),
                             'sha256': expected, 'bytes': actual.stat().st_size})
    assert len(p_hashes) == 40
    write_json(attempt / 'prediction_input_lock.json', {'at': now(), 'gt_opened': False, 'predictions': p_hashes})
    # The first GT read is below, after the entire prediction inventory is durable.
    former_gt = read_json(ROOT / 'reports/diagnostics/s48_identity_diagnostics_v1_20261217/evidence/a_summary.json')['gt']
    gt_hashes = former_gt['gt_sha256']
    assert set(gt_hashes) == set(spec['data']['frames'])
    write_json(attempt / 'gt_boundary.json', {'at': now(), 'prediction_lock_sha256': sha256_file(attempt / 'prediction_input_lock.json'),
                                             'predictions_verified': 40, 'gt_role': 'offline diagnostics'})
    seq_records = {}
    for seq, frames in spec['data']['frames'].items():
        assert seq_info(seq)[2] == frames, seq
        gt = DANCE_TRAIN_ROOT / seq / 'gt/gt.txt'
        assert sha256_file(gt) == gt_hashes[seq], gt
        seq_records[seq] = {'gt_path': str(gt), 'gt_sha256': gt_hashes[seq], 'frames': frames,
                            'gt_person_frames': former_gt['pedestrian_frames_by_sequence'][seq],
                            'seqinfo_sha256': sha256_file(DANCE_TRAIN_ROOT / seq / 'seqinfo.ini')}
    write_json(attempt / 'locks.json', {'at': now(), 'frozen_files': spec['locks'], 'sequence_inputs': seq_records,
                                       'prediction_lock_sha256': sha256_file(attempt / 'prediction_input_lock.json'),
                                       's48_holds': {'path': str(HOLDS / old_holds), 'sha256': old_hold_entry['sha256']}})

    imports = ('torch', 'torchvision', 'numpy', 'scipy', 'cv2', 'yaml')
    environment = {'python': sys.version.split()[0], 'packages': {}}
    for name in imports:
        environment['packages'][name] = __import__(name).__version__
    assert Path(sys.executable) == SCORE_PY and environment == provenance['score_env'], environment
    expected = spec['data']['trackeval_parent']
    assert git('rev-parse', 'HEAD', cwd=TRACKEVAL_ROOT.parent) == expected
    assert not git('status', '--porcelain', '--untracked-files=no', '--', 'TrackEval', cwd=TRACKEVAL_ROOT.parent)
    untracked = git('ls-files', '--others', '--exclude-standard', '--', 'TrackEval', cwd=TRACKEVAL_ROOT.parent).splitlines()
    assert all(Path(name).suffix == '.pyc' and '__pycache__' in Path(name).parts for name in untracked), untracked
    write_json(attempt / 'environment.json', {**environment, 'python_executable': sys.executable,
        'trackeval_parent': expected, 'trackeval_tracked_status': 'clean',
        'untracked_python_cache_files': len(untracked), 'bytecode_write_disabled': sys.dont_write_bytecode})
    write_json(attempt / 'fixtures.json', fixtures())
    for item in p_hashes:
        link = attempt / 'inputs' / item['condition'] / f"{item['sequence']}.txt"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(item['path'])
    (attempt / 'seqmap.txt').write_text('name\n' + ''.join(f'{s}\n' for s in spec['data']['frames']))
    write_json(attempt / 'stage_A.json', {'at': now(), 'status': 'PASS', 'predictions_checked': 40,
        'gt_checked': 8, 'seqinfo_checked': 8, 'frozen_file_locks': len(spec['locks'])})


def hold_bucket(duration):
    if duration == 1:
        return HOLD_BUCKETS[0]
    if duration <= 8:
        return HOLD_BUCKETS[1]
    if duration <= 32:
        return HOLD_BUCKETS[2]
    return HOLD_BUCKETS[3]


def clear_evidence(arm, seq, data, gt_map, pred_map):
    from s48_stage_b import clear_matches

    pairs = clear_matches(data)
    gt_count, pred_count = (int(data[k]) for k in ('num_gt_dets', 'num_tracker_dets'))
    matches = {}
    by_frame = defaultdict(list)
    switches = []
    last = {}
    n = data['num_timesteps']
    for (f, g), p in pairs.items():
        g, p = gt_map[g], pred_map[p]
        matches[f, g] = p
        by_frame[f].append((g, p))
        previous = last.get(g)
        if previous is not None and previous[1] != p:
            switches.append({'arm': arm.removesuffix('_MIX'), 'sequence': seq, 'frame': f, 'gt_id': g,
                             'new_tid': p, 'previous_frame': previous[0], 'previous_tid': previous[1]})
        last[g] = (f, p)
    holds = []
    for switch in switches:
        f, g, p = (switch[name] for name in ('frame', 'gt_id', 'new_tid'))
        end = f
        while end < n and matches.get((end + 1, g)) == p:
            end += 1
        holds.append({**switch, 'hold_frames': end - f + 1, 'last_frame': end,
                      'right_censored': end == n, 'bucket': hold_bucket(end - f + 1)})
    return by_frame, holds, {'FP': pred_count - len(pairs), 'FN': gt_count - len(pairs), 'IDSW': len(holds)}


def match_frames(prepared, gt_map, pred_map):
    rows = []
    for gt, pred, sim in zip(prepared['gt_ids'], prepared['tracker_ids'], prepared['similarity_scores'], strict=True):
        assert sim.shape == (len(gt), len(pred)) and np.isfinite(sim).all()
        a, b = np.where(sim >= 0.5)
        rows.append({(gt_map[int(gt[i])], pred_map[int(pred[j])]) for i, j in zip(a, b)})
    assert len(rows) == prepared['num_timesteps']
    return rows


def process_one(attempt, dataset, arm, seq, n, old_score, old_count, gt_total, widths):
    from s47r_residuals import _build_verified_clear_id_maps

    raw = dataset.get_raw_seq_data(arm, seq)
    prepared = dataset.get_preprocessed_seq_data(raw, 'pedestrian')
    assert int(prepared['num_timesteps']) == n
    gt_map, pred_map = _build_verified_clear_id_maps(dataset, raw, prepared)
    frames = match_frames(prepared, gt_map, pred_map)
    hits, holds, clear = clear_evidence(arm, seq, prepared, gt_map, pred_map)
    gt, pred = int(prepared['num_gt_dets']), int(prepared['num_tracker_dets'])
    assert gt == gt_total and gt + pred == old_count[1]
    assert all(clear[k] == old_score[k] for k in clear), (arm, seq, clear)
    phases = {w: phase_masses(frames, w) for w in widths}
    full = solve(Counter(pair for frame in frames for pair in frame))
    assert full == old_count[0], (arm, seq, full, old_count[0])
    values = {w: Fraction(sum(totals), w) for w, totals in phases.items()}
    values['full'] = full
    chain = [values[w] for w in widths] + [full]
    assert min(gt, pred) >= chain[0] and all(a >= b for a, b in zip(chain, chain[1:])), (arm, seq, chain)
    assert decomposition(values, values) == (0, 0, 0)
    first, second = sorted(pred_map.values())[:2]
    renamed = [{(g, second if p == first else first if p == second else p) for g, p in frame} for frame in frames]
    assert full == solve(Counter(pair for frame in renamed for pair in frame))
    assert all(phases[w] == phase_masses(renamed, w) for w in widths), (arm, seq)
    error = 200 * full / (gt + pred) - old_score['IDF1']
    assert abs(error) <= 1e-10

    base = attempt / 'cells' / arm / seq
    base.mkdir(parents=True)
    outside = 0
    boundary_frames = 0
    with gzip.open(base / 'frames.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for f, g in enumerate(frames, 1):
            chosen = hits.get(f, [])
            excepted = sorted(set(chosen) - g)
            outside += len(excepted)
            boundary_frames += bool(excepted)
            stream.write(json.dumps({'frame': f, 'eligible_identity_edges': sorted(g), 'clear_matches': sorted(chosen),
                                     'clear_outside_identity': excepted}, separators=(',', ':')) + '\n')
    write_json(base / 'holds.json', holds)
    row = {'condition': arm, 'sequence': seq, 'frames': n, 'GT': gt, 'predictions': pred, 'threshold': 0.5,
           'Bfull_num': full, 'Bfull_den': 1, 'old_IDTP': old_count[0], 'error_IDTP': full - old_count[0],
           'old_IDF1_points': old_score['IDF1'], 'reconstructed_IDF1_points': 200 * full / (gt + pred),
           'error_IDF1_points': error, 'clear_selected_outside_identity': outside,
           'frames_clear_selected_outside_identity': boundary_frames,
           'eligible_edge_frame_visits': sum(map(len, frames)), 'gt_empty_frames': sum(not len(a) for a in prepared['gt_ids']),
           'pred_empty_frames': sum(not len(a) for a in prepared['tracker_ids']),
           'phase_checks': sum(widths), 'permutation_phase_checks': sum(widths), 'permutation_pred_ids': [first, second],
           'row_origin': 'S49 old official pedestrian table and sealed prediction, see locks.json'}
    for field, count in clear.items():
        row.update({field: count, f'old_{field}': old_score[field], f'error_{field}': count - old_score[field]})
    for w in widths:
        row.update({f'B{w}_num': sum(phases[w]), f'B{w}_den': w})
    write_json(base / 'cell.json', row)
    phase_rows = [{'condition': arm, 'sequence': seq, 'width': w, 'phase': i, 'block_optima_sum': total,
                   'frames_covered': n} for w, numbers in phases.items() for i, total in enumerate(numbers)]
    phase_rows.append({'condition': arm, 'sequence': seq, 'width': 'full', 'phase': 0, 'block_optima_sum': full, 'frames_covered': n})
    write_csv(base / 'phases.csv', list(phase_rows[0]), phase_rows)
    return row


def stage_b(attempt, spec, budget):
    prediction_lock = read_json(attempt / 'prediction_input_lock.json')['predictions']
    for item in prediction_lock:
        assert sha256_file(Path(item['path'])) == item['sha256']
    for row in read_json(attempt / 'locks.json')['sequence_inputs'].values():
        assert sha256_file(Path(row['gt_path'])) == row['gt_sha256']
    sys.path.insert(0, str(TRACKEVAL_ROOT))
    import trackeval
    assert Path(trackeval.__file__).is_relative_to(TRACKEVAL_ROOT)
    dataset_config = read_json(attempt / 'resolved_commands.json')['preprocess']
    options = {k: v for k, v in dataset_config.items() if k not in ('dataset', 'seqmap_file')}
    options.update(SEQMAP_FILE=dataset_config['seqmap_file'], PRINT_CONFIG=False,
                   TRACKERS_TO_EVAL=spec['data']['conditions'], TRACKER_DISPLAY_NAMES=spec['data']['conditions'])
    dataset = trackeval.datasets.MotChallenge2DBox(options)
    videos, gt, scores, counts, _ = load_counts()
    assert list(spec['data']['frames']) == videos
    result = []
    for arm in spec['data']['conditions']:
        for seq, n in spec['data']['frames'].items():
            budget('B')
            row = process_one(attempt, dataset, arm, seq, n, scores[arm]['per_sequence'][seq], counts[arm, seq],
                              gt[seq], spec['analysis']['widths'])
            result.append(row)
            print(f'B {len(result):02d}/40 {arm}/{seq} IDTP={row["Bfull_num"]}', flush=True)
    pooled = []
    for arm in spec['data']['conditions']:
        batch = [row for row in result if row['condition'] == arm]
        gt_pred = sum(row['GT'] + row['predictions'] for row in batch)
        idtp = sum(row['Bfull_num'] for row in batch)
        f1 = 200 * idtp / gt_pred
        source = scores[arm]['COMBINED_SEQ']
        error = f1 - source['IDF1']
        assert abs(error) <= 1e-10
        assert all(sum(row[k] for row in batch) == source[k] for k in ('FP', 'FN', 'IDSW'))
        pooled.append({'condition': arm, 'IDTP': idtp, 'GT_plus_predictions': gt_pred, 'IDF1_points': f1,
                       'old_IDF1_points': source['IDF1'], 'error_IDF1_points': error})
    write_csv(attempt / 'pooled_idf1.csv', list(pooled[0]), pooled)
    write_json(attempt / 'stage_B.json', {'at': now(), 'status': 'COUNTS_READY', 'cells': 40,
        'frame_visits': sum(row['frames'] for row in result), 'official_rescoring_calls': 0,
        'max_abs_pooled_IDF1_error': max(abs(row['error_IDF1_points']) for row in pooled)})
    budget('B')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--started-at', required=True)
    parser.add_argument('--start-mono', type=float, required=True)
    parser.add_argument('--attempt', choices=('r0', 'r1'), default='r0')
    args = parser.parse_args()
    spec = yaml.safe_load(PROTOCOL.read_text())
    caps = spec['execution']
    assert sha256_file(PROTOCOL) == SPEC_SHA and sha256_file(TASK) == TASK_SHA
    assert RUN.parent.is_dir()
    assert 0 <= time.monotonic() - args.start_mono < caps['stages_minutes']['A'] * 60
    attempt = RUN / 'attempts' / args.attempt
    if args.attempt == 'r0':
        assert not RUN.exists() and not REPORT.exists()
    else:
        old = RUN / 'attempts/r0'
        original = read_json(old / 'start.json')
        failed = read_json(old / 'failure.json')
        assert original['monotonic'] == args.start_mono and original['at'] == args.started_at
        assert failed['stage'] == 'A' and failed['error_type'] == 'ModuleNotFoundError' and failed['message'] == "No module named 'scripts'"
        assert caps['compatibility_repairs'] == 1 and REPORT.is_dir()
    attempt.mkdir(parents=True)
    start_record = {'at': args.started_at, 'supervisor_started_at': now(), 'monotonic': args.start_mono, 'attempt': args.attempt}
    if args.attempt == 'r1':
        from s49_temporal_audit_export import replay
        prior = attempt / 'prior_report_r0'
        checked = replay(REPORT)
        shutil.copytree(REPORT, prior)
        assert replay(prior) == checked and checked['completed_cells'] == 0
        manifest = read_json(prior / 'run_manifest.json')
        diffs = []
        for name in ('s49_temporal_audit_run.py', 's49_temporal_audit_export.py'):
            before = (old / 'source_snapshot' / name).read_text().splitlines(keepends=True)
            after = (ROOT / 'scripts' / name).read_text().splitlines(keepends=True)
            diffs.extend(unified_diff(before, after, f'r0/{name}', f'r1/{name}'))
        (attempt / 'repair_source.diff').write_text(''.join(diffs))
        write_json(attempt / 'repair.json', {'at': now(), 'parent': str(old), 'prior_failure': failed,
            'prior_report': str(prior), 'prior_attempt': manifest['attempts'][0],
            'prior_report_sha256': sha256_file(prior / 'artifacts.json'),
            'prior_export_wall_s': manifest['resources']['wall_through_report_s'] - manifest['resources']['wall_through_B_s'],
            'change': 'Set PYTHONPATH to the repository root for importing the frozen synthetic test module.',
            'checkpoint': 'A restarted before any empirical window results existed.', 'scientific_inputs_changed': False})
    write_json(attempt / 'start.json', start_record)
    stage_start = {'A': args.start_mono}
    stages = {}

    def budget(stage):
        elapsed = time.monotonic() - stage_start[stage]
        if stage == 'R' and args.attempt == 'r1':
            elapsed += read_json(attempt / 'repair.json')['prior_export_wall_s']
        assert elapsed < caps['stages_minutes'][stage] * 60, (stage, 'stage deadline', elapsed)
        assert time.monotonic() - args.start_mono < caps['total_wall_minutes'] * 60, 'total deadline'
        scratch = sum(p.stat().st_size for p in attempt.rglob('*') if p.is_file() and not p.is_symlink())
        assert scratch <= caps['scratch_GiB'] * 2**30, 'scratch cap'

    stage = 'A'
    failure = None
    try:
        import signal

        def expired(signum, frame):
            raise TimeoutError(f'{stage} deadline')

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(0.01, caps['stages_minutes']['A'] * 60 - (time.monotonic() - args.start_mono)))
        stage_a(attempt, spec, [sys.executable, *sys.orig_argv[1:]])
        budget('A')
        stages['A'] = {'status': 'PASS', 'wall_s': time.monotonic() - stage_start['A']}
        print('A PASS: 40 sealed predictions, 8 GT, 8 seqinfo, and fixtures', flush=True)
        stage = 'B'
        stage_start['B'] = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, caps['stages_minutes']['B'] * 60)
        stage_b(attempt, spec, budget)
        from s49_temporal_audit_export import finalize_b
        finalize_b(attempt, spec)
        budget('B')
        stages['B'] = {'status': 'PASS', 'wall_s': time.monotonic() - stage_start['B']}
    except Exception as exc:
        failure = {'stage': stage, 'error_type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'at': now()}
        write_json(attempt / 'failure.json', failure)
        stages[stage] = {'status': 'FAIL', 'wall_s': time.monotonic() - stage_start[stage]}
        print(f'{stage} STOP: {failure["message"]}', flush=True)
    finally:
        import signal
        signal.setitimer(signal.ITIMER_REAL, 0)

    stage = 'R'
    stage_start[stage] = time.monotonic()
    prior_r = read_json(attempt / 'repair.json')['prior_export_wall_s'] if args.attempt == 'r1' else 0
    signal.setitimer(signal.ITIMER_REAL, caps['stages_minutes'][stage] * 60 - prior_r)
    from s49_temporal_audit_export import export_report
    use = resource.getrusage(resource.RUSAGE_SELF)
    resources = {'wall_through_B_s': time.monotonic() - args.start_mono, 'CPU_user_s': use.ru_utime,
                 'CPU_system_s': use.ru_stime, 'peak_rss_KiB': use.ru_maxrss, 'GPUh': 0,
                 'gpu_probes': 0, 'thread_cap': caps['cpu_threads']}
    result = export_report(attempt, REPORT, spec, start_record, stages, failure, resources, budget)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    # Importable by the exporter during a script-mode run.
    sys.modules.setdefault('s49_temporal_audit_run', sys.modules[__name__])
    main()
