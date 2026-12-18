"""Offline scoring and descriptive identity diagnostics after blind seal."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from s42_score_helper import score_conditions
from s47r_common import METRICS_9, box_iou_matrix_f64
from s50_runtime import DANCE_TRAIN_ROOT, SOURCE, now, read_json, rehash, sha256_file, spec, write_csv, write_json


def decisions(scores):
    baseline = max(('B2', 'HYBRID'), key=lambda arm: (scores[arm]['COMBINED_SEQ']['HOTA'], arm == 'B2'))
    anchor = scores[baseline]['COMBINED_SEQ']
    rows, system, paired = [], [], []
    cfg = spec()['decision']
    primary = cfg['primary']
    for arm in cfg['system_candidates']:
        metric = scores[arm]['COMBINED_SEQ']
        checks = [('HOTA', metric['HOTA'], max(57.572, anchor['HOTA']) + .75),
                  ('AssA', metric['AssA'] - anchor['AssA'], 1.0),
                  ('IDF1', metric['IDF1'] - anchor['IDF1'], 0.),
                  ('DetA', metric['DetA'] - anchor['DetA'], -.50)]
        for name, measured, threshold in checks:
            rows.append({'group': 'system', 'arm': arm, 'reference': baseline, 'metric': name, 'arm_value': metric[name],
                         'reference_value': anchor[name], 'delta': metric[name] - anchor[name],
                         'measured_for_gate': measured, 'threshold': threshold, 'passed': measured >= threshold})
        if all(value >= threshold for _, value, threshold in checks):
            system.append(arm)
    for arm in ('LOCAL', 'BAG', 'HEAD', 'POOL'):
        for name, threshold in (('HOTA', .30), ('AssA', .40)):
            a, b = scores[primary]['COMBINED_SEQ'][name], scores[arm]['COMBINED_SEQ'][name]
            passed = a - b >= threshold
            rows.append({'group': 'paired', 'arm': primary, 'reference': arm, 'metric': name, 'arm_value': a,
                         'reference_value': b, 'delta': a-b, 'measured_for_gate': a-b, 'threshold': threshold, 'passed': passed})
            paired.append(passed)
    decision = ('REVIEW_PAIRED' if all(paired) else 'REVIEW_SYSTEM') if primary in system else (
        'EXPLORATORY_ONLY' if system else 'STOP')
    def rank(arm):
        d = scores[arm]['COMBINED_SEQ']
        return (-d['HOTA'], -d['AssA'], -d['IDF1'], d['IDSW'], ['POOL', 'HEAD', 'BAG', 'LOCAL', 'FULL'].index(arm))
    return rows, {'decision': decision, 'system_reference': baseline, 'passed_system': system,
                  'recommended_for_review': min(system, key=rank) if system else None,
                  'gates_passed': sum(row['passed'] for row in rows), 'gate_count': len(rows)}


def data_for_sequence(seq):
    ds = SOURCE / 'detector_features/train' / seq
    with np.load(ds / 'index.npz', allow_pickle=False) as a:
        offsets = a['offsets']
    boxes = np.memmap(ds / 'boxes.bin', dtype=np.float32, mode='r', shape=(int(offsets[-1]), 5))
    truth = defaultdict(list)
    with (DANCE_TRAIN_ROOT / seq / 'gt/gt.txt').open(newline='') as stream:
        for row in csv.reader(stream):
            if int(row[6]) == 0 or int(row[7]) != 1:
                continue
            x, y, w, h = map(float, row[2:6])
            truth[int(row[0])].append((int(row[1]), x, y, x+w, y+h))
    labels, crowded = {}, {}
    for t in range(1, len(offsets)):
        gt = sorted(truth.get(t, []))
        b = boxes[offsets[t-1]:offsets[t], :4].astype(np.float64)
        targets = np.asarray([r[1:] for r in gt], dtype=np.float64).reshape(-1,4)
        iid = box_iou_matrix_f64(b, targets)
        i, j = linear_sum_assignment(np.where(iid >= .50, -iid, 100.))
        for d, g in zip(i, j):
            if iid[d, g] >= .50:
                labels[t, int(d)] = (gt[g][0], float(iid[d, g]))
        overlap = box_iou_matrix_f64(b, b)
        np.fill_diagonal(overlap, 0)
        crowded[t] = (overlap >= .30).any(axis=1)
    return labels, crowded


def read_ledger(path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


LAYERS = ('success', 'harm', 'both_correct', 'both_wrong')


def correctness(a, b):
    return {(True, False): LAYERS[0], (False, True): LAYERS[1], (True, True): LAYERS[2],
            (False, False): LAYERS[3]}[a, b]


def shadow_stats(seq, led, labels, crowded, selected):
    sums, strata = Counter(), defaultdict(Counter)
    for r in led:
        f, n, e = r['t'], r['n'], r['shadow']
        actual = {u[0]: u[1:] for u in e['actual']}
        other = {u[0]: u[1:] for u in e['without_source']}
        old = {t: (pf, pd, hits, born) for t, pf, pd, hits, born in e['last_observed']}
        assert all(0 < info[0] < f and info[3] <= info[0] for info in old.values())
        sums.update(frames=1, detections=n, eligible_edges=e['eligible_edges'], all_edges=e['all_scores'],
                    eligible_changed_scores=e['eligible_changed_scores'], changed_scores=e['changed_scores'],
                    actual_assigned=len(actual), shadow_assigned=len(other),
                    births=sum(x[-1]=='birth' for x in r['associations']), emitted=len(r['emitted']))
        source_target = {'actual': actual, 'without_source': other}
        frame_out = []
        for det in range(n):
            found = {name: mapping[det] for name, mapping in source_target.items() if det in mapping}
            if not found:
                sums['neither_assigned'] += 1
                continue
            if len(found) == 1:
                sums['actual_only' if 'actual' in found else 'shadow_only'] += 1
                continue
            ao, bo = found['actual'], found['without_source']
            sums['both_assigned'] += 1
            sums['different_history'] += ao[0] != bo[0]
            truth = labels.get((f, det))
            aa, bb = old[ao[0]], old[bo[0]]
            la, lb = labels.get(aa[:2]), labels.get(bb[:2])
            if truth is None or la is None or lb is None:
                sums['unlabeled_both_assigned'] += 1
                continue
            label = correctness(la[0] == truth[0], lb[0] == truth[0])
            sums[label] += 1
            is_crowd = bool(crowded[f][det])
            age = f - aa[3]
            gap = f - aa[0]
            for group, key in [('overlap', 'overlap_ge_030' if is_crowd else 'other'),
                               ('track_age', '1–8' if age <= 8 else '9–32' if age <= 32 else '≥33'),
                               ('last_observation_gap', '1' if gap == 1 else '2–8' if gap <= 8 else '≥9')]:
                strata[group, key][label] += 1
            frame_out.append({'seq': seq, 'frame': f, 'det_id': det, 'gt': truth, 'stratum': label,
                'actual_history': {'local_tid': ao[0], 'last_frame': aa[0], 'last_det_id': aa[1], 'GT': la,
                                   'score': ao[1], 'pass': ao[2], 'base_score': ao[3], 'additive_score': ao[4]},
                'shadow_history': {'local_tid': bo[0], 'last_frame': bb[0], 'last_det_id': bb[1], 'GT': lb,
                                   'score': bo[1], 'pass': bo[2], 'base_score': bo[3], 'additive_score': bo[4]},
                'actual_track_age_frames': age, 'actual_previous_gap_frames': gap, 'actual_history_hits': aa[2],
                'strong_overlap': is_crowd})
        for case in frame_out:
            layer = case['stratum']
            if len(selected[layer]) < 2:
                f, det = case['frame'], case['det_id']
                context = []
                for x in led[max(0, f-1-8):f+8]:
                    gt_id = case['gt'][0]
                    observed = [[d, p] for d, p in x['emitted'] if labels.get((x['t'], d), (None,))[0] == gt_id]
                    context.append({'frame': x['t'], 'actual_emitted_for_GT': observed})
                selected[layer].append({**case, 'comparison': 'FULL same state before any writes', 'GT_role': 'offline annotation',
                    'context': context, 'other_same_frame_labeled_assignments': [x for x in frame_out if x['det_id'] != det]})
    sums['comparable'] = sum(sums[k] for k in LAYERS)
    assert sums['both_assigned'] == sums['comparable'] + sums['unlabeled_both_assigned']
    return dict(sums), strata


def common_stats(seq, full, baseline, labels, ref, selected):
    first, second = ({(r['t'], d): t for r in lines for d,t in r['emitted']} for lines in (full, baseline))
    common = sorted(first.keys() & second.keys())
    matched = defaultdict(list)
    for key in common:
        if key in labels:
            matched[labels[key][0]].append(key)
    c = Counter(common_rows=len(common), full_only_rows=len(first.keys()-second.keys()),
                reference_only_rows=len(second.keys()-first.keys()), gt_labeled_common_rows=sum(map(len, matched.values())))
    candidates = []
    for g, keys in matched.items():
        for a,b in zip(keys, keys[1:]):
            if 1 <= b[0]-a[0] <= 30:
                name = correctness(first[a] == first[b], second[a] == second[b])
                c[name] += 1
                candidates.append({'seq': seq, 'frame': a[0], 'det_id': a[1], 'last_frame': b[0],
                    'last_det_id': b[1], 'gt_id': g, 'first_iou': labels[a][1],
                    'last_iou': labels[b][1], 'full_local_tids': [first[a],first[b]],
                    'reference_local_tids': [second[a],second[b]], 'stratum': name,
                    'comparison': f'FULL vs {ref}, independent trajectories; within-arm ID continuity',
                    'GT_role': 'offline original-detection identity match'})
    for case in sorted(candidates,key=lambda x:(x['frame'],x['det_id'],x['last_frame'],x['last_det_id'])):
        rows = selected[case['stratum']]
        if len(rows) < 2:
            rows.append(case)
    c['comparable'] = sum(c[k] for k in LAYERS)
    return {'condition': 'FULL', 'reference': ref, 'sequence': seq, **{k:c[k] for k in
        ('common_rows','full_only_rows','reference_only_rows','gt_labeled_common_rows','comparable',*LAYERS)}}


def pairs_and_scores(root, attempt, scores):
    arms = spec()['model']['evaluate']
    dev = spec()['data']['dev']
    summary = []
    for arm in arms:
        if arm == 'B2':
            continue
        delta = [scores[arm]['per_sequence'][s]['HOTA']-scores['B2']['per_sequence'][s]['HOTA'] for s in dev]
        summary.append({'arm': arm, 'reference': 'B2', 'HOTA_wins': sum(d>0 for d in delta),
                        'HOTA_ties': sum(d==0 for d in delta), 'HOTA_losses': sum(d<0 for d in delta),
                        'HOTA_median': median(delta), 'worst_sequence': min(dev, key=lambda s:delta[list(dev).index(s)])})
    write_csv(root / 'paired_video_summary.csv', list(summary[0]), summary)
    selected = {key: defaultdict(list) for key in ('FULL_SHADOW', 'B2', 'LOCAL')}
    comparisons, shadow, subgroups = [], [], []
    for seq, n in dev.items():
        labels, crowded = data_for_sequence(seq)
        led = read_ledger(attempt / 'stage_c/rollouts/FULL' / f'{seq}.jsonl.gz')
        assert len(led) == n
        report, strata = shadow_stats(seq, led, labels, crowded, selected['FULL_SHADOW'])
        shadow.append({'sequence': seq, **report})
        for (group, key), counts in sorted(strata.items()):
            subgroups.append({'sequence': seq, 'group': group, 'level': key, 'comparable': sum(counts.values()),
                              **{k: counts[k] for k in LAYERS}})
        for ref in ('B2', 'LOCAL'):
            old = read_ledger(attempt / 'stage_c/rollouts' / ref / f'{seq}.jsonl.gz')
            comparisons.append(common_stats(seq, led, old, labels, ref, selected[ref]))
    fields = list(dict.fromkeys(k for row in shadow for k in row))
    for name, rows, keys in [('same_state', shadow, fields), ('subgroups', subgroups, ['sequence','group','level','comparable',*LAYERS]),
                             ('common_detection', comparisons, list(comparisons[0]))]:
        zero = [dict.fromkeys(keys, 0) | row for row in rows]
        write_csv(root / f'{name}.csv', keys, zero)
    case_rows = [row for group in selected.values() for layer in LAYERS for row in group[layer]]
    with (root / 'cases.jsonl').open('x', encoding='utf-8') as stream:
        for i, case in enumerate(case_rows):
            stream.write(json.dumps({'case_id': f's50_{i+1:02d}', **case}, allow_nan=False) + '\n')
    plan = {name:{s:len(rows[s]) for s in LAYERS} for name,rows in selected.items()}
    write_json(root / 'diagnostics.json', {'GT_role': 'offline only', 'case_sample_sizes': plan,
        'same_state': {'definition': 'FULL before writes versus same scores with source increment removed',
                       'comparable': sum(row['comparable'] for row in shadow), 'unit': 'current detections'},
        'common_detection': {'definition': 'shared emitted detection key, same GT adjacent within 1..30 frames',
                             'comparisons': len(comparisons), 'unit': 'matched GT pairs'},
        'caveat': 'Different rollouts have local identities. These diagnostics do not identify individual write causality.'})


def score(root, attempt):
    lock_path = attempt / 'stage_c/blind_lock.json'
    lock = read_json(lock_path)
    assert rehash(attempt, lock['files']) == lock['file_count']
    assert len(lock['coverage']) == 64 and not lock['gt_opened']
    score_path = root / 'scores.json'
    assert not score_path.exists() and not (root / 'trackeval').exists()
    write_json(root / 'gt_boundary.json', {'at': now(), 'blind_lock_sha256': sha256_file(lock_path),
        'files_rehashed': lock['file_count'], 'scope': list(spec()['data']['dev']), 'official_calls_planned': 1})
    refs = read_json(attempt / 'stage_a0/input_lock.json')['cache_receipts']
    for seq in spec()['data']['dev']:
        assert sha256_file(DANCE_TRAIN_ROOT / seq / 'gt/gt.txt') == refs[seq]['gt_sha256_expected'], seq
    score_conditions(attempt / 'stage_c/rollouts', spec()['model']['evaluate'], list(spec()['data']['dev']),
                     root / 'trackeval', score_path)
    raw = read_json(score_path)['scores']
    assert set(raw) == set(spec()['model']['evaluate'])
    for s in raw.values():
        assert set(s['per_sequence']) == set(spec()['data']['dev'])
        assert all(np.isfinite(r[v]) for r in [s['COMBINED_SEQ'],*s['per_sequence'].values()] for v in METRICS_9)
    gates, outcome = decisions(raw)
    write_csv(root / 'gates.csv', list(gates[0]), gates)
    pairs_and_scores(root, attempt, raw)
    write_json(root / 'summary.json', {'at': now(), 'status': 'PASS', 'official_calls': 1, 'aggregate_rows': 8,
                                       'sequence_rows': 64, **outcome})


if __name__ == '__main__':
    score(Path(sys.argv[1]), Path(sys.argv[2]))
