"""Verify and export S49 temporal counts and the frozen decision."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from s47r_common import ROOT, now, read_json, sha256_file, write_csv, write_json
from s49_temporal import decomposition
from s49_temporal_audit_run import HOLD_BUCKETS, HOLD_FIELDS, HOLDS, TASK, PROTOCOL, ID


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def values(row, widths):
    return {**{w: Fraction(int(row[f'B{w}_num']), int(row[f'B{w}_den'])) for w in widths},
            'full': int(row['Bfull_num'])}


def comparison_set(spec):
    arms = spec['data']['conditions']
    return [('S4_MIX', arm) for arm in arms if arm != 'S4_MIX'] + [('MATCH_MIX', 'SELF_MIX')]


def make_contrasts(counts, spec):
    rows = []
    summaries = []
    gates = []
    widths = spec['analysis']['widths']
    videos = list(spec['data']['frames'])
    for reference, condition in comparison_set(spec):
        batch = []
        for seq in videos:
            base, arm = counts[reference, seq], counts[condition, seq]
            x, y = values(base, widths), values(arm, widths)
            capacity, within, across = decomposition(x, y)
            assert capacity + within + across == y['full'] - x['full']
            row = {'reference': reference, 'condition': condition, 'sequence': seq, 'delta_IDTP': y['full'] - x['full'],
                   'delta_IDSW': int(arm['IDSW']) - int(base['IDSW']), 'capacity_person_frames': int(capacity),
                   'within32_num': int(within * 32), 'within32_den': 32,
                   'across32_num': int(across * 32), 'across32_den': 32}
            assert Fraction(row['within32_num'], 32) == within and Fraction(row['across32_num'], 32) == across
            for width in widths:
                value = (x[width] - x['full']) - (y[width] - y['full'])
                assert value == Fraction(int(value * width), width)
                row.update({f'across{width}_num': int(value * width), f'across{width}_den': width})
            batch.append(row)
        sums = {key: sum(row[key] for row in batch) for key in
                ('delta_IDTP', 'delta_IDSW', 'capacity_person_frames', 'within32_num', 'across32_num',
                 *(f'across{w}_num' for w in widths if w != 32))}
        total = sums['across32_num']
        for row in batch:
            row.update(leave_one_across32_num=total - row['across32_num'], leave_one_across32_den=32)
        rows.extend(batch)
        positive = sum(row['across32_num'] > 0 for row in batch)
        min_leave_one = min(row['leave_one_across32_num'] for row in batch)
        summaries.append({'reference': reference, 'condition': condition, **sums, 'within32_den': 32,
                          'across32_den': 32, 'positive_videos': positive, 'leave_one_min_numerator': min_leave_one,
                          'leave_one_min_denominator': 32})
        if condition != 'SELF_MIX':
            continue
        known = spec['decision']['known_delta_IDTP'][reference]
        assert sums['delta_IDTP'] == known
        gates.extend([
            {'reference': reference, 'gate': 'cross_window_at_least_half_IDTP_gain', 'numerator': total,
             'denominator': 32, 'threshold': known // 2, 'operator': '>=', 'passed': 2 * total >= 32 * known},
            {'reference': reference, 'gate': 'positive_videos', 'numerator': positive,
             'denominator': 1, 'threshold': 4, 'operator': '>=', 'passed': positive >= 4},
            {'reference': reference, 'gate': 'minimum_leave_one_positive', 'numerator': min_leave_one,
             'denominator': 32, 'threshold': 0, 'operator': '>', 'passed': min_leave_one > 0},
        ])
    assert len(rows) == 40 and len(gates) == 6
    decision = spec['decision']['pass' if all(row['passed'] for row in gates) else 'fail']
    gates.append({'reference': 'BOTH', 'gate': 'overall', 'numerator': sum(row['passed'] for row in gates),
                  'denominator': 1, 'threshold': 6, 'operator': '==', 'passed': decision == spec['decision']['pass']})
    for row in gates:
        row['decision'] = decision if row['reference'] == 'BOTH' else ''
    return rows, summaries, gates, decision


def key_hold(row):
    def boolean(value):
        assert value in (True, False, 'True', 'False'), value
        return value in (True, 'True')
    return tuple(boolean(row[k]) if k == 'right_censored' else row[k] if k in ('arm', 'sequence') else int(row[k])
                 for k in HOLD_FIELDS)


def clear_reports(attempt, spec, counts):
    arms = spec['data']['conditions']
    video_order = list(spec['data']['frames'])
    sequence_index = {s: i for i, s in enumerate(video_order)}
    by_arm = defaultdict(list)
    for (arm, seq), row in counts.items():
        source = attempt / 'cells' / arm / seq / 'holds.json'
        items = read_json(source)
        assert len(items) == row['IDSW']
        assert len(set(map(key_hold, items))) == len(items)
        by_arm[arm].extend(items)
    old_file = HOLDS / 'evidence/clear_new_tid_holds.csv'
    assert sha256_file(old_file) == read_json(attempt / 'locks.json')['s48_holds']['sha256']
    old = [key_hold(row) for row in csv_rows(old_file) if row['arm'] == 'S4']
    new = list(map(key_hold, by_arm['S4_MIX']))
    assert len(old) == len(set(old)) == len(new) == len(set(new))
    assert set(old) == set(new), (set(old) - set(new), set(new) - set(old))
    selected = []
    plan = []
    distributions = []
    all_holds = []
    for arm in arms:
        events = by_arm[arm]
        all_holds.extend(events)
        for seq in (*video_order, 'COMBINED_SEQ'):
            eligible = [event for event in events if seq == 'COMBINED_SEQ' or event['sequence'] == seq]
            for bucket in HOLD_BUCKETS:
                sliced = [row for row in eligible if row['bucket'] == bucket]
                distributions.append({'condition': arm, 'sequence': seq, 'bucket_frames': bucket,
                                      'count': len(sliced), 'IDSW_denominator': len(eligible),
                                      'right_censored_count': sum(row['right_censored'] for row in sliced)})
        for bucket in HOLD_BUCKETS:
            candidates = sorted((row for row in events if row['bucket'] == bucket),
                                key=lambda r: (sequence_index[r['sequence']], r['frame'], r['gt_id'], r['new_tid']))
            picked = candidates[0] if candidates else None
            label = None
            if picked:
                seq, f, g = (picked[k] for k in ('sequence', 'frame', 'gt_id'))
                label = f'{arm}/{seq}/{f}/{g}/{picked["new_tid"]}'
                sources = {}
                for condition in dict.fromkeys((arm, 'S4_MIX')):
                    source = attempt / 'cells' / condition / seq / 'frames.jsonl.gz'
                    with gzip.open(source, 'rt', encoding='utf-8') as stream:
                        sources[condition] = {x['frame']: dict(x['clear_matches']) for x in map(json.loads, stream)
                                              if f - 8 <= x['frame'] <= f + 8}
                timeline = []
                end = spec['data']['frames'][seq]
                for t in range(max(1, f - 8), min(end, f + 8) + 1):
                    timeline.append({'frame': t, 'matched_tids': {key: series[t].get(g) for key, series in sources.items()},
                                     'other_identity_clear_matches': {key: [[i, p] for i, p in series[t].items() if i != g]
                                                                       for key, series in sources.items()}})
                selected.append({'case_id': label, 'condition': arm, 'reference': 'S4_MIX', 'event': picked,
                                 'frame_window': [timeline[0]['frame'], timeline[-1]['frame']],
                                 'selection': 'first sequence, frame, GT then new tid within hold bucket',
                                 'GT_role': 'offline CLEAR replay', 'tid_scope': 'local to each rollout', 'timeline': timeline})
            plan.append({'condition': arm, 'bucket_frames': bucket, 'eligible_events': len(candidates), 'case_id': label,
                         'reason': 'EARLIEST_EVENT' if picked else 'EMPTY_LAYER'})
    return distributions, selected, plan, all_holds, len(new)


def jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def finalize_b(attempt, spec):
    arrays = [read_json(p) for p in sorted((attempt / 'cells').glob('*/*/cell.json'))]
    counts = {(r['condition'], r['sequence']): r for r in arrays}
    assert len(arrays) == len(counts) == 40
    assert set(counts) == {(c, s) for c in spec['data']['conditions'] for s in spec['data']['frames']}
    contrasts, summary, gates, decision = make_contrasts(counts, spec)
    distributions, cases, case_plan, holds, parent_matches = clear_reports(attempt, spec, counts)
    expected = sum(row['IDSW'] for row in arrays)
    assert len(holds) == expected and sum(r['count'] for r in distributions if r['sequence'] == 'COMBINED_SEQ') == expected
    for name, data in [('contrasts', contrasts), ('gates', gates), ('hold_distribution', distributions)]:
        write_csv(attempt / f'{name}.csv', list(data[0]), data)
    write_csv(attempt / 'all_clear_holds.csv', list(holds[0]), holds)
    jsonl(attempt / 'cases.jsonl', cases)
    write_json(attempt / 'case_plan.json', case_plan)
    write_json(attempt / 'comparisons.json', summary)
    write_json(attempt / 'acceptance_B.json', {'at': now(), 'status': 'PASS', 'cells': 40, 'decision': decision,
        'frozen_gates_passed': sum(row['passed'] for row in gates[:-1]), 'frozen_gates': 6, 'case_count': len(cases),
        's4_hold_rows_equal': parent_matches, 'all_hold_rows': expected, 'official_rescoring_calls': 0})


def export_rows(attempt, folder, spec, failure):
    cells = {}
    phases = []
    lockfile = attempt / 'prediction_input_lock.json'
    locked = {(r['condition'], r['sequence']): r for r in read_json(lockfile)['predictions']} if lockfile.is_file() else {}
    for path in (attempt / 'cells').glob('*/*/cell.json'):
        phase_path = path.with_name('phases.csv')
        if not phase_path.is_file():
            continue
        row = read_json(path)
        identity = (row['condition'], row['sequence'])
        assert identity not in cells
        phase_rows = csv_rows(phase_path)
        assert len(phase_rows) == 170 and all((r['condition'], r['sequence']) == identity for r in phase_rows)
        assert {(r['width'], int(r['phase'])) for r in phase_rows} == {
            (str(w), p) for w in spec['analysis']['widths'] for p in range(w)} | {('full', 0)}
        for w in (*spec['analysis']['widths'], 'full'):
            assert sum(int(r['block_optima_sum']) for r in phase_rows if r['width'] == str(w)) == row[f'B{w}_num']
        assert all(int(r['frames_covered']) == row['frames'] for r in phase_rows)
        cells[identity] = row
        phases.extend(phase_rows)
    coverage = []
    counts = []
    for arm in spec['data']['conditions']:
        for seq, frames in spec['data']['frames'].items():
            key = arm, seq
            item = locked.get(key, {})
            done = key in cells
            status = 'COMPLETED' if done else 'NOT_RUN'
            coverage.append({'condition': arm, 'sequence': seq, 'frames': frames, 'status': status, 'attempt': attempt.name,
                             'prediction_sha256': item.get('sha256', ''), 'prediction_locked': bool(item),
                             'missing_reason': '' if done else (failure or {}).get('message', 'Unavailable')})
            counts.append({**{'condition': arm, 'sequence': seq, 'frames': frames}, **cells.get(key, {}),
                           'status': status})
    write_csv(folder / 'coverage.csv', list(coverage[0]), coverage)
    write_csv(folder / 'counts.csv', list(dict.fromkeys(k for row in counts for k in row)), counts)
    cols = ['condition', 'sequence', 'width', 'phase', 'block_optima_sum', 'frames_covered']
    phase_order = {str(w): i for i, w in enumerate((*spec['analysis']['widths'], 'full'))}
    phases.sort(key=lambda r: (spec['data']['conditions'].index(r['condition']), r['sequence'],
                              phase_order[r['width']], int(r['phase'])))
    write_csv(folder / 'phases.csv', cols, phases)
    return len(cells), len(phases)


def rendering(folder, spec, result, decision, resources, failure):
    with (folder / 'README.md').open('w', encoding='utf-8') as stream:
        print('# S49 旧预测的时间尺度核验 v1\n', file=stream)
        print(f'**{result}/40 个视频与策略组合完成。裁决 `{decision}`。**\n', file=stream)
        if failure:
            print(f"A → B → R 实际停在 {failure['stage']}，原因见运行清单。 [运行清单](run_manifest.json)\n", file=stream)
        else:
            pairs = read_json(folder / 'evidence/comparisons.json')
            gates = csv_rows(folder / 'gates.csv')
            print('32 帧为冻结主尺度。跨窗分量衡量从分窗匹配收紧到整段一对一身份匹配时，SELF 相对参照减少的行人帧。\n', file=stream)
            print('| SELF 对照 | 全段 IDTP 差 | 逐帧容量差 | 窗内分量 | 跨窗分量 | 正向视频 | 留一最小 | ΔIDSW |', file=stream)
            print('|---|---:|---:|---:|---:|---:|---:|---:|', file=stream)
            for row in pairs:
                if row['condition'] != 'SELF_MIX':
                    continue
                print(f"| {row['reference']} | {row['delta_IDTP']:+d} | {row['capacity_person_frames']:+d} | "
                      f"{row['within32_num']/32:+.3f} | {row['across32_num']/32:+.3f} | {row['positive_videos']}/8 | "
                      f"{row['leave_one_min_numerator']/32:+.3f} | {row['delta_IDSW']:+d} |", file=stream)
            passed = sum(row['passed'] == 'True' for row in gates[:-1])
            print(f'\n冻结门通过 {passed}/6 项。S4 与 MATCH 各须满足跨窗收益达已知 IDTP 差额一半、至少 4 段为正、每次留一仍为正。'
                  '门槛在见到旧整段分数后制定，用于决定是否值得进一步研究。 [逐项判门](gates.csv) · [逐段分解](contrasts.csv)\n', file=stream)
            print('切换后的匹配保持按连续匹配帧统计，缺帧截断，片尾截尾单列。保持时长衡量事件后连续匹配长度。'
                  '每层选择最早病例，病例表展示前后 8 帧。 [保持时长](hold_distribution.csv) · [病例](cases.jsonl)\n', file=stream)
        print(f"用量为 0 GPUh，至报告导出前墙钟 {resources['wall_through_B_s']:.1f} 秒，"
              '原预测和正式分数沿用封存版本。本轮在反复使用且被检测器训练覆盖的 `motion_dev8` 上做探索性诊断，原单种子 73，'
              'S4 的 73 为历史标签。病例描述不同闭环中的匹配结果，单次写入的因果效应仍缺证据。\n', file=stream)
        print('研究端下一步核对冻结裁决并归档本轮。 [覆盖](coverage.csv) · [精确计数](counts.csv) · '
              '[相位总和](phases.csv) · [核验](checks.json) · [冻结协议](../../../manifests/protocols/'
              + ID + '.yaml)', file=stream)


def index_bundle(folder, attempt):
    local = []
    for file in sorted(folder.rglob('*')):
        if file.is_file() and file.name != 'artifacts.json':
            rel = str(file.relative_to(folder))
            local.append({'path': rel, 'location': 'git', 'bytes': file.stat().st_size, 'sha256': sha256_file(file),
                          'role': 'temporal diagnostic report artifact'})
    server = []
    for file in sorted(attempt.rglob('*')):
        if file.is_file() and not file.is_symlink():
            rel = str(file.relative_to(attempt))
            server.append({'path': rel, 'location': 'server', 'bytes': file.stat().st_size, 'sha256': sha256_file(file),
                           'role': 'sealed execution or cell evidence'})
    write_json(folder / 'artifacts.json', {'schema_version': 'mot-report-v1', 'self_hash_excluded': True,
                                           'server_root': str(attempt), 'files': local, 'server_only': server})
    return len(local)


def replay(folder):
    inventory = read_json(folder / 'artifacts.json')['files']
    assert {x['path'] for x in inventory} == {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p.name != 'artifacts.json'}
    for item in inventory:
        file = folder / item['path']
        assert file.stat().st_size == item['bytes'] and sha256_file(file) == item['sha256'], item['path']
    manifest = read_json(folder / 'run_manifest.json')
    spec = manifest['protocol']['frozen_design']
    all_counts = csv_rows(folder / 'counts.csv')
    coverage = csv_rows(folder / 'coverage.csv')
    identities = {(c, s) for c in spec['data']['conditions'] for s in spec['data']['frames']}
    assert len(all_counts) == len(coverage) == 40
    assert {(r['condition'], r['sequence']) for r in all_counts} == {(r['condition'], r['sequence']) for r in coverage} == identities
    phases = csv_rows(folder / 'phases.csv')
    groups = defaultdict(list)
    for row in phases:
        groups[row['condition'], row['sequence']].append(row)
    counts = {(r['condition'], r['sequence']): r for r in all_counts if r['status'] == 'COMPLETED'}
    assert len(counts) == manifest['completed_cells'] and set(counts) == set(groups)
    for key, row in counts.items():
        batch = groups[key]
        assert len(batch) == 170 and len({(r['width'], r['phase']) for r in batch}) == 170
        for width in (*spec['analysis']['widths'], 'full'):
            assert sum(int(r['block_optima_sum']) for r in batch if r['width'] == str(width)) == int(row[f'B{width}_num'])
        assert all(int(row['error_' + key]) == 0 for key in ('IDTP', 'FP', 'FN', 'IDSW'))
    if len(counts) == 40 and manifest['attempt_status'] == 'COMPLETED':
        contrasts, _, gates, decision = make_contrasts(counts, spec)
        assert csv_rows(folder / 'contrasts.csv') == [{k: str(v) for k, v in row.items()} for row in contrasts]
        assert csv_rows(folder / 'gates.csv') == [{k: str(v) for k, v in row.items()} for row in gates]
        assert decision == manifest['decision']
    return {'artifacts_verified': len(inventory), 'completed_cells': len(counts), 'phase_rows': len(phases),
            'decision': manifest['decision']}


def export_report(attempt, report, spec, start, stages, failure, resources, budget):
    with TemporaryDirectory(prefix='.s49_temporal_', dir=report.parent) as directory:
        temp = Path(directory) / report.name
        temp.mkdir()
        evidence = temp / 'evidence'
        evidence.mkdir()
        for name in ('resolved_commands.json', 'tracked_source.diff', 'environment.json', 'prediction_input_lock.json',
                     'locks.json', 'gt_boundary.json', 'fixtures.json', 'stage_A.json', 'stage_B.json', 'start.json',
                     'failure.json', 'acceptance_B.json', 'comparisons.json', 'case_plan.json', 'repair.json', 'repair_source.diff'):
            source = attempt / name
            if source.exists():
                shutil.copyfile(source, evidence / name)
        for name in ('gates.csv', 'contrasts.csv', 'hold_distribution.csv', 'pooled_idf1.csv', 'cases.jsonl'):
            source = attempt / name
            if source.exists():
                shutil.copyfile(source, temp / name)
        n, phases = export_rows(attempt, temp, spec, failure)
        acceptance = read_json(attempt / 'acceptance_B.json') if failure is None else {}
        decision = acceptance.get('decision', spec['decision']['missing'])
        completed = failure is None and n == 40
        omissions = [{'item': 'training_curves_and_checkpoints', 'reason': 'No training or selection'},
                     {'item': 'new_official_metrics', 'reason': 'Frozen diagnosis reuses official scores'}]
        if failure:
            omissions.append({'item': 'downstream_frozen_evidence', 'reason': failure['message']})
        repair = read_json(attempt / 'repair.json') if (attempt / 'repair.json').is_file() else None
        attempts = [repair['prior_attempt']] if repair else []
        attempts.append({'id': attempt.name, 'start': start, 'stages': stages, 'failure': failure})
        manifest = read_json(ROOT / 'docs/templates/report_bundle/run_manifest.json')
        manifest.update(experiment_id=ID, stage='R', created_at=now(), status='COMPLETED' if completed else 'PARTIAL',
                        attempt_status='COMPLETED' if completed else 'FAILED', decision=decision,
                        decision_reason='Frozen paired checks' if completed else failure,
                        completed_cells=n, planned_cells=40, phase_rows=phases,
                        protocol={'path': str(PROTOCOL.relative_to(ROOT)), 'sha256': sha256_file(PROTOCOL),
                                  'task': str(TASK.relative_to(ROOT)), 'task_sha256': sha256_file(TASK),
                                  'frozen_design': spec, 'runtime_snapshot': 'evidence/resolved_commands.json',
                                  'known_results_at_freeze': [spec['known']], 'deviations': [repair] if repair else []},
                        scopes=[{'id': 'motion_dev8', 'frames': spec['data']['frames']}],
                        conditions=spec['data']['conditions'], planned_runs=csv_rows(temp / 'coverage.csv'),
                        attempts=attempts,
                        environment_artifact_id='evidence/environment.json',
                        inputs={'prediction_locks': 'evidence/prediction_input_lock.json', 'gt_locks': 'evidence/locks.json',
                                'scope': spec['data']['scope'], 'gt_usage': spec['data']['gt']},
                        resources=resources, omissions=omissions, limitations=['post-hoc repeated development data',
                            'single historical seed and known detector training overlap', 'A1 gap from the original round retained'],
                        authoritative_evaluations=[], next_action='Research-side review and archive; end at R')
        write_json(temp / 'run_manifest.json', manifest)
        checks = [
            {'name': name, 'status': status, 'evidence': evidence_paths}
            for name, status, evidence_paths in [
                ('sealed_inputs_and_runtime', 'PASS' if 'A' in stages and stages['A']['status'] == 'PASS' else 'FAIL',
                 ['evidence/locks.json', 'evidence/environment.json']),
                ('coverage_and_integer_phases', 'PASS' if completed else 'NOT_RUN', ['coverage.csv', 'counts.csv', 'phases.csv']),
                ('metric_source_counts', 'PASS' if completed else 'NOT_RUN', ['counts.csv', 'pooled_idf1.csv']),
                ('decomposition_and_frozen_gates', 'PASS' if completed else 'NOT_RUN', ['contrasts.csv', 'gates.csv']),
                ('S4_switch_hold_events', 'PASS' if completed else 'NOT_RUN', ['evidence/acceptance_B.json']),
                ('independent_official_rescoring', 'NOT_RUN', []),
            ]]
        for item in checks:
            item['evidence'] = [p for p in item['evidence'] if (temp / p).exists()]
        write_json(temp / 'checks.json', {'schema_version': 'mot-report-v1', 'executed_at': now(), 'checks': checks,
                                         'execution_decision': decision})
        write_json(temp / 'diagnostics.json', {'comparison_type': 'same prediction across temporal scopes, independent rollouts across arms',
            'gt_role': 'offline postprocessing and CLEAR event replay', 'decision': decision, 'scope': spec['data']['scope'],
            'statistics': [{'name': 'phase mean maximum identity matches', 'definition': spec['analysis']['grid'],
                            'value': 'per-video B_w numerator divided by denominator', 'unit': 'person-frames',
                            'numerator': 'sum of per-phase block optima', 'denominator': 'number of phases', 'source': 'counts.csv'},
                           {'name': 'CLEAR new-id hold', 'definition': 'consecutive matches to new tracker ID by same GT, stopping at first missing match',
                            'value': 'count per bucket', 'unit': 'switch events', 'numerator': 'count',
                            'denominator': 'IDSW_denominator', 'source': 'hold_distribution.csv'}], 'B_acceptance': acceptance})
        rendering(temp, spec, n, decision, resources, failure)
        resources['wall_through_report_s'] = time.monotonic() - start['monotonic']
        write_json(temp / 'run_manifest.json', manifest)
        index_bundle(temp, attempt)
        final = replay(temp)
        budget('R')
        if repair:
            assert replay(report) == replay(attempt / 'prior_report_r0')
            preliminary = temp.parent / 'preliminary'
            report.rename(preliminary)
            try:
                temp.rename(report)
            except BaseException:
                preliminary.rename(report)
                raise
        else:
            assert not report.exists()
            temp.rename(report)
    return final


if __name__ == '__main__':
    import sys
    print(json.dumps(replay(Path(sys.argv[1])), ensure_ascii=False))
