"""Add offline context to the selected common-detection cases from sealed S50 artifacts."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

from s50_diagnose import data_for_sequence, read_ledger
from s50_runtime import DANCE_TRAIN_ROOT, REPORT, RUN, read_json, rehash, sha256_file, spec


def export_context(attempt: Path):
    seal_file = attempt / 'stage_c/blind_lock.json'
    seal = read_json(seal_file)
    boundary = read_json(attempt / 'stage_d/gt_boundary.json')
    assert seal['at'] < boundary['at'] and sha256_file(seal_file) == boundary['blind_lock_sha256']
    assert rehash(attempt, seal['files']) == boundary['files_rehashed'] == 151
    case_file = REPORT / 'cases.jsonl'
    assert sha256_file(case_file) == sha256_file(attempt / 'stage_d/cases.jsonl')
    cases = [json.loads(line) for line in case_file.read_text(encoding='utf-8').splitlines()]
    common = [case for case in cases if 'reference_local_tids' in case]
    assert len(cases) == 24 and len(common) == 16
    truth_receipts = read_json(attempt / 'stage_a0/input_lock.json')['cache_receipts']

    @lru_cache(maxsize=2)
    def sequence_labels(seq):
        gt = DANCE_TRAIN_ROOT / seq / 'gt/gt.txt'
        assert sha256_file(gt) == truth_receipts[seq]['gt_sha256_expected']
        labels, _ = data_for_sequence(seq)
        by_frame = defaultdict(dict)
        for (f, det), (gid, iou) in labels.items():
            assert gid not in by_frame[f]
            by_frame[f][gid] = (det, iou)
        return by_frame

    @lru_cache(maxsize=4)
    def emitted(seq, arm):
        path = attempt / 'stage_c/rollouts' / arm / f'{seq}.jsonl.gz'
        return {row['t']: dict(row['emitted']) for row in read_ledger(path)}

    rows = []
    for case in common:
        seq = case['seq']
        baseline = case['comparison'].split(',')[0].removeprefix('FULL vs ')
        assert baseline in ('B2', 'LOCAL')
        arms = ('FULL', baseline)
        lo, hi = case['frame'], case['last_frame']
        gid = case['gt_id']
        labels = sequence_labels(seq)
        predictions = {arm: emitted(seq, arm) for arm in arms}

        def observation(f, gt_id):
            det, iou = labels[f].get(gt_id, (None, None))
            return {'frame': f, 'original_det_id': det, 'det_gt_iou': iou,
                    'emitted_local_tid': {arm: predictions[arm][f].get(det) for arm in arms}}

        target = [observation(f, gid) for f in (lo, hi)]
        assert [x['original_det_id'] for x in target] == [case['det_id'], case['last_det_id']]
        assert [x['emitted_local_tid']['FULL'] for x in target] == case['full_local_tids']
        assert [x['emitted_local_tid'][baseline] for x in target] == case['reference_local_tids']
        peers = []
        for peer in sorted((labels[lo].keys() | labels[hi].keys()) - {gid}):
            points = [observation(f, peer) for f in (lo, hi)]
            tids = {a: [point['emitted_local_tid'][a] for point in points] for a in arms}
            both = all(None not in values for values in tids.values())
            continuity = {a: values[0] == values[1] for a, values in tids.items()} if both else None
            peers.append({'GT_id': peer, 'endpoints': points, 'comparable_continuity': both,
                          'continuity_within_arms': continuity,
                          'FULL_minus_reference_continuity': int(continuity['FULL'])-int(continuity[baseline]) if both else None})
        end = spec()['data']['dev'][seq]
        surrounding = sorted({f for center in (lo, hi) for f in range(max(1, center-8), min(end, center+8)+1)})
        rows.append({'case_id': case['case_id'], 'sequence': seq, 'condition': 'FULL', 'reference': baseline,
                     'GT_id': gid, 'target_endpoints': target,
                     'target_context': [observation(f, gid) for f in surrounding],
                     'other_GT_endpoint_comparisons': peers,
                     'terminology': 'IDs are local to each rollout; comparable peers share the original labeled detection keys.'})
    path = REPORT / 'evidence/common_case_context.jsonl'
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    return len(rows)


if __name__ == '__main__':
    import sys

    print(export_context(Path(sys.argv[1])))
