"""S50 source score extension, strict calibration, blind tracking and timing."""
from __future__ import annotations

from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

import s23_track as native_step
import s26_detector as detector
import s26_trackers as native
import s50_source
from s27_pair import truncated
from s31_hybrid import HybridTracker
from s50_fit import SEED, load_model, reset
from s50_runtime import SOURCE, inventory, read_json, sha256_file, spec, write_json

SMOKE_CFG = (.40, .43, .36)


class SourceTracker(native_step.Tracker):
    """The S23 update with a source score and an optional read-only alternative."""

    def __init__(self, model, config, *, disabled=False, shadow=False, smoke=False):
        super().__init__(model.b2, tuple(config))
        self.head = model.head
        self.disabled = disabled
        self.shadow = shadow
        self.smoke = smoke
        self.last_detection = {}
        self.birth_frame = {}
        self.details = None
        self.total_scores = None

    def step(self, frame, raw, encoded, collect):
        predicted = self.prediction(frame)
        boxes, feature, quality, spatial, logits = encoded
        count = len(self.entries)
        if not np.isfinite(raw).all() or not np.isfinite(predicted).all():
            raise RuntimeError('Nonfinite S50 input or prediction')
        geometry = distance = base_scores = scores = delta = np.zeros((len(raw), count), dtype=np.float32)
        if count and len(raw):
            device = feature.device
            temporal = self.temporal_representation(self.entries, frame, device)
            pred = torch.as_tensor(predicted, device=device)
            age = torch.tensor([frame - track.last for track in self.entries], device=device)
            confidence = torch.as_tensor(raw[:, 4], device=device)
            parts = native_step.score_parts(self.model, feature, temporal, boxes, pred, confidence, quality, age)
            base = native_step.combine_scores(*parts, self.calibration[0])
            if self.disabled:
                scores = base.cpu().numpy()
            else:
                increment = self.head(spatial, feature, logits, temporal)
                scores = (base + increment).cpu().numpy()
                if self.shadow:
                    base_scores = base.cpu().numpy()
                    delta = increment.cpu().numpy()
            geometry = parts[0].cpu().numpy()
            scale = np.maximum(1, predicted[:, 2:] - predicted[:, :2])
            center = ((raw[:, :2] + raw[:, 2:4])[:, None] - (predicted[:, :2] + predicted[:, 2:])[None]) * .5
            distance = np.linalg.norm(center / scale[None], axis=-1)
        if not np.isfinite(scores).all() or not np.isfinite(geometry).all() or not np.isfinite(distance).all():
            raise RuntimeError('Nonfinite S50 association score')
        if self.smoke:
            self.total_scores = scores.copy()
        high, unmatched, candidates = native_step.match_passes(geometry, distance, scores, raw[:, 4], self.calibration)
        if self.shadow:
            _, _, alternative = native_step.match_passes(geometry, distance, base_scores, raw[:, 4], self.calibration)
            identities = [track.identity for track in self.entries]
            self.last_detection = {i: self.last_detection[i] for i in identities}
            self.birth_frame = {i: self.birth_frame[i] for i in identities}
            high_mask = raw[:, 4] > .60
            low_mask = (raw[:, 4] > .10) & ~high_mask
            eligible = (high_mask[:, None] & ((geometry >= .05) | (distance <= 1.25))) | (low_mask[:, None] & (geometry >= .30))

            def matches(edges):
                return [[i, identities[j], s, stage, float(base_scores[i, j]), float(delta[i, j])]
                        for i, (j, s, stage) in sorted(edges.items())]
            self.details = {'actual': matches(candidates), 'without_source': matches(alternative),
                'last_observed': [[track.identity, *self.last_detection[track.identity], int(track.total_hits), self.birth_frame[track.identity]]
                                  for track in self.entries],
                'eligible_edges': int(eligible.sum()), 'eligible_changed_scores': int(((delta != 0) & eligible).sum()),
                'all_scores': scores.size, 'changed_scores': int((delta != 0).sum()),
                'max_abs_source_score': float(np.max(np.abs(delta))) if delta.size else 0.0}
        rows, events, observations, output = [], [], [], []
        for i, (j, score, stage) in sorted(candidates.items()):
            track = self.entries[j]
            track.update(raw[i].copy(), feature[i], float(quality[i]), frame, self.model.quality_memory)
            output.append((i, track))
            if self.shadow:
                self.last_detection[track.identity] = (frame, i)
            if collect:
                events.append([i, track.identity, score, stage])
        for j in unmatched:
            self.entries[j].native.update(None)
        for i in high:
            if i in candidates:
                continue
            track = native_step.TrackState(raw[i].copy(), feature[i], float(quality[i]), frame, self.kalman, self.history_size)
            self.entries.append(track)
            output.append((i, track))
            if self.shadow:
                self.last_detection[track.identity] = (frame, int(i))
                self.birth_frame[track.identity] = frame
            if collect:
                events.append([int(i), track.identity, None, 'birth'])
        for i, track in sorted(output):
            if (track.total_hits < 3 and frame > 3) or raw[i, 4] <= .60:
                continue
            x1, y1, x2, y2 = raw[i, :4]
            rows.append(f'{frame},{track.identity},{x1:.9g},{y1:.9g},{x2-x1:.9g},{y2-y1:.9g},1,-1,-1,-1\n')
            observations.append((track.identity, *raw[i, :4]))
        return rows, events, observations


def make_tracker(arm, model, cfg, *, ledger=False):
    reset()
    if arm == 'B2':
        return native.PolicyTracker(model.b2, tuple(cfg), True)
    if arm == 'HYBRID':
        return HybridTracker(model.b2, tuple(cfg), True)
    return SourceTracker(model, cfg, disabled=arm == 'FULL_OFF', shadow=arm == 'FULL' and ledger)


def encode(arm, model, raw, tokens, dev):
    if arm in ('B2', 'HYBRID'):
        return native.encode_pair_frame(model.b2, raw, tokens, dev)
    box = torch.as_tensor(raw[:, :4], device=dev, dtype=torch.float32)
    features = torch.from_numpy(np.array(tokens, copy=True)).to(dev)
    spatial, f, logits = s50_source.encode_spatial(
        model.b2, features, box, torch.zeros(len(raw), device=dev, dtype=torch.long))
    return box, f, model.b2.quality(logits), spatial, logits


def features(arm, model, reader, frame, dev):
    sl = reader.slice_indices(frame, frame)
    raw = reader.get_boxes(sl)
    return raw, encode(arm, model, raw, reader.get_tokens(sl), dev)


@torch.inference_mode()
def smoke_parity(fits, dev):
    model, digest = load_model('FULL', fits, dev)
    reader = truncated(native.FeatureReader('train', 'dancetrack0001', kind='pafpn', min_conf=None), 200)
    assert reader.frames == 200
    original = make_tracker('B2', model, SMOKE_CFG)
    base_combine = native_step.combine_scores
    rows = 0
    maximum = 0.0
    t0 = time.monotonic()
    reference = []
    for f in range(1, 201):
        o = []

        def capture(*args):
            result = base_combine(*args)
            o.append(result.cpu().numpy())
            return result

        raw, baseline_encoded = features('B2', model, reader, f, dev)
        native_step.combine_scores = capture
        try:
            a, _, _ = original.step(f, raw, baseline_encoded, False)
        finally:
            native_step.combine_scores = base_combine
        reference.append((a, o))
    # The inherited Kalman tracker allocates IDs through a class-level counter.
    # Complete each rollout before constructing the next tracker.
    reset()
    disabled = SourceTracker(model, SMOKE_CFG, disabled=True, smoke=True)
    for f, (a, o) in enumerate(reference, 1):
        raw, alt = features('FULL_OFF', model, reader, f, dev)
        b, _, _ = disabled.step(f, raw, alt, False)
        assert a == b, f'A1 row mismatch at {f}'
        if o:
            assert len(o) == 1 and o[0].shape == disabled.total_scores.shape
            maximum = max(maximum, float(np.max(np.abs(o[0] - disabled.total_scores))))
        else:
            assert disabled.total_scores.size == 0
        rows += len(a)
    assert maximum <= 1e-6
    return {'sequence': 'dancetrack0001', 'physical_input_prefix': 200, 'full_smoke_weights_sha256': digest,
        'rows_identical': True, 'matched_output_rows': rows, 'max_abs_score_diff': maximum, 'cfg': list(SMOKE_CFG),
        'seconds': time.monotonic() - t0}


def trial_objective(tally):
    proxy = 200.0 * tally['idtp_proxy'] / max(1, tally['gt'] + tally['pred'])
    penalty = 5.0 * max(0, tally['pred'] - tally['gt']) / max(1, tally['gt'])
    return proxy, penalty, proxy - .15 * tally['switches_proxy'] - penalty


def choose(trials):
    return min(trials, key=lambda item: (-item['objective'], item['switches_proxy'], -item['high'],
                                         -item['low'], item['appearance']))


@torch.inference_mode()
def calibrate(arm, dest, a0, fits, dev):
    dest.mkdir(parents=True, exist_ok=False)
    model, digest = load_model(arm, fits, dev)
    locked = read_json(a0 / 'input_lock.json')
    assert sha256_file(a0 / 'train_inventory.json') == locked['train_inventory_sha256']
    inv = read_json(a0 / 'train_inventory.json')
    tails = inv['train40_calibration_suffixes']
    assert tails == spec()['data']['calibration']
    grid = spec()['calibration']['grid']
    trials = {t: Counter() for t in product(grid['appearance'], grid['high'], grid['low']) if t[2] <= t[1]}
    assert len(trials) == 27
    t0 = time.monotonic()
    for seq, (first, final) in sorted(tails.items()):
        meta = inv['sequences']['train'][seq]
        file = Path(meta['path']) / 'gt/gt.txt'
        assert sha256_file(file) == meta['gt_sha256']
        gt = native.gts(file)
        reader = native.FeatureReader('train', seq, kind='pafpn', min_conf=None)
        cache = [features(arm, model, reader, f, dev) for f in range(first, final + 1)]
        for cfg, count in trials.items():
            tracker = make_tracker(arm, model, cfg)
            pairs, prev = Counter(), {}
            for f, (raw, encoded) in enumerate(cache, 1):
                _, _, obs = tracker.step(f, raw, encoded, False)
                truth = gt.get(first + f - 1, native.EMPTY_GT)
                out = np.asarray(obs, dtype=np.float32).reshape(-1, 5)
                count.update(frames=1, gt=len(truth), pred=len(out))
                for i, j in native.one_to_one(native.numpy_iou(truth[:, 1:], out[:, 1:]), .50):
                    a, b = int(truth[i, 0]), int(out[j, 0])
                    pairs[(a, b)] += 1
                    count['switches_proxy'] += int(a in prev and prev[a] != b)
                    prev[a] = b
            count['idtp_proxy'] += native._identity_proxy(pairs)
        del cache
        print(f'CAL {arm} {seq}: all 27 candidates', flush=True)
    table = []
    for (w, h, l), count in trials.items():
        assert count['frames'] == 512
        proxy, penalty, value = trial_objective(count)
        table.append({'arm': arm, 'appearance': w, 'high': h, 'low': l, 'frames': count['frames'],
                      'gt': count['gt'], 'pred': count['pred'], 'idtp_proxy': count['idtp_proxy'],
                      'switches_proxy': count['switches_proxy'], 'matched_IDF1_proxy': proxy,
                      'excess_prediction_penalty': penalty, 'objective': value})
    selected = choose(table)
    cfg = [selected[k] for k in ('appearance', 'high', 'low')]
    for row in table:
        row['selected'] = row is selected
    write_json(dest / 'receipt.json', {'arm': arm, 'status': 'COMPLETED', 'checkpoint_sha256': digest, 'selected': cfg,
        'trials': table, 'seconds': time.monotonic() - t0, 'scope': 'four train32 calibration tails',
        'policy': 'STRICT_HIGH_EMIT', 'dev_gt_read': False, 'selected_on_axis_boundary':
            {k: selected[k] in (min(grid[k]), max(grid[k])) for k in grid}})


@torch.inference_mode()
def rollout(arm, model, cfg, reader, frames, dev, ledger):
    tracker = make_tracker(arm, model, cfg, ledger=ledger)
    preds, logs = [], []
    assert reader.frames == frames
    for f in range(1, frames + 1):
        raw, encoded = features(arm, model, reader, f, dev)
        out, events, _ = tracker.step(f, raw, encoded, ledger)
        preds.extend(out)
        if ledger:
            emitted_ids = {int(row.split(',')[1]) for row in out}
            observed = [[int(det), int(tid)] for det, tid, _, _ in events if tid in emitted_ids]
            assert len(observed) == len(out)
            evidence = {'t': f, 'n': len(raw), 'emitted': observed,
                        'associations': [[int(i), int(tid), sc, tag] for i, tid, sc, tag in events]}
            if arm == 'FULL':
                evidence['shadow'] = tracker.details
            logs.append(evidence)
    return preds, logs


def config_for(arm, cal, digest):
    c = read_json(cal / ('FULL' if arm == 'FULL_OFF' else arm) / 'receipt.json')
    assert c['checkpoint_sha256'] == digest and c['status'] == 'COMPLETED'
    chosen = choose(c['trials'])
    assert [chosen[k] for k in ('appearance', 'high', 'low')] == c['selected']
    for row in c['trials']:
        assert row['frames'] == 512 and row['objective'] == trial_objective(row)[2]
    return c['selected']


@torch.inference_mode()
def evaluate(arm, dest, a0, fits, cal, dev):
    dest.mkdir(parents=True, exist_ok=False)
    model, digest = load_model(arm, fits, dev)
    params = config_for(arm, cal, digest)
    meta = read_json(a0 / 'dev_inventory.json')
    assert sha256_file(a0 / 'dev_inventory.json') == read_json(a0 / 'input_lock.json')['dev_inventory_sha256']
    cfg = {'arm': arm, 'parameters': params, 'checkpoint_sha256': digest, 'STRICT_HIGH_EMIT': True,
           'disabled_source': arm == 'FULL_OFF', 'seed': SEED,
           'calibration_source': 'FULL' if arm == 'FULL_OFF' else arm, 'gt_read': False}
    write_json(dest / 'config.json', cfg)
    t0 = time.monotonic()
    result, stored = {}, [dest / 'config.json']
    for seq, info in meta.items():
        reader = native.FeatureReader('train', seq, kind='pafpn', min_conf=None)
        begin = time.monotonic()
        rows, logs = rollout(arm, model, params, reader, info['frames'], dev, True)
        prefix = None
        if seq == 'dancetrack0012':
            sub = truncated(reader, 200)
            check, _ = rollout(arm, model, params, sub, 200, dev, False)
            assert check == [row for row in rows if int(row.split(',')[0]) <= 200]
            prefix = {'status': 'PASS', 'frames': 200, 'rows': len(check)}
        pred, trace = dest / f'{seq}.txt', dest / f'{seq}.jsonl.gz'
        pred.write_text(''.join(rows), encoding='utf-8')
        with gzip.open(trace, 'wt', encoding='utf-8') as out:
            for r in logs:
                out.write(json.dumps(r, allow_nan=False, separators=(',', ':')) + '\n')
        result[seq] = {'frames': info['frames'], 'rows': len(rows), 'prefix': prefix, 'seconds': time.monotonic() - begin}
        stored.extend([pred, trace])
        print(f'DEV {arm} {seq} {len(rows)} rows', flush=True)
    write_json(dest / 'receipt.json', {'status': 'COMPLETED', 'arm': arm, 'gt_read': False, 'scope': result,
        'seconds': time.monotonic() - t0, 'files': inventory(dest, stored),
        'peak_vram_allocated_bytes': int(torch.cuda.max_memory_allocated(dev)), 'effective_cuda_visible_devices':
            __import__('os').environ['CUDA_VISIBLE_DEVICES']})


@torch.inference_mode()
def profile(arm, dest, a0, fits, cal, dev):
    import cv2

    model, digest = load_model(arm, fits, dev)
    opts = config_for(arm, cal, digest)
    tracker = make_tracker(arm, model, opts)
    path = Path(read_json(a0 / 'input_lock.json')['detector_path'])
    det = detector.StageBDetector(dev, checkpoint=path, extract_roi=True)
    info = read_json(a0 / 'dev_inventory.json')['dancetrack0012']
    files = sorted(Path(info['image_dir']).glob('*.jpg'))
    assert len(files) == info['frames'] == 1203
    torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for f, file in enumerate(files, 1):
        pic = cv2.imread(str(file))
        assert pic is not None
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        raw, roi, (det_time, feat_time) = det(pic, profile=True)
        tokens = roi.to(torch.float16).reshape(len(raw), 256, 49).transpose(1, 2).cpu().numpy()
        torch.cuda.synchronize(dev)
        prepared = time.perf_counter()
        enc = encode(arm, model, raw, tokens, dev)
        tracker.step(f, raw, enc, False)
        torch.cuda.synchronize(dev)
        end = time.perf_counter()
        if f > 20:
            times.append([det_time, prepared - t0 - det_time, end - prepared, end - t0])
    a = np.asarray(times)
    names = ('detection_ms', 'feature_ms', 'association_ms', 'total_ms')
    assert len(a) == 1183 and np.isfinite(a).all() and (a >= 0).all()
    write_json(dest, {'arm': arm, 'sequence': 'dancetrack0012', 'warmup_frames': 20, 'measured_frames': len(a),
        'median': dict(zip(names, np.median(a, axis=0) * 1000)), 'mean': dict(zip(names, np.mean(a, axis=0) * 1000)),
        'p95': dict(zip(names, np.quantile(a, .95, axis=0) * 1000)), 'fps': len(a)/a[:, 3].sum(),
        'peak_vram_allocated_bytes': int(torch.cuda.max_memory_allocated(dev)), 'batch': 1, 'excludes_image_decoding': True})
