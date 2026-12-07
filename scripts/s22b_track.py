#!/usr/bin/env python3
"""Strictly causal S22b Kalman/Byte rollout and held-out suffix calibration."""

import argparse
from collections import Counter
import json
from itertools import product
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from s22_model import numpy_iou
from s22_track import HIGH, LOW, TrackState, Tracker as BaseTracker, prefix_rows
from s22_train import one_to_one
from s22b_assets import CONDITIONS, GRID, RUN, json_dump, read, require_gpu, sequence_data, sha256_file
from s22b_model import (
    ALPHA, DEFAULT_CALIBRATION, SHIFT_OVERLAP, SHIFT_SEVERITY, VisibilityAssociation, combine_scores,
    gated_boxes, score_parts, similarity,
)
from s22b_train import SEED, TrainSequences

GRID_WEIGHTS = (.25, .40, .55)
GRID_HIGH = (.35, .43, .51)
GRID_LOW = (.30, .36, .42)
CALIBRATION_GRID = tuple(row for row in product(GRID_WEIGHTS, GRID_HIGH, GRID_LOW) if row[2] <= row[1])
INFERENCE = dict(
    bounded_residual=ALPHA, shift_severity_min=SHIFT_SEVERITY, shift_neighbor_iou_min=SHIFT_OVERLAP,
    default=list(DEFAULT_CALIBRATION), calibration_grid=[list(row) for row in CALIBRATION_GRID],
    high_detection_score_strict=HIGH, low_detection_score_strict=LOW, legal_high_iou_min=.05,
    legal_high_center_distance_max=1.25, legal_low_iou_min=.30, max_age=30,
    min_hits=3, output_first_three_frame_grace=True, low_can_birth=False,
    geometry="Kalman update and legality use gated shift; raw detector boxes exported",
    dev8_default_comparison="same observed rollout state, unsaved counterfactual policy edges, no additional dev8 rollout",
)


def encode_frame(model, raw, tokens):
    boxes = torch.as_tensor(raw[:, :4], device=tokens.device)
    if model is None:
        feature = F.normalize(tokens.float().mean(1), dim=-1)
        visibility = tokens.new_ones((len(raw), GRID * GRID), dtype=torch.float32)
    else:
        feature, logits, shift = model.encode(tokens, boxes, torch.zeros(len(raw), device=tokens.device, dtype=torch.long))
        visibility = logits.sigmoid() if model.has_mask else torch.ones_like(logits)
    quality = visibility.mean(1)
    gate = torch.zeros(len(boxes), device=tokens.device, dtype=torch.bool)
    if model is not None and model.has_shift:
        boxes, gate = gated_boxes(boxes, shift, quality)
    return boxes, feature, visibility, quality, gate


def match_passes(geometry, distance, scores, confidence, calibration):
    _, high_min, low_min = calibration
    high = np.flatnonzero(confidence > HIGH)
    low = np.flatnonzero((confidence > LOW) & (confidence <= HIGH))
    unmatched = list(range(geometry.shape[1]))
    candidates = {}
    for indices, eligible, minimum, tag in (
        (high, (geometry >= .05) | (distance <= 1.25), high_min, "high"),
        (low, geometry >= .30, low_min, "low"),
    ):
        if not len(indices) or not unmatched:
            continue
        sub = np.ix_(indices, unmatched)
        matches = one_to_one(np.where(eligible[sub], scores[sub], -1), minimum)
        occupied = set()
        for i, j in matches:
            det, track = int(indices[i]), unmatched[j]
            candidates[det] = (track, float(scores[det, track]), tag)
            occupied.add(track)
        unmatched = [index for index in unmatched if index not in occupied]
    return high, unmatched, candidates


class Tracker(BaseTracker):
    def __init__(self, model, calibration):
        super().__init__(model, calibration[0])
        self.calibration = calibration

    def step(self, frame, raw, encoded, collect):
        predicted = self.prediction(frame)
        corrected, feature, vis, quality, shifted = encoded
        corrected_np = corrected.cpu().numpy()
        count = len(self.entries)
        scores = geometry = distance = np.zeros((len(raw), count), dtype=np.float32)
        alternative = {}
        if count and len(raw):
            device = feature.device
            temporal = self.temporal_representation(self.entries, frame, device)
            pred = torch.as_tensor(predicted, device=device)
            if self.model is None:
                geo, cosine = similarity(feature, temporal, corrected, pred)
                parts = geo, cosine, 0
            else:
                age = torch.tensor([frame - track.last for track in self.entries], device=device)
                confidence = torch.as_tensor(raw[:, 4], device=device)
                parts = score_parts(self.model, feature, temporal, corrected, pred, confidence, quality, age)
            scores = combine_scores(*parts, self.calibration[0]).cpu().numpy()
            geometry = parts[0].cpu().numpy()
            scale = np.maximum(1, predicted[:, 2:] - predicted[:, :2])
            center = ((corrected_np[:, :2] + corrected_np[:, 2:])[:, None]
                      - (predicted[:, :2] + predicted[:, 2:])[None]) * .5
            distance = np.linalg.norm(center / scale[None], axis=-1)
            if collect:
                default_scores = combine_scores(*parts, DEFAULT_CALIBRATION[0]).cpu().numpy()
                _, _, default = match_passes(geometry, distance, default_scores, raw[:, 4], DEFAULT_CALIBRATION)
                alternative = {idx: self.entries[item[0]].identity for idx, item in default.items()}
        high, unmatched, candidates = match_passes(geometry, distance, scores, raw[:, 4], self.calibration)
        accepted = {idx: self.entries[item[0]].identity for idx, item in candidates.items()}
        lines, events, observations = [], [], []
        if collect:
            diagnostic = dict(default_matches=len(alternative), calibrated_matches=len(candidates),
                              changed_assignment_count=sum(alternative.get(i) != accepted.get(i)
                                                           for i in alternative.keys() | accepted.keys()),
                              gated_boxes=int(shifted.sum().item()), candidate_pairs=int(scores.size),
                              score_min=float(scores.min()) if scores.size else None,
                              score_max=float(scores.max()) if scores.size else None)
        else:
            diagnostic = {}
        target = []
        for i, (j, score, stage) in sorted(candidates.items()):
            track = self.entries[j]
            motion = np.r_[corrected_np[i], raw[i, 4]]
            track.update(motion, feature[i], float(quality[i]), frame, self.model is not None and self.model.has_mask)
            target.append((i, track))
            if collect:
                events.append([i, track.identity, score, stage])
        for j in unmatched:
            self.entries[j].native.update(None)
        for i in high:
            if i in candidates:
                continue
            motion = np.r_[corrected_np[i], raw[i, 4]]
            track = TrackState(motion, feature[i], float(quality[i]), frame, self.kalman)
            self.entries.append(track)
            target.append((i, track))
            if collect:
                events.append([int(i), track.identity, None, "birth"])
        for i, track in sorted(target):
            if track.total_hits < 3 and frame > 3:
                continue
            x1, y1, x2, y2 = raw[i, :4]
            lines.append(f"{frame},{track.identity},{x1:.9g},{y1:.9g},{x2-x1:.9g},{y2-y1:.9g},1,-1,-1,-1\n")
            observations.append((track.identity, *raw[i, :4]))
        return lines, events, observations, diagnostic


def load_model(condition, smoke):
    if condition == CONDITIONS[0]:
        return None
    model = VisibilityAssociation(condition).cuda().eval()
    if not smoke:
        planned = read(RUN / "runtime_lock.json")["training"][condition]
        summary = read(RUN / "train" / planned["run_id"] / "summary.json")
        path = Path(summary["checkpoint"])
        if sha256_file(path) != summary["checkpoint_sha256"]:
            raise RuntimeError("final checkpoint hash differs")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model


@torch.inference_mode()
def rollout(model, calibration, boxes, offsets, tokens, collect=False):
    tracker = Tracker(model, calibration)
    track_rows, logs, masks = [], [], []
    for frame, (first, stop) in enumerate(zip(offsets, offsets[1:]), 1):
        raw = boxes[first:stop]
        features = torch.from_numpy(np.array(tokens[first:stop], copy=True)).cuda()
        encoded = encode_frame(model, raw, features)
        rows, events, _, diagnostic = tracker.step(frame, raw, encoded, collect)
        track_rows.extend(rows)
        if collect:
            logs.append(dict(frame=frame, associations=events, calibration_shadow=diagnostic))
            masks.append(encoded[2].cpu().numpy().astype(np.float16))
    return track_rows, logs, masks


def test_prefix(model, calibration, boxes, offsets, tokens, complete):
    import hashlib
    if len(offsets) <= 201:
        raise RuntimeError("prefix test needs a nonempty removed suffix")
    stop = int(offsets[200])
    expected = prefix_rows(complete)
    prefix, _, _ = rollout(model, calibration, boxes[:stop].copy(), offsets[:201].copy(), tokens[:stop].copy())
    if expected != prefix:
        raise RuntimeError("physically truncating the suffix changed the first 200 trajectory frames")
    return dict(frames=200, rows=len(prefix), sha256=hashlib.sha256("".join(prefix).encode()).hexdigest(),
                suffix_removed_frames=len(offsets) - 201)


def run(condition, attempt, physical, smoke):
    require_gpu(physical)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    calibration = DEFAULT_CALIBRATION
    model = load_model(condition, smoke)
    source = read(RUN / "source_audit.json")
    sequences = ["dancetrack0001"]
    if not smoke:
        locked = read(RUN / "runtime_lock.json")
        if locked["inference"] != INFERENCE or locked["evaluation"][condition]["run_id"] != attempt:
            raise RuntimeError("dev8 run differs from locked comparison")
        path = RUN / "calibration" / locked["calibration"][condition]["run_id"] / "summary.json"
        calibrated = read(path)
        if calibrated["condition"] != condition or calibrated["status"] != "COMPLETED":
            raise RuntimeError("missing completed train32-only calibration")
        calibration = tuple(calibrated["selected"])
        if calibration not in CALIBRATION_GRID:
            raise RuntimeError("calibrated score outside the frozen grid")
        sequences = sorted(source["sequences"]["dev"])
    folder = RUN / ("prefix_smoke" if smoke else "rollouts") / attempt
    folder.mkdir(parents=True)
    if not smoke:
        (RUN / "trackers" / condition).mkdir(parents=True)
    started = time.monotonic()
    records = {}
    for seq in sequences:
        boxes, offsets, tokens = sequence_data(seq)
        lines, logs, masks = rollout(model, calibration, boxes, offsets, tokens, collect=not smoke)
        prefix = test_prefix(model, calibration, boxes, offsets, tokens, lines)
        record = dict(frames=len(offsets) - 1, prefix=prefix, gt_read=False, track_rows=len(lines))
        if not smoke:
            path = RUN / "trackers" / condition / f"{seq}.txt"
            path.write_text("".join(lines))
            record["output_sha256"] = sha256_file(path)
            with (folder / f"{seq}.jsonl").open("x") as stream:
                for row in logs:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            np.save(folder / f"{seq}_visibility.npy", np.concatenate(masks), allow_pickle=False)
        records[seq] = record
        print(condition, seq, record, flush=True)
    json_dump(folder / "summary.json", dict(status="COMPLETED", run_id=attempt, condition=condition,
              physical_gpu=physical, sequence_results=records, calibration=list(calibration), gt_read=False,
              elapsed_seconds=time.monotonic() - started))


def identity_proxy(pair_counts):
    gt_ids = sorted({i for i, _ in pair_counts})
    tracks = sorted({j for _, j in pair_counts})
    values = np.asarray([[pair_counts[(i, j)] for j in tracks] for i in gt_ids], dtype=np.int32).reshape(
        len(gt_ids), len(tracks))
    i, j = linear_sum_assignment(values, maximize=True)
    return int(values[i, j].sum())


@torch.inference_mode()
def calibrate(condition, attempt, physical):
    require_gpu(physical)
    torch.manual_seed(SEED)
    locked = read(RUN / "runtime_lock.json")
    if locked["calibration"][condition]["run_id"] != attempt or locked["inference"] != INFERENCE:
        raise RuntimeError("calibration does not match runtime lock")
    model = load_model(condition, False)
    data = TrainSequences()
    destination = RUN / "calibration" / attempt
    destination.mkdir(parents=True)
    results = {config: Counter() for config in CALIBRATION_GRID}
    began = time.monotonic()
    for seq, (first, last) in data.calibration.items():
        boxes, offsets, tokens, gt = data.data[seq]
        encoded = []
        for frame in range(first, last + 1):
            start, stop = offsets[frame - 1:frame + 1]
            raw = boxes[start:stop]
            gpu = torch.from_numpy(np.array(tokens[start:stop], copy=True)).cuda()
            encoded.append((raw, encode_frame(model, raw, gpu)))
        for config in CALIBRATION_GRID:
            tracker = Tracker(model, config)
            previous = {}
            pair_counts = Counter()
            tally = results[config]
            for i, (raw, cached) in enumerate(encoded, 1):
                _, _, observations, _ = tracker.step(i, raw, cached, False)
                gt_frame = gt.get(first + i - 1, np.empty((0, 5), dtype=np.float32))
                predicted = np.asarray(observations, dtype=np.float32).reshape(-1, 5)
                tally.update(frames=1, gt=len(gt_frame), predicted=len(predicted))
                for row, col in one_to_one(numpy_iou(gt_frame[:, 1:], predicted[:, 1:]), .50):
                    truth, matched = int(gt_frame[row, 0]), int(predicted[col, 0])
                    pair_counts[(truth, matched)] += 1
                    tally["switches_proxy"] += int(truth in previous and previous[truth] != matched)
                    previous[truth] = matched
            tally["idtp_proxy"] += identity_proxy(pair_counts)
        print(condition, "held-out suffix completed", seq, first, last, flush=True)
    results = [dict(parameters=list(config), **tally,
                    matched_idf1_proxy=200 * tally["idtp_proxy"] / (tally["gt"] + tally["predicted"]))
               for config, tally in results.items()]
    selected = sorted(results, key=lambda row: (-row["matched_idf1_proxy"], row["switches_proxy"],
                                                 tuple(row["parameters"])))[0]
    default = next(row for row in results if tuple(row["parameters"]) == DEFAULT_CALIBRATION)
    json_dump(destination / "summary.json", dict(status="COMPLETED", condition=condition, run_id=attempt,
              selected=selected["parameters"], chosen=selected, default=default, candidates=results,
              suffixes=data.calibration, elapsed_seconds=time.monotonic() - began,
              objective="pooled matched-IDF1 proxy after per-frame IoU>=0.50 one-to-one GT matching on four "
                        "train32 suffix rollouts reset at suffix start; tie by fewer proxy switches then tuple order",
              split="held-out train32 suffixes only", dev8_read=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "calibrate"))
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("attempt")
    parser.add_argument("physical", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "calibrate":
        calibrate(args.condition, args.attempt, args.physical)
    else:
        run(args.condition, args.attempt, args.physical, args.smoke)
