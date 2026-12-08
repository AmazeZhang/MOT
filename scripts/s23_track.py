#!/usr/bin/env python3
"""S23 online tracking, immutable checkpoint reuse and train-only grid calibration."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from s22_model import numpy_iou
from s22b_model import combine_scores, score_parts, similarity
from s22b_track import CALIBRATION_GRID, DEFAULT_CALIBRATION, identity_proxy, match_passes
from s22_track import TrackState as S22TrackState, Tracker as S22Tracker, prefix_rows
from s22_train import one_to_one
from s23_assets import B0, B1, B2, GRID, POLICY, RUN, STATIC, json_dump, read, require_gpu, sequence_data, sha256_file
from s23_model import Association
from s23_train import TrainSequences, arm_name
import run_s20

INFERENCE = dict(
    high_detector_threshold=.60, low_detector_threshold=.10, low_det_can_birth=False,
    high_iou_threshold=.05, high_center_limit=1.25, low_iou_threshold=.30, min_hits=3,
    alpha_res=.15, no_shift_all_arms=True, calibration_grid=[list(row) for row in CALIBRATION_GRID],
    default_calibration=list(DEFAULT_CALIBRATION), checkpoint="fixed final epoch",
    cutoff_selection="train32 suffix matched-IDF1, then fewer proxy switches and tuple order",
    native_b0=dict(det_thresh=.60, iou_threshold=.30, delta_t=3, inertia=.20, use_byte=True),
)


class TrackState(S22TrackState):
    def __init__(self, det, feature, quality, frame, kalman, history_size):
        self.history_size = history_size
        super().__init__(det, feature, quality, frame, kalman)

    def append(self, feature, quality, frame):
        self.record.append((feature, quality, frame))
        self.record = self.record[-self.history_size:]


class Tracker(S22Tracker):
    def __init__(self, model, calibration):
        super().__init__(model, calibration[0])
        self.calibration = calibration
        self.history_size = 4 if model is None else model.history_size
        self.max_age = 30 if model is None else model.max_age

    def prediction(self, frame):
        retained, predicted = [], []
        for track in self.entries:
            if frame - track.last <= self.max_age:
                box = track.native.predict().reshape(-1)[:4]
                if np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
                    retained.append(track)
                    predicted.append(box)
        self.entries = retained
        return np.asarray(predicted, dtype=np.float32).reshape(-1, 4)

    def temporal_representation(self, state, frame, device):
        if self.model is None or self.history_size == 4:
            return super().temporal_representation(state, frame, device)
        anchors = torch.stack([track.anchor for track in state])
        rep = anchors.new_zeros((len(state), self.history_size, anchors.shape[-1]))
        quality = anchors.new_zeros((len(state), self.history_size))
        valid = torch.zeros((len(state), self.history_size), device=device, dtype=torch.bool)
        ages = anchors.new_zeros((len(state), self.history_size))
        for i, track in enumerate(state):
            for j, (feature, score, observed_at) in enumerate(track.record):
                if observed_at >= frame:
                    raise RuntimeError("temporal history accessed a nonprior frame")
                rep[i, j], quality[i, j], ages[i, j], valid[i, j] = feature, score, frame - observed_at, True
        memory = self.model.combine(rep, valid, ages, quality)
        return F.normalize(.70 * memory + .30 * anchors, dim=-1)

    def step(self, frame, raw, encoded, collect):
        predicted = self.prediction(frame)
        boxes, feature, quality = encoded
        count = len(self.entries)
        geometry = distance = scores = np.zeros((len(raw), count), dtype=np.float32)
        if count and len(raw):
            device = feature.device
            temporal = self.temporal_representation(self.entries, frame, device)
            pred = torch.as_tensor(predicted, device=device)
            if self.model is None:
                geo, cosine = similarity(feature, temporal, boxes, pred)
                parts = geo, cosine, 0
            else:
                age = torch.tensor([frame - track.last for track in self.entries], device=device)
                confidence = torch.as_tensor(raw[:, 4], device=device)
                parts = score_parts(self.model, feature, temporal, boxes, pred, confidence, quality, age)
            scores = combine_scores(*parts, self.calibration[0]).cpu().numpy()
            geometry = parts[0].cpu().numpy()
            scale = np.maximum(1, predicted[:, 2:] - predicted[:, :2])
            center = ((raw[:, :2] + raw[:, 2:4])[:, None] - (predicted[:, :2] + predicted[:, 2:])[None]) * .5
            distance = np.linalg.norm(center / scale[None], axis=-1)
        high, unmatched, candidates = match_passes(geometry, distance, scores, raw[:, 4], self.calibration)
        rows, events, observations, output = [], [], [], []
        for i, (j, score, stage) in sorted(candidates.items()):
            track = self.entries[j]
            track.update(raw[i].copy(), feature[i], float(quality[i]), frame,
                         self.model is not None and self.model.quality_memory)
            output.append((i, track))
            if collect:
                events.append([i, track.identity, score, stage])
        for j in unmatched:
            self.entries[j].native.update(None)
        for i in high:
            if i in candidates:
                continue
            track = TrackState(raw[i].copy(), feature[i], float(quality[i]), frame, self.kalman, self.history_size)
            self.entries.append(track)
            output.append((i, track))
            if collect:
                events.append([int(i), track.identity, None, "birth"])
        for i, track in sorted(output):
            if track.total_hits < 3 and frame > 3:
                continue
            x1, y1, x2, y2 = raw[i, :4]
            rows.append(f"{frame},{track.identity},{x1:.9g},{y1:.9g},{x2-x1:.9g},{y2-y1:.9g},1,-1,-1,-1\n")
            observations.append((track.identity, *raw[i, :4]))
        return rows, events, observations


def encode_frame(model, rows, tokens):
    boxes = torch.as_tensor(rows[:, :4], device=tokens.device)
    if model is None:
        return boxes, F.normalize(tokens.float().mean(1), dim=-1), boxes.new_ones(len(rows))
    groups = torch.zeros(len(rows), device=tokens.device, dtype=torch.long)
    feature, logits = model.encode(tokens, boxes, groups)
    return boxes, feature, model.quality(logits)


def inputs(condition, seed, smoke):
    if condition == B0:
        return None, None, None
    if condition == STATIC:
        return None, tuple(POLICY[STATIC]["calibrated_tuple"]), None
    model = Association(condition).cuda().eval()
    lock = None if smoke else read(RUN / "runtime_lock.json")
    inherited = condition in (B1, B2) and seed == 13
    if inherited:
        info = read(RUN / "source_audit.json")["seed13"][condition]
        calibration, digest = info["calibration"], info["sha256"]
        path = Path(info["checkpoint"])
    elif smoke:
        return model, DEFAULT_CALIBRATION, None
    else:
        key = arm_name(condition, seed)
        step = read(RUN / "train" / lock["training"][key]["run_id"] / "summary.json")
        path, digest = Path(step["checkpoint"]), step["checkpoint_sha256"]
        calibration = None
    if sha256_file(path) != digest:
        raise RuntimeError(f"final or inherited checkpoint changed: {path}")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model, None if calibration is None else tuple(calibration), digest


def native_rollout(boxes, offsets, meta):
    import sys
    sys.path.insert(0, str(run_s20.UPSTREAM))
    from trackers.ocsort_tracker.ocsort import OCSort

    shape = (meta["height"], meta["width"])
    tracker = OCSort(**INFERENCE["native_b0"])
    rows = []
    for f, (start, stop) in enumerate(zip(offsets, offsets[1:]), 1):
        raw = None if start == stop else boxes[start:stop].copy()
        active = tracker.update(raw, shape, shape)
        for x1, y1, x2, y2, identity in active:
            if x2 > x1 and y2 > y1:
                rows.append(f"{f},{int(identity)},{float(x1)},{float(y1)},{float(x2-x1)},{float(y2-y1)},1,-1,-1,-1\n")
    return rows, []


@torch.inference_mode()
def rollout(condition, model, calibration, boxes, offsets, tokens, meta, collect=False):
    if condition == B0:
        return native_rollout(boxes, offsets, meta)
    tracker = Tracker(model, calibration)
    output, log = [], []
    for frame, (start, stop) in enumerate(zip(offsets, offsets[1:]), 1):
        raw = boxes[start:stop]
        features = torch.from_numpy(np.array(tokens[start:stop], copy=True)).cuda()
        rows, events, _ = tracker.step(frame, raw, encode_frame(model, raw, features), collect)
        output.extend(rows)
        if collect:
            log.append(dict(frame=frame, associations=events))
    return output, log


def code_prefix(condition, model, calibration, boxes, offsets, tokens, meta, original):
    if len(offsets) <= 201:
        raise RuntimeError("requested prefix has no suffix to remove")
    stop = offsets[200]
    token_prefix = None if condition == B0 else tokens[:stop].copy()
    test, _ = rollout(condition, model, calibration, boxes[:stop].copy(), offsets[:201].copy(), token_prefix, meta)
    expected = prefix_rows(original)
    if test != expected:
        raise RuntimeError("physically truncated input changed 1..200 output trajectories")
    return dict(frames=200, rows=len(test), suffix_removed_frames=len(offsets) - 201,
                sha256=hashlib.sha256("".join(test).encode()).hexdigest())


def run(condition, seed, scope, attempt, physical):
    if condition == B0:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or physical != -1:
            raise RuntimeError("native rollout runs CPU only")
        torch.set_num_threads(2)
    else:
        require_gpu(physical)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    smoke = scope == "smoke"
    key = arm_name(condition, seed)
    all_scopes = read(RUN / "source_audit.json")["sequences"]
    model, calibration, checkpoint = inputs(condition, seed, smoke)
    if smoke:
        selected = (("train", "dancetrack0001"), ("dev", min(all_scopes["dev"])), ("val", min(all_scopes["val"])))
    else:
        locked = read(RUN / "runtime_lock.json")
        if locked["inference"] != INFERENCE:
            raise RuntimeError("rollout configuration differs from pre-evaluation lock")
        if scope not in ("dev", "val") or key not in locked["evaluation"][scope]:
            raise RuntimeError("policy outside locked rollout matrix")
        row = locked["evaluation"][scope][key]
        if row["run_id"] != attempt:
            raise RuntimeError("immutable rollout attempt differs")
        if row["conditional"] and read(RUN / "stage_c_gate.json")["long_status"] != "LONG_PROMOTED_TO_VAL25":
            raise RuntimeError("LONG arms require a passing Stage C val promotion gate")
        if model is not None and calibration is None:
            path = RUN / "calibration" / locked["calibration"][key]["run_id"] / "summary.json"
            record = read(path)
            calibration = tuple(record["selected"])
            if record["condition"] != condition or record["seed"] != seed or calibration not in CALIBRATION_GRID:
                raise RuntimeError("calibration differs from the frozen train32 result")
        selected = tuple((scope, seq) for seq in sorted(all_scopes[scope]))
    trace = RUN / ("prefix_smoke" if smoke else "rollouts") / attempt
    trace.mkdir(parents=True)
    if not smoke:
        out = RUN / "trackers" / scope / key
        out.mkdir(parents=True)
    start = time.monotonic()
    entries = {}
    for split, seq in selected:
        meta = all_scopes[split][seq]
        meta = meta if split == "val" else meta["image"]
        boxes, offsets, tokens = sequence_data(split, seq)
        lines, events = rollout(condition, model, calibration, boxes, offsets, tokens, meta, not smoke)
        prefix = None
        if smoke or seq == selected[0][1]:
            prefix = code_prefix(condition, model, calibration, boxes, offsets, tokens, meta, lines)
        info = dict(frames=len(offsets) - 1, split=split, gt_read=False, prefix=prefix, track_rows=len(lines))
        if not smoke:
            output = out / f"{seq}.txt"
            output.write_text("".join(lines))
            info["output_sha256"] = sha256_file(output)
            if events:
                with (trace / f"{seq}.jsonl").open("x") as stream:
                    for item in events:
                        stream.write(json.dumps(item, allow_nan=False) + "\n")
        entries[seq] = info
        print(key, split, seq, info, flush=True)
    json_dump(trace / "summary.json", dict(status="COMPLETED", scope=scope, condition=condition, seed=seed,
              run_id=attempt, physical_gpu=physical, checkpoint_sha256=checkpoint, calibration=calibration,
              sequence_results=entries, gt_read=False, elapsed_seconds=time.monotonic() - start))


@torch.inference_mode()
def calibrate(condition, seed, attempt, physical):
    require_gpu(physical)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = read(RUN / "runtime_lock.json")
    key = arm_name(condition, seed)
    if lock["calibration"][key]["run_id"] != attempt or lock["inference"] != INFERENCE:
        raise RuntimeError("calibration does not match runtime lock")
    model, _, _ = inputs(condition, seed, False)
    data = TrainSequences(condition, seed)
    directory = RUN / "calibration" / attempt
    directory.mkdir(parents=True)
    grid = {config: Counter() for config in CALIBRATION_GRID}
    began = time.monotonic()
    for seq, (first, last) in data.calibration.items():
        boxes, offsets, tokens, gt = data.data[seq]
        encoded = []
        for frame in range(first, last + 1):
            start, stop = offsets[frame - 1:frame + 1]
            gpu = torch.from_numpy(np.array(tokens[start:stop], copy=True)).cuda()
            rows = boxes[start:stop]
            encoded.append((rows, encode_frame(model, rows, gpu)))
        for config, tally in grid.items():
            tracker = Tracker(model, config)
            recent = {}
            pairs = Counter()
            for i, (rows, features) in enumerate(encoded, 1):
                _, _, observations = tracker.step(i, rows, features, False)
                truth = gt.get(first + i - 1, np.empty((0, 5), dtype=np.float32))
                pred = np.asarray(observations, dtype=np.float32).reshape(-1, 5)
                tally.update(frames=1, gt=len(truth), predicted=len(pred))
                for a, b in one_to_one(numpy_iou(truth[:, 1:], pred[:, 1:]), .50):
                    label, estimate = int(truth[a, 0]), int(pred[b, 0])
                    pairs[(label, estimate)] += 1
                    tally["switches_proxy"] += int(label in recent and recent[label] != estimate)
                    recent[label] = estimate
            tally["idtp_proxy"] += identity_proxy(pairs)
        print(key, seq, first, last, flush=True)
    results = [dict(parameters=list(config), **dict(switches_proxy=tally["switches_proxy"], frames=tally["frames"],
                    gt=tally["gt"], predicted=tally["predicted"], idtp_proxy=tally["idtp_proxy"]),
                    matched_idf1_proxy=200 * tally["idtp_proxy"] / (tally["gt"] + tally["predicted"]))
               for config, tally in grid.items()]
    chosen = min(results, key=lambda row: (-row["matched_idf1_proxy"], row["switches_proxy"], tuple(row["parameters"])))
    json_dump(directory / "summary.json", dict(status="COMPLETED", condition=condition, seed=seed, run_id=attempt,
              selected=chosen["parameters"], chosen=chosen, candidates=results, suffixes=data.calibration,
              max_age=model.max_age, history=model.history_size, scope="association-fit held-out train32 only",
              official_mot_metric=False, dev_or_val_read=False, elapsed_seconds=time.monotonic() - began))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "calibrate"))
    parser.add_argument("condition", choices=(B0, STATIC, *(name for name in POLICY if name not in (B0, STATIC))))
    parser.add_argument("seed", type=int)
    parser.add_argument("scope", choices=("smoke", "dev", "val", "train"))
    parser.add_argument("attempt")
    parser.add_argument("physical", type=int)
    args = parser.parse_args()
    if args.action == "run":
        run(args.condition, args.seed, args.scope, args.attempt, args.physical)
    else:
        if args.scope != "train":
            raise RuntimeError("only train32 suffixes can be calibrated")
        calibrate(args.condition, args.seed, args.attempt, args.physical)
