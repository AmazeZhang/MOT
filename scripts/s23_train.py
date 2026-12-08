#!/usr/bin/env python3
"""S23 fixed-split multi-seed, component, and temporal-scaling training."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from s22_model import box_iou, numpy_iou
from s22_train import BATCH, FRAME_STRIDE, LR, gts, one_to_one
from s22b_train import BOX_JITTER, FIT_SUFFIX, GAP_KEEP_PROBABILITY, cut_paste, info_nce
from s23_assets import B0, STATIC, POLICY, GRID, RUN, SPEC, json_dump, read, require_gpu, sequence_data, sha256_file
from s23_model import Association, DEFAULT_CALIBRATION, combine_scores, score_parts

WEIGHTS = dict(association=1., contrastive=.5, visibility=.35, separation=.1)
LEARNED = tuple(name for name in POLICY if name not in (B0, STATIC))


def arm_name(condition, seed):
    return f"{condition}_s{seed}"


class TrainSequences:
    def __init__(self, condition, seed):
        self.config = POLICY[condition]
        self.seed = seed
        self.history = self.config['history']
        self.gap = self.config['max_gap']
        source = read(RUN / "source_audit.json")["sequences"]["train"]
        self.data, self.fit, self.calibration = {}, [], {}
        for sequence in sorted(source):
            meta = source[sequence]["image"]
            gt = Path(meta["path"]) / "gt/gt.txt"
            if sha256_file(gt) != meta["gt_sha256"]:
                raise RuntimeError(f"train32 GT changed: {sequence}")
            boxes, offsets, tokens = sequence_data("train", sequence)
            self.data[sequence] = (boxes, offsets, tokens, gts(gt))
            frames = len(offsets) - 1
            held = sequence in sorted(source)[::8]
            end = frames - FIT_SUFFIX if held else frames
            self.fit.extend((sequence, frame) for frame in range(self.gap + 1, end + 1, FRAME_STRIDE)
                            if offsets[frame] > offsets[frame - 1])
            if held:
                self.calibration[sequence] = (end + 1, frames)
        if len(self.calibration) != 4 or not self.fit:
            raise RuntimeError("wrong held-out train32 suffix coverage")

    def sample(self, sequence, frame, epoch):
        boxes, offsets, tokens, annotation = self.data[sequence]
        rng = np.random.default_rng([self.seed, epoch, int(sequence[-4:]), frame])
        # Start with distinct random offsets and independently drop interior history frames.
        ages = rng.choice(np.arange(1, self.gap + 1), self.history, replace=False)
        keep = rng.random(self.history) < GAP_KEEP_PROBABILITY
        if not keep.any():
            keep[rng.integers(self.history)] = True
        times = sorted(frame - ages[keep]) + [frame]
        selections = [np.arange(offsets[i - 1], offsets[i]) for i in times]
        starts = np.r_[0, np.cumsum([len(selection) for selection in selections])].astype(np.int64)
        selected = np.concatenate(selections)
        dets = boxes[selected]
        groups = np.repeat(np.arange(len(times)), np.diff(starts))
        labels = np.full(len(dets), -1, dtype=np.int64)
        target_visibility = np.ones((len(selections[-1]), GRID * GRID), dtype=np.float32)
        centers = (np.arange(GRID, dtype=np.float32) + .5) / GRID
        xx, yy = np.meshgrid(centers, centers)
        tracks = []
        for index, time_index in enumerate(times):
            indices = np.arange(starts[index], starts[index + 1])
            gt = annotation.get(time_index, np.empty((0, 5), dtype=np.float32))
            for i, j in one_to_one(numpy_iou(dets[indices, :4], gt[:, 1:]), .50):
                matched = indices[i]
                labels[matched] = int(gt[j, 0])
                if time_index == frame:
                    x1, y1, x2, y2 = dets[matched, :4]
                    x, y = x1 + (x2 - x1) * xx, y1 + (y2 - y1) * yy
                    front = gt[gt[:, 4] > gt[j, 4]]
                    blocked = ((x[..., None] >= front[:, 1]) & (x[..., None] < front[:, 3])
                               & (y[..., None] >= front[:, 2]) & (y[..., None] < front[:, 4])).any(-1)
                    target_visibility[i] = (~blocked).reshape(-1)
            if time_index == frame:
                break
            previous = [history[-1][0] for history in tracks]
            matched = one_to_one(numpy_iou(dets[indices, :4], dets[previous, :4]), .25)
            claimed = set()
            for i, j in matched:
                tracks[j].append((indices[i], time_index))
                claimed.add(i)
            tracks.extend([(i, time_index)] for j, i in enumerate(indices) if j not in claimed)
        indices = np.zeros((len(tracks), self.history), dtype=np.int64)
        deltas = np.zeros((len(tracks), self.history), dtype=np.float32)
        valid = np.zeros_like(deltas, dtype=bool)
        last = np.empty(len(tracks), dtype=np.int64)
        predictions = np.empty((len(tracks), 4), dtype=np.float32)
        for i, history in enumerate(tracks):
            last_index, last_time = history[-1]
            last[i] = last_index
            previous_box = dets[last_index, :4]
            size = np.maximum(1, previous_box[2:] - previous_box[:2])
            center = (previous_box[2:] + previous_box[:2]) * .5
            if len(history) > 1:
                older_index, older_time = history[-2]
                older_box = dets[older_index, :4]
                older_center = (older_box[:2] + older_box[2:]) * .5
                drift = (center - older_center) * ((frame - last_time) / (last_time - older_time))
                center += np.clip(drift, -.75 * size, .75 * size)
            center += rng.uniform(-BOX_JITTER, BOX_JITTER, size=2) * size
            size *= 1 + rng.uniform(-BOX_JITTER, BOX_JITTER, size=2)
            predictions[i] = np.r_[center - size * .5, center + size * .5]
            for j, (old_index, old_time) in enumerate(history[-self.history:]):
                indices[i, j], deltas[i, j], valid[i, j] = old_index, frame - old_time, True
        q = labels[starts[-2]:]
        positives = (q[:, None] == labels[last][None, :]) & (q[:, None] >= 0)
        return dict(tokens=np.array(tokens[selected], copy=True), dets=dets, groups=groups, ids=indices,
                    ages=deltas, valid=valid, predictions=predictions, visibility=target_visibility,
                    start=starts[-2], labels=q, positives=positives, sampled_gaps=tuple(map(int, ages[keep])))


def objective(model, sample, generator):
    ex = {key: torch.from_numpy(value).cuda() if isinstance(value, np.ndarray) else value
          for key, value in sample.items()}
    boxes = ex["dets"][:, :4]
    feature, logits = model.encode(ex["tokens"], boxes, ex["groups"])
    quality = model.quality(logits)
    query = slice(ex["start"], None)
    indices = ex["ids"]
    memory = model.combine(feature[indices], ex["valid"], ex["ages"], quality[indices])
    zero = feature.sum() * 0
    losses = dict.fromkeys(WEIGHTS, zero)
    positives = ex["positives"]
    if len(memory) and len(boxes[query]):
        ages = torch.where(ex["valid"], ex["ages"], 100).amin(1)
        parts = score_parts(model, feature[query], memory, boxes[query], ex["predictions"],
                            ex["dets"][query, 4], quality[query], ages)
        score = combine_scores(*parts, DEFAULT_CALIBRATION[0])
        losses["association"] = F.binary_cross_entropy_with_logits(8 * (score - .43), positives.float())
        if positives.any():
            similarity = feature[query] @ memory.T / .12
            losses["contrastive"] = .5 * (info_nce(similarity, positives) + info_nce(similarity.T, positives.T))
    supervised = ex["labels"] >= 0
    if model.learn_visibility and supervised.any():
        losses["visibility"] = F.binary_cross_entropy_with_logits(logits[query][supervised],
                                                                 ex["visibility"][supervised])
        if model.spatial_mask:
            overlap = box_iou(boxes[query], boxes[query])
            overlap.fill_diagonal_(0)
            same = ex["labels"][:, None] == ex["labels"][None, :]
            hard = ~same & supervised[:, None] & supervised[None, :] & (overlap >= .30)
            if hard.any():
                losses["separation"] = F.relu((feature[query] @ feature[query].T)[hard] - .30).mean()
        augmented, partial, mask, _, ids = cut_paste(ex["tokens"][query], boxes[query], ex["visibility"],
                                                    ex["labels"], generator)
        if ids:
            _, synthetic = model.encode(augmented, partial, ex["groups"][query])
            losses["visibility"] = .5 * (losses["visibility"]
                                         + F.binary_cross_entropy_with_logits(synthetic[ids], mask[ids]))
    return sum(WEIGHTS[key] * value for key, value in losses.items()), losses


def training_size(condition, data):
    config = POLICY[condition]
    batch = config.get("batch", BATCH)
    return config["epochs"], batch, math.ceil(len(data.fit) / batch) * config["epochs"]


def train(condition, seed, attempt, physical, smoke):
    require_gpu(physical)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if seed not in POLICY[condition]["seeds"]:
        raise RuntimeError("seed outside the frozen condition matrix")
    data = TrainSequences(condition, seed)
    if not smoke:
        row = read(RUN / "runtime_lock.json")["training"][arm_name(condition, seed)]
        if (row["run_id"], row["physical_gpu"]) != (attempt, physical):
            raise RuntimeError("worker differs from locked training attempt")
    epochs, batch_size, steps = training_size(condition, data)
    if smoke:
        epochs, steps = 1, smoke
    model = Association(condition).cuda().train()
    config = POLICY[condition]
    rate = config.get("lr", LR)
    floor = config.get("min_lr_ratio", .1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    destination = RUN / "train" / attempt
    destination.mkdir(parents=True)
    began = time.monotonic()
    order = list(data.fit)
    generator = random.Random(seed + 19)
    step = samples = 0
    gaps = dict.fromkeys(range(1, data.gap + 1), 0)
    epoch_totals = {}
    with (destination / "steps.jsonl").open("x", buffering=1) as stream:
        for epoch in range(1, epochs + 1):
            random.Random(seed + epoch).shuffle(order)
            start_step = step
            totals = dict.fromkeys(("loss", "grad_norm", *WEIGHTS), 0.)
            for first in range(0, len(order), batch_size):
                batch = order[first:first + batch_size]
                optimizer.zero_grad(set_to_none=True)
                parts = []
                for seq, frame in batch:
                    example = data.sample(seq, frame, epoch)
                    for gap in example["sampled_gaps"]:
                        gaps[gap] += 1
                    loss, pieces = objective(model, example, generator)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError("nonfinite training loss")
                    (loss / len(batch)).backward()
                    parts.append(dict(loss=float(loss.detach()), **{k: float(v.detach()) for k, v in pieces.items()}))
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True))
                optimizer.step()
                step += 1
                samples += len(batch)
                lr = rate * (floor + (1. - floor) * .5 * (1. + math.cos(math.pi * step / steps)))
                optimizer.param_groups[0]["lr"] = lr
                row = dict(epoch=epoch, step=step, samples=samples, lr=lr, grad_norm=grad,
                           elapsed=time.monotonic() - began,
                           **{key: sum(item[key] for item in parts) / len(parts) for key in parts[0]})
                for key in totals:
                    totals[key] += row[key]
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if step % 100 == 0:
                    print(arm_name(condition, seed), row, flush=True)
                if smoke and step == steps:
                    break
            epoch_totals[epoch] = dict(steps=step - start_step, end_step=step, samples=samples,
                                      elapsed_seconds=time.monotonic() - began, lr_end=lr,
                                      **{key: value / (step - start_step) for key, value in totals.items()})
    if step != steps or not all(gaps.values()):
        raise RuntimeError("optimizer-step or variable-gap coverage differs")
    out = dict(status="COMPLETED", condition=condition, seed=seed, epochs=epochs, steps=step, samples=samples,
               parameters=sum(p.numel() for p in model.parameters()), fit_items_per_epoch=len(data.fit),
               max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, gap_counts=gaps,
               epoch_totals=epoch_totals, elapsed_seconds=time.monotonic() - began)
    if not smoke:
        path = destination / "final.pt"
        model.cpu()
        torch.save(model.state_dict(), path)
        reloaded = Association(condition)
        reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        if any(not torch.equal(value, reloaded.state_dict()[key]) for key, value in model.state_dict().items()):
            raise RuntimeError("fixed final checkpoint CPU reload differs")
        out.update(checkpoint=str(path), checkpoint_sha256=sha256_file(path), cpu_reload_difference=0.)
    json_dump(destination / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=LEARNED)
    parser.add_argument("seed", type=int)
    parser.add_argument("attempt")
    parser.add_argument("physical", type=int)
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    train(args.condition, args.seed, args.attempt, args.physical, args.smoke)
