#!/usr/bin/env python3
"""Train the S22b association heads with causal jittered detector histories."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from s22_model import HISTORY, box_centers, box_iou, box_sizes, numpy_iou
from s22_train import BATCH, EPOCHS, FRAME_STRIDE, LR, gts, one_to_one
from s22b_assets import CONDITIONS, GRID, RUN, SPEC, json_dump, read, require_gpu, sequence_data, sha256_file
from s22b_model import (
    DEFAULT_CALIBRATION, SHIFT_OVERLAP, VisibilityAssociation, combine_scores, gated_boxes,
    score_parts,
)

SEED = SPEC["model_and_training_policy"]["seed"]
MAX_GAP = 12
FIT_SUFFIX = 128
GAP_KEEP_PROBABILITY = .75
BOX_JITTER = .04
WEIGHTS = dict(association=1.0, contrastive=.5, visibility=.35, shift=.5, shift_null=.25, separation=.1)


class TrainSequences:
    def __init__(self):
        source = read(RUN / "source_audit.json")["sequences"]["train"]
        self.data, self.fit, self.calibration = {}, [], {}
        for sequence in sorted(source):
            meta = source[sequence]["image"]
            gt = Path(meta["path"]) / "gt/gt.txt"
            if sha256_file(gt) != meta["gt_sha256"]:
                raise RuntimeError(f"train32 GT changed: {sequence}")
            boxes, offsets, tokens = sequence_data(sequence)
            self.data[sequence] = (boxes, offsets, tokens, gts(gt))
            frames = len(offsets) - 1
            held = sequence in sorted(source)[::8]
            end = frames - FIT_SUFFIX if held else frames
            self.fit.extend((sequence, frame) for frame in range(MAX_GAP + 1, end + 1, FRAME_STRIDE)
                            if offsets[frame] > offsets[frame - 1])
            if held:
                self.calibration[sequence] = (end + 1, frames)
        if len(self.calibration) != 4 or not self.fit:
            raise RuntimeError("wrong held-out train32 suffix coverage")

    def sample(self, sequence, frame, epoch):
        boxes, offsets, tokens, annotation = self.data[sequence]
        rng = np.random.default_rng([SEED, epoch, int(sequence[-4:]), frame])
        # Start with distinct random offsets and independently drop interior history frames.
        ages = rng.choice(np.arange(1, MAX_GAP + 1), HISTORY, replace=False)
        keep = rng.random(HISTORY) < GAP_KEEP_PROBABILITY
        if not keep.any():
            keep[rng.integers(HISTORY)] = True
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
        indices = np.zeros((len(tracks), HISTORY), dtype=np.int64)
        deltas = np.zeros((len(tracks), HISTORY), dtype=np.float32)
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
            for j, (old_index, old_time) in enumerate(history[-HISTORY:]):
                indices[i, j], deltas[i, j], valid[i, j] = old_index, frame - old_time, True
        q = labels[starts[-2]:]
        positives = (q[:, None] == labels[last][None, :]) & (q[:, None] >= 0)
        return dict(tokens=np.array(tokens[selected], copy=True), dets=dets, groups=groups, ids=indices,
                    ages=deltas, valid=valid, predictions=predictions, visibility=target_visibility,
                    start=starts[-2], labels=q, positives=positives, sampled_gaps=tuple(map(int, ages[keep])))


def cut_paste(tokens, boxes, mask, labels, generator):
    """Paste a border patch copied from another labeled person in the current frame."""
    count = len(tokens)
    source = tokens.reshape(count, GRID, GRID, -1)
    augmented = source.clone()
    target = mask.reshape(count, GRID, GRID).clone()
    partial = boxes.clone()
    shifts = boxes.new_zeros((count, 2))
    labeled = labels.tolist()
    candidates = [i for i, identity in enumerate(labeled) if identity >= 0]
    ids = []
    for index in generator.sample(candidates, min(len(candidates), 4)):
        neighbors = [j for j in candidates if labeled[index] != labeled[j]]
        if not neighbors:
            continue
        neighbor = generator.choice(neighbors)
        axis, side = generator.randrange(2), generator.randrange(2)
        width = generator.choice((1, 2))
        # x/y in boxes correspond to column/row in token space.
        destination = slice(0, width) if side == 0 else slice(GRID - width, GRID)
        origin = generator.randrange(GRID - width + 1)
        origin = slice(origin, origin + width)
        if axis == 0:
            augmented[index, :, destination] = source[neighbor, :, origin]
            target[index, :, destination] = 0
        else:
            augmented[index, destination, :] = source[neighbor, origin, :]
            target[index, destination, :] = 0
        extent = box_sizes(boxes[index])[axis]
        partial[index, axis + 2 * side] += (1 if side == 0 else -1) * extent * width / GRID
        shifts[index] = (box_centers(boxes[index]) - box_centers(partial[index])) / box_sizes(partial[index])
        ids.append(index)
    return augmented.flatten(1, 2), partial, target.flatten(1), shifts, ids


def info_nce(similarity, labels):
    valid = labels.any(1)
    selected = similarity[valid]
    positives = selected.masked_fill(~labels[valid], -torch.inf)
    return (selected.logsumexp(1) - positives.logsumexp(1)).mean()


def objective(model, sample, generator):
    ex = {key: torch.from_numpy(value).cuda() if isinstance(value, np.ndarray) else value
          for key, value in sample.items()}
    boxes = ex["dets"][:, :4]
    feature, vis, shifts = model.encode(ex["tokens"], boxes, ex["groups"])
    visibility = vis.sigmoid() if model.has_mask else torch.ones_like(vis)
    quality = visibility.mean(1)
    q = slice(ex["start"], None)
    info = ex["ids"]
    memory = model.combine(feature[info], ex["valid"], ex["ages"], quality[info])
    zero = feature.sum() * 0
    losses = dict.fromkeys(WEIGHTS, zero)
    query_boxes = boxes[q]
    if model.has_shift:
        query_boxes, _ = gated_boxes(query_boxes, shifts[q], quality[q])
    positives = ex["positives"]
    if len(memory) and len(query_boxes):
        age = torch.where(ex["valid"], ex["ages"], 100).amin(1)
        parts = score_parts(model, feature[q], memory, query_boxes, ex["predictions"], ex["dets"][q, 4], quality[q], age)
        score = combine_scores(*parts, DEFAULT_CALIBRATION[0])
        # Scale binary log odds around the fixed training center; the tracker uses the raw score.
        losses["association"] = F.binary_cross_entropy_with_logits(8 * (score - .43), positives.float())
        if positives.any():
            similarity = feature[q] @ memory.T / .12
            losses["contrastive"] = .5 * (info_nce(similarity, positives) + info_nce(similarity.T, positives.T))
    supervised = ex["labels"] >= 0
    if model.has_mask and supervised.any():
        losses["visibility"] = F.binary_cross_entropy_with_logits(vis[q][supervised], ex["visibility"][supervised])
        overlap = box_iou(boxes[q], boxes[q])
        overlap.fill_diagonal_(0)
        disjoint = (ex["labels"][:, None] != ex["labels"][None, :]) & supervised[:, None] & supervised[None, :]
        hard = disjoint & (overlap >= .30)
        if hard.any():
            losses["separation"] = F.relu((feature[q] @ feature[q].T)[hard] - .30).mean()
        if model.has_shift:
            clear = supervised & (overlap.amax(1) < SHIFT_OVERLAP) & (ex["visibility"].mean(1) >= .95)
            if clear.any():
                losses["shift_null"] = shifts[q][clear].square().sum(1).mean()
        augmented, partial, mask, target, ids = cut_paste(ex["tokens"][q], boxes[q], ex["visibility"], ex["labels"], generator)
        if ids:
            _, synthetic_vis, synthetic_shift = model.encode(augmented, partial, ex["groups"][q])
            losses["visibility"] = .5 * (losses["visibility"]
                                         + F.binary_cross_entropy_with_logits(synthetic_vis[ids], mask[ids]))
            if model.has_shift:
                losses["shift"] = F.smooth_l1_loss(synthetic_shift[ids], target[ids], beta=.05)
    return sum(WEIGHTS[key] * value for key, value in losses.items()), losses


def train(condition, run_id, physical, smoke):
    require_gpu(physical)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    target = RUN / "train" / run_id
    target.mkdir(parents=True)
    data = TrainSequences()
    model = VisibilityAssociation(condition).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    epochs = 1 if smoke else EPOCHS
    steps = smoke or math.ceil(len(data.fit) / BATCH) * epochs
    if not smoke:
        planned = read(RUN / "runtime_lock.json")["training"][condition]
        if planned["run_id"] != run_id or planned["optimizer_steps"] != steps:
            raise RuntimeError("optimizer schedule differs from runtime lock")
    started = time.monotonic()
    order = list(data.fit)
    generator = random.Random(SEED + 19)
    step = samples = 0
    gaps = dict.fromkeys(range(1, MAX_GAP + 1), 0)
    with (target / "steps.jsonl").open("x", buffering=1) as log:
        for epoch in range(1, epochs + 1):
            random.Random(SEED + epoch).shuffle(order)
            for first in range(0, len(order), BATCH):
                batch = order[first:first + BATCH]
                optimizer.zero_grad(set_to_none=True)
                records = []
                for seq, frame in batch:
                    example = data.sample(seq, frame, epoch)
                    for gap in example["sampled_gaps"]:
                        gaps[gap] += 1
                    total, parts = objective(model, example, generator)
                    if not torch.isfinite(total).item():
                        raise RuntimeError("nonfinite loss")
                    (total / len(batch)).backward()
                    records.append(dict(loss=float(total.detach()), **{k: float(v.detach()) for k, v in parts.items()}))
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True))
                optimizer.step()
                step += 1
                samples += len(batch)
                lr = LR * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / steps)))
                optimizer.param_groups[0]["lr"] = lr
                row = dict(epoch=epoch, step=step, samples=samples, lr=lr, grad_norm=grad,
                           elapsed=time.monotonic() - started,
                           **{key: sum(x[key] for x in records) / len(batch) for key in records[0]})
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if step % 100 == 0:
                    print(condition, row, flush=True)
                if smoke and step == steps:
                    break
    if step != steps or not all(gaps.values()):
        raise RuntimeError("optimizer steps or 1..12 gap coverage did not match")
    result = dict(status="COMPLETED", epochs=epochs, steps=step, samples=samples, seed=SEED,
                  elapsed_seconds=time.monotonic() - started, max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  parameters=sum(p.numel() for p in model.parameters()), fit_items_per_epoch=len(data.fit), gap_counts=gaps)
    if not smoke:
        final = target / "final.pt"
        model.cpu()
        torch.save(model.state_dict(), final)
        reloaded = VisibilityAssociation(condition)
        reloaded.load_state_dict(torch.load(final, map_location="cpu", weights_only=True), strict=True)
        if any(not torch.equal(value, reloaded.state_dict()[key]) for key, value in model.state_dict().items()):
            raise RuntimeError("final checkpoint does not reload exactly on CPU")
        result.update(checkpoint=str(final), checkpoint_sha256=sha256_file(final), cpu_reload_difference=0)
    json_dump(target / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("condition", choices=CONDITIONS[1:])
    p.add_argument("run_id")
    p.add_argument("physical", type=int)
    p.add_argument("--smoke", type=int, default=0)
    args = p.parse_args()
    train(args.condition, args.run_id, args.physical, args.smoke)
