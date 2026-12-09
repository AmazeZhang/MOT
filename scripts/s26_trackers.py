#!/usr/bin/env python3
"""Unified S26 Stage C trainers, calibration, val25 rollouts, and GPU1 profiling."""

import argparse
from collections import Counter, deque
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import sys
import time

sys.modules["av"] = None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from s22_model import GRID, NEIGHBORS, box_centers, box_iou, box_sizes, numpy_iou
from s22_train import BATCH, FRAME_STRIDE, LR, gts, one_to_one
from s22b_model import DEFAULT_CALIBRATION, ALPHA, combine_scores, score_parts
from s22b_train import BOX_JITTER, FIT_SUFFIX, GAP_KEEP_PROBABILITY, cut_paste, info_nce
from s23_track import Tracker as S23Tracker, encode_frame as s23_encode_frame, native_rollout
from s24_track import HIGH, LOW, WEIGHTS, PolicyTracker
from s25_association import ARMS as MOTIP_ARMS, FEATURE as MOTIP_DIM, SLOTS, Association as MotipCore, Online as MotipOnline, labels_for, mot_row

from s26_assets import DATA, FEATURE_DIM, ROOT, RUN, SPEC, read, sha, visual_model, write
from s26_detector import CACHE_CONF, StageBDetector, device_for, feature_folder, final_checkpoint, finite_all, seeds
from s26_guard import GPU, parallel
from s26_vit import VIT_DIM, vit_folder


# Exact 7 S26 arms matching protocol names.
B0 = "B0_OCSORT_USEBYTE"
B1_PAFPN = "B1_PAFPN_RT"
B2_PAFPN = "B2_PAFPN_RT"
MOTIP_BASE = "YOLOX_MOTIP_BASE"
MOTIP_OUR = "YOLOX_VDA_MOTIP_OUR"
B1_VIT = "B1_VIT_T40"
B2_VIT = "B2_VIT_T40"

PAIR_ARMS = (B1_PAFPN, B2_PAFPN, B1_VIT, B2_VIT)
MOTIP_MAP = {MOTIP_BASE: "E2E_BASE", MOTIP_OUR: "E2E_OUR"}
MOTIP_REV = {"E2E_BASE": MOTIP_BASE, "E2E_OUR": MOTIP_OUR}
ALL_LEARNED = (B1_PAFPN, B2_PAFPN, MOTIP_BASE, MOTIP_OUR, B1_VIT, B2_VIT)
ALL_ARMS = (B0, *ALL_LEARNED)

SEED = int(SPEC["model_and_training_policy"]["seed"])
WIDTH = 128
HISTORY = 4
MAX_GAP = 12
MAX_AGE = 30
PAIR_EPOCHS = 6
PAIR_WEIGHTS = dict(association=1.0, contrastive=0.5, visibility=0.35, separation=0.1)
CALIBRATION_GRID = tuple(t for t in product(WEIGHTS, HIGH, LOW) if t[2] <= t[1])

MOTIP_OFFSETS = (-8, -4, -2, -1)
MOTIP_STRIDE = 6
MOTIP_EPOCHS = 12
MOTIP_CAL_GRID = (0.10, 0.20, 0.30, 0.40, 0.50)
MOTIP_LOSS = dict(identity=1.0, visibility=0.35, separation=0.1)
EMPTY_GT = np.empty((0, 5), dtype=np.float32)


class TemporalAssociation(nn.Module):
    """Parameterized B1/B2 spatial+temporal association head matching S23/S24 (dim=256 PAFPN or 768 ViT)."""

    def __init__(self, dim, has_mask):
        super().__init__()
        self.dim = dim
        self.width = WIDTH
        self.history_size = HISTORY
        self.max_gap = MAX_GAP
        self.max_age = MAX_AGE
        self.spatial_mask = has_mask
        self.quality_memory = has_mask
        self.learn_visibility = has_mask
        self.has_mask = has_mask
        self.has_shift = False

        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, WIDTH))
        self.position = nn.Parameter(torch.empty(GRID * GRID, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        self.context_geometry = nn.Sequential(nn.Linear(4, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.spatial_attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.spatial_norm = nn.LayerNorm(WIDTH)
        self.spatial_mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.output_norm = nn.LayerNorm(WIDTH)
        self.time_embedding = nn.Sequential(nn.Linear(2, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.temporal = nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, dropout=0.0, batch_first=True, norm_first=True)
        self.pair = nn.Sequential(nn.Linear(WIDTH + 8, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        if has_mask:
            self.visibility = nn.Linear(WIDTH, 1)

    def encode(self, tokens, boxes, group):
        count = len(tokens)
        if count == 0:
            return tokens.new_empty((0, WIDTH)), tokens.new_empty((0, GRID * GRID)), tokens.new_empty((0, 2))
        projected = self.project(tokens.float()) + self.position
        image = projected.reshape(count, GRID, GRID, WIDTH).permute(0, 3, 1, 2)
        quadrants = F.adaptive_avg_pool2d(image, (2, 2)).flatten(2).transpose(1, 2)
        local = boxes.new_tensor([[-0.25, -0.25, 0.5, 0.5], [-0.25, 0.25, 0.5, 0.5], [0.25, -0.25, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]])
        own = quadrants + self.context_geometry(local)[None]
        keys, pad = own, None
        if self.has_mask:
            centers, sizes = box_centers(boxes), box_sizes(boxes)
            scores = box_iou(boxes, boxes)
            compatible = group[:, None] == group[None, :]
            compatible.fill_diagonal_(False)
            scores = scores.masked_fill(~compatible, -1)
            values, index = scores.topk(min(count, NEIGHBORS), dim=1, sorted=True)
            relative = (centers[index] - centers[:, None]) / sizes[:, None]
            ratios = (sizes[index] / sizes[:, None]).log()
            geometry = torch.cat((relative, ratios), dim=-1).clamp(-4, 4)
            neighbors = own[index] + self.context_geometry(geometry)[:, :, None]
            keys = torch.cat((own, neighbors.flatten(1, 2)), dim=1)
            pad = torch.cat(
                (
                    torch.zeros((count, 4), device=tokens.device, dtype=torch.bool),
                    (values <= 0)[:, :, None].expand(-1, -1, 4).flatten(1, 2),
                ),
                dim=1,
            )
        context, _ = self.spatial_attention(projected, keys, keys, key_padding_mask=pad, need_weights=False)
        spatial = self.spatial_norm(projected + context)
        spatial = self.output_norm(spatial + self.spatial_mlp(spatial))
        logits = self.visibility(spatial).squeeze(-1) if self.has_mask else spatial.new_zeros((count, GRID * GRID))
        mask = logits.sigmoid() if self.has_mask else torch.ones_like(logits)
        pooled = (spatial * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1e-5)
        return F.normalize(pooled, dim=-1), logits, pooled.new_zeros((count, 2))

    def combine(self, history, valid, ages, quality):
        if len(history) == 0:
            return history.new_empty((0, WIDTH))
        stamp = torch.stack((ages.float() / MAX_AGE, quality), dim=-1)
        values = self.temporal(history + self.time_embedding(stamp), src_key_padding_mask=~valid)
        weights = valid.float() * quality.clamp_min(0.1) / (1.0 + ages.float() * 0.1)
        return F.normalize((values * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(0.1), dim=-1)

    def logits(self, current, history, boxes, predicted, confidence, det_quality, age):
        diff = (current[:, None] - history[None]).abs()
        cosine = current @ history.T
        scale = box_sizes(predicted)
        delta = (box_centers(boxes)[:, None] - box_centers(predicted)[None]) / scale[None]
        ratio = (box_sizes(boxes)[:, None] / scale[None]).log()
        iou = box_iou(boxes, predicted)
        evidence = torch.cat(
            (
                delta.clamp(-4, 4),
                ratio.clamp(-4, 4),
                cosine[..., None],
                iou[..., None],
                (confidence * det_quality)[:, None, None].expand_as(iou[..., None]),
                age[None, :, None].expand_as(iou[..., None]) / MAX_AGE,
            ),
            dim=-1,
        )
        return self.pair(torch.cat((diff, evidence), dim=-1)).squeeze(-1)

    def quality(self, logits):
        return logits.sigmoid().mean(1) if self.quality_memory else torch.ones_like(logits[:, 0])


def build_pair_model(arm):
    if arm not in PAIR_ARMS:
        raise ValueError(f"Unknown pair arm: {arm}")
    dim = FEATURE_DIM if "PAFPN" in arm else VIT_DIM
    has_mask = arm.startswith("B2_")
    return TemporalAssociation(dim, has_mask)


def build_motip_model(arm):
    if arm not in MOTIP_MAP:
        raise ValueError(f"Unknown MOTIP arm: {arm}")
    return MotipCore(MOTIP_MAP[arm])


def build_model(arm):
    if arm in PAIR_ARMS:
        return build_pair_model(arm)
    if arm in MOTIP_MAP:
        return build_motip_model(arm)
    return None


def verify_stage_a_pairs():
    """Verify <= +-5% parameter match, shared initialization identity, and gradient flow across all 3 pairs."""
    pairs = ((B1_PAFPN, B2_PAFPN), (MOTIP_BASE, MOTIP_OUR), (B1_VIT, B2_VIT))
    report = {}
    for left, right in pairs:
        seeds()
        m_left = build_model(left)
        seeds()
        m_right = build_model(right)
        p_left = labels_for(m_left.parameters())
        p_right = labels_for(m_right.parameters())
        gap = abs(p_right - p_left) / p_left
        if gap > 0.05:
            raise RuntimeError(f"Parameter count mismatch for {(left, right)}: {p_left} vs {p_right} ({gap:.4f})")
        s_left, s_right = m_left.state_dict(), m_right.state_dict()
        shared = sorted(set(s_left) & set(s_right))
        if not all(torch.equal(s_left[k], s_right[k]) for k in shared):
            raise RuntimeError(f"Shared parameter init diverges between {left} and {right}")
        report[f"{left}_vs_{right}"] = dict(
            left=left, right=right, left_params=p_left, right_params=p_right, gap_ratio=gap, shared_tensors_equal=len(shared)
        )
    return report


class FeatureReader:
    """Zero-copy memmap reader for Stage B PAFPN detections+ROIs or Stage C transient ViT tokens."""

    def __init__(self, split, seq, kind="pafpn", min_conf=None):
        fdir = feature_folder(split, seq)
        det = read(fdir / "summary.json")
        n = int(det["boxes"])
        with np.load(fdir / "index.npz", allow_pickle=False) as idx:
            offsets = idx["offsets"]
        if det["gt_read"] or int(offsets[-1]) != n:
            raise RuntimeError(f"Stage B feature integrity failed for {split}/{seq}")
        boxes = np.memmap(fdir / "boxes.bin", np.float32, mode="r", shape=(n, 5)) if n else np.empty((0, 5), np.float32)

        if kind == "pafpn":
            roi = np.memmap(fdir / "roi.bin", np.float16, mode="r", shape=(n, FEATURE_DIM, GRID, GRID)) if n else np.empty((0, FEATURE_DIM, GRID, GRID), np.float16)
            tokens = None
        elif kind == "vit":
            vdir = vit_folder(split, seq)
            vmeta = read(vdir / "summary.json")
            if vmeta["gt_read"] or int(vmeta["boxes"]) != n:
                raise RuntimeError(f"Stage C ViT token integrity failed for {split}/{seq}")
            tokens = np.load(vdir / "tokens.npy", mmap_mode="r", allow_pickle=False) if n else np.empty((0, GRID * GRID, VIT_DIM), np.float16)
            roi = None
        else:
            roi = tokens = None

        if min_conf is not None and min_conf > CACHE_CONF and n:
            keep = np.asarray(boxes[:, 4] >= np.float32(min_conf))
            prefix = np.r_[0, keep.cumsum(dtype=np.int64)]
            self.offsets = prefix[offsets]
            self.keep = np.flatnonzero(keep)
        else:
            self.offsets = offsets
            self.keep = None
        self.boxes = boxes
        self.roi = roi
        self.tokens = tokens
        self.kind = kind
        self.frames = len(self.offsets) - 1

    def slice_indices(self, start_f, end_f):
        a, b = int(self.offsets[start_f - 1]), int(self.offsets[end_f])
        return slice(a, b) if self.keep is None else self.keep[a:b]

    def get_boxes(self, sel):
        return np.array(self.boxes[sel], copy=True)

    def get_tokens(self, sel):
        if self.kind == "vit":
            return np.array(self.tokens[sel], copy=True)
        # PAFPN (N, 256, 7, 7) -> (N, 49, 256)
        arr = np.array(self.roi[sel], copy=True)
        return np.transpose(arr.reshape(len(arr), FEATURE_DIM, GRID * GRID), (0, 2, 1))

    def get_roi_and_query(self, sel):
        arr = np.array(self.roi[sel], copy=True)
        q = arr.astype(np.float32).mean(axis=(2, 3)).astype(np.float16)
        return arr, q


def encode_pair_frame(model, raw, token_arr, device):
    boxes = torch.as_tensor(raw[:, :4], device=device, dtype=torch.float32)
    t = torch.from_numpy(np.array(token_arr, copy=True)).to(device)
    if not len(raw):
        return boxes, boxes.new_empty((0, WIDTH)), boxes.new_ones(0)
    group = torch.zeros(len(raw), device=device, dtype=torch.long)
    feat, logits, _ = model.encode(t, boxes, group)
    return boxes, feat, model.quality(logits)


# ---------------------------------------------------------------------------
# Wave 1: Track 1 (PAFPN_RT) & Track 3 (VIT_T40) - 6 epochs, train40[::8] held out
# ---------------------------------------------------------------------------
class PairTrainDataset:
    def __init__(self, kind):
        self.kind = kind
        inv = read(RUN / "input_inventory.json")
        train_meta = inv["sequences"]["train"]
        suffixes = inv["train40_calibration_suffixes"]
        self.data, self.fit, self.calibration = {}, [], {}
        for seq in sorted(train_meta):
            meta = train_meta[seq]
            gt = Path(meta["path"]) / "gt/gt.txt"
            if sha(gt) != meta["gt_sha256"]:
                raise RuntimeError(f"train40 GT changed: {seq}")
            reader = FeatureReader("train", seq, kind=kind)
            self.data[seq] = (reader, gts(gt))
            frames = reader.frames
            end = suffixes[seq][0] - 1 if seq in suffixes else frames
            self.fit.extend(
                (seq, frame)
                for frame in range(MAX_GAP + 1, end + 1, FRAME_STRIDE)
                if reader.offsets[frame] > reader.offsets[frame - 1]
            )
            if seq in suffixes:
                self.calibration[seq] = tuple(suffixes[seq])
        if len(self.calibration) != 5 or not self.fit:
            raise RuntimeError("wrong train40 calibration tail layout")

    def sample(self, seq, frame, epoch):
        reader, annotation = self.data[seq]
        rng = np.random.default_rng([SEED, epoch, int(seq[-4:]), frame])
        ages = rng.choice(np.arange(1, MAX_GAP + 1), HISTORY, replace=False)
        keep = rng.random(HISTORY) < GAP_KEEP_PROBABILITY
        if not keep.any():
            keep[rng.integers(HISTORY)] = True
        times = sorted(frame - ages[keep]) + [frame]
        starts = [0]
        dets_list, tok_list = [], []
        for t in times:
            a, b = int(reader.offsets[t - 1]), int(reader.offsets[t])
            sel = slice(a, b)
            dets_list.append(reader.get_boxes(sel))
            tok_list.append(reader.get_tokens(sel))
            starts.append(starts[-1] + (b - a))
        starts = np.asarray(starts, dtype=np.int64)
        dets = np.concatenate(dets_list, axis=0)
        tokens = np.concatenate(tok_list, axis=0)
        groups = np.repeat(np.arange(len(times)), np.diff(starts))
        labels = np.full(len(dets), -1, dtype=np.int64)
        target_vis = np.ones((starts[-1] - starts[-2], GRID * GRID), dtype=np.float32)
        centers = (np.arange(GRID, dtype=np.float32) + 0.5) / GRID
        xx, yy = np.meshgrid(centers, centers)
        tracks = []
        for index, time_index in enumerate(times):
            indices = np.arange(starts[index], starts[index + 1])
            gt = annotation.get(time_index, EMPTY_GT)
            for i, j in one_to_one(numpy_iou(dets[indices, :4], gt[:, 1:]), 0.50):
                matched = indices[i]
                labels[matched] = int(gt[j, 0])
                if time_index == frame:
                    x1, y1, x2, y2 = dets[matched, :4]
                    x, y = x1 + (x2 - x1) * xx, y1 + (y2 - y1) * yy
                    front = gt[gt[:, 4] > gt[j, 4]]
                    blocked = ((x[..., None] >= front[:, 1]) & (x[..., None] < front[:, 3]) & (y[..., None] >= front[:, 2]) & (y[..., None] < front[:, 4])).any(-1)
                    target_vis[i] = (~blocked).reshape(-1)
            if time_index == frame:
                break
            previous = [h[-1][0] for h in tracks]
            matched = one_to_one(numpy_iou(dets[indices, :4], dets[previous, :4]), 0.25)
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
        for i, hist in enumerate(tracks):
            last_idx, last_t = hist[-1]
            last[i] = last_idx
            prev_box = dets[last_idx, :4]
            sz = np.maximum(1.0, prev_box[2:] - prev_box[:2])
            ctr = (prev_box[2:] + prev_box[:2]) * 0.5
            if len(hist) > 1:
                old_idx, old_t = hist[-2]
                old_box = dets[old_idx, :4]
                old_ctr = (old_box[:2] + old_box[2:]) * 0.5
                drift = (ctr - old_ctr) * ((frame - last_t) / (last_t - old_t))
                ctr += np.clip(drift, -0.75 * sz, 0.75 * sz)
            ctr += rng.uniform(-BOX_JITTER, BOX_JITTER, size=2) * sz
            sz *= 1.0 + rng.uniform(-BOX_JITTER, BOX_JITTER, size=2)
            predictions[i] = np.r_[ctr - sz * 0.5, ctr + sz * 0.5]
            for j, (oi, ot) in enumerate(hist[-HISTORY:]):
                indices[i, j], deltas[i, j], valid[i, j] = oi, frame - ot, True

        q = labels[starts[-2]:]
        positives = (q[:, None] == labels[last][None, :]) & (q[:, None] >= 0)
        return dict(
            tokens=tokens,
            dets=dets,
            groups=groups,
            ids=indices,
            ages=deltas,
            valid=valid,
            predictions=predictions,
            visibility=target_vis,
            start=int(starts[-2]),
            labels=q,
            positives=positives,
            sampled_gaps=tuple(map(int, ages[keep])),
        )


def pair_objective(model, sample, generator, dev):
    ex = {k: torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v for k, v in sample.items()}
    boxes = ex["dets"][:, :4]
    feat, logits, _ = model.encode(ex["tokens"], boxes, ex["groups"])
    qual = model.quality(logits)
    query = slice(ex["start"], None)
    idx = ex["ids"]
    mem = model.combine(feat[idx], ex["valid"], ex["ages"], qual[idx])
    zero = feat.sum() * 0.0
    losses = dict.fromkeys(PAIR_WEIGHTS, zero)
    pos = ex["positives"]
    if len(mem) and len(boxes[query]):
        ages = torch.where(ex["valid"], ex["ages"], 100.0).amin(1)
        parts = score_parts(model, feat[query], mem, boxes[query], ex["predictions"], ex["dets"][query, 4], qual[query], ages)
        score = combine_scores(*parts, DEFAULT_CALIBRATION[0])
        losses["association"] = F.binary_cross_entropy_with_logits(8.0 * (score - 0.43), pos.float())
        if pos.any():
            sim = feat[query] @ mem.T / 0.12
            losses["contrastive"] = 0.5 * (info_nce(sim, pos) + info_nce(sim.T, pos.T))
    sup = ex["labels"] >= 0
    if model.learn_visibility and sup.any():
        losses["visibility"] = F.binary_cross_entropy_with_logits(logits[query][sup], ex["visibility"][sup])
        if model.spatial_mask:
            ov = box_iou(boxes[query], boxes[query])
            ov.fill_diagonal_(0.0)
            same = ex["labels"][:, None] == ex["labels"][None, :]
            hard = (~same) & sup[:, None] & sup[None, :] & (ov >= 0.30)
            if hard.any():
                losses["separation"] = F.relu((feat[query] @ feat[query].T)[hard] - 0.30).mean()
        aug, partial, mask, _, ids = cut_paste(ex["tokens"][query], boxes[query], ex["visibility"], ex["labels"], generator)
        if ids:
            _, syn, _ = model.encode(aug, partial, ex["groups"][query])
            losses["visibility"] = 0.5 * (losses["visibility"] + F.binary_cross_entropy_with_logits(syn[ids], mask[ids]))
    return sum(PAIR_WEIGHTS[k] * v for k, v in losses.items()), losses


def train_pair(arm, physical, smoke=0):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = device_for((physical,))
    seeds()
    kind = "pafpn" if "PAFPN" in arm else "vit"
    data = PairTrainDataset(kind)
    epochs = 1 if smoke else PAIR_EPOCHS
    batch_size = BATCH
    total_steps = smoke or math.ceil(len(data.fit) / batch_size) * epochs
    model = build_pair_model(arm).to(dev).train()
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    floor = 0.1
    dest = RUN / ("pair_smoke" if smoke else "pair_fit") / arm
    dest.mkdir(parents=True, exist_ok=True)
    order = list(data.fit)
    gen = random.Random(SEED + 19)
    step = samples = 0
    gaps = dict.fromkeys(range(1, MAX_GAP + 1), 0)
    began = time.monotonic()
    with (dest / "steps.jsonl").open("w", buffering=1) as stream:
        for epoch in range(1, epochs + 1):
            random.Random(SEED + epoch).shuffle(order)
            for first in range(0, len(order), batch_size):
                batch = order[first:first + batch_size]
                optim.zero_grad(set_to_none=True)
                parts = []
                for seq, frame in batch:
                    ex = data.sample(seq, frame, epoch)
                    for g in ex["sampled_gaps"]:
                        gaps[g] += 1
                    loss, pieces = pair_objective(model, ex, gen, dev)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"nonfinite training loss on {arm}")
                    (loss / len(batch)).backward()
                    parts.append(dict(loss=float(loss.detach()), **{k: float(v.detach()) for k, v in pieces.items()}))
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True))
                optim.step()
                step += 1
                samples += len(batch)
                lr = LR * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
                optim.param_groups[0]["lr"] = lr
                rec = dict(epoch=epoch, step=step, samples=samples, lr=lr, grad_norm=grad, elapsed_seconds=time.monotonic() - began,
                           **{k: sum(p[k] for p in parts) / len(parts) for k in parts[0]})
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
                if step % 200 == 0:
                    print(arm, "epoch", epoch, "step", step, "/", total_steps, "loss", round(rec["loss"], 4), flush=True)
                if smoke and step == smoke:
                    break
            if smoke and step == smoke:
                break
    if step != total_steps or (not smoke and not all(gaps.values())):
        raise RuntimeError(f"step/gap coverage mismatch on {arm}: {step} vs {total_steps}")
    out = dict(
        status="COMPLETED",
        arm=arm,
        kind=kind,
        seed=SEED,
        epochs=epochs if not smoke else None,
        steps=step,
        samples=samples,
        parameters=labels_for(model.parameters()),
        fit_items_per_epoch=len(data.fit),
        elapsed_seconds=time.monotonic() - began,
        peak_bytes=torch.cuda.max_memory_allocated(dev),
        physical_gpu=physical,
    )
    if not smoke:
        cp = dest / "final.pt"
        model.cpu()
        torch.save(model.state_dict(), cp)
        reloaded = build_pair_model(arm)
        reloaded.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
        if any(not torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items()):
            raise RuntimeError(f"fixed final checkpoint CPU reload differs for {arm}")
        out.update(checkpoint=str(cp), checkpoint_sha256=sha(cp), reload="EXACT")
    write(dest / "summary.json", out)


# ---------------------------------------------------------------------------
# Wave 2: Track 2 (YOLOX_MOTIP_BASE vs YOLOX_VDA_MOTIP_OUR) - 12 epochs, 3-GPU DDP
# ---------------------------------------------------------------------------
def motip_layout():
    inv = read(RUN / "input_inventory.json")
    train_meta = inv["sequences"]["train"]
    suffixes = inv["train40_calibration_suffixes"]
    plan = {}
    for seq, meta in sorted(train_meta.items()):
        last = suffixes[seq][0] - 1 if seq in suffixes else int(meta["frames"])
        targets = list(range(1 - MOTIP_OFFSETS[0], last + 1, MOTIP_STRIDE))
        cal = list(range(suffixes[seq][0], suffixes[seq][1] + 1)) if seq in suffixes else []
        plan[seq] = dict(targets=targets, calibration=cal)
    return plan


class MotipDataset(torch.utils.data.Dataset):
    def __init__(self, det_cutoff):
        self.plan = motip_layout()
        inv = read(RUN / "input_inventory.json")["sequences"]["train"]
        self.cache = {seq: FeatureReader("train", seq, kind="pafpn", min_conf=det_cutoff) for seq in sorted(inv)}
        self.truth = {}
        for seq, meta in sorted(inv.items()):
            gt = Path(meta["path"]) / "gt/gt.txt"
            if sha(gt) != meta["gt_sha256"]:
                raise RuntimeError(f"train40 GT changed for MOTIP: {seq}")
            self.truth[seq] = gts(gt)
        self.samples = [(seq, t) for seq in sorted(self.plan) for t in self.plan[seq]["targets"]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, frame = self.samples[idx]
        reader = self.cache[seq]
        truth = self.truth[seq]
        coord = (np.arange(GRID, dtype=np.float32) + 0.5) / GRID
        xx, yy = np.meshgrid(coord, coord)
        frames = []
        for when in (*MOTIP_OFFSETS, 0):
            t = frame + when
            sel = reader.slice_indices(t, t)
            boxes = reader.get_boxes(sel)
            roi, query = reader.get_roi_and_query(sel)
            gt = truth.get(t, EMPTY_GT)
            labels = np.full(len(boxes), -1, dtype=np.int64)
            mask = np.ones((len(boxes), GRID * GRID), dtype=np.float32)
            for i, j in one_to_one(numpy_iou(boxes[:, :4], gt[:, 1:]), 0.50):
                labels[i] = int(gt[j, 0])
                x1, y1, x2, y2 = boxes[i, :4]
                gx, gy = x1 + (x2 - x1) * xx, y1 + (y2 - y1) * yy
                front = gt[gt[:, 4] > gt[j, 4]]
                overlap = ((gx[..., None] >= front[:, 1]) & (gx[..., None] < front[:, 3]) & (gy[..., None] >= front[:, 2]) & (gy[..., None] < front[:, 4])).any(-1)
                mask[i] = (~overlap).reshape(-1)
            frames.append((boxes, roi, query, labels, mask))
        return idx, frames


class MotipObjective(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.model = build_motip_model(arm)

    def forward(self, frames, index, epoch):
        device = next(self.parameters()).device
        rng = random.Random(SEED + epoch * 100000 + index)
        persistent = sorted({int(t) for frame in frames[:-1] for t in frame[3] if t >= 0})
        slots = dict(zip(persistent, rng.sample(range(SLOTS), min(len(persistent), SLOTS))))
        prior, quality, words, ages = [], [], [], []
        for time_offset, data in zip(MOTIP_OFFSETS, frames[:-1]):
            boxes, roi, query, labels, _ = data
            idx_list = [i for i, t in enumerate(labels) if int(t) in slots]
            if idx_list:
                z, q, _, _ = self.model.encode(
                    torch.from_numpy(roi).to(device, dtype=torch.float32),
                    torch.from_numpy(query).to(device, dtype=torch.float32),
                    torch.from_numpy(boxes[:, :4]).to(device, dtype=torch.float32),
                )
                prior.append(z[idx_list])
                quality.append(q[idx_list])
                words.extend(slots[int(labels[j])] for j in idx_list)
                ages.extend([-time_offset] * len(idx_list))
        viewport, patches, queries, ids, masks = frames[-1]
        boxes = torch.from_numpy(viewport[:, :4]).to(device, dtype=torch.float32)
        roi = torch.from_numpy(patches).to(device, dtype=torch.float32)
        query = torch.from_numpy(queries).to(device, dtype=torch.float32)
        labels = torch.from_numpy(ids).to(device)
        mask = torch.from_numpy(masks).to(device)
        feature, _, logits, _ = self.model.encode(roi, query, boxes)
        zero = self.model.fusion.weight.sum() * 0.0
        losses = dict.fromkeys(MOTIP_LOSS, zero)
        valid = labels >= 0
        if valid.any():
            history = torch.cat(prior) if prior else feature.new_zeros((1, MOTIP_DIM))
            reliability = torch.cat(quality) if quality else feature.new_zeros(1)
            out = self.model.decode(
                feature,
                history,
                torch.tensor(words or [0], device=device),
                torch.tensor(ages or [0], device=device),
                reliability,
            )
            target = torch.tensor([slots.get(int(t), SLOTS) for t in ids], device=device)
            losses["identity"] = F.cross_entropy(out[valid], target[valid])
            if self.model.condition == "E2E_OUR":
                losses["visibility"] = F.binary_cross_entropy_with_logits(logits[valid], mask[valid])
                ov = torch.as_tensor(numpy_iou(viewport[:, :4], viewport[:, :4]), device=device)
                hard = (ov >= 0.30) & (labels[:, None] != labels[None, :]) & valid[:, None] & valid[None, :]
                if hard.any():
                    norm = F.normalize(feature, dim=-1)
                    losses["separation"] = F.relu((norm @ norm.T)[hard] - 0.30).mean()
                pasted, partial, vis, _, chosen = cut_paste(roi.flatten(2).transpose(1, 2), boxes, mask, labels, rng)
                if chosen:
                    _, _, altered, _ = self.model.encode(pasted.transpose(1, 2).reshape(-1, MOTIP_DIM, GRID, GRID), query, partial)
                    losses["visibility"] = 0.5 * (losses["visibility"] + F.binary_cross_entropy_with_logits(altered[chosen], vis[chosen]))
        return sum(MOTIP_LOSS[k] * v for k, v in losses.items()), {k: v.detach() for k, v in losses.items()}, int(valid.sum())


def train_motip(arm, cards_csv, smoke=0):
    cards = tuple(map(int, cards_csv.split(",")))
    dev = device_for(cards)
    torch.distributed.init_process_group("nccl")
    rank = torch.distributed.get_rank()
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    torch.set_num_threads(2)
    seeds()
    det_cutoff = float(read(RUN / "stage_b_detector_gate.json")["threshold"]) if (RUN / "stage_b_detector_gate.json").exists() else 0.45
    helper = MotipObjective(arm).to(dev)
    engine = DistributedDataParallel(helper, device_ids=[rank], find_unused_parameters=True)
    data = MotipDataset(det_cutoff)
    sampler = torch.utils.data.DistributedSampler(data, shuffle=True, seed=SEED, drop_last=False)
    epochs = 1 if smoke else MOTIP_EPOCHS
    total = smoke or len(sampler) * epochs
    optim = torch.optim.AdamW(engine.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, total, eta_min=3e-5)
    step = 0
    state = RUN / ("motip_smoke" if smoke else "motip_fit") / arm
    if rank == 0:
        state.mkdir(parents=True, exist_ok=True)
    torch.distributed.barrier()
    tick = time.monotonic()
    with (state / f"rank{rank}.jsonl").open("w", buffering=1) as handle:
        for epoch in range(epochs):
            sampler.set_epoch(epoch)
            for idx in sampler:
                sample_idx, frames = data[idx]
                optim.zero_grad(set_to_none=True)
                total_loss, losses, valid = engine(frames, sample_idx, epoch)
                finite_all(total_loss, dev)
                total_loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(engine.parameters(), 2.0, error_if_nonfinite=True)
                optim.step()
                sched.step()
                step += 1
                handle.write(
                    json.dumps(
                        dict(
                            step=step,
                            epoch=epoch + 1,
                            identity_targets=valid,
                            lr=optim.param_groups[0]["lr"],
                            loss=float(total_loss.detach()),
                            grad_norm=float(norm),
                            elapsed_seconds=time.monotonic() - tick,
                            **{k: float(v) for k, v in losses.items()},
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                if step % 500 == 0 and rank == 0:
                    print(arm, "epoch", epoch + 1, "step", step, "/", total, "loss", round(float(total_loss.detach()), 4), flush=True)
                if smoke and step == smoke:
                    break
            if smoke and step == smoke:
                break
    if step != total:
        raise RuntimeError(f"MOTIP optimizer coverage mismatch {arm}: {step} != {total}")
    write(
        state / f"rank{rank}_summary.json",
        dict(
            arm=arm,
            rank=rank,
            physical=cards[rank],
            steps=step,
            examples=step,
            elapsed_seconds=time.monotonic() - tick,
            parameters=labels_for(helper.model.parameters()),
            peak_bytes=torch.cuda.max_memory_allocated(dev),
            epochs=None if smoke else MOTIP_EPOCHS,
            detector_cutoff=det_cutoff,
        ),
    )
    torch.distributed.barrier()
    if not smoke and rank == 0:
        cp = state / "final.pt"
        cpu_state = {k: v.cpu() for k, v in helper.model.state_dict().items()}
        torch.save(cpu_state, cp)
        reloaded = build_motip_model(arm)
        reloaded.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
        if any(not torch.equal(cpu_state[k], reloaded.state_dict()[k]) for k in cpu_state):
            raise RuntimeError(f"MOTIP checkpoint changed on CPU reload: {arm}")
        write(
            state / "final.json",
            dict(checkpoint=str(cp), sha256=sha(cp), epoch=MOTIP_EPOCHS, steps_per_rank=step, capacity=labels_for(helper.model.parameters()), reload="EXACT"),
        )
    torch.distributed.destroy_process_group()


def load_trained_model(arm, dev, allow_untrained=False):
    if arm == B0:
        return None, None
    if allow_untrained:
        seeds()
        return build_model(arm).to(dev).eval(), None
    sub = "pair_fit" if arm in PAIR_ARMS else "motip_fit"
    meta_file = RUN / sub / arm / ("summary.json" if arm in PAIR_ARMS else "final.json")
    info = read(meta_file)
    cp = Path(info["checkpoint"])
    digest = info["checkpoint_sha256" if arm in PAIR_ARMS else "sha256"]
    if sha(cp) != digest:
        raise RuntimeError(f"checkpoint SHA mismatch for {arm}")
    model = build_model(arm)
    model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
    return model.to(dev).eval(), digest


# ---------------------------------------------------------------------------
# Calibration (strictly train40 held-out suffixes, zero val25 access)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def calibrate(arm, physical):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = device_for((physical,))
    seeds()
    model, digest = load_trained_model(arm, dev)
    inv = read(RUN / "input_inventory.json")
    train_meta = inv["sequences"]["train"]
    suffixes = inv["train40_calibration_suffixes"]
    t0 = time.monotonic()

    if arm in PAIR_ARMS:
        kind = "pafpn" if "PAFPN" in arm else "vit"
        grid = {t: Counter() for t in CALIBRATION_GRID}
        for seq, (first, final) in sorted(suffixes.items()):
            gt = Path(train_meta[seq]["path"]) / "gt/gt.txt"
            if sha(gt) != train_meta[seq]["gt_sha256"]:
                raise RuntimeError("calibration GT changed")
            labels = gts(gt)
            reader = FeatureReader("train", seq, kind=kind)
            cache = []
            for f in range(first, final + 1):
                sel = reader.slice_indices(f, f)
                raw = reader.get_boxes(sel)
                tok = reader.get_tokens(sel)
                cache.append((raw, encode_pair_frame(model, raw, tok, dev)))
            for cfg, tally in grid.items():
                tracker = PolicyTracker(model, cfg, False)
                pairs, prev = Counter(), {}
                for idx, (raw, enc) in enumerate(cache, 1):
                    _, _, out = tracker.step(idx, raw, enc, False)
                    truth = labels.get(first + idx - 1, EMPTY_GT)
                    pred = np.asarray(out, dtype=np.float32).reshape(-1, 5)
                    tally.update(frames=1, gt=len(truth), pred=len(pred))
                    for x, y in one_to_one(numpy_iou(truth[:, 1:], pred[:, 1:]), 0.50):
                        ident, tid = int(truth[x, 0]), int(pred[y, 0])
                        pairs[(ident, tid)] += 1
                        tally["switches_proxy"] += int(ident in prev and prev[ident] != tid)
                        prev[ident] = tid
                tally["idtp_proxy"] += _identity_proxy(pairs)
        trials = []
        for cfg, tally in grid.items():
            proxy = 200.0 * tally["idtp_proxy"] / max(1, tally["gt"] + tally["pred"])
            penalty = 5.0 * max(0, tally["pred"] - tally["gt"]) / max(1, tally["gt"])
            val = proxy - 0.15 * tally["switches_proxy"] - penalty
            trials.append(dict(parameters=list(cfg), matched_idf1_proxy=proxy, objective=val, excess_prediction_penalty=penalty, switches_proxy=tally["switches_proxy"], gt=tally["gt"], pred=tally["pred"], idtp_proxy=tally["idtp_proxy"], frames=tally["frames"]))
        chosen = min(trials, key=lambda x: (-x["objective"], x["switches_proxy"], -x["parameters"][1], -x["parameters"][2], x["parameters"][0]))
        write(RUN / "calibration" / arm / "summary.json", dict(arm=arm, seed=SEED, scope="train40_suffixes", suffixes=suffixes, selected=chosen["parameters"], chosen=chosen, candidates=trials, checkpoint_sha256=digest, val25_read=False, elapsed_seconds=time.monotonic() - t0))
    else:
        det_cutoff = float(read(RUN / "stage_b_detector_gate.json")["threshold"])
        grid = {v: Counter() for v in MOTIP_CAL_GRID}
        for seq, (first, final) in sorted(suffixes.items()):
            gt = Path(train_meta[seq]["path"]) / "gt/gt.txt"
            if sha(gt) != train_meta[seq]["gt_sha256"]:
                raise RuntimeError("calibration GT changed")
            labels = gts(gt)
            reader = FeatureReader("train", seq, kind="pafpn", min_conf=det_cutoff)
            for v, tally in grid.items():
                online = MotipOnline(model, v)
                pairs = Counter()
                for idx, f in enumerate(range(first, final + 1), 1):
                    sel = reader.slice_indices(f, f)
                    boxes = reader.get_boxes(sel)
                    roi, q = reader.get_roi_and_query(sel)
                    pred, _ = online.step(idx, boxes, torch.from_numpy(roi).to(dev, dtype=torch.float32), torch.from_numpy(q).to(dev, dtype=torch.float32))
                    truth = labels.get(f, EMPTY_GT)
                    tally.update(frames=1, gt=len(truth), pred=len(pred))
                    for i, j in one_to_one(numpy_iou(boxes[:, :4], truth[:, 1:]), 0.50):
                        pairs[(int(truth[j, 0]), pred[i])] += 1
                tally["idtp_proxy"] += _identity_proxy(pairs)
        values = {str(v): dict(tally, proxy=200.0 * tally["idtp_proxy"] / max(1, tally["gt"] + tally["pred"])) for v, tally in grid.items()}
        sel_val = max(MOTIP_CAL_GRID, key=lambda v: (values[str(v)]["proxy"], v))
        write(RUN / "calibration" / arm / "summary.json", dict(arm=arm, seed=SEED, scope="train40_suffixes", suffixes=suffixes, selected=sel_val, detector_cutoff=det_cutoff, candidates=values, checkpoint_sha256=digest, val25_read=False, elapsed_seconds=time.monotonic() - t0))
    print(f"Calibrated {arm} strictly on 640 train40 suffix frames.", flush=True)


def _identity_proxy(pairs):
    from scipy.optimize import linear_sum_assignment

    if not pairs:
        return 0
    left = sorted({a for a, _ in pairs})
    right = sorted({b for _, b in pairs})
    m = np.zeros((len(left), len(right)), dtype=np.int64)
    li = {a: i for i, a in enumerate(left)}
    ri = {b: j for j, b in enumerate(right)}
    for (a, b), count in pairs.items():
        m[li[a], ri[b]] = count
    r, c = linear_sum_assignment(-m)
    return int(m[r, c].sum())


# ---------------------------------------------------------------------------
# Online val25 rollout + 200-frame physical truncation prefix verification
# ---------------------------------------------------------------------------
@torch.inference_mode()
def rollout_sequence(arm, model, cfg, reader, seq_meta, dev, collect=True, stop_frame=None):
    frames = stop_frame if stop_frame is not None else int(seq_meta["frames"])
    if arm == B0:
        offsets = reader.offsets[:frames + 1]
        boxes = reader.boxes[:int(offsets[-1])].copy()
        return native_rollout(boxes, offsets, seq_meta)

    if arm in PAIR_ARMS:
        tracker = PolicyTracker(model, tuple(cfg), True)
        rows, logs = [], []
        for f in range(1, frames + 1):
            sel = reader.slice_indices(f, f)
            raw = reader.get_boxes(sel)
            tok = reader.get_tokens(sel)
            enc = encode_pair_frame(model, raw, tok, dev)
            r, ev, _ = tracker.step(f, raw, enc, collect)
            rows.extend(r)
            if collect:
                logs.append(dict(frame=f, associations=ev))
        return rows, logs

    online = MotipOnline(model, float(cfg))
    rows, logs = [], []
    for f in range(1, frames + 1):
        sel = reader.slice_indices(f, f)
        raw = reader.get_boxes(sel)
        roi, q = reader.get_roi_and_query(sel)
        sel_map, ev = online.step(
            f,
            raw,
            torch.from_numpy(roi).to(dev, dtype=torch.float32),
            torch.from_numpy(q).to(dev, dtype=torch.float32),
        )
        rows.extend(mot_row(f, tid, raw[j]) for j, tid in sorted(sel_map.items()))
        if collect:
            logs.append(dict(frame=f, associations=ev))
    return rows, logs


def eval_val(arm, physical, names, allow_untrained=False):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = device_for((physical,))
    seeds()
    model, digest = load_trained_model(arm, dev, allow_untrained=allow_untrained)
    if allow_untrained:
        cfg = DEFAULT_CALIBRATION if arm in PAIR_ARMS else 0.20
    else:
        cfg = read(RUN / "calibration" / arm / "summary.json")["selected"]
    det_cutoff = float(read(RUN / "stage_b_detector_gate.json")["threshold"]) if (arm in MOTIP_MAP and not allow_untrained) else None
    kind = "vit" if arm in (B1_VIT, B2_VIT) else "pafpn"
    val = read(RUN / "input_inventory.json")["sequences"]["val"]
    out_dir = RUN / ("prefix_smoke" if allow_untrained else "val_trackers") / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq in names:
        meta = val[seq]
        reader = FeatureReader("val", seq, kind=kind, min_conf=det_cutoff)
        lines, _ = rollout_sequence(arm, model, cfg, reader, meta, dev, collect=False)
        prefix = None
        if seq == sorted(val)[0]:
            short, _ = rollout_sequence(arm, model, cfg, reader, meta, dev, collect=False, stop_frame=200)
            expected = [line for line in lines if int(line.split(",", 1)[0]) <= 200]
            if short != expected:
                raise RuntimeError(f"200-frame physical truncation prefix mismatch for {arm}/{seq}")
            prefix = dict(frames=200, rows=len(short), sha256=hashlib.sha256("".join(short).encode()).hexdigest())
        txt = out_dir / f"{seq}.txt"
        txt.write_text("".join(lines))
        write(
            out_dir / f"{seq}.json",
            dict(
                arm=arm,
                sequence=seq,
                frames=int(meta["frames"]),
                rows=len(lines),
                sha256=sha(txt),
                prefix=prefix,
                calibration=cfg,
                checkpoint_sha256=digest,
                gt_read=False,
                physical_gpu=physical,
            ),
        )
        print(f"eval {arm}/{seq}: rows={len(lines)}", flush=True)


# ---------------------------------------------------------------------------
# Physical GPU 1 Online Batch=1 End-to-End Frontier Profiling (dancetrack0004)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def profile_arm(arm, physical, seq="dancetrack0004"):
    import cv2
    sys.path.insert(0, str(read(RUN / "input_inventory.json").get("upstream_path", "/media/imc/data/mot-data/third_party/OC_SORT")))
    from trackers.ocsort_tracker.ocsort import OCSort

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = device_for((physical,))
    seeds()

    val = read(RUN / "input_inventory.json")["sequences"]["val"]
    meta = val[seq]
    h, w = int(meta["height"]), int(meta["width"])
    img_dir = Path(meta["image_dir"])
    detector = StageBDetector(dev, final_checkpoint(), extract_roi=(arm in (B1_PAFPN, B2_PAFPN, MOTIP_BASE, MOTIP_OUR)))

    vit_model = None
    mean = std = crop_buf = None
    if arm in (B1_VIT, B2_VIT):
        vit_model, _ = visual_model()
        vit_model.to(dev).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    if arm == B0:
        tracker = OCSort(det_thresh=0.60, iou_threshold=0.30, delta_t=3, inertia=0.20, use_byte=True)
        model = None
        det_cutoff = CACHE_CONF
    else:
        model, _ = load_trained_model(arm, dev)
        cfg = read(RUN / "calibration" / arm / "summary.json")["selected"]
        if arm in PAIR_ARMS:
            tracker = PolicyTracker(model, tuple(cfg), True)
            det_cutoff = CACHE_CONF
        else:
            tracker = MotipOnline(model, float(cfg))
            det_cutoff = float(read(RUN / "stage_b_detector_gate.json")["threshold"])

    stage_b_reader = FeatureReader("val", seq, kind=None, min_conf=det_cutoff)
    torch.cuda.reset_peak_memory_stats(dev)
    t_det_all, t_feat_all, t_assoc_all = [], [], []
    lines = []

    for f in range(1, int(meta["frames"]) + 1):
        img = cv2.imread(str(img_dir / f"{f:08d}.jpg"))
        boxes, roi, (td, tr) = detector(img, conf_min=det_cutoff, profile=True)
        expected_boxes = stage_b_reader.get_boxes(stage_b_reader.slice_indices(f, f))
        if not np.allclose(boxes, expected_boxes, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"Live online detection mismatch vs frozen Stage B cache on {arm} frame {f}")

        torch.cuda.synchronize(dev)
        tf_start = time.perf_counter()
        if arm in (B1_VIT, B2_VIT):
            if len(boxes):
                low = np.floor(boxes[:, :2]).astype(int).clip([0, 0], [w - 1, h - 1])
                high = np.ceil(boxes[:, 2:4]).astype(int).clip(low + 1, [w, h])
                crops = np.stack([cv2.resize(img[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for (x1, y1), (x2, y2) in zip(low, high)], axis=0)
                rgb = torch.from_numpy(crops).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
                rgb = (rgb - mean) / std
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    patches = vit_model.conv_proj(rgb).flatten(2).transpose(1, 2)
                    cls = vit_model.class_token.expand(len(boxes), -1, -1)
                    enc = vit_model.encoder(torch.cat((cls, patches), dim=1))[:, 1:]
                spatial = enc.transpose(1, 2).reshape(len(boxes), VIT_DIM, 14, 14).float()
                tok_t = F.avg_pool2d(spatial, 2).flatten(2).transpose(1, 2)
            else:
                tok_t = torch.empty((0, GRID * GRID, VIT_DIM), device=dev, dtype=torch.float32)
            torch.cuda.synchronize(dev)
            tf = time.perf_counter() - tf_start
        else:
            tf = tr

        torch.cuda.synchronize(dev)
        ta_start = time.perf_counter()
        if arm == B0:
            raw = None if not len(boxes) else boxes.copy()
            active = tracker.update(raw, (h, w), (h, w))
            for x1, y1, x2, y2, tid in active:
                if x2 > x1 and y2 > y1:
                    lines.append(f"{f},{int(tid)},{float(x1)},{float(y1)},{float(x2-x1)},{float(y2-y1)},1,-1,-1,-1\n")
        elif arm in (B1_PAFPN, B2_PAFPN):
            tok_t = roi.flatten(2).transpose(1, 2) if len(boxes) else torch.empty((0, GRID * GRID, FEATURE_DIM), device=dev)
            b_t = torch.as_tensor(boxes[:, :4], device=dev, dtype=torch.float32)
            if len(boxes):
                feat, logits, _ = model.encode(tok_t, b_t, torch.zeros(len(boxes), device=dev, dtype=torch.long))
                enc_out = (b_t, feat, model.quality(logits))
            else:
                enc_out = (b_t, b_t.new_empty((0, WIDTH)), b_t.new_ones(0))
            r, _, _ = tracker.step(f, boxes, enc_out, False)
            lines.extend(r)
        elif arm in (B1_VIT, B2_VIT):
            b_t = torch.as_tensor(boxes[:, :4], device=dev, dtype=torch.float32)
            if len(boxes):
                feat, logits, _ = model.encode(tok_t, b_t, torch.zeros(len(boxes), device=dev, dtype=torch.long))
                enc_out = (b_t, feat, model.quality(logits))
            else:
                enc_out = (b_t, b_t.new_empty((0, WIDTH)), b_t.new_ones(0))
            r, _, _ = tracker.step(f, boxes, enc_out, False)
            lines.extend(r)
        else:
            q_t = roi.mean(dim=(2, 3)) if len(boxes) else torch.empty((0, MOTIP_DIM), device=dev)
            sel_map, _ = tracker.step(f, boxes, roi, q_t)
            lines.extend(mot_row(f, tid, boxes[j]) for j, tid in sorted(sel_map.items()))
        torch.cuda.synchronize(dev)
        ta = time.perf_counter() - ta_start

        if f > 20:
            t_det_all.append(td)
            t_feat_all.append(tf)
            t_assoc_all.append(ta)

    n = len(t_det_all)
    det_ms = 1000.0 * sum(t_det_all) / n
    feat_ms = 1000.0 * sum(t_feat_all) / n
    assoc_ms = 1000.0 * sum(t_assoc_all) / n
    tot_ms = det_ms + feat_ms + assoc_ms
    fps = 1000.0 / tot_ms
    peak_bytes = torch.cuda.max_memory_allocated(dev)
    out = dict(
        arm=arm,
        sequence=seq,
        physical_gpu=physical,
        total_frames=int(meta["frames"]),
        measured_frames=n,
        warmup_frames=20,
        detector_ms=det_ms,
        feature_ms=feat_ms,
        association_ms=assoc_ms,
        ms_per_frame=tot_ms,
        fps=fps,
        peak_vram_gib=peak_bytes / (1024 ** 3),
        peak_bytes=peak_bytes,
        online_rows=len(lines),
        gt_read=False,
    )
    write(RUN / "efficiency" / f"{arm}.json", out)
    print(f"profile {arm}: det={det_ms:.2f}ms feat={feat_ms:.2f}ms assoc={assoc_ms:.2f}ms total={tot_ms:.2f}ms ({fps:.2f} FPS) VRAM={out['peak_vram_gib']:.3f} GiB", flush=True)


def stage_a_prefix_and_pair_smoke():
    """Verify parameter matching and run 100-frame live prefix equivalence for all 7 arms during Stage A."""
    import cv2

    pair_report = verify_stage_a_pairs()
    inv = read(RUN / "input_inventory.json")
    seq = sorted(inv["sequences"]["val"])[0]
    meta = inv["sequences"]["val"][seq]
    img_dir = Path(meta["image_dir"])
    dev = device_for((1,))
    detector = StageBDetector(dev, checkpoint=None, extract_roi=True)

    n_frames = 220
    boxes_arr, roi_arr, vit_arr = [], [], []
    vit_model, _ = visual_model()
    vit_model.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    h, w = int(meta["height"]), int(meta["width"])
    for f in range(1, n_frames + 1):
        img = cv2.imread(str(img_dir / f"{f:08d}.jpg"))
        b, r = detector(img, conf_min=CACHE_CONF, profile=False)
        boxes_arr.append(b)
        roi_arr.append(r)
        if len(b):
            low = np.floor(b[:, :2]).astype(int).clip([0, 0], [w - 1, h - 1])
            high = np.ceil(b[:, 2:4]).astype(int).clip(low + 1, [w, h])
            crops = np.stack([cv2.resize(img[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for (x1, y1), (x2, y2) in zip(low, high)], axis=0)
            rgb = torch.from_numpy(crops).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
            rgb = (rgb - mean) / std
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                patches = vit_model.conv_proj(rgb).flatten(2).transpose(1, 2)
                cls = vit_model.class_token.expand(len(b), -1, -1)
                enc = vit_model.encoder(torch.cat((cls, patches), dim=1))[:, 1:]
                spatial = enc.transpose(1, 2).reshape(len(b), VIT_DIM, 14, 14).float()
                vt = F.avg_pool2d(spatial, 2).flatten(2).transpose(1, 2).to(torch.float16).cpu().numpy()
        else:
            vt = np.empty((0, GRID * GRID, VIT_DIM), dtype=np.float16)
        vit_arr.append(vt)

    class MemReader:
        def __init__(self, kind):
            self.kind = kind
            self.offsets = np.r_[0, np.cumsum([len(x) for x in boxes_arr], dtype=np.int64)]
            self.boxes = np.concatenate(boxes_arr, axis=0) if any(len(x) for x in boxes_arr) else np.empty((0, 5), np.float32)
            self.rois = np.concatenate(roi_arr, axis=0) if any(len(x) for x in roi_arr) else np.empty((0, FEATURE_DIM, GRID, GRID), np.float16)
            self.vits = np.concatenate(vit_arr, axis=0) if any(len(x) for x in vit_arr) else np.empty((0, GRID * GRID, VIT_DIM), np.float16)

        def slice_indices(self, a, b):
            return slice(int(self.offsets[a - 1]), int(self.offsets[b]))

        def get_boxes(self, sel):
            return self.boxes[sel].copy()

        def get_tokens(self, sel):
            if self.kind == "vit":
                return self.vits[sel].copy()
            a = self.rois[sel].copy()
            return np.transpose(a.reshape(len(a), FEATURE_DIM, GRID * GRID), (0, 2, 1))

        def get_roi_and_query(self, sel):
            a = self.rois[sel].copy()
            q = a.astype(np.float32).mean(axis=(2, 3)).astype(np.float16)
            return a, q

    prefix_results = {}
    for arm in ALL_ARMS:
        seeds()
        model, _ = load_trained_model(arm, dev, allow_untrained=True)
        cfg = None if arm == B0 else (DEFAULT_CALIBRATION if arm in PAIR_ARMS else 0.20)
        kind = "vit" if arm in (B1_VIT, B2_VIT) else "pafpn"
        reader = MemReader(kind)
        sub_meta = dict(meta, frames=n_frames)
        full_rows, _ = rollout_sequence(arm, model, cfg, reader, sub_meta, dev, collect=False)
        trunc_rows, _ = rollout_sequence(arm, model, cfg, reader, sub_meta, dev, collect=False, stop_frame=200)
        expected = [row for row in full_rows if int(row.split(",", 1)[0]) <= 200]
        if trunc_rows != expected:
            raise RuntimeError(f"Stage A physical prefix equivalence failed for {arm}")
        prefix_results[arm] = dict(prefix_frames=200, engineering_frames=n_frames, prefix_rows=len(trunc_rows), full_rows=len(full_rows), gt_read=False)

    # Also test 1 backward step on Pair & MOTIP models to verify non-zero gradient flow on both BASE and OUR.
    grad_checks = {}
    for arm in ALL_LEARNED:
        seeds()
        m = build_model(arm).to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        opt.zero_grad()
        if arm in PAIR_ARMS:
            dim = FEATURE_DIM if "PAFPN" in arm else VIT_DIM
            tok = torch.randn(4, 49, dim, device=dev)
            b = torch.tensor([[10., 10., 60., 120.], [25., 20., 75., 130.], [200., 10., 260., 150.], [300., 50., 360., 200.]], device=dev)
            feat, log, _ = m.encode(tok, b, torch.zeros(4, device=dev, dtype=torch.long))
            q = m.quality(log)
            mem = m.combine(feat[:2].unsqueeze(1), torch.ones(2, 1, device=dev, dtype=torch.bool), torch.ones(2, 1, device=dev), q[:2].unsqueeze(1))
            parts = score_parts(m, feat[2:], mem, b[2:], b[:2], torch.ones(2, device=dev), q[2:], torch.ones(2, device=dev))
            loss = parts[2].square().mean() + (feat.square().mean()) + (log.square().mean() if m.has_mask else 0.0)
        else:
            roi = torch.randn(4, MOTIP_DIM, 7, 7, device=dev)
            qry = roi.mean((2, 3))
            b = torch.tensor([[10., 10., 60., 120.], [25., 20., 75., 130.], [200., 10., 260., 150.], [300., 50., 360., 200.]], device=dev)
            feat, q, log, _ = m.encode(roi, qry, b)
            out = m.decode(feat[2:], feat[:2], torch.tensor([0, 1], device=dev), torch.tensor([1, 2], device=dev), q[:2])
            loss = out.square().mean() + (log.square().mean() if m.condition == "E2E_OUR" else 0.0)
        loss.backward()
        n_nonzero = sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)
        if n_nonzero == 0:
            raise RuntimeError(f"Zero gradients on Stage A wiring test for {arm}")
        grad_checks[arm] = dict(nonzero_grad_tensors=n_nonzero, total_tensors=sum(1 for _ in m.parameters()))

    write(RUN / "stage_a_trackers_smoke.json", dict(status="PASS", pairs=pair_report, prefix=prefix_results, grad_flow=grad_checks, gt_read=False))
    print("S26 Stage A trackers param-match, gradient-flow, and 200-frame prefix checks PASSED.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("stage_a_smoke")
    tp = sub.add_parser("train_pair")
    tp.add_argument("arm", choices=PAIR_ARMS)
    tp.add_argument("physical", type=int)
    tp.add_argument("--smoke", type=int, default=0)
    tm = sub.add_parser("train_motip")
    tm.add_argument("arm", choices=tuple(MOTIP_MAP))
    tm.add_argument("cards")
    tm.add_argument("--smoke", type=int, default=0)
    cal = sub.add_parser("calibrate")
    cal.add_argument("arm", choices=ALL_LEARNED)
    cal.add_argument("physical", type=int)
    ev = sub.add_parser("eval")
    ev.add_argument("arm", choices=ALL_LEARNED)
    ev.add_argument("physical", type=int)
    ev.add_argument("names", nargs="+")
    pr = sub.add_parser("profile")
    pr.add_argument("arm", choices=ALL_ARMS)
    pr.add_argument("physical", type=int)
    pr.add_argument("--seq", default="dancetrack0004")

    args = p.parse_args()
    if args.action == "stage_a_smoke":
        stage_a_prefix_and_pair_smoke()
    elif args.action == "train_pair":
        train_pair(args.arm, args.physical, args.smoke)
    elif args.action == "train_motip":
        train_motip(args.arm, args.cards, args.smoke)
    elif args.action == "calibrate":
        calibrate(args.arm, args.physical)
    elif args.action == "eval":
        eval_val(args.arm, args.physical, args.names)
    else:
        profile_arm(args.arm, args.physical, args.seq)
