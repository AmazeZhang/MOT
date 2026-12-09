#!/usr/bin/env python3
"""Track-aligned MOTIP v2 + VDA dataset, unit verification, Stage A 1-epoch gate, and Stage B 24-epoch DDP trainer."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

sys.modules.setdefault("av", None)

from s22_model import numpy_iou  # noqa: E402
from s22_train import gts, one_to_one  # noqa: E402
from s26_trackers import FeatureReader  # noqa: E402
from s28_common import ARMS, BASE_V2, OUR_V2, RUN, S26, SEED, SPEC, now, read, sha, write  # noqa: E402
from s28_model import DIM, MOTIPv2Aligned, SLOTS  # noqa: E402

CLIP_LEN = 20
STRIDES = (1, 2)
ANCHOR_STRIDE = 16
GROUPS = 4
HISTORY_DROPOUT = 0.10
DET_CUTOFF = 0.45
ACCUM_CLIPS = 4
BASE_LR = 1.5e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
WARMUP_FRAC = 0.05
COSINE_MIN_MULT = 0.10
GRID = 7
EMPTY_GT = np.empty((0, 5), dtype=np.float32)


def clip_layout():
    inv = read(S26 / "input_inventory.json")
    train_meta = inv["sequences"]["train"]
    suffixes = inv["train40_calibration_suffixes"]
    clips = []
    for seq, meta in sorted(train_meta.items()):
        last = int(suffixes[seq][0]) - 1 if seq in suffixes else int(meta["frames"])
        for stride in STRIDES:
            span = (CLIP_LEN - 1) * stride + 1
            for start in range(1, last - span + 2, ANCHOR_STRIDE):
                clips.append((seq, start, stride))
    return clips


class TrackAlignedClipDataset(Dataset):
    """Contiguous L=20 clip dataset enforcing strict track-column alignment & shuffled unknown order."""

    def __init__(self, det_cutoff=DET_CUTOFF, seed=SEED):
        inv = read(S26 / "input_inventory.json")
        self.train_meta = inv["sequences"]["train"]
        self.clips = clip_layout()
        self.seed = seed
        self.epoch = 0

        self.cache = {}
        self.frame_gt = {}
        self.sizes = {}

        coord = (np.arange(GRID, dtype=np.float32) + 0.5) / GRID
        xx, yy = np.meshgrid(coord, coord)

        for seq, meta in sorted(self.train_meta.items()):
            gt_path = Path(meta["path"]) / "gt/gt.txt"
            if sha(gt_path) != meta["gt_sha256"]:
                raise RuntimeError(f"train40 GT checksum changed on {seq}")
            reader = FeatureReader("train", seq, kind="pafpn", min_conf=det_cutoff)
            truth = gts(gt_path)
            self.cache[seq] = reader
            self.sizes[seq] = (int(meta["width"]), int(meta["height"]))

            last_frame = int(inv["train40_calibration_suffixes"][seq][0]) - 1 if seq in inv["train40_calibration_suffixes"] else int(meta["frames"])
            per_frame = {}
            for f in range(1, last_frame + 1):
                sel = reader.slice_indices(f, f)
                boxes = reader.get_boxes(sel)
                gt = truth.get(f, EMPTY_GT)
                labels = np.full(len(boxes), -1, dtype=np.int64)
                mask = np.ones((len(boxes), GRID * GRID), dtype=np.float32)
                if len(boxes) and len(gt):
                    for i, j in one_to_one(numpy_iou(boxes[:, :4], gt[:, 1:]), 0.50):
                        labels[i] = int(gt[j, 0])
                        x1, y1, x2, y2 = boxes[i, :4]
                        gx, gy = x1 + (x2 - x1) * xx, y1 + (y2 - y1) * yy
                        front = gt[gt[:, 4] > gt[j, 4]]
                        if len(front):
                            overlap = (
                                (gx[..., None] >= front[:, 1])
                                & (gx[..., None] < front[:, 3])
                                & (gy[..., None] >= front[:, 2])
                                & (gy[..., None] < front[:, 4])
                            ).any(-1)
                            mask[i] = (~overlap).reshape(-1)
                per_frame[f] = (labels, mask)
            self.frame_gt[seq] = per_frame

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        seq, start, stride = self.clips[idx]
        reader = self.cache[seq]
        per_frame = self.frame_gt[seq]
        rng = random.Random(self.seed + self.epoch * 1000003 + idx * 97 + 17)

        frames = []
        track_counts = {}
        for step_t in range(CLIP_LEN):
            f = start + step_t * stride
            sel = reader.slice_indices(f, f)
            boxes = reader.get_boxes(sel)
            roi, query = reader.get_roi_and_query(sel)
            labels, mask = per_frame[f]
            for tid in labels.tolist():
                if tid >= 0:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
            frames.append(
                dict(
                    boxes=torch.from_numpy(boxes[:, :4].copy()),
                    roi=torch.from_numpy(roi.copy()),
                    query=torch.from_numpy(query.copy()),
                    gt_labels=torch.from_numpy(labels.copy()),
                    vis_mask=torch.from_numpy(mask.copy()),
                )
            )

        if len(track_counts) > SLOTS:
            ranked = sorted(track_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:SLOTS]
            track_ids = sorted(k for k, _ in ranked)
        else:
            track_ids = sorted(track_counts)

        m_tracks = max(1, len(track_ids))
        track_to_col = {tid: j for j, tid in enumerate(track_ids)}

        # Trajectory occupies frames 0..CLIP_LEN-2 -> T_len = 19.
        t_len = CLIP_LEN - 1
        hist_det_idx = torch.full((t_len, m_tracks), -1, dtype=torch.long)
        for t in range(t_len):
            lbls = frames[t]["gt_labels"].tolist()
            for det_i, tid in enumerate(lbls):
                col = track_to_col.get(tid)
                if col is not None:
                    hist_det_idx[t, col] = det_i

        # Independent G=4 random slot permutations and 10% causal history dropout.
        slot_maps = torch.zeros((GROUPS, m_tracks), dtype=torch.long)
        for g in range(GROUPS):
            chosen = rng.sample(range(SLOTS), len(track_ids)) if track_ids else []
            if chosen:
                slot_maps[g, : len(chosen)] = torch.tensor(chosen, dtype=torch.long)

        hist_drop = torch.zeros((GROUPS, t_len, m_tracks), dtype=torch.bool)
        for g in range(GROUPS):
            for t in range(t_len):
                for j in range(len(track_ids)):
                    if hist_det_idx[t, j] >= 0 and rng.random() < HISTORY_DROPOUT:
                        hist_drop[g, t, j] = True

        # Unknown queries span frames 1..CLIP_LEN-1 with shuffled per-frame detection order.
        unk_lists = []
        max_unk = 1
        for u in range(t_len):
            lbls = frames[u + 1]["gt_labels"].tolist()
            pairs = [(det_i, track_to_col.get(tid, -1)) for det_i, tid in enumerate(lbls) if tid >= 0]
            rng.shuffle(pairs)
            unk_lists.append(pairs)
            max_unk = max(max_unk, len(pairs))

        unk_det_idx = torch.full((t_len, max_unk), -1, dtype=torch.long)
        unk_col = torch.full((t_len, max_unk), -1, dtype=torch.long)
        for u, pairs in enumerate(unk_lists):
            for k, (det_i, col) in enumerate(pairs):
                unk_det_idx[u, k] = det_i
                unk_col[u, k] = col

        return dict(
            idx=idx,
            seq=seq,
            size=self.sizes[seq],
            frames=frames,
            track_ids=torch.tensor(track_ids, dtype=torch.long),
            slot_maps=slot_maps,
            hist_det_idx=hist_det_idx,
            hist_drop=hist_drop,
            unk_det_idx=unk_det_idx,
            unk_col=unk_col,
        )


def _collate_single(batch):
    assert len(batch) == 1
    return batch[0]


def verify_unit_alignment_and_init():
    """Run CPU unit checks for Fix 1-3: param match, shared init, track alignment, unknown shuffle, grads."""
    m_base = MOTIPv2Aligned(BASE_V2)
    m_our = MOTIPv2Aligned(OUR_V2)

    sd_base = m_base.state_dict()
    sd_our = m_our.state_dict()
    common = sorted(set(sd_base) & set(sd_our))
    identical = all(torch.equal(sd_base[k], sd_our[k]) for k in common)
    n_base = sum(p.numel() for p in m_base.parameters() if p.requires_grad)
    n_our = sum(p.numel() for p in m_our.parameters() if p.requires_grad)
    diff_frac = abs(n_our - n_base) / n_base
    if not identical or diff_frac > 0.05:
        raise RuntimeError(f"Init/capacity mismatch: identical={identical}, diff={diff_frac:.4f}")

    ds = TrackAlignedClipDataset()
    sample_clip = None
    shuffled_observed = False
    aligned_checked = 0
    for idx in range(0, min(len(ds), 400), 17):
        clip = ds[idx]
        t_ids = clip["track_ids"].tolist()
        if len(t_ids) >= 3:
            # Verify column j holds only track_ids[j] across every history frame t.
            for t in range(CLIP_LEN - 1):
                lbls = clip["frames"][t]["gt_labels"]
                for j, tid in enumerate(t_ids):
                    d_i = int(clip["hist_det_idx"][t, j])
                    if d_i >= 0 and int(lbls[d_i]) != tid:
                        raise RuntimeError(f"Column misalignment at idx={idx}, t={t}, j={j}")
            # Verify unknown detection order is non-identity shuffled on multi-object frames.
            for u in range(CLIP_LEN - 1):
                dets = [int(x) for x in clip["unk_det_idx"][u].tolist() if x >= 0]
                if len(dets) >= 3 and dets != sorted(dets):
                    shuffled_observed = True
            aligned_checked += 1
            if sample_clip is None:
                sample_clip = clip
        if aligned_checked >= 8 and shuffled_observed:
            break

    if aligned_checked < 3 or not shuffled_observed or sample_clip is None:
        raise RuntimeError(f"Alignment/shuffling verification failed: checked={aligned_checked}, shuffled={shuffled_observed}")

    # Verify aux_loss=True output layers, zero unused params, finite nonzero gradients across BOTH arms.
    grad_reports = {}
    for arm, model in ((BASE_V2, m_base), (OUR_V2, m_our)):
        model.train()
        model.zero_grad(set_to_none=True)
        loss, metrics = model.forward_clip_loss(sample_clip, torch.device("cpu"), rng_vda=random.Random(SEED))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite CPU unit loss for {arm}")
        loss.backward()
        zero_or_none = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0)]
        # Note: in eval mode single clip may have 0 hard overlap -> sep is zero, still context/geometry/visible get vis loss.
        if zero_or_none:
            raise RuntimeError(f"Zero/nonfinite/missing parameter gradients on {arm}: {zero_or_none[:6]}")
        grad_reports[arm] = dict(
            trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            loss=float(loss.item()),
            final_ce=float(metrics["final_identity_ce"].item()),
            all_params_nonzero_grad=True,
        )

    report = dict(
        status="PASS",
        checked_at=now(),
        total_clips_per_epoch=len(ds),
        common_tensors=len(common),
        shared_initialization_identical=identical,
        trainable_params=dict(BASE_V2=n_base, OUR_V2=n_our),
        param_diff_fraction=diff_frac,
        aligned_clips_checked=aligned_checked,
        shuffled_unknown_verified=shuffled_observed,
        grad_reports=grad_reports,
    )
    write(RUN / "unit_check.json", report)
    print(f"CPU unit checks PASS: clips={len(ds)}, params BASE={n_base} OUR={n_our} (diff={diff_frac:.4%})", flush=True)


def _lr_for_step(step, total_steps, stage):
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    if step <= warmup_steps:
        return BASE_LR * (step / warmup_steps)
    if stage == "A":
        # Stage A uses warmed-up constant lr=1.5e-4 without premature decay to 0.1x.
        return BASE_LR
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return BASE_LR * (COSINE_MIN_MULT + (1.0 - COSINE_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def train_arm(arm, stage):
    is_ddp = torch.distributed.is_available() and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_ddp:
        torch.distributed.init_process_group("nccl")
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        rank = 0
        world_size = 1

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_num_threads(2)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    epochs = 1 if stage == "A" else int(SPEC["model_and_training_policy"].get("epochs", 24) if isinstance(SPEC["model_and_training_policy"], dict) else 24)
    # Protocol specifies 24 epochs for Stage B.
    if stage == "B":
        epochs = 24

    ds = TrackAlignedClipDataset(det_cutoff=DET_CUTOFF, seed=SEED)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED, drop_last=False) if is_ddp else None
    dl_gen = torch.Generator().manual_seed(SEED) if not is_ddp else None
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=(not is_ddp),
        sampler=sampler,
        generator=dl_gen,
        num_workers=0,
        collate_fn=_collate_single,
    )

    model = MOTIPv2Aligned(arm).to(device)
    engine = DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True) if is_ddp else model

    optim = torch.optim.AdamW(engine.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(loader) / ACCUM_CLIPS)
    total_steps = epochs * steps_per_epoch

    out_dir = RUN / ("stage_a" if stage == "A" else "stage_b") / arm
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        torch.distributed.barrier()

    step = 0
    seen_clips = 0
    start_t = time.monotonic()
    last20_start = int(math.floor(0.80 * total_steps))
    tail_ces, tail_accs = [], []

    torch.cuda.reset_peak_memory_stats(device)
    log_file = (out_dir / f"rank{rank}_steps.jsonl").open("w")

    for epoch in range(1, epochs + 1):
        ds.set_epoch(epoch - 1)
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        engine.train()

        optim.zero_grad(set_to_none=True)
        accum_buf = []

        # Compute exact bucket sizes to normalize accumulated gradients cleanly (handles tail < ACCUM_CLIPS).
        n_batches = len(loader)
        for b_idx, clip in enumerate(loader):
            bucket_idx = b_idx // ACCUM_CLIPS
            bucket_start = bucket_idx * ACCUM_CLIPS
            bucket_size = min(ACCUM_CLIPS, n_batches - bucket_start)

            rng_vda = random.Random(SEED + 99991 + (epoch - 1) * 1000003 + int(clip["idx"])) if arm == OUR_V2 else None
            loss, metrics = engine(clip, device, rng_vda=rng_vda)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss on {arm} stage {stage} epoch {epoch} step {step}")

            sync_now = ((b_idx + 1) % ACCUM_CLIPS == 0) or (b_idx + 1 == n_batches)
            scaled = loss / bucket_size
            if is_ddp and not sync_now:
                with engine.no_sync():
                    scaled.backward()
            else:
                scaled.backward()

            accum_buf.append({k: float(v.item()) if torch.is_tensor(v) else float(v) for k, v in metrics.items()})
            seen_clips += 1

            if sync_now:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.parameters(), GRAD_CLIP, error_if_nonfinite=True))
                step += 1
                lr = _lr_for_step(step, total_steps, stage)
                for pg in optim.param_groups:
                    pg["lr"] = lr
                optim.step()
                optim.zero_grad(set_to_none=True)

                avg = {k: sum(x[k] for x in accum_buf) / len(accum_buf) for k in accum_buf[0]}
                accum_buf.clear()

                if step > last20_start:
                    tail_ces.append(avg["final_identity_ce"])
                    tail_accs.append(avg["final_top1_acc"])

                if rank == 0:
                    rec = dict(
                        epoch=epoch,
                        step=step,
                        total_steps=total_steps,
                        clips=seen_clips,
                        lr=lr,
                        grad_norm=grad_norm,
                        elapsed_seconds=time.monotonic() - start_t,
                        **avg,
                    )
                    log_file.write(json.dumps(rec, allow_nan=False) + "\n")
                    if step % 100 == 0 or step == total_steps:
                        log_file.flush()
                        print(
                            f"[{stage}] {arm} ep={epoch}/{epochs} step={step}/{total_steps} "
                            f"ce={avg['final_identity_ce']:.4f} acc={avg['final_top1_acc']:.3f} grad={grad_norm:.3f}",
                            flush=True,
                        )

        if rank == 0 and stage == "B":
            ckpt_latest = out_dir / "latest.pt"
            torch.save(model.state_dict(), ckpt_latest)

    log_file.close()
    peak_bytes = torch.cuda.max_memory_allocated(device)

    if is_ddp:
        torch.distributed.barrier()

    if rank == 0:
        ckpt_name = "epoch1.pt" if stage == "A" else "final.pt"
        ckpt_path = out_dir / ckpt_name
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(cpu_state, ckpt_path)
        ckpt_sha = sha(ckpt_path)

        reloaded = MOTIPv2Aligned(arm)
        reloaded.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
        exact = all(torch.equal(cpu_state[k], reloaded.state_dict()[k]) for k in cpu_state)
        if not exact:
            raise RuntimeError(f"Exact CPU reload check failed on {arm} {ckpt_path}")

        tail_ce = float(np.mean(tail_ces)) if tail_ces else float("nan")
        tail_acc = float(np.mean(tail_accs)) if tail_accs else float("nan")
        summary = dict(
            status="COMPLETED",
            stage=stage,
            arm=arm,
            seed=SEED,
            epochs=epochs,
            world_size=world_size,
            steps=step,
            total_steps=total_steps,
            clips_per_rank=seen_clips,
            effective_clips=seen_clips * world_size,
            effective_group_clips_per_step=world_size * ACCUM_CLIPS * GROUPS,
            tail20_final_identity_ce=tail_ce,
            tail20_final_top1_acc=tail_acc,
            checkpoint=str(ckpt_path),
            checkpoint_sha256=ckpt_sha,
            reload="EXACT",
            peak_bytes=peak_bytes,
            elapsed_seconds=time.monotonic() - start_t,
            finished_at=now(),
        )
        write(out_dir / "summary.json", summary)
        if stage == "B" and (out_dir / "latest.pt").exists():
            (out_dir / "latest.pt").unlink()

    if is_ddp:
        torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unit_test")
    tr = sub.add_parser("train")
    tr.add_argument("--arm", required=True, choices=ARMS)
    tr.add_argument("--stage", required=True, choices=("A", "B"))
    args = parser.parse_args()
    if args.cmd == "unit_test":
        verify_unit_alignment_and_init()
    elif args.cmd == "train":
        train_arm(args.arm, args.stage)


if __name__ == "__main__":
    main()
