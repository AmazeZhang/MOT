#!/usr/bin/env python3
"""S37 M3: Parameterized wrapper delegating directly to S36 AmodalRefinerMLP & exact 22-dim features (DanceTrack + SportsMOT)."""

import csv
from pathlib import Path
import random

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

from s36_amodal import (
    AmodalRefinerMLP,
    FEAT_DIM,
    MAX_PARAMS,
    _box_iou_matrix,
    apply_amodal_delta,
    build_amodal_feature,
    build_features_from_cache_npz,
    decode_delta_batch_np,
    decode_delta_torch,
    giou_loss,
)
from s37_common import now, write


def load_gt_by_frame(gt_train_root: Path, seq: str) -> dict[int, np.ndarray]:
    gt_path = gt_train_root / seq / "gt/gt.txt"
    by_frame: dict[int, list[list[float]]] = {}
    with gt_path.open("r") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 6:
                continue
            fr = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 1.0 or h <= 1.0:
                continue
            by_frame.setdefault(fr, []).append([x, y, x + w, y + h])
    return {fr: np.asarray(rows, dtype=np.float32) for fr, rows in by_frame.items()}


def build_training_arrays(cache_dir: Path, gt_train_root: Path, seq_names: list[str]) -> tuple[np.ndarray, ...]:
    feats_list, modals_list, gts_list, clean_list, img_wh_list = [], [], [], [], []
    for seq in sorted(seq_names):
        npz = np.load(cache_dir / f"{seq}.npz")
        frames = npz["frames"]
        if len(frames) == 0:
            continue
        modals = npz["modal_boxes"].astype(np.float32)
        nu_arr = npz["nu"].astype(np.float32)
        miou_arr = npz["miou"].astype(np.float32)
        wh = npz["img_wh"].astype(np.float32)
        feats = build_features_from_cache_npz(npz)
        gt_by_frame = load_gt_by_frame(gt_train_root, seq)

        for fr in np.unique(frames):
            gt_boxes = gt_by_frame.get(int(fr))
            if gt_boxes is None or len(gt_boxes) == 0:
                continue
            idx = np.where(frames == fr)[0]
            iou = _box_iou_matrix(modals[idx], gt_boxes)
            r_idx, c_idx = linear_sum_assignment(1.0 - iou)
            for ri, ci in zip(r_idx, c_idx):
                if iou[ri, ci] < 0.35:
                    continue
                k = idx[ri]
                feats_list.append(feats[k])
                modals_list.append(modals[k])
                gts_list.append(gt_boxes[ci])
                clean_list.append((nu_arr[k] >= 0.85) and (miou_arr[k] < 0.08))
                img_wh_list.append(wh)

    return (
        np.asarray(feats_list, dtype=np.float32),
        np.asarray(modals_list, dtype=np.float32),
        np.asarray(gts_list, dtype=np.float32),
        np.asarray(clean_list, dtype=bool),
        np.asarray(img_wh_list, dtype=np.float32),
    )


def train_amodal_model(
    cache_dir: Path,
    gt_train_root: Path,
    train_seqs: list[str],
    out_ckpt: Path,
    curve_csv: Path,
    seed: int = 73,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    feats, modals, gts, clean, img_wh = build_training_arrays(cache_dir, gt_train_root, train_seqs)
    if len(feats) < 100:
        raise RuntimeError(f"Too few matched amodal training pairs ({len(feats)}) from {cache_dir}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device)
    model = AmodalRefinerMLP().to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params >= MAX_PARAMS:
        raise RuntimeError(f"Amodal model exceeds <50K param limit: {n_params}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.from_numpy(feats).to(dev)
    m_t = torch.from_numpy(modals).to(dev)
    g_t = torch.from_numpy(gts).to(dev)
    c_t = torch.from_numpy(clean).to(dev)
    wh_t = torch.from_numpy(img_wh).to(dev)

    model.eval()
    with torch.no_grad():
        pred0 = decode_delta_torch(m_t, model(x_t), c_t)
        loss0_giou = float(giou_loss(pred0, g_t).item())

    n_total = len(feats)
    sample_w = torch.where(c_t, 1.0, 2.0)

    curve_rows = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_total, device=dev)
        tot_loss = tot_giou = tot_l1 = 0.0
        n_batches = 0
        for s in range(0, n_total, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            delta = model(x_t[idx])
            pred = decode_delta_torch(m_t[idx], delta, c_t[idx])
            norm_scale = torch.cat([wh_t[idx], wh_t[idx]], dim=-1).clamp(min=1.0)
            l1 = nn.functional.smooth_l1_loss(pred / norm_scale, g_t[idx] / norm_scale, reduction="none").mean(-1)
            l1_w = (l1 * sample_w[idx]).mean()
            lg = giou_loss(pred, g_t[idx])
            loss = lg + 15.0 * l1_w
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            tot_giou += float(lg.item())
            tot_l1 += float(l1.mean().item())
            n_batches += 1
        sched.step()
        curve_rows.append(
            dict(
                epoch=ep,
                lr=float(opt.param_groups[0]["lr"]),
                loss=tot_loss / max(n_batches, 1),
                giou_loss=tot_giou / max(n_batches, 1),
                norm_l1=tot_l1 / max(n_batches, 1),
            )
        )

    model.eval()
    with torch.no_grad():
        pred_f = decode_delta_torch(m_t, model(x_t), c_t)
        final_giou = float(giou_loss(pred_f, g_t).item())
        occ_mask = ~c_t
        occ_giou0 = float(giou_loss(pred0[occ_mask], g_t[occ_mask]).item()) if occ_mask.any() else loss0_giou
        occ_giouf = float(giou_loss(pred_f[occ_mask], g_t[occ_mask]).item()) if occ_mask.any() else final_giou

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "trainable_params": n_params,
            "seed": seed,
            "epochs": epochs,
            "train_seqs": sorted(train_seqs),
            "sample_count": int(n_total),
            "occluded_sample_count": int((~clean).sum()),
        },
        out_ckpt,
    )

    curve_csv.parent.mkdir(parents=True, exist_ok=True)
    with curve_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "lr", "loss", "giou_loss", "norm_l1"])
        w.writeheader()
        w.writerows(curve_rows)

    summary = dict(
        at=now(),
        seed=seed,
        epochs=epochs,
        trainable_params=n_params,
        train_seqs_count=len(train_seqs),
        sample_count=int(n_total),
        occluded_sample_count=int((~clean).sum()),
        step0_giou_loss=loss0_giou,
        final_giou_loss=final_giou,
        occ_step0_giou_loss=occ_giou0,
        occ_final_giou_loss=occ_giouf,
        ckpt_path=str(out_ckpt),
        curve_csv=str(curve_csv),
    )
    write(out_ckpt.with_suffix(".json"), summary)
    return summary
