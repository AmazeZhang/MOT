#!/usr/bin/env python3
"""S40 LOCK + FIT implementation (CPU-only float32/float64, zero dev8 GT access)."""

import argparse
import csv
import json
from pathlib import Path
import random
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

from s36_amodal import (
    FEAT_DIM,
    AmodalRefinerMLP,
    _box_iou_matrix,
    build_amodal_feature,
    build_features_from_cache_npz,
    build_training_arrays,
    decode_delta_batch_np,
    decode_delta_torch,
    giou_loss,
    load_gt_by_frame,
)
from s36_engine import emit_arm_from_cache, write_mot_txt
from s40_common import (
    ARMS,
    DANCE_ROOT,
    FEATURE_NAMES_22,
    ID,
    PROTOCOL,
    RUN,
    S36_CACHE_DIR,
    S36_M3_TRAIN32_CKPT,
    S36_M3_TRAIN32_CURVE,
    S36_M3_TRAIN32_JSON,
    S36_REV2_ANCHOR_CSV,
    SPLIT_MANIFEST,
    enforce_cpu_only,
    now,
    read_json,
    seq_length_ini,
    sha256_file,
    spec,
    splits,
    write_json,
)


def clip_boxes_xyxy_np(boxes_xyxy: np.ndarray, img_wh: tuple[int, int]) -> np.ndarray:
    """Apply exact s36_amodal.decode_delta_batch_np final image boundary clipping."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    W, H = float(img_wh[0]), float(img_wh[1])
    b = np.asarray(boxes_xyxy, dtype=np.float32)
    x1_in, y1_in, x2_in, y2_in = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    w = np.maximum(x2_in - x1_in, 2.0)
    h = np.maximum(y2_in - y1_in, 2.0)
    cx = 0.5 * (x1_in + x2_in)
    cy = 0.5 * (y1_in + y2_in)
    x1 = np.clip(cx - 0.5 * w, 0.0, W - 2.0)
    y1 = np.clip(cy - 0.5 * h, 0.0, H - 2.0)
    x2 = np.clip(cx + 0.5 * w, x1 + 2.0, W)
    y2 = np.clip(cy + 0.5 * h, y1 + 2.0, H)
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def build_features_no_context(npz) -> np.ndarray:
    """Build 22-dim features replacing roll_wh with (0, 0) and nbr_box with None before construction."""
    modals = npz["modal_boxes"].astype(np.float32)
    dets = npz["det_boxes"].astype(np.float32)
    has_det = npz["has_det"].astype(bool)
    det_conf = npz["det_conf"].astype(np.float32)
    nu = npz["nu"].astype(np.float32)
    ell = npz["ell"].astype(np.float32)
    miou = npz["miou"].astype(np.float32)
    wh = tuple(map(int, npz["img_wh"]))

    feats = np.empty((len(modals), FEAT_DIM), dtype=np.float32)
    for k in range(len(modals)):
        feats[k] = build_amodal_feature(
            modal_box=modals[k],
            det_box=dets[k] if has_det[k] else None,
            det_conf=float(det_conf[k]),
            nu_i=float(nu[k]),
            ell_i=float(ell[k]),
            miou_i=float(miou[k]),
            roll_wh=(0.0, 0.0),
            nbr_box=None,
            img_wh=wh,
        )
    return feats


def build_train32_aligned_pairs(cache_dir: Path, train32: list[str]) -> dict:
    """Reproduce exact s36_amodal.build_training_arrays pair ordering while retaining det_boxes/has_det alignment."""
    feats_list, feats_nc_list = [], []
    modals_list, dets_list, has_det_list = [], [], []
    gts_list, clean_list, img_wh_list = [], [], []
    row_keys = []

    for seq in sorted(train32):
        npz = np.load(cache_dir / f"{seq}.npz")
        frames = npz["frames"]
        tids = npz["tids"]
        modals = npz["modal_boxes"].astype(np.float32)
        dets = npz["det_boxes"].astype(np.float32)
        has_det = npz["has_det"].astype(bool)
        nu_arr = npz["nu"].astype(np.float32)
        miou_arr = npz["miou"].astype(np.float32)
        wh = npz["img_wh"].astype(np.float32)
        feats = build_features_from_cache_npz(npz)
        feats_nc = build_features_no_context(npz)
        gt_by_frame = load_gt_by_frame(seq)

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
                k = int(idx[ri])
                feats_list.append(feats[k])
                feats_nc_list.append(feats_nc[k])
                modals_list.append(modals[k])
                dets_list.append(dets[k])
                has_det_list.append(bool(has_det[k]))
                gts_list.append(gt_boxes[ci])
                clean_list.append(bool((nu_arr[k] >= 0.85) and (miou_arr[k] < 0.08)))
                img_wh_list.append(wh)
                row_keys.append((seq, int(fr), k, int(tids[k])))

    return {
        "feats": np.asarray(feats_list, dtype=np.float32),
        "feats_no_context": np.asarray(feats_nc_list, dtype=np.float32),
        "modals": np.asarray(modals_list, dtype=np.float32),
        "dets": np.asarray(dets_list, dtype=np.float32),
        "has_det": np.asarray(has_det_list, dtype=bool),
        "gts": np.asarray(gts_list, dtype=np.float32),
        "clean": np.asarray(clean_list, dtype=bool),
        "img_wh": np.asarray(img_wh_list, dtype=np.float32),
        "row_keys": row_keys,
    }


def apply_scale_np(modals: np.ndarray, scale_w: float, scale_h: float, img_wh: tuple[int, int]) -> np.ndarray:
    mw = np.maximum(modals[:, 2] - modals[:, 0], 2.0)
    mh = np.maximum(modals[:, 3] - modals[:, 1], 2.0)
    cx = 0.5 * (modals[:, 0] + modals[:, 2])
    cy = 0.5 * (modals[:, 1] + modals[:, 3])
    w = mw * float(scale_w)
    h = mh * float(scale_h)
    raw = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1).astype(np.float32)
    return clip_boxes_xyxy_np(raw, img_wh)


def apply_mix_np(modals: np.ndarray, dets: np.ndarray, has_det: np.ndarray, alpha: float, img_wh: tuple[int, int]) -> np.ndarray:
    raw = modals.astype(np.float32).copy()
    mask = has_det.astype(bool)
    if mask.any():
        raw[mask] = modals[mask] + float(alpha) * (dets[mask] - modals[mask])
    return clip_boxes_xyxy_np(raw, img_wh)


class Linear22Head(nn.Module):
    """92-parameter zero-initialized linear baseline sharing the exact S36 bounded decoder."""

    def __init__(self, in_dim: int = FEAT_DIM):
        super().__init__()
        self.linear = nn.Linear(in_dim, 4)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def run_synthetic_unit_checks() -> dict:
    """LOCK synthetic checks: no-det fallback, bounds clipping, and zero-residual at init."""
    wh = (1920, 1080)
    modals = np.array([
        [100.0, 120.0, 220.0, 480.0],
        [-5.0, 5.0, 40.0, 1090.0],  # crosses image boundary
        [1890.0, 1040.0, 1930.0, 1095.0],
    ], dtype=np.float32)
    dets = np.array([
        [110.0, 115.0, 230.0, 490.0],
        [0.0, 0.0, 0.0, 0.0],
        [1880.0, 1030.0, 1918.0, 1078.0],
    ], dtype=np.float32)
    has_det = np.array([True, False, True], dtype=bool)
    nu = np.array([0.90, 0.40, 0.95], dtype=np.float32)
    miou = np.array([0.02, 0.30, 0.01], dtype=np.float32)

    # Zero residual parity with S36 decoder
    zeros = np.zeros((3, 4), dtype=np.float32)
    s36_zero = decode_delta_batch_np(modals, zeros, nu, miou, wh)
    clip_zero = clip_boxes_xyxy_np(modals, wh)
    assert np.allclose(s36_zero, clip_zero, atol=1e-6), "clip_boxes_xyxy_np != S36 zero-delta decoder"

    # MIX fallback check: row 1 (has_det=False) must equal clipped modal exactly regardless of dets[1]
    mix_out = apply_mix_np(modals, dets, has_det, alpha=0.75, img_wh=wh)
    assert np.allclose(mix_out[1], clip_zero[1], atol=1e-6), "MIX failed no-detection fallback"
    assert (mix_out[:, 0] >= 0.0).all() and (mix_out[:, 2] <= wh[0]).all()
    assert (mix_out[:, 1] >= 0.0).all() and (mix_out[:, 3] <= wh[1]).all()
    assert ((mix_out[:, 2] - mix_out[:, 0]) >= 2.0 - 1e-4).all()
    assert ((mix_out[:, 3] - mix_out[:, 1]) >= 2.0 - 1e-4).all()

    # SCALE bounds check
    sc_out = apply_scale_np(modals, 1.5, 1.8, wh)
    assert (sc_out[:, 0] >= 0.0).all() and (sc_out[:, 2] <= wh[0]).all()
    assert (sc_out[:, 1] >= 0.0).all() and (sc_out[:, 3] <= wh[1]).all()

    # LIN22 & NO_CONTEXT zero-init zero-residual check
    x_dummy = torch.randn(3, FEAT_DIM, dtype=torch.float32)
    lin = Linear22Head()
    mlp = AmodalRefinerMLP()
    with torch.no_grad():
        d_lin = lin(x_dummy).numpy()
        d_mlp = mlp(x_dummy).numpy()
    assert np.all(d_lin == 0.0) and np.all(d_mlp == 0.0), "Zero-init residual check failed"
    assert np.allclose(decode_delta_batch_np(modals, d_lin, nu, miou, wh), s36_zero, atol=1e-6)
    assert np.allclose(decode_delta_batch_np(modals, d_mlp, nu, miou, wh), s36_zero, atol=1e-6)

    return {
        "clip_matches_s36_zero_delta": True,
        "mix_no_det_fallback_exact": True,
        "bounds_clipped_in_image": True,
        "lin22_and_nocontext_zero_init_zero_residual": True,
    }


def stage_lock() -> dict:
    t0 = time.perf_counter()
    proto = spec()
    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]

    # 1. Verify manifests, split sha256, sequence counts, frame counts, and S36 files
    proto_sha = sha256_file(PROTOCOL)
    split_sha = sha256_file(SPLIT_MANIFEST)
    assert split_sha == proto["data"]["split_sha256"], f"Split SHA mismatch: {split_sha}"
    assert len(train32) == 32 and len(dev8) == 8 and set(train32).isdisjoint(set(dev8))

    t32_frames = sum(seq_length_ini(s, "train") for s in train32)
    d8_frames = sum(seq_length_ini(s, "train") for s in dev8)
    assert t32_frames == 34231 and d8_frames == 7565

    assert S36_M3_TRAIN32_CKPT.exists() and S36_REV2_ANCHOR_CSV.exists()
    m3_ckpt_sha = sha256_file(S36_M3_TRAIN32_CKPT)
    m3_meta = read_json(S36_M3_TRAIN32_JSON)
    anchor_sha = sha256_file(S36_REV2_ANCHOR_CSV)

    cache_hashes = {}
    for seq in sorted(train32 + dev8):
        npz_p = S36_CACHE_DIR / f"{seq}.npz"
        assert npz_p.exists(), f"Missing cache: {npz_p}"
        cache_hashes[seq] = sha256_file(npz_p)

    # 2. Verify train32 pair alignment against exact s36_amodal.build_training_arrays
    s36_f, s36_m, s36_g, s36_c, s36_wh = build_training_arrays(S36_CACHE_DIR, train32)
    aligned = build_train32_aligned_pairs(S36_CACHE_DIR, train32)
    assert len(s36_f) == 259811, f"Expected 259811 train pairs, got {len(s36_f)}"
    assert int((~s36_c).sum()) == 16385, f"Expected 16385 non-clean pairs, got {int((~s36_c).sum())}"
    assert np.array_equal(s36_f, aligned["feats"])
    assert np.array_equal(s36_m, aligned["modals"])
    assert np.array_equal(s36_g, aligned["gts"])
    assert np.array_equal(s36_c, aligned["clean"])
    assert np.array_equal(s36_wh, aligned["img_wh"])

    # Verify all dev8 caches have finite inputs & zero duplicate (frame, tid) keys
    dev8_row_stats = {}
    for seq in dev8:
        npz = np.load(S36_CACHE_DIR / f"{seq}.npz")
        fr = npz["frames"].astype(np.int64)
        td = npz["tids"].astype(np.int64)
        keys = set(zip(fr.tolist(), td.tolist()))
        assert len(keys) == len(fr), f"Duplicate (frame, tid) in cache {seq}"
        assert np.isfinite(npz["modal_boxes"]).all() and np.isfinite(npz["scores"]).all()
        dev8_row_stats[seq] = {"rows": int(len(fr)), "has_det_rows": int(npz["has_det"].sum())}

    # 3. Synthetic boundary & fallback unit checks
    synth = run_synthetic_unit_checks()

    payload = {
        "at": now(),
        "stage": "LOCK",
        "status": "PASS",
        "passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "protocol_id": ID,
        "protocol_sha256": proto_sha,
        "split_sha256": split_sha,
        "train32_frames": t32_frames,
        "dev8_frames": d8_frames,
        "train_pairs": int(len(s36_f)),
        "nonclean_pairs": int((~s36_c).sum()),
        "has_det_train_pairs": int(aligned["has_det"].sum()),
        "m3_train32_ckpt_sha256": m3_ckpt_sha,
        "m3_train32_record": m3_meta,
        "anchor_csv_sha256": anchor_sha,
        "cache_sha256": cache_hashes,
        "dev8_row_stats": dev8_row_stats,
        "synthetic_checks": synth,
        "dev8_gt_accessed": False,
    }
    write_json(RUN / "lock_summary.json", payload)
    print("S40 LOCK PASS:", json.dumps({k: payload[k] for k in ("train_pairs", "nonclean_pairs", "has_det_train_pairs", "elapsed_seconds")}, indent=2))
    return payload


def _train_cpu_arm(
    arm_name: str,
    model: nn.Module,
    feats: np.ndarray,
    modals: np.ndarray,
    gts: np.ndarray,
    clean: np.ndarray,
    img_wh: np.ndarray,
    perm_rng_state: torch.Tensor,
    out_ckpt: Path,
    curve_csv: Path,
    epochs: int = 16,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> dict:
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0)

    x_t = torch.from_numpy(feats).to(dtype=torch.float32, device=dev)
    m_t = torch.from_numpy(modals).to(dtype=torch.float32, device=dev)
    g_t = torch.from_numpy(gts).to(dtype=torch.float32, device=dev)
    c_t = torch.from_numpy(clean).to(dtype=torch.bool, device=dev)
    wh_t = torch.from_numpy(img_wh).to(dtype=torch.float32, device=dev)

    model.eval()
    with torch.no_grad():
        pred0 = decode_delta_torch(m_t, model(x_t), c_t)
        loss0_giou = float(giou_loss(pred0, g_t).item())

    n_total = len(feats)
    sample_w = torch.where(c_t, 1.0, 2.0)

    # Constant vs active input column audit
    col_std = feats.std(axis=0)
    const_cols = [
        {"index": int(i), "name": FEATURE_NAMES_22[i], "constant_value": float(feats[0, i])}
        for i in range(FEAT_DIM) if col_std[i] == 0.0
    ]
    active_cols = [FEATURE_NAMES_22[i] for i in range(FEAT_DIM) if col_std[i] > 0.0]

    # Track exact RNG state for the 16 randperm(N) epochs
    torch.set_rng_state(perm_rng_state.clone())

    grad_nonzero_mask = {name: torch.zeros_like(param, dtype=torch.bool) for name, param in model.named_parameters()}
    optimizer_steps = 0
    samples_exposed = 0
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
            assert torch.isfinite(loss), f"Non-finite loss in {arm_name} epoch {ep}"
            loss.backward()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_nonzero_mask[name] |= (param.grad != 0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            optimizer_steps += 1
            samples_exposed += int(len(idx))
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
                samples_seen=samples_exposed,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
            )
        )

    active_grad_params = sum(int(m.sum().item()) for m in grad_nonzero_mask.values())

    model.eval()
    with torch.no_grad():
        pred_f = decode_delta_torch(m_t, model(x_t), c_t)
        final_giou = float(giou_loss(pred_f, g_t).item())
        occ_mask = ~c_t
        occ_giou0 = float(giou_loss(pred0[occ_mask], g_t[occ_mask]).item())
        occ_giouf = float(giou_loss(pred_f[occ_mask], g_t[occ_mask]).item())

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "arm": arm_name,
            "nominal_params": n_params,
            "active_grad_params": active_grad_params,
            "seed": 73,
            "epochs": epochs,
            "optimizer_steps": optimizer_steps,
            "samples_exposed": samples_exposed,
        },
        out_ckpt,
    )

    curve_csv.parent.mkdir(parents=True, exist_ok=True)
    with curve_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "lr", "loss", "giou_loss", "norm_l1", "samples_seen", "elapsed_seconds"])
        w.writeheader()
        w.writerows(curve_rows)

    return {
        "arm": arm_name,
        "nominal_trainable_params": n_params,
        "active_grad_params": active_grad_params,
        "constant_input_columns": const_cols,
        "active_input_columns_count": len(active_cols),
        "sample_count": int(n_total),
        "occluded_sample_count": int((~clean).sum()),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer_steps": optimizer_steps,
        "samples_exposed": samples_exposed,
        "step0_giou_loss": loss0_giou,
        "final_giou_loss": final_giou,
        "occ_step0_giou_loss": occ_giou0,
        "occ_final_giou_loss": occ_giouf,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "ckpt_path": str(out_ckpt),
        "ckpt_sha256": sha256_file(out_ckpt),
        "curve_csv": str(curve_csv),
    }


def stage_fit() -> dict:
    t0 = time.perf_counter()
    lock_p = RUN / "lock_summary.json"
    assert lock_p.exists() and read_json(lock_p).get("passed") is True, "LOCK must pass before FIT"

    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]

    # 1. Build paired train32 arrays (reads GT strictly from train32 only)
    aligned = build_train32_aligned_pairs(S36_CACHE_DIR, train32)
    N = len(aligned["feats"])
    assert N == 259811

    # 2. Analytic fit 1: SCALE (float64 componentwise median GT/modal width and height ratios clamped to [1, 2])
    m64 = aligned["modals"].astype(np.float64)
    g64 = aligned["gts"].astype(np.float64)
    mw64 = np.maximum(m64[:, 2] - m64[:, 0], 2.0)
    mh64 = np.maximum(m64[:, 3] - m64[:, 1], 2.0)
    gw64 = np.maximum(g64[:, 2] - g64[:, 0], 1.0)
    gh64 = np.maximum(g64[:, 3] - g64[:, 1], 1.0)
    raw_med_w = float(np.median(gw64 / mw64))
    raw_med_h = float(np.median(gh64 / mh64))
    scale_w = float(np.clip(raw_med_w, 1.0, 2.0))
    scale_h = float(np.clip(raw_med_h, 1.0, 2.0))

    # 3. Analytic fit 2: MIX (float64 LS alpha over has_det pairs in train32)
    hd = aligned["has_det"]
    d64 = aligned["dets"][hd].astype(np.float64)
    md64 = m64[hd]
    gd64 = g64[hd]
    wh64 = aligned["img_wh"][hd].astype(np.float64)
    norm4 = np.stack([wh64[:, 0], wh64[:, 1], wh64[:, 0], wh64[:, 1]], axis=1)
    X = (d64 - md64) / norm4
    Y = (gd64 - md64) / norm4
    denom = float(np.sum(X * X))
    numer = float(np.sum(X * Y))
    alpha_raw = (numer / denom) if denom > 0.0 else 0.0
    alpha = float(np.clip(alpha_raw, 0.0, 1.0))

    analytic_summary = {
        "SCALE": {
            "sample_count": int(N),
            "raw_median_w_ratio": raw_med_w,
            "raw_median_h_ratio": raw_med_h,
            "clamped_scale_w": scale_w,
            "clamped_scale_h": scale_h,
            "fit_scalars": 2,
        },
        "MIX": {
            "sample_count_has_det": int(hd.sum()),
            "raw_alpha": alpha_raw,
            "clamped_alpha": alpha,
            "numerator": numer,
            "denominator": denom,
            "fit_scalars": 1,
        },
    }

    # 4. Learned fits: capture exact CPU RNG state right after seeded S36 AmodalRefinerMLP() construction
    random.seed(73)
    np.random.seed(73)
    torch.manual_seed(73)
    _ref_mlp_for_rng = AmodalRefinerMLP()
    perm_rng_state = torch.get_rng_state().clone()
    del _ref_mlp_for_rng

    # Also cross-check that this seeded RNG reproduces the exact historical S36 m3_train32 training curve?
    # Note: s36_amodal.py evaluates pred0 with no_grad (does not advance RNG) then calls torch.randperm(n_total).
    m3_fit_dir = RUN / "models"
    lin22_model = Linear22Head(in_dim=FEAT_DIM)
    lin22_summary = _train_cpu_arm(
        arm_name="LIN22",
        model=lin22_model,
        feats=aligned["feats"],
        modals=aligned["modals"],
        gts=aligned["gts"],
        clean=aligned["clean"],
        img_wh=aligned["img_wh"],
        perm_rng_state=perm_rng_state,
        out_ckpt=m3_fit_dir / "lin22_train32.pt",
        curve_csv=m3_fit_dir / "lin22_train32_curve.csv",
    )

    random.seed(73)
    np.random.seed(73)
    torch.manual_seed(73)
    nc_model = AmodalRefinerMLP()
    nc_summary = _train_cpu_arm(
        arm_name="NO_CONTEXT",
        model=nc_model,
        feats=aligned["feats_no_context"],
        modals=aligned["modals"],
        gts=aligned["gts"],
        clean=aligned["clean"],
        img_wh=aligned["img_wh"],
        perm_rng_state=perm_rng_state,
        out_ckpt=m3_fit_dir / "no_context_train32.pt",
        curve_csv=m3_fit_dir / "no_context_train32_curve.csv",
    )

    # 5. Lock all 7 predictions on dev8 (ZERO GT access on dev8!)
    pred_root = RUN / "predictions"
    lin22_model.eval()
    nc_model.eval()

    locked_hashes = {arm: {} for arm in ARMS}
    a0_keys_ref = {}
    a0_scores_ref = {}
    row_counts = {arm: 0 for arm in ARMS}

    for seq in dev8:
        npz = np.load(S36_CACHE_DIR / f"{seq}.npz")
        frames = npz["frames"].astype(np.int32)
        tids = npz["tids"].astype(np.int32)
        modals = npz["modal_boxes"].astype(np.float32)
        dets = npz["det_boxes"].astype(np.float32)
        has_det = npz["has_det"].astype(bool)
        scores = npz["scores"].astype(np.float32)
        nu = npz["nu"].astype(np.float32)
        miou = npz["miou"].astype(np.float32)
        img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

        # A0, A1, M3 emitted via exact S36 code
        rows_a0 = emit_arm_from_cache(S36_CACHE_DIR / f"{seq}.npz", "A0_S0_PERSISTENT_SAM2")
        rows_a1 = emit_arm_from_cache(S36_CACHE_DIR / f"{seq}.npz", "A1_S0_RULE_CTRL")
        rows_m3 = emit_arm_from_cache(S36_CACHE_DIR / f"{seq}.npz", "A2_S0_M3_ONLINE", amodal_ckpt=str(S36_M3_TRAIN32_CKPT))

        # SCALE & MIX
        boxes_scale = apply_scale_np(modals, scale_w, scale_h, img_wh)
        boxes_mix = apply_mix_np(modals, dets, has_det, alpha, img_wh)

        # LIN22
        feats_full = build_features_from_cache_npz(npz)
        with torch.inference_mode():
            d_lin = lin22_model(torch.from_numpy(feats_full)).numpy()
        boxes_lin22 = decode_delta_batch_np(modals, d_lin, nu, miou, img_wh)

        # NO_CONTEXT
        feats_nc = build_features_no_context(npz)
        with torch.inference_mode():
            d_nc = nc_model(torch.from_numpy(feats_nc)).numpy()
        boxes_nc = decode_delta_batch_np(modals, d_nc, nu, miou, img_wh)

        def _to_rows(boxes_np: np.ndarray) -> list[tuple]:
            out = []
            for k in range(len(frames)):
                x1, y1, x2, y2 = map(float, boxes_np[k])
                out.append((int(frames[k]), int(tids[k]), x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), float(scores[k])))
            return out

        rows_by_arm = {
            "A0": rows_a0,
            "A1": rows_a1,
            "SCALE": _to_rows(boxes_scale),
            "MIX": _to_rows(boxes_mix),
            "LIN22": _to_rows(boxes_lin22),
            "NO_CONTEXT": _to_rows(boxes_nc),
            "M3": rows_m3,
        }

        a0_keys = [(r[0], r[1]) for r in rows_a0]
        a0_sc = [f"{r[6]:.4f}" for r in rows_a0]
        assert len(set(a0_keys)) == len(a0_keys), f"Duplicate keys in A0/{seq}"
        a0_keys_ref[seq] = a0_keys
        a0_scores_ref[seq] = a0_sc

        for arm in ARMS:
            rlist = rows_by_arm[arm]
            assert len(rlist) == len(a0_keys), f"Row count mismatch {arm}/{seq}"
            keys_arm = [(r[0], r[1]) for r in rlist]
            sc_arm = [f"{r[6]:.4f}" for r in rlist]
            assert keys_arm == a0_keys, f"Key/order mismatch {arm}/{seq}"
            assert sc_arm == a0_scores_ref[seq], f"Score mismatch {arm}/{seq}"
            for r in rlist:
                assert all(np.isfinite(r[2:7])), f"Non-finite output in {arm}/{seq}"
            txt_p = pred_root / arm / f"{seq}.txt"
            write_mot_txt(rlist, txt_p)
            locked_hashes[arm][seq] = sha256_file(txt_p)
            row_counts[arm] += len(rlist)

    fit_summary = {
        "at": now(),
        "stage": "FIT",
        "status": "PASS",
        "passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "analytic": analytic_summary,
        "learned": {
            "LIN22": lin22_summary,
            "NO_CONTEXT": nc_summary,
            "M3_historical_reference": {
                "ckpt_path": str(S36_M3_TRAIN32_CKPT),
                "ckpt_sha256": sha256_file(S36_M3_TRAIN32_CKPT),
                "curve_csv": str(S36_M3_TRAIN32_CURVE),
                "record": read_json(S36_M3_TRAIN32_JSON),
                "nominal_trainable_params": 12292,
                "active_grad_params_note": "Historical S36 weights frozen; S40 did not retrain M3.",
            },
        },
        "locked_row_counts": row_counts,
        "prediction_key_score_order_parity": True,
        "locked_prediction_sha256": locked_hashes,
        "dev8_gt_accessed": False,
    }
    write_json(RUN / "fit_summary.json", fit_summary)
    print("S40 FIT PASS:", json.dumps({
        "SCALE": (scale_w, scale_h),
        "MIX_alpha": alpha,
        "LIN22_final_giou": lin22_summary["final_giou_loss"],
        "NO_CONTEXT_final_giou": nc_summary["final_giou_loss"],
        "row_counts": row_counts,
        "elapsed_seconds": fit_summary["elapsed_seconds"],
    }, indent=2))
    return fit_summary


def main():
    enforce_cpu_only(torch)
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["LOCK", "FIT"])
    args = p.parse_args()
    if args.stage == "LOCK":
        stage_lock()
    elif args.stage == "FIT":
        stage_fit()


if __name__ == "__main__":
    main()
