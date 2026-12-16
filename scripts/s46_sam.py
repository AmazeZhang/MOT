#!/usr/bin/env python3
"""S46 Stage B SAM 2.1 Large prompt/read engine, 256-grid readout, 2x2 decomposition, and offline fixtures."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from s36_engine import (
    CleanSamModels,
    MotionState,
    TrackObj,
    _batched_propagate_tracks,
    _box_to_point_inputs,
    _pack_mem_entry,
)
from s46_common import CHANNELS


def compute_256_readout(
    out_dict: dict[str, torch.Tensor],
    query_box_xyxy: np.ndarray | list[float],
    img_wh: tuple[int, int],
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Compute (object_score_logits, mean_sigmoid_inside_d, soft_iou_d) on the 256x256 SAM mask grid."""
    lr = out_dict["pred_masks"]
    assert lr.ndim == 4 and lr.shape[0] == 1 and lr.shape[1] == 1 and lr.shape[2:] == (256, 256), f"Unexpected shape: {lr.shape}"
    prob = torch.sigmoid(lr[0, 0].to(torch.float64)).detach().cpu().numpy()
    return compute_256_readout_from_prob_grid(
        prob_grid=prob,
        ell_scalar=float(out_dict["object_score_logits"].reshape(-1)[0].to(torch.float64).item()),
        query_box_xyxy=query_box_xyxy,
        img_wh=img_wh,
    )


def compute_256_readout_from_prob_grid(
    prob_grid: np.ndarray,
    ell_scalar: float,
    query_box_xyxy: np.ndarray | list[float],
    img_wh: tuple[int, int],
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Pure-numpy 256x256 grid readout using half-open [x1,x2) x [y1,y2) pixel bounds and center fallback."""
    prob = np.asarray(prob_grid, dtype=np.float64)
    assert prob.shape == (256, 256)
    W, H = float(img_wh[0]), float(img_wh[1])
    x1, y1, x2, y2 = map(float, query_box_xyxy)

    gx = (np.arange(256, dtype=np.float64) + 0.5) * (W / 256.0)
    gy = (np.arange(256, dtype=np.float64) + 0.5) * (H / 256.0)
    in_x = (gx >= x1) & (gx < x2)
    in_y = (gy >= y1) & (gy < y2)
    inside = in_y[:, None] & in_x[None, :]

    fallback_used = False
    cnt = int(inside.sum())
    if cnt == 0:
        fallback_used = True
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        ix = int(np.clip(np.floor(cx / W * 256.0), 0, 255))
        iy = int(np.clip(np.floor(cy / H * 256.0), 0, 255))
        inside = np.zeros((256, 256), dtype=bool)
        inside[iy, ix] = True
        cnt = 1

    sum_inside = float(prob[inside].sum())
    sum_all = float(prob.sum())
    count_f = float(cnt)
    mean_sig = float(sum_inside / count_f)
    denom = sum_all + count_f - sum_inside
    soft_iou = float(sum_inside / denom) if denom > 0.0 else 0.0
    ell = float(ell_scalar)
    assert math.isfinite(ell) and math.isfinite(mean_sig) and math.isfinite(soft_iou)
    return (ell, mean_sig, soft_iou), {"inside_count": cnt, "fallback_used": fallback_used}


def decompose_2x2(z11: float, z12: float, z21: float, z22: float) -> tuple[float, float, float, float]:
    """Return (m, R, C, I) where R=mean(row1)-mean(row2), C=mean(col1)-mean(col2), I=z11-z12-z21+z22."""
    m = 0.25 * (z11 + z12 + z21 + z22)
    r = 0.5 * (z11 + z12) - 0.5 * (z21 + z22)
    c = 0.5 * (z11 + z21) - 0.5 * (z12 + z22)
    inter = z11 - z12 - z21 + z22
    return float(m), float(r), float(c), float(inter)


def reconstruct_add(m: float, r: float, c: float) -> np.ndarray:
    """Reconstruct 2x2 additive surface preserving all row and column means."""
    return np.array(
        [
            [m + 0.5 * r + 0.5 * c, m + 0.5 * r - 0.5 * c],
            [m - 0.5 * r + 0.5 * c, m - 0.5 * r - 0.5 * c],
        ],
        dtype=np.float64,
    )


def reconstruct_full(m: float, r: float, c: float, inter: float) -> np.ndarray:
    """Reconstruct exact 2x2 matrix from (m, R, C, I)."""
    cb = 0.25 * inter * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    return reconstruct_add(m, r, c) + cb


def run_stage_b_offline_fixtures() -> dict[str, Any]:
    """Run required Stage B math, grid, empty/small-box fallback, swap symmetry, ADD mean, and FULL reconstruction tests."""
    # 1. Exact [[8,7],[4,3]] -> I=0 and [[8,3],[4,7]] -> I=8
    m0, r0, c0, i0 = decompose_2x2(8.0, 7.0, 4.0, 3.0)
    assert abs(i0 - 0.0) <= 1e-12 and abs(m0 - 5.5) <= 1e-12 and abs(r0 - 4.0) <= 1e-12 and abs(c0 - 1.0) <= 1e-12
    m1, r1, c1, i1 = decompose_2x2(8.0, 3.0, 4.0, 7.0)
    assert abs(i1 - 8.0) <= 1e-12 and abs(m1 - 5.5) <= 1e-12 and abs(r1 - 0.0) <= 1e-12 and abs(c1 - 1.0) <= 1e-12

    # 2. Per-channel swap symmetries, ADD row/col mean preservation, FULL reconstruction <= 1e-10
    rng = np.random.default_rng(73)
    max_recon_err = 0.0
    max_mean_err = 0.0
    for _ch_idx, _ch in enumerate(CHANNELS):
        for _ in range(25):
            mat = rng.normal(loc=0.0, scale=10.0, size=(2, 2))
            z11, z12, z21, z22 = map(float, mat.ravel())
            m, r, c, inter = decompose_2x2(z11, z12, z21, z22)
            # Row swap: z21,z22,z11,z12 -> R negates, I negates, m,C unchanged
            mr, rr, cr, ir = decompose_2x2(z21, z22, z11, z12)
            assert abs(mr - m) <= 1e-12 and abs(rr + r) <= 1e-12 and abs(cr - c) <= 1e-12 and abs(ir + inter) <= 1e-12
            # Col swap: z12,z11,z22,z21 -> C negates, I negates, m,R unchanged
            mc, rc, cc, ic = decompose_2x2(z12, z11, z22, z21)
            assert abs(mc - m) <= 1e-12 and abs(rc - r) <= 1e-12 and abs(cc + c) <= 1e-12 and abs(ic + inter) <= 1e-12
            # Both swap: z22,z21,z12,z11 -> I unchanged, R,C negate
            mb, rb, cb, ib = decompose_2x2(z22, z21, z12, z11)
            assert abs(mb - m) <= 1e-12 and abs(rb + r) <= 1e-12 and abs(cb + c) <= 1e-12 and abs(ib - inter) <= 1e-12

            add_mat = reconstruct_add(m, r, c)
            max_mean_err = max(
                max_mean_err,
                abs(add_mat[0].mean() - mat[0].mean()),
                abs(add_mat[1].mean() - mat[1].mean()),
                abs(add_mat[:, 0].mean() - mat[:, 0].mean()),
                abs(add_mat[:, 1].mean() - mat[:, 1].mean()),
            )
            full_mat = reconstruct_full(m, r, c, inter)
            max_recon_err = max(max_recon_err, float(np.max(np.abs(full_mat - mat))))
    assert max_mean_err <= 1e-12
    assert max_recon_err <= 1e-10

    # 3. 256 grid empty mask and small-box fallback (box fitting strictly between two grid centers)
    zero_prob = np.zeros((256, 256), dtype=np.float64)
    (z_e, z_m, z_s), meta_zero = compute_256_readout_from_prob_grid(zero_prob, -7.5, [100.0, 100.0, 200.0, 200.0], (1280, 720))
    assert z_e == -7.5 and z_m == 0.0 and z_s == 0.0 and not meta_zero["fallback_used"]

    # Grid spacing for W=1280 is 5.0 px (centers at 2.5, 7.5, ...). Box [3.0, 3.0, 7.0, 7.0] covers NO grid center!
    hi_prob = np.zeros((256, 256), dtype=np.float64)
    # Center of [3.0, 3.0, 7.0, 7.0] is (5.0, 5.0). floor(5/1280*256)=floor(1.0)=1; floor(5/720*256)=floor(1.77)=1
    hi_prob[1, 1] = 1.0
    (e_fb, m_fb, s_fb), meta_fb = compute_256_readout_from_prob_grid(hi_prob, 2.5, [3.0, 3.0, 7.0, 7.0], (1280, 720))
    assert meta_fb["fallback_used"] and meta_fb["inside_count"] == 1
    assert abs(m_fb - 1.0) <= 1e-12 and abs(s_fb - 1.0) <= 1e-12

    return {
        "passed": True,
        "matrix_8743_I": i0,
        "matrix_8347_I": i1,
        "max_add_marginal_err": max_mean_err,
        "max_full_recon_err": max_recon_err,
        "small_box_fallback_verified": True,
        "empty_mask_verified": True,
    }


def _fresh_track(cond_anchor: tuple[int, dict], fifo_slots: dict[int, dict] | None = None) -> TrackObj:
    dummy_box = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    return TrackObj(
        tid=0,
        birth_t=cond_anchor[0],
        motion=MotionState(dummy_box, cond_anchor[0]),
        roll_w=10.0,
        roll_h=10.0,
        roll_area=100.0,
        cond_anchor=cond_anchor,
        fifo_slots=dict(fifo_slots) if fifo_slots else {},
    )


def prompt_box_birth(
    models: CleanSamModels,
    feat_entry: dict[str, Any],
    frame_1based: int,
    box_xyxy: np.ndarray | list[float],
    img_wh: tuple[int, int],
) -> dict[str, torch.Tensor]:
    """Independent S36 birth at frame_1based (empty memory, run_mem_encoder=False -> _encode_new_memory(is_mask_from_pts=True))."""
    sam = models.sam
    device = models.device
    v_feats = feat_entry["vision_feats"]
    v_pos = feat_entry["vision_pos_embeds"]
    f_sizes = feat_entry["feat_sizes"]
    num_frames = max(int(frame_1based) + 1, int(sam.max_obj_ptrs_in_encoder))
    pt = _box_to_point_inputs(np.asarray(box_xyxy, dtype=np.float32), img_wh, device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = sam.track_step(
            frame_idx=int(frame_1based),
            is_init_cond_frame=True,
            current_vision_feats=v_feats,
            current_vision_pos_embeds=v_pos,
            feat_sizes=f_sizes,
            point_inputs=pt,
            mask_inputs=None,
            output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
            num_frames=num_frames,
            track_in_reverse=False,
            run_mem_encoder=False,
            prev_sam_mask_logits=None,
        )
        mf, mp = sam._encode_new_memory(
            current_vision_feats=v_feats,
            feat_sizes=f_sizes,
            pred_masks_high_res=out["pred_masks_high_res"],
            object_score_logits=out["object_score_logits"],
            is_mask_from_pts=True,
        )
    return _pack_mem_entry(out, mf, mp)


def read_memory_at_frame(
    models: CleanSamModels,
    feat_entry: dict[str, Any],
    cur_t: int,
    cond_anchor: tuple[int, dict],
    fifo_slots: dict[int, dict] | None = None,
) -> dict[str, torch.Tensor]:
    """Single-track S36 _batched_propagate_tracks read at cur_t with empty or single-entry fifo_slots."""
    sam = models.sam
    tr = _fresh_track(cond_anchor=cond_anchor, fifo_slots=fifo_slots)
    num_frames = max(int(cur_t) + 1, int(sam.max_obj_ptrs_in_encoder))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outs = _batched_propagate_tracks(
            sam=sam,
            tracks={0: tr},
            live_tids=[0],
            vision_feats=feat_entry["vision_feats"],
            vision_pos_embeds=feat_entry["vision_pos_embeds"],
            feat_sizes=feat_entry["feat_sizes"],
            cur_t=int(cur_t),
            num_frames=num_frames,
        )
    return outs[0]


def chain_encode_at_r(
    models: CleanSamModels,
    feat_r: dict[str, Any],
    r_frame: int,
    cond_anchor_s: tuple[int, dict],
) -> dict[str, torch.Tensor]:
    """Propagate anchor P(a_i) from s to r without prompt, then encode at r with is_mask_from_pts=False."""
    sam = models.sam
    prop_r = read_memory_at_frame(models, feat_r, cur_t=r_frame, cond_anchor=cond_anchor_s, fifo_slots={})
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        mf_r, mp_r = sam._encode_new_memory(
            current_vision_feats=[feat_r["vision_feats"][-1]],
            feat_sizes=feat_r["feat_sizes"][-1:],
            pred_masks_high_res=prop_r["pred_masks_high_res"],
            object_score_logits=prop_r["object_score_logits"],
            is_mask_from_pts=False,
        )
    return _pack_mem_entry(prop_r, mf_r, mp_r)
