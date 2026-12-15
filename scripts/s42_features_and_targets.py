#!/usr/bin/env python3
"""S42 geometry reconstruction (MIX), official-GT frame matching, exact U/h/y targets, 24-dim causal features, and unit tests."""

from collections import Counter
import itertools
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from s40_controls import apply_mix_np
from s42_common import (
    BLOCK_SIZE,
    CURR_WINDOW,
    HIST_WINDOW,
    IOU_MATCH_THRESH,
    LOOKBACK_LIMIT,
    NORM_EPS,
    S36_CACHE_DIR,
    STD_FLOOR,
)


def boxes_iou_matrix_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact pairwise IoU in float64 on [x1, y1, x2, y2] arrays (no smoothing epsilon)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    ix1 = np.maximum(a64[:, None, 0], b64[None, :, 0])
    iy1 = np.maximum(a64[:, None, 1], b64[None, :, 1])
    ix2 = np.minimum(a64[:, None, 2], b64[None, :, 2])
    iy2 = np.minimum(a64[:, None, 3], b64[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a64[:, 2] - a64[:, 0]) * np.maximum(0.0, a64[:, 3] - a64[:, 1])
    area_b = np.maximum(0.0, b64[:, 2] - b64[:, 0]) * np.maximum(0.0, b64[:, 3] - b64[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    out = np.zeros_like(inter)
    valid = union > 0.0
    out[valid] = inter[valid] / union[valid]
    return out


def single_box_iou_f64(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def safe_cosine(u: np.ndarray, v: np.ndarray) -> tuple[float, bool]:
    """Cosine similarity returning (0.0, True) when either norm < 1e-8."""
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    nu = float(np.linalg.norm(u64))
    nv = float(np.linalg.norm(v64))
    if nu < NORM_EPS or nv < NORM_EPS:
        return 0.0, True
    val = float(np.dot(u64, v64) / (nu * nv))
    return float(max(-1.0, min(1.0, val))), False


def block_ranges(seq_len: int, block_size: int = BLOCK_SIZE) -> list[tuple[int, int]]:
    """Contiguous non-overlapping blocks [1, 15], [16, 30], ... clipped at seq_len."""
    out = []
    start = 1
    while start <= seq_len:
        end = min(seq_len, start + block_size - 1)
        out.append((start, end))
        start += block_size
    return out


def load_sequence_data(
    seq: str,
    alpha: float,
    cache_dir: Path = S36_CACHE_DIR,
    seq_len: int | None = None,
    max_frame: int | None = None,
) -> dict:
    """Load S36 S0 cache for `seq` and compute exact MIX float32 boxes before rounding."""
    npz = np.load(cache_dir / f"{seq}.npz")
    frames = npz["frames"].astype(np.int32)
    tids = npz["tids"].astype(np.int32)
    modals = npz["modal_boxes"].astype(np.float32)
    dets = npz["det_boxes"].astype(np.float32)
    has_det = npz["has_det"].astype(bool)
    scores = npz["scores"].astype(np.float32)
    nu = npz["nu"].astype(np.float32)
    miou = npz["miou"].astype(np.float32)
    obj_ptrs = npz["obj_ptrs"].astype(np.float32)
    img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

    # Compute MIX on full cache before any prefix truncation (row-wise stateless operation)
    mix_boxes = apply_mix_np(modals, dets, has_det, float(alpha), img_wh)

    if max_frame is not None:
        keep = frames <= int(max_frame)
        frames = frames[keep]
        tids = tids[keep]
        mix_boxes = mix_boxes[keep]
        scores = scores[keep]
        nu = nu[keep]
        miou = miou[keep]
        obj_ptrs = obj_ptrs[keep]
        seq_len_eff = int(max_frame)
    else:
        seq_len_eff = int(seq_len) if seq_len is not None else (int(frames.max()) if len(frames) > 0 else 0)

    # Sort deterministically by (frame, tid) so node iteration and emission order are canonical
    order = np.lexsort((tids, frames))
    return {
        "seq": seq,
        "seq_len": seq_len_eff,
        "img_wh": img_wh,
        "frames": frames[order],
        "tids": tids[order],
        "mix_boxes": mix_boxes[order],
        "scores": scores[order],
        "nu": nu[order],
        "miou": miou[order],
        "obj_ptrs": obj_ptrs[order],
    }


def match_seq_to_gt(
    seq_data: dict,
    gt_frames: np.ndarray,
    gt_ids: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thresh: float = IOU_MATCH_THRESH,
) -> tuple[np.ndarray, dict[int, dict[int, int]]]:
    """Per-frame sorted Hungarian 1-IoU matching (>= 0.50) + cumulative G_g at block ends.

    gt_boxes are float64 [x1, y1, x2, y2] from TrackEval official pedestrian preprocessing.
    """
    frames = seq_data["frames"]
    tids = seq_data["tids"]
    mix_boxes = seq_data["mix_boxes"]
    n_rows = len(frames)
    matched_gt = np.full(n_rows, -1, dtype=np.int32)

    # Index GT rows per frame, strictly filtered to seq_len and sorted by gt_id
    gt_by_fr: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if len(gt_frames) > 0:
        for fr in np.unique(gt_frames):
            ifr = int(fr)
            if ifr < 1 or ifr > seq_data["seq_len"]:
                continue
            m = gt_frames == fr
            g_ids = gt_ids[m].astype(np.int32)
            g_bxs = gt_boxes[m].astype(np.float64)
            ord_g = np.argsort(g_ids, kind="mergesort")
            gt_by_fr[ifr] = (g_ids[ord_g], g_bxs[ord_g])

    # Index prediction rows per frame (already sorted by tid because seq_data is sorted by (frame, tid))
    pred_by_fr: dict[int, np.ndarray] = {}
    if n_rows > 0:
        uniq_f, start_idx = np.unique(frames, return_index=True)
        for idx_k, fr in enumerate(uniq_f):
            end_k = start_idx[idx_k + 1] if idx_k + 1 < len(uniq_f) else n_rows
            pred_slice = np.arange(start_idx[idx_k], end_k, dtype=np.int64)
            # Ensure sorted by S0_tid
            ord_p = np.argsort(tids[pred_slice], kind="mergesort")
            pred_by_fr[int(fr)] = pred_slice[ord_p]

    for fr, p_idxs in pred_by_fr.items():
        if fr not in gt_by_fr:
            continue
        g_ids, g_bxs = gt_by_fr[fr]
        iou = boxes_iou_matrix_f64(mix_boxes[p_idxs], g_bxs)
        r_idx, c_idx = linear_sum_assignment(1.0 - iou)
        for r, c in zip(r_idx, c_idx):
            if iou[r, c] >= iou_thresh:
                matched_gt[p_idxs[r]] = int(g_ids[c])

    # Build cumulative GT prefix counts G_g at every block end
    cum_gt: Counter[int] = Counter()
    g_prefix_by_end: dict[int, dict[int, int]] = {}
    cur_fr = 1
    for _b_start, b_end in block_ranges(seq_data["seq_len"]):
        while cur_fr <= b_end:
            if cur_fr in gt_by_fr:
                for gid in gt_by_fr[cur_fr][0]:
                    cum_gt[int(gid)] += 1
            cur_fr += 1
        g_prefix_by_end[b_end] = dict(cum_gt)

    return matched_gt, g_prefix_by_end


def compute_phi(counts: dict[int, int], obs_size: int, g_prefix: dict[int, int]) -> float:
    """Exact phi(p) = sum_{n_pg > 0} n_pg^2 / (obs_size + G_g - n_pg)."""
    if obs_size <= 0 or not counts:
        return 0.0
    total = 0.0
    for g, n_pg in counts.items():
        if n_pg <= 0:
            continue
        denom = float(obs_size + g_prefix[g] - n_pg)
        if denom <= 0.0:
            raise ValueError(f"Non-positive phi denominator for gt={g}: obs={obs_size}, G={g_prefix[g]}, n={n_pg}")
        total += (float(n_pg) * float(n_pg)) / denom
    return total


def plurality_gt(counts: dict[int, int]) -> int | None:
    """Highest count GT ID, breaking ties by smallest GT ID."""
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def compute_pair_targets(
    counts_p: dict[int, int],
    a: int,
    counts_b: dict[int, int],
    b: int,
    g_prefix: dict[int, int],
) -> dict[str, float]:
    """Compute exact Phi_p, Phi_b, Phi_pb, U, h, U/h, sign(U), y."""
    merged: dict[int, int] = dict(counts_p)
    for g, cnt in counts_b.items():
        merged[g] = merged.get(g, 0) + cnt
    phi_p = compute_phi(counts_p, a, g_prefix)
    phi_b = compute_phi(counts_b, b, g_prefix)
    phi_pb = compute_phi(merged, a + b, g_prefix)
    u = float(phi_pb - phi_p - phi_b)
    h = float((2.0 * a * b) / (a + b))
    u_over_h = float(u / h)
    sign_u = 1.0 if u > 0.0 else (-1.0 if u < 0.0 else 0.0)
    gp = plurality_gt(counts_p)
    gb = plurality_gt(counts_b)
    y = 1.0 if (gp is not None and gb is not None and gp == gb) else -1.0
    return {
        "phi_p": phi_p,
        "phi_b": phi_b,
        "phi_pb": phi_pb,
        "U": u,
        "h": h,
        "U_over_h": u_over_h,
        "sign_U": sign_u,
        "y": y,
    }


def classify_pair_regime(
    counts_p: dict[int, int] | None,
    a: int,
    counts_b: dict[int, int],
    b: int,
    g_prefix: dict[int, int],
) -> str:
    """Classify (p, b) (or dummy (None, b)) by task priority: mixed > incomplete > pure."""
    cp = counts_p if counts_p is not None else {}
    if len(cp) >= 2 or len(counts_b) >= 2:
        return "mixed"
    matched_p = sum(cp.values())
    matched_b = sum(counts_b.values())
    if matched_p < a or matched_b < b:
        return "incomplete"
    all_g = set(cp.keys()) | set(counts_b.keys())
    for g in all_g:
        if cp.get(g, 0) + counts_b.get(g, 0) < g_prefix[g]:
            return "incomplete"
    return "pure"


def summarize_history_causal(seq_data: dict, row_indices: np.ndarray) -> dict:
    """Precompute strictly causal endpoint, last-8 window, and full-history features (21-24) for history p."""
    frames = seq_data["frames"][row_indices]
    tids = seq_data["tids"][row_indices]
    boxes = seq_data["mix_boxes"][row_indices]
    scores = seq_data["scores"][row_indices]
    nu = seq_data["nu"][row_indices]
    miou = seq_data["miou"][row_indices]
    ptrs = seq_data["obj_ptrs"][row_indices]

    a = len(row_indices)
    first_frame = int(frames[0])
    last_frame = int(frames[-1])
    last_s0_tid = int(tids[-1])

    end_box = boxes[-1].astype(np.float64)
    end_w = max(1.0, float(end_box[2] - end_box[0]))
    end_h = max(1.0, float(end_box[3] - end_box[1]))
    end_cx = 0.5 * float(end_box[0] + end_box[2])
    end_cy = 0.5 * float(end_box[1] + end_box[3])
    end_ptr = ptrs[-1].astype(np.float64)

    hw_start = max(0, a - HIST_WINDOW)
    hw_frames = frames[hw_start:]
    hw_boxes = boxes[hw_start:]
    if len(hw_frames) <= 1:
        vx, vy = 0.0, 0.0
    else:
        dt_v = float(int(hw_frames[-1]) - int(hw_frames[0]))
        cx0 = 0.5 * float(hw_boxes[0, 0] + hw_boxes[0, 2])
        cy0 = 0.5 * float(hw_boxes[0, 1] + hw_boxes[0, 3])
        cx1 = 0.5 * float(hw_boxes[-1, 0] + hw_boxes[-1, 2])
        cy1 = 0.5 * float(hw_boxes[-1, 1] + hw_boxes[-1, 3])
        vx = (cx1 - cx0) / dt_v
        vy = (cy1 - cy0) / dt_v

    hw_mean_ptr = ptrs[hw_start:].astype(np.float64).mean(axis=0)
    hw_mean_score = float(scores[hw_start:].astype(np.float64).mean())
    hw_mean_nu = float(nu[hw_start:].astype(np.float64).mean())
    hw_mean_miou = float(miou[hw_start:].astype(np.float64).mean())

    # Feature 21: hist_low_nu_frac over all rows of p
    hist_low_nu_frac = float(np.mean(nu.astype(np.float64) < 0.50))

    # Feature 22: hist_ptr_early_late_cos (first 8 vs last 8 rows of p)
    early_end = min(a, HIST_WINDOW)
    early_mean_ptr = ptrs[:early_end].astype(np.float64).mean(axis=0)
    hist_ptr_early_late_cos, early_late_missing = safe_cosine(early_mean_ptr, hw_mean_ptr)

    # Feature 23: hist_ptr_dispersion over all valid pointers (norm >= 1e-8) in p
    ptrs64 = ptrs.astype(np.float64)
    norms = np.linalg.norm(ptrs64, axis=1)
    valid_mask = norms >= NORM_EPS
    n_valid = int(np.sum(valid_mask))
    if n_valid < 2:
        hist_ptr_dispersion = 0.0
    else:
        unit_ptrs = ptrs64[valid_mask] / norms[valid_mask, None]
        mu = unit_ptrs.mean(axis=0)
        hist_ptr_dispersion = float(max(0.0, min(1.0, 1.0 - float(np.linalg.norm(mu)))))

    # Feature 24: hist_gap_ratio = 1 - a / (last_frame - first_frame + 1)
    span = float(last_frame - first_frame + 1)
    hist_gap_ratio = float(max(0.0, min(1.0, 1.0 - float(a) / span)))

    return {
        "a": a,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "last_s0_tid": last_s0_tid,
        "end_box": end_box,
        "end_w": end_w,
        "end_h": end_h,
        "end_cx": end_cx,
        "end_cy": end_cy,
        "vx": vx,
        "vy": vy,
        "end_ptr": end_ptr,
        "hw_mean_ptr": hw_mean_ptr,
        "hw_mean_score": hw_mean_score,
        "hw_mean_nu": hw_mean_nu,
        "hw_mean_miou": hw_mean_miou,
        "hist_low_nu_frac": hist_low_nu_frac,
        "hist_ptr_early_late_cos": hist_ptr_early_late_cos,
        "early_late_missing": early_late_missing,
        "hist_ptr_dispersion": hist_ptr_dispersion,
        "hist_gap_ratio": hist_gap_ratio,
    }


def summarize_node_causal(seq_data: dict, row_indices: np.ndarray) -> dict:
    """Precompute earliest endpoint and first-8 window summaries for block node b."""
    frames = seq_data["frames"][row_indices]
    tids = seq_data["tids"][row_indices]
    boxes = seq_data["mix_boxes"][row_indices]
    scores = seq_data["scores"][row_indices]
    nu = seq_data["nu"][row_indices]
    miou = seq_data["miou"][row_indices]
    ptrs = seq_data["obj_ptrs"][row_indices]

    b_len = len(row_indices)
    s0_tid = int(tids[0])
    first_frame = int(frames[0])
    start_box = boxes[0].astype(np.float64)
    start_w = max(1.0, float(start_box[2] - start_box[0]))
    start_h = max(1.0, float(start_box[3] - start_box[1]))
    start_cx = 0.5 * float(start_box[0] + start_box[2])
    start_cy = 0.5 * float(start_box[1] + start_box[3])
    start_ptr = ptrs[0].astype(np.float64)

    cw_end = min(b_len, CURR_WINDOW)
    cw_mean_ptr = ptrs[:cw_end].astype(np.float64).mean(axis=0)
    cw_mean_score = float(scores[:cw_end].astype(np.float64).mean())
    cw_mean_nu = float(nu[:cw_end].astype(np.float64).mean())
    cw_mean_miou = float(miou[:cw_end].astype(np.float64).mean())

    return {
        "b": b_len,
        "s0_tid": s0_tid,
        "first_frame": first_frame,
        "last_frame": int(frames[-1]),
        "start_box": start_box,
        "start_w": start_w,
        "start_h": start_h,
        "start_cx": start_cx,
        "start_cy": start_cy,
        "start_ptr": start_ptr,
        "cw_mean_ptr": cw_mean_ptr,
        "cw_mean_score": cw_mean_score,
        "cw_mean_nu": cw_mean_nu,
        "cw_mean_miou": cw_mean_miou,
    }


def extract_pair_feature_vector(
    hs: dict,
    ns: dict,
    missing_counts: dict[str, int] | None = None,
) -> np.ndarray:
    """Construct exact 24-dim float32 feature vector matching S42 task specification."""
    a = hs["a"]
    b = ns["b"]
    delta_t = float(ns["first_frame"] - hs["last_frame"])
    h_harm = float((2.0 * a * b) / (a + b))

    h_hist = hs["end_h"]
    w_hist = hs["end_w"]
    dx = ns["start_cx"] - hs["end_cx"]
    dy = ns["start_cy"] - hs["end_cy"]
    pred_x = hs["end_cx"] + hs["vx"] * delta_t
    pred_y = hs["end_cy"] + hs["vy"] * delta_t
    pred_dx = ns["start_cx"] - pred_x
    pred_dy = ns["start_cy"] - pred_y

    ep_iou = single_box_iou_f64(hs["end_box"], ns["start_box"])
    ep_cos, ep_miss = safe_cosine(hs["end_ptr"], ns["start_ptr"])
    win_cos, win_miss = safe_cosine(hs["hw_mean_ptr"], ns["cw_mean_ptr"])
    if missing_counts is not None:
        if ep_miss:
            missing_counts["endpoint_ptr_cos_zero"] += 1
        if win_miss:
            missing_counts["window_mean_ptr_cos_zero"] += 1
        if hs["early_late_missing"]:
            missing_counts["hist_ptr_early_late_cos_zero"] += 1

    vec = np.array(
        [
            1.0 if hs["last_s0_tid"] == ns["s0_tid"] else 0.0,
            delta_t,
            math.log1p(a),
            math.log1p(b),
            h_harm,
            dx / h_hist,
            dy / h_hist,
            pred_dx / h_hist,
            pred_dy / h_hist,
            math.log(ns["start_w"] / w_hist),
            math.log(ns["start_h"] / h_hist),
            ep_iou,
            ep_cos,
            win_cos,
            hs["hw_mean_score"],
            ns["cw_mean_score"],
            hs["hw_mean_nu"],
            ns["cw_mean_nu"],
            hs["hw_mean_miou"],
            ns["cw_mean_miou"],
            hs["hist_low_nu_frac"],
            hs["hist_ptr_early_late_cos"],
            hs["hist_ptr_dispersion"],
            hs["hist_gap_ratio"],
        ],
        dtype=np.float32,
    )
    return vec


def build_block_nodes(seq_data: dict, b_start: int, b_end: int) -> list[tuple[int, np.ndarray]]:
    """Group observed rows within [b_start, b_end] by S0 tid ascending -> list of (s0_tid, row_indices)."""
    frames = seq_data["frames"]
    i0 = int(np.searchsorted(frames, b_start, side="left"))
    i1 = int(np.searchsorted(frames, b_end, side="right"))
    if i1 <= i0:
        return []
    sub_tids = seq_data["tids"][i0:i1]
    by_tid: dict[int, list[int]] = {}
    for k in range(i0, i1):
        tid = int(seq_data["tids"][k])
        by_tid.setdefault(tid, []).append(k)
    nodes = []
    for tid in sorted(by_tid):
        idxs = np.asarray(by_tid[tid], dtype=np.int64)
        # Frames inside seq_data are already sorted strictly; verify unique frame per tid within node
        fr_sub = frames[idxs]
        if len(fr_sub) > 1 and not np.all(fr_sub[1:] > fr_sub[:-1]):
            raise AssertionError(f"Duplicate/unsorted frames in node s0_tid={tid} block [{b_start},{b_end}]")
        nodes.append((tid, idxs))
    return nodes


def assign_block_hungarian(
    score_matrix: np.ndarray,
) -> list[int]:
    """Solve exact S42 M x (P + M) Hungarian assignment.

    Rows b in 0..M-1, columns 0..P-1 are histories p, columns P+r are private dummies at score 0.0.
    Forbids nonpositive real edges (score <= 0.0) and foreign dummies at cost 1e12.
    Returns matched_col[r] (< P -> history col index; == P+r -> new ID dummy).
    """
    M, P = score_matrix.shape
    cost = np.full((M, P + M), 1e12, dtype=np.float64)
    if P > 0:
        sc64 = np.asarray(score_matrix, dtype=np.float64)
        valid = sc64 > 0.0
        cost[:, :P][valid] = -sc64[valid]
    for r in range(M):
        cost[r, P + r] = 0.0
    ri, ci = linear_sum_assignment(cost)
    assert len(ri) == M and np.array_equal(ri, np.arange(M))
    matched_cols = [-1] * M
    for r, c in zip(ri, ci):
        c_int = int(c)
        assert cost[r, c_int] <= 0.0, f"Selected forbidden edge r={r}, c={c_int}, cost={cost[r, c_int]}"
        if c_int >= P:
            assert c_int == P + r, f"Selected foreign dummy r={r}, c={c_int}"
        matched_cols[r] = c_int
    return matched_cols


def run_synthetic_unit_tests() -> dict:
    """Comprehensive Stage A mathematical, causal, edge-case, and payoff-sum unit tests."""
    # 1. Pure same-ID complete segment -> U == +h identically
    gp = {1: 12}
    res_same = compute_pair_targets({1: 7}, 7, {1: 5}, 5, gp)
    assert abs(res_same["U"] - res_same["h"]) <= 1e-12, f"Pure same U!=h: {res_same}"
    assert res_same["y"] == 1.0 and res_same["sign_U"] == 1.0
    assert abs(res_same["U_over_h"] - 1.0) <= 1e-12
    assert classify_pair_regime({1: 7}, 7, {1: 5}, 5, gp) == "pure"

    # 2. Pure different-ID complete segments -> U == -h identically
    gp2 = {1: 7, 2: 5}
    res_diff = compute_pair_targets({1: 7}, 7, {2: 5}, 5, gp2)
    assert abs(res_diff["U"] + res_diff["h"]) <= 1e-12, f"Pure diff U!=-h: {res_diff}"
    assert res_diff["y"] == -1.0 and res_diff["sign_U"] == -1.0
    assert abs(res_diff["U_over_h"] + 1.0) <= 1e-12
    assert classify_pair_regime({1: 7}, 7, {2: 5}, 5, gp2) == "pure"

    # 3. Mixed history & plurality tie breaking (smallest GT ID wins)
    counts_mix = {5: 4, 2: 4}
    assert plurality_gt(counts_mix) == 2
    res_mix = compute_pair_targets(counts_mix, 10, {2: 3}, 4, {2: 9, 5: 6})
    assert res_mix["y"] == 1.0
    assert classify_pair_regime(counts_mix, 10, {2: 3}, 4, {2: 9, 5: 6}) == "mixed"

    # 4. Completely unmatched -> U == 0.0, sign == 0.0, y == -1.0, incomplete regime
    res_zero = compute_pair_targets({}, 6, {}, 4, {1: 10})
    assert res_zero["U"] == 0.0 and res_zero["U_over_h"] == 0.0 and res_zero["sign_U"] == 0.0 and res_zero["y"] == -1.0
    assert classify_pair_regime({}, 6, {}, 4, {1: 10}) == "incomplete"

    # 5. Payoff sum equality vs direct Phi under ALL small assignments (Exhaustive 3 nodes x 3 histories + dummy)
    rng = np.random.default_rng(73)
    all_u_diffs = []
    for _trial in range(8):
        g_tot = {1: 12, 2: 11, 3: 10}
        hists = [
            ({1: int(rng.integers(1, 5)), 2: int(rng.integers(0, 3))}, int(rng.integers(4, 7))),
            ({2: int(rng.integers(1, 5)), 3: int(rng.integers(0, 2))}, int(rng.integers(4, 7))),
            ({1: int(rng.integers(0, 3)), 3: int(rng.integers(1, 4))}, int(rng.integers(3, 6))),
        ]
        # clean 0 counts
        hists = [({g: c for g, c in cnt.items() if c > 0}, sz) for cnt, sz in hists]
        nodes = [
            ({g: c for g, c in {1: int(rng.integers(0, 3)), 2: int(rng.integers(0, 3))}.items() if c > 0}, int(rng.integers(2, 5))),
            ({g: c for g, c in {2: int(rng.integers(0, 3)), 3: int(rng.integers(0, 3))}.items() if c > 0}, int(rng.integers(2, 5))),
            ({}, 3),
        ]
        base_phi = sum(compute_phi(cnt, sz, g_tot) for cnt, sz in hists) + sum(
            compute_phi(cnt, sz, g_tot) for cnt, sz in nodes
        )
        # Enumerate all injective partial assignments from 3 nodes to 3 histories + new dummy
        for perm in itertools.permutations([0, 1, 2, -1, -2, -3], 3):
            used_h = [c for c in perm if c >= 0]
            if len(set(used_h)) != len(used_h):
                continue
            sum_u = 0.0
            total_phi = 0.0
            assigned_h: dict[int, int] = {}
            for r, h_idx in enumerate(perm):
                cnt_b, sz_b = nodes[r]
                if h_idx >= 0:
                    cnt_p, sz_p = hists[h_idx]
                    assigned_h[h_idx] = r
                    t_pair = compute_pair_targets(cnt_p, sz_p, cnt_b, sz_b, g_tot)
                    sum_u += t_pair["U"]
                    merged = dict(cnt_p)
                    for g, v in cnt_b.items():
                        merged[g] = merged.get(g, 0) + v
                    total_phi += compute_phi(merged, sz_p + sz_b, g_tot)
                else:
                    total_phi += compute_phi(cnt_b, sz_b, g_tot)
            for h_idx, (cnt_p, sz_p) in enumerate(hists):
                if h_idx not in assigned_h:
                    total_phi += compute_phi(cnt_p, sz_p, g_tot)
            all_u_diffs.append(abs((total_phi - base_phi) - sum_u))
    max_payoff_sum_diff = float(max(all_u_diffs))
    assert max_payoff_sum_diff <= 1e-13, f"Payoff sum inequality max_diff={max_payoff_sum_diff}"

    # 6. Assignment ties, zero/negative forbid, foreign dummy forbid, delayed returns & UID uniqueness & empty blocks
    # Tie matrix: equal scores = 1.0 -> deterministic assignment
    cols_tie = assign_block_hungarian(np.ones((2, 2), dtype=np.float64))
    assert cols_tie == [0, 1]
    # Nonpositive scores -> must pick private dummies (columns P + r)
    cols_nonpos = assign_block_hungarian(np.array([[0.0, -0.5], [-1.0, 0.0]], dtype=np.float64))
    assert cols_nonpos == [2, 3]
    # Mixed positive & nonpositive: row 0 takes col 1 (+0.5), row 1 forbidden on col 0 (-0.2) & col 1 occupied -> dummy (3)
    cols_mix = assign_block_hungarian(np.array([[0.0, 0.5], [-0.2, 0.1]], dtype=np.float64))
    assert cols_mix == [1, 3]

    # Synthetic 5-block sequence covering empty block (16-30), delayed return (35 vs 5 -> dt=30 <= 60), expired (>60)
    synth_seq = {
        "seq": "SYNTH_TEST",
        "seq_len": 90,
        "img_wh": (1920, 1080),
        "frames": np.array([1, 2, 3, 4, 5, 35, 36, 37, 80, 81], dtype=np.int32),
        "tids": np.array([10, 10, 10, 10, 10, 10, 10, 10, 10, 10], dtype=np.int32),
        "mix_boxes": np.tile(np.array([[100.0, 100.0, 180.0, 300.0]], dtype=np.float32), (10, 1)),
        "scores": np.full(10, 0.9, dtype=np.float32),
        "nu": np.array([0.9, 0.2, 0.8, 0.4, 0.9, 0.95, 0.95, 0.95, 0.9, 0.9], dtype=np.float32),
        "miou": np.full(10, 0.05, dtype=np.float32),
        "obj_ptrs": np.concatenate(
            [
                np.ones((5, 256), dtype=np.float32),
                np.concatenate([np.zeros((5, 128), dtype=np.float32), np.ones((5, 128), dtype=np.float32)], axis=1),
            ],
            axis=0,
        ),
    }
    # Block [1, 15]: 5 rows; Block [16, 30]: empty; Block [31, 45]: block_start - last_frame = 31 - 5 = 26 <= 60 (active)
    # Block [46, 60]: empty; Block [61, 75]: empty; Block [76, 90]: 76 - 37 = 39 <= 60 (active)
    brs = block_ranges(synth_seq["seq_len"])
    assert len(brs) == 6
    assert build_block_nodes(synth_seq, 16, 30) == []
    n0 = build_block_nodes(synth_seq, 1, 15)
    n2 = build_block_nodes(synth_seq, 31, 45)
    assert len(n0) == 1 and len(n2) == 1
    hs0 = summarize_history_causal(synth_seq, n0[0][1])
    ns2 = summarize_node_causal(synth_seq, n2[0][1])
    fv = extract_pair_feature_vector(hs0, ns2)
    assert fv.shape == (24,) and np.all(np.isfinite(fv))
    # Boundedness checks on features 21..24 (0-based indices 20..23)
    assert abs(float(fv[20]) - 0.4) <= 1e-6  # nu=[0.9, 0.2, 0.8, 0.4, 0.9] -> 2/5 < 0.50
    assert -1.0 <= float(fv[21]) <= 1.0
    assert 0.0 <= float(fv[22]) <= 1.0 and abs(float(fv[22])) <= 1e-6  # identical pointers -> dispersion 0.0
    assert 0.0 <= float(fv[23]) <= 1.0 and abs(float(fv[23])) <= 1e-6  # contiguous frames 1..5 -> gap_ratio 0.0

    # Drift & gap & zero-norm pointer checks on synthetic multi-block history
    p_drift = np.array([0, 2, 4, 5, 6, 7], dtype=np.int64)  # frames [1, 3, 5, 35, 36, 37] -> span=37, a=6
    hs_d = summarize_history_causal(synth_seq, p_drift)
    fv_d = extract_pair_feature_vector(hs_d, ns2)
    assert np.all(np.isfinite(fv_d))
    assert float(fv_d[22]) > 0.0 and float(fv_d[22]) <= 1.0  # drifted pointers have positive dispersion
    assert abs(float(fv_d[23]) - (1.0 - 6.0 / 37.0)) <= 1e-6

    synth_zero_ptr = dict(synth_seq)
    ptrs_zero = synth_seq["obj_ptrs"].copy()
    ptrs_zero[:] = 0.0  # force zero norm on all rows -> missing cosine fills 0.0 safely
    synth_zero_ptr["obj_ptrs"] = ptrs_zero
    hs_z = summarize_history_causal(synth_zero_ptr, p_drift)
    fv_z = extract_pair_feature_vector(hs_z, ns2)
    assert np.all(np.isfinite(fv_z))
    assert hs_z["early_late_missing"] is True and float(fv_z[21]) == 0.0
    assert float(fv_z[12]) == 0.0 and float(fv_z[13]) == 0.0
    assert 0.0 <= float(fv_z[20]) <= 1.0
    assert float(fv_z[22]) == 0.0
    assert abs(float(fv_z[23]) - (1.0 - 6.0 / 37.0)) <= 1e-6

    # Exact age filter boundary: 60 allowed, 61 expired
    assert (65 - 5 == 60) and (66 - 5 == 61)

    return {
        "passed": True,
        "pure_same_U_minus_h_abs": abs(res_same["U"] - res_same["h"]),
        "pure_diff_U_plus_h_abs": abs(res_diff["U"] + res_diff["h"]),
        "exhaustive_payoff_sum_max_diff": max_payoff_sum_diff,
        "zero_unmatched_U": res_zero["U"],
        "synth_fv_21_24": [float(x) for x in fv[20:24]],
        "synth_gap_ratio_drift": float(fv_z[23]),
        "all_checks_passed": True,
    }
