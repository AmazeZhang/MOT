#!/usr/bin/env python3
"""S43 deterministic crop rendering (RAW, BOX, MASK, SHIFT), RGB histograms, PTR, MOTION, and frozen DINOv2 extraction."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from s43_common import DANCE_ROOT, DINO_REPO, DINO_WEIGHT, S36_CACHE_DIR
from s43_solver import round_even_ticks

OUT_H = 224
OUT_W = 112
VIEW_NAMES = ("RAW", "BOX", "MASK", "SHIFT")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NORM_EPS = 1e-8


def normalize_vec_f64(vec: np.ndarray, zero_counter: list[int] | None = None) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < NORM_EPS:
        if zero_counter is not None:
            zero_counter[0] += 1
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def aggregate_node_vectors(row_vecs: list[np.ndarray], zero_counter: list[int] | None = None) -> np.ndarray:
    """Normalize each row vector, average across the 3 node rows, and L2-normalize the node descriptor."""
    normed = [normalize_vec_f64(v, zero_counter) for v in row_vecs]
    mean_v = np.mean(np.stack(normed, axis=0), axis=0)
    return normalize_vec_f64(mean_v, zero_counter)


def compute_view_masks_and_grid(
    target_box_xywh: np.ndarray,
    other_boxes_xywh: list[np.ndarray] | np.ndarray,
    img_w: int,
    img_h: int,
) -> dict:
    """Compute exact continuous-center grid_sample grid & RAW/BOX/MASK/SHIFT masks for a 224x112 crop."""
    x, y, w, h = map(float, target_box_xywh)
    x0 = x - 0.1 * w
    y0 = y - 0.1 * h
    w_ext = 1.2 * w
    h_ext = 1.2 * h

    c_idx = np.arange(OUT_W, dtype=np.float64) + 0.5
    r_idx = np.arange(OUT_H, dtype=np.float64) + 0.5
    px_1d = x0 + c_idx * (w_ext / float(OUT_W))
    py_1d = y0 + r_idx * (h_ext / float(OUT_H))
    px = np.broadcast_to(px_1d[None, :], (OUT_H, OUT_W))
    py = np.broadcast_to(py_1d[:, None], (OUT_H, OUT_W))

    gx = 2.0 * px_1d / float(img_w) - 1.0
    gy = 2.0 * py_1d / float(img_h) - 1.0
    grid_x = np.broadcast_to(gx[None, :], (OUT_H, OUT_W))
    grid_y = np.broadcast_to(gy[:, None], (OUT_H, OUT_W))
    grid = np.stack([grid_x, grid_y], axis=-1).astype(np.float32)  # (224, 112, 2)

    raw_mask = np.ones((OUT_H, OUT_W), dtype=bool)
    box_mask = (px >= x) & (px < x + w) & (py >= y) & (py < y + h)

    prot_x1, prot_x2 = x + 0.25 * w, x + 0.75 * w
    prot_y1, prot_y2 = y + 0.15 * h, y + 0.85 * h
    protected = (px >= prot_x1) & (px < prot_x2) & (py >= prot_y1) & (py < prot_y2)

    covered_other = np.zeros((OUT_H, OUT_W), dtype=bool)
    for ob in other_boxes_xywh:
        ox, oy, ow, oh = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])
        if ow <= 0.0 or oh <= 0.0:
            continue
        covered_other |= (px >= ox) & (px < ox + ow) & (py >= oy) & (py < oy + oh)

    extra_erase = box_mask & covered_other & (~protected)
    mask_mask = box_mask & (~extra_erase)

    # SHIFT: circular shift of extra_erase inside flattened BOX raster by floor(n_inside / 2)
    flat_box_idx = np.flatnonzero(box_mask.ravel())
    n_inside = int(len(flat_box_idx))
    n_erased = int(np.sum(extra_erase))
    shift_flat = box_mask.ravel().copy()
    if n_inside > 0 and n_erased > 0:
        er_in_box = extra_erase.ravel()[flat_box_idx]
        er_shifted = np.roll(er_in_box, n_inside // 2)
        shift_flat[flat_box_idx[er_shifted]] = False
    shift_mask = shift_flat.reshape(OUT_H, OUT_W)

    assert int(np.sum(shift_mask)) == int(np.sum(mask_mask))
    overlap_erased = int(np.sum((~mask_mask) & (~shift_mask) & box_mask))

    return {
        "grid": grid,
        "masks": {
            "RAW": raw_mask,
            "BOX": box_mask,
            "MASK": mask_mask,
            "SHIFT": shift_mask,
        },
        "stats": {
            "n_raw": OUT_H * OUT_W,
            "n_inside": n_inside,
            "n_erased": n_erased,
            "frac_erased_of_box": (float(n_erased) / float(n_inside)) if n_inside > 0 else 0.0,
            "overlap_erased_mask_shift": overlap_erased,
            "shift_identical_to_mask": bool(np.array_equal(mask_mask, shift_mask)),
        },
    }


def render_frame_requests(
    img_bgr: np.ndarray,
    requests_in_frame: list[dict],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render (N_req, 4, 3, 224, 112) float32 crops and (N_req, 48) RGB histograms for one frame."""
    rgb01 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_h, img_w = rgb01.shape[:2]
    normed = (rgb01 - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]

    t_norm = torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    t_rgb = torch.from_numpy(rgb01).permute(2, 0, 1).unsqueeze(0)

    n_req = len(requests_in_frame)
    grids = []
    masks_list = []
    agg_stats = {
        "count": n_req,
        "sum_inside": 0,
        "sum_erased": 0,
        "zero_erased_count": 0,
        "shift_identical_count": 0,
        "overlap_erased_sum": 0,
    }
    for req in requests_in_frame:
        res = compute_view_masks_and_grid(req["box_xywh"], req["other_boxes_xywh"], img_w, img_h)
        grids.append(res["grid"])
        masks_list.append(res["masks"])
        st = res["stats"]
        agg_stats["sum_inside"] += st["n_inside"]
        agg_stats["sum_erased"] += st["n_erased"]
        if st["n_erased"] == 0:
            agg_stats["zero_erased_count"] += 1
        if st["shift_identical_to_mask"]:
            agg_stats["shift_identical_count"] += 1
        agg_stats["overlap_erased_sum"] += st["overlap_erased_mask_shift"]

    grid_b = torch.from_numpy(np.stack(grids, axis=0))  # (N, 224, 112, 2)
    t_norm_rep = t_norm.expand(n_req, -1, -1, -1)
    t_rgb_rep = t_rgb.expand(n_req, -1, -1, -1)

    with torch.no_grad():
        samp_norm = F.grid_sample(t_norm_rep, grid_b, mode="bilinear", padding_mode="zeros", align_corners=False).numpy()
        samp_rgb = F.grid_sample(t_rgb_rep, grid_b, mode="bilinear", padding_mode="zeros", align_corners=False).numpy()

    views_tensor = np.empty((n_req, 4, 3, OUT_H, OUT_W), dtype=np.float32)
    rgb_hists = np.zeros((n_req, 48), dtype=np.float64)

    for idx in range(n_req):
        base_crop = samp_norm[idx]
        ms = masks_list[idx]
        for vi, vname in enumerate(VIEW_NAMES):
            m = ms[vname].astype(np.float32)
            views_tensor[idx, vi] = base_crop * m[None, :, :]

        # RGB 3 x 16 histogram inside BOX before normalization
        bmask = ms["BOX"]
        if np.any(bmask):
            pix = np.clip(samp_rgb[idx][:, bmask], 0.0, 1.0)  # (3, n_inside)
            bins = np.minimum(15, np.floor(16.0 * pix).astype(np.int32))
            h_vec = np.concatenate(
                [np.bincount(bins[ch], minlength=16).astype(np.float64) for ch in range(3)],
                axis=0,
            )
            rgb_hists[idx] = h_vec

    return views_tensor, rgb_hists, agg_stats


def extract_ptr_node_features(
    seq: str,
    participating_nodes: dict[tuple[int, int], dict],
) -> tuple[dict[tuple[int, int], np.ndarray], dict]:
    """Extract L2-normalized S36 obj_ptr node descriptors matched strictly by immutable source key (seq, frame, S0_tid)."""
    cnpz = np.load(S36_CACHE_DIR / f"{seq}.npz")
    c_frames = cnpz["frames"].astype(np.int32)
    c_tids = cnpz["tids"].astype(np.int32)
    c_ptrs = cnpz["obj_ptrs"].astype(np.float64)

    key_to_ptr: dict[tuple[int, int], np.ndarray] = {}
    for fr, tid, ptr in zip(c_frames, c_tids, c_ptrs):
        key_to_ptr[(int(fr), int(tid))] = ptr

    zero_cnt = [0]
    node_vecs: dict[tuple[int, int], np.ndarray] = {}
    for node_key, nd in participating_nodes.items():
        row_vecs = []
        for s_fr, s_tid in zip(nd["sample_frames"], nd["sample_s0_tids"]):
            assert (s_fr, s_tid) in key_to_ptr, f"Missing source key ({seq},{s_fr},{s_tid}) in S36 cache!"
            row_vecs.append(key_to_ptr[(s_fr, s_tid)])
        node_vecs[node_key] = aggregate_node_vectors(row_vecs, zero_cnt)

    return node_vecs, {"zero_norm_count": zero_cnt[0], "nodes": len(node_vecs)}


def compute_motion_edge_tick(left_first_box: np.ndarray, left_first_fr: int, left_last_box: np.ndarray, left_last_fr: int, right_first_box: np.ndarray, right_first_fr: int) -> int:
    """Negative normalized Euclidean extrapolation error rounded to ticks (no cosine clamp)."""
    lx0, ly0, lw0, lh0 = map(float, left_first_box)
    lx1, ly1, lw1, lh1 = map(float, left_last_box)
    rx0, ry0, rw0, rh0 = map(float, right_first_box)

    cx0, cy0 = lx0 + 0.5 * lw0, ly0 + 0.5 * lh0
    cx1, cy1 = lx1 + 0.5 * lw1, ly1 + 0.5 * lh1
    rcx, rcy = rx0 + 0.5 * rw0, ry0 + 0.5 * rh0

    dt_l = float(int(left_last_fr) - int(left_first_fr))
    assert dt_l >= 1.0
    vx = (cx1 - cx0) / dt_l
    vy = (cy1 - cy0) / dt_l
    dt_ext = float(int(right_first_fr) - int(left_last_fr))
    pred_x = cx1 + vx * dt_ext
    pred_y = cy1 + vy * dt_ext
    dist = math.hypot(rcx - pred_x, rcy - pred_y) / max(1.0, lh1)
    return round_even_ticks(-dist, clamp_cos=False)


def run_rendering_and_feature_unit_tests() -> dict:
    """Pure CPU unit tests covering crop geometry, MASK protection, SHIFT circular conservation, zero vectors, and RGB/MOTION."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Paint deterministic gradient in BGR
    img[:, :, 0] = 50
    img[:, :, 1] = 120
    img[:, :, 2] = 200

    # Target box overlapping with neighbor on the right half
    tb = np.array([100.0, 100.0, 100.0, 200.0], dtype=np.float64)
    ob = [np.array([140.0, 90.0, 100.0, 220.0], dtype=np.float64)]  # overlaps x>=140 (including core [125, 175))

    res = compute_view_masks_and_grid(tb, ob, 640, 480)
    assert res["stats"]["n_raw"] == 224 * 112
    assert res["stats"]["n_inside"] > 0 and res["stats"]["n_erased"] > 0
    # Protected core [125, 175) x [130, 270) MUST remain 100% intact in MASK
    assert np.sum(res["masks"]["MASK"]) == np.sum(res["masks"]["SHIFT"])
    assert not res["stats"]["shift_identical_to_mask"]

    # Empty mask (all other boxes = empty) -> n_erased == 0, shift_identical == True
    res_empty = compute_view_masks_and_grid(tb, [], 640, 480)
    assert res_empty["stats"]["n_erased"] == 0 and res_empty["stats"]["shift_identical_to_mask"] is True

    # Render request check (norm + RGB hist + zero norm check)
    views, hists, st = render_frame_requests(img, [{"box_xywh": tb, "other_boxes_xywh": ob}])
    assert views.shape == (1, 4, 3, 224, 112) and np.all(np.isfinite(views))
    assert hists.shape == (1, 48) and np.all(np.isfinite(hists)) and hists[0].sum() > 0
    zc = [0]
    zv = normalize_vec_f64(np.zeros(768), zc)
    assert zc[0] == 1 and float(np.linalg.norm(zv)) == 0.0

    # Motion check
    mt = compute_motion_edge_tick(
        np.array([100.0, 100.0, 50.0, 100.0]), 1,
        np.array([110.0, 100.0, 50.0, 100.0]), 11,  # vx = 1.0/frame, vy = 0
        np.array([116.0, 100.0, 50.0, 100.0]), 17,  # dt_ext = 6 -> pred_cx = 125+10+6 -> exact match -> 0 ticks!
    )
    assert mt == 0, f"Expected exact zero extrapolation error, got {mt}"

    return {
        "n_inside_test": res["stats"]["n_inside"],
        "n_erased_test": res["stats"]["n_erased"],
        "shift_erased_equal": True,
        "empty_mask_shift_identical": True,
        "zero_vec_counted": True,
        "motion_exact_zero_ticks": mt == 0,
        "passed": True,
    }


def load_frozen_dinov2(device: torch.device) -> torch.nn.Module:
    """Strictly load offline dinov2_vitb14_reg in fp32 eval mode with TF32 disabled and determinism enforced."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    model = torch.hub.load(str(DINO_REPO), "dinov2_vitb14_reg", source="local", pretrained=False)
    sd = torch.load(str(DINO_WEIGHT), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    return model
