#!/usr/bin/env python3
"""S36 Core Innovation 2: Learned Spatio-Temporal Identity Corrector (ST-IDC, ~478K params, bounded W<=60f) & A3/A4/A5 linkers."""

import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import random

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from s36_amodal import build_features_from_cache_npz, decode_delta_batch_np, load_gt_by_frame
from s36_common import DANCE_ROOT, now, split_sequences, worker_device, write


W_LOOKAHEAD = 60
ENDPOINT_LEN = 16
MIN_GAP_DT = -3
MAX_GAP_DT = 60
BRIDGE_DIM = 20
TOKEN_DIM = 10


@dataclass
class Tracklet:
    tid: int
    frames: np.ndarray       # (M,) int32, strictly ascending
    boxes: np.ndarray        # (M, 4) float32
    scores: np.ndarray       # (M,) float32
    nu: np.ndarray           # (M,) float32
    ell: np.ndarray          # (M,) float32
    miou: np.ndarray         # (M,) float32
    obj_ptrs: np.ndarray     # (M, 256) float32
    img_wh: tuple[int, int]

    @property
    def t_start(self) -> int:
        return int(self.frames[0])

    @property
    def t_end(self) -> int:
        return int(self.frames[-1])


def _load_gt_with_ids(seq: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    gt_path = DANCE_ROOT / "train" / seq / "gt/gt.txt"
    by_frame: dict[int, tuple[list[int], list[list[float]]]] = {}
    with gt_path.open("r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            fr = int(parts[0])
            gid = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 1.0 or h <= 1.0:
                continue
            if fr not in by_frame:
                by_frame[fr] = ([], [])
            by_frame[fr][0].append(gid)
            by_frame[fr][1].append([x, y, x + w, y + h])
    return {
        fr: (np.asarray(gids, dtype=np.int32), np.asarray(boxes, dtype=np.float32))
        for fr, (gids, boxes) in by_frame.items()
    }


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    ab = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / (aa + ab - inter + 1e-6)


def _single_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (aa + ab - inter + 1e-6)


def build_a2_tracklets_from_cache(
    cache_npz_path: Path,
    amodal_mlp=None,
    max_frame: int | None = None,
) -> tuple[list[Tracklet], tuple[int, int]]:
    """Build causal A2 (S0+M3) Tracklets from cached rollout npz, strictly filtering frame <= max_frame."""
    npz = np.load(cache_npz_path)
    frames = npz["frames"].astype(np.int32)
    mask = frames <= int(max_frame) if max_frame is not None else np.ones(len(frames), dtype=bool)
    frames = frames[mask]
    tids = npz["tids"].astype(np.int32)[mask]
    modals = npz["modal_boxes"].astype(np.float32)[mask]
    scores = npz["scores"].astype(np.float32)[mask]
    nu = npz["nu"].astype(np.float32)[mask]
    ell = npz["ell"].astype(np.float32)[mask]
    miou = npz["miou"].astype(np.float32)[mask]
    ptrs = npz["obj_ptrs"].astype(np.float32)[mask]
    img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

    if amodal_mlp is not None and len(frames) > 0:
        from s36_amodal import build_amodal_feature
        dets = npz["det_boxes"].astype(np.float32)[mask]
        has_det = npz["has_det"].astype(bool)[mask]
        det_conf = npz["det_conf"].astype(np.float32)[mask]
        roll_wh = npz["roll_wh"].astype(np.float32)[mask]
        nbrs = npz["nbr_boxes"].astype(np.float32)[mask]
        has_nbr = npz["has_nbr"].astype(bool)[mask]
        feats = np.empty((len(frames), 22), dtype=np.float32)
        for k in range(len(frames)):
            feats[k] = build_amodal_feature(
                modal_box=modals[k],
                det_box=dets[k] if has_det[k] else None,
                det_conf=float(det_conf[k]),
                nu_i=float(nu[k]),
                ell_i=float(ell[k]),
                miou_i=float(miou[k]),
                roll_wh=(float(roll_wh[k, 0]), float(roll_wh[k, 1])),
                nbr_box=nbrs[k] if has_nbr[k] else None,
                img_wh=img_wh,
            )
        with torch.inference_mode():
            deltas = amodal_mlp(torch.from_numpy(feats)).numpy()
        boxes = decode_delta_batch_np(modals, deltas, nu, miou, img_wh)
    else:
        boxes = modals

    by_tid: dict[int, list[int]] = {}
    for idx, tid in enumerate(tids):
        by_tid.setdefault(int(tid), []).append(idx)

    tracklets = []
    for tid in sorted(by_tid):
        idxs = np.asarray(by_tid[tid], dtype=np.int64)
        order = np.argsort(frames[idxs])
        idxs = idxs[order]
        tracklets.append(
            Tracklet(
                tid=tid,
                frames=frames[idxs],
                boxes=boxes[idxs],
                scores=scores[idxs],
                nu=nu[idxs],
                ell=ell[idxs],
                miou=miou[idxs],
                obj_ptrs=ptrs[idxs],
                img_wh=img_wh,
            )
        )
    return tracklets, img_wh


def split_tracklets_on_severe_collision(
    tracklets: list[Tracklet],
    miou_thresh: float = 0.55,
    nu_thresh: float = 0.45,
    min_run_frames: int = 2,
    min_seg_frames: int = 3,
) -> tuple[list[Tracklet], int]:
    """A5 causal node splitting: split tracklets after contiguous severe occlusion collisions (zero boxes dropped)."""
    out: list[Tracklet] = []
    next_tid = (max((tr.tid for tr in tracklets), default=0) + 1)
    splits_count = 0

    for tr in tracklets:
        n = len(tr.frames)
        if n < 2 * min_seg_frames + min_run_frames:
            out.append(tr)
            continue
        coll = (tr.miou > miou_thresh) & (tr.nu < nu_thresh)
        cut_starts = [0]
        i = 0
        while i < n:
            if not coll[i]:
                i += 1
                continue
            j = i
            while j < n and coll[j]:
                j += 1
            run_len = j - i
            # Split immediately after collision node j if left/right clean pieces are non-trivial
            if run_len >= min_run_frames and (j - cut_starts[-1]) >= min_seg_frames and (n - j) >= min_seg_frames:
                cut_starts.append(j)
                splits_count += 1
            i = j

        if len(cut_starts) == 1:
            out.append(tr)
        else:
            cut_starts.append(n)
            for si in range(len(cut_starts) - 1):
                s0, s1 = cut_starts[si], cut_starts[si + 1]
                new_id = tr.tid if si == 0 else next_tid
                if si > 0:
                    next_tid += 1
                out.append(
                    Tracklet(
                        tid=new_id,
                        frames=tr.frames[s0:s1],
                        boxes=tr.boxes[s0:s1],
                        scores=tr.scores[s0:s1],
                        nu=tr.nu[s0:s1],
                        ell=tr.ell[s0:s1],
                        miou=tr.miou[s0:s1],
                        obj_ptrs=tr.obj_ptrs[s0:s1],
                        img_wh=tr.img_wh,
                    )
                )
    return out, splits_count


def _endpoint_kinematics(tr: Tracklet, is_tail: bool, end_idx: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute (anchor_box, vx, vy, clean_ptr, clean_frac) strictly using indices <= end_idx (for causal head slicing)."""
    n_tot = len(tr.frames) if end_idx is None else end_idx
    if is_tail:
        s0 = max(0, n_tot - ENDPOINT_LEN)
        s1 = n_tot
    else:
        s0 = 0
        s1 = min(n_tot, ENDPOINT_LEN)
    fr = tr.frames[s0:s1]
    bx = tr.boxes[s0:s1]
    nu_s = tr.nu[s0:s1]
    ell_s = tr.ell[s0:s1]
    miou_s = tr.miou[s0:s1]
    ptrs = tr.obj_ptrs[s0:s1]

    # Anchor box: last box for tail, first box for head
    anchor = bx[-1] if is_tail else bx[0]

    # Robust linear velocity estimate over up to 8 least-occluded points near endpoint
    m = len(fr)
    k_vel = min(m, 8)
    vx_f, vy_f = fr[-k_vel:] if is_tail else fr[:k_vel], bx[-k_vel:] if is_tail else bx[:k_vel]
    vx_nu = nu_s[-k_vel:] if is_tail else nu_s[:k_vel]
    if len(vx_f) >= 2:
        t_c = vx_f.astype(np.float64) - float(vx_f[-1] if is_tail else vx_f[0])
        cx = 0.5 * (vy_f[:, 0] + vy_f[:, 2])
        cy = 0.5 * (vy_f[:, 1] + vy_f[:, 3])
        w = np.clip(vx_nu.astype(np.float64), 0.1, 1.0)
        denom = float(np.sum(w * (t_c - np.average(t_c, weights=w)) ** 2))
        if denom > 1e-3:
            tc_mean = np.average(t_c, weights=w)
            vx = float(np.sum(w * (t_c - tc_mean) * (cx - np.average(cx, weights=w))) / denom)
            vy = float(np.sum(w * (t_c - tc_mean) * (cy - np.average(cy, weights=w))) / denom)
        else:
            vx, vy = 0.0, 0.0
    else:
        vx, vy = 0.0, 0.0

    # Clip extreme outlier velocities (pixels/frame)
    diag = max(20.0, float(np.hypot(anchor[2] - anchor[0], anchor[3] - anchor[1])))
    max_v = 0.5 * diag
    vx = float(np.clip(vx, -max_v, max_v))
    vy = float(np.clip(vy, -max_v, max_v))

    clean_mask = (nu_s >= 0.75) & (miou_s < 0.15) & (ell_s >= 2.0)
    clean_frac = float(clean_mask.mean()) if len(clean_mask) > 0 else 0.0
    if clean_mask.any():
        w_p = nu_s[clean_mask][:, None]
        p_avg = (ptrs[clean_mask] * w_p).sum(axis=0)
    else:
        w_p = np.clip(nu_s, 0.05, 1.0)[:, None]
        p_avg = (ptrs * w_p).sum(axis=0)
    norm = float(np.linalg.norm(p_avg))
    clean_ptr = (p_avg / norm).astype(np.float32) if norm > 1e-6 else np.zeros(256, dtype=np.float32)
    return anchor, np.array([vx, vy], dtype=np.float32), clean_ptr, clean_frac


def _encode_endpoint_tokens(tr: Tracklet, is_tail: bool, end_idx: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (tokens [16, 10], valid_mask [16]) strictly reading observations < end_idx."""
    W, H = float(tr.img_wh[0]), float(tr.img_wh[1])
    n_tot = len(tr.frames) if end_idx is None else end_idx
    if is_tail:
        s0, s1 = max(0, n_tot - ENDPOINT_LEN), n_tot
        t_ref = int(tr.frames[s1 - 1])
    else:
        s0, s1 = 0, min(n_tot, ENDPOINT_LEN)
        t_ref = int(tr.frames[s0])

    fr = tr.frames[s0:s1]
    bx = tr.boxes[s0:s1]
    nu_s = tr.nu[s0:s1]
    ell_s = tr.ell[s0:s1]
    miou_s = tr.miou[s0:s1]

    k = len(fr)
    tokens = np.zeros((ENDPOINT_LEN, TOKEN_DIM), dtype=np.float32)
    valid = np.zeros((ENDPOINT_LEN,), dtype=bool)
    if k == 0:
        return tokens, valid

    cx = 0.5 * (bx[:, 0] + bx[:, 2])
    cy = 0.5 * (bx[:, 1] + bx[:, 3])
    bw = np.maximum(bx[:, 2] - bx[:, 0], 2.0)
    bh = np.maximum(bx[:, 3] - bx[:, 1], 2.0)

    vx = np.zeros(k, dtype=np.float32)
    vy = np.zeros(k, dtype=np.float32)
    if k > 1:
        dt_s = np.maximum(1.0, (fr[1:] - fr[:-1]).astype(np.float32))
        vx[1:] = (cx[1:] - cx[:-1]) / dt_s
        vy[1:] = (cy[1:] - cy[:-1]) / dt_s
        vx[0] = vx[1]
        vy[0] = vy[1]

    sig_ell = 1.0 / (1.0 + np.exp(-np.clip(ell_s / 3.0, -8.0, 8.0)))
    rel_t = (fr.astype(np.float32) - float(t_ref)) / float(ENDPOINT_LEN)

    arr = np.stack([
        cx / W,
        cy / H,
        bw / W,
        bh / H,
        np.clip(vx * 10.0 / W, -1.0, 1.0),
        np.clip(vy * 10.0 / H, -1.0, 1.0),
        np.clip(nu_s, 0.0, 1.0),
        sig_ell.astype(np.float32),
        np.clip(miou_s, 0.0, 1.0),
        np.clip(rel_t, -1.0, 1.0),
    ], axis=-1).astype(np.float32)

    if is_tail:
        # Right-align tail tokens so index -1 is the boundary frame
        tokens[ENDPOINT_LEN - k :] = arr
        valid[ENDPOINT_LEN - k :] = True
    else:
        tokens[:k] = arr
        valid[:k] = True
    return tokens, valid


def _compute_pair_bridge(
    tr_i: Tracklet,
    end_i: tuple,
    tr_j: Tracklet,
    head_j: tuple,
    j_len_observed: int,
) -> tuple[np.ndarray, float, float]:
    """Compute raw bridge geometry/kinematics + zero-param A3 kinematic score."""
    anchor_i, vel_i, ptr_i, cfrac_i = end_i
    anchor_j, vel_j, ptr_j, cfrac_j = head_j
    W, H = float(tr_i.img_wh[0]), float(tr_i.img_wh[1])
    dt = int(tr_j.t_start - tr_i.t_end)
    dt_pos = max(0, dt)

    wi = max(2.0, float(anchor_i[2] - anchor_i[0]))
    hi = max(2.0, float(anchor_i[3] - anchor_i[1]))
    wj = max(2.0, float(anchor_j[2] - anchor_j[0]))
    hj = max(2.0, float(anchor_j[3] - anchor_j[1]))
    cxi, cyi = 0.5 * (anchor_i[0] + anchor_i[2]), 0.5 * (anchor_i[1] + anchor_i[3])
    cxj, cyj = 0.5 * (anchor_j[0] + anchor_j[2]), 0.5 * (anchor_j[1] + anchor_j[3])
    diag_avg = max(20.0, 0.5 * (math.hypot(wi, hi) + math.hypot(wj, hj)))

    damp = 0.90 ** min(dt_pos, 15)
    # Forward prediction from tail_i -> t_start_j
    fcx, fcy = cxi + float(vel_i[0]) * dt, cyi + float(vel_i[1]) * dt
    fcx_d, fcy_d = cxi + float(vel_i[0]) * dt * damp, cyi + float(vel_i[1]) * dt * damp
    fwd_err = math.hypot(fcx - cxj, fcy - cyj) / diag_avg
    fwd_d_err = math.hypot(fcx_d - cxj, fcy_d - cyj) / diag_avg

    # Backward prediction from head_j -> t_end_i
    bcx, bcy = cxj - float(vel_j[0]) * dt, cyj - float(vel_j[1]) * dt
    bcx_d, bcy_d = cxj - float(vel_j[0]) * dt * damp, cyj - float(vel_j[1]) * dt * damp
    bwd_err = math.hypot(bcx - cxi, bcy - cyi) / diag_avg
    bwd_d_err = math.hypot(bcx_d - cxi, bcy_d - cyi) / diag_avg

    fwd_box = np.array([fcx_d - 0.5 * wi, fcy_d - 0.5 * hi, fcx_d + 0.5 * wi, fcy_d + 0.5 * hi], dtype=np.float32)
    bwd_box = np.array([bcx_d - 0.5 * wj, bcy_d - 0.5 * hj, bcx_d + 0.5 * wj, bcy_d + 0.5 * hj], dtype=np.float32)
    fwd_iou = _single_iou(fwd_box, anchor_j)
    bwd_iou = _single_iou(anchor_i, bwd_box)
    end_iou = _single_iou(anchor_i, anchor_j)
    end_dist = math.hypot(cxi - cxj, cyi - cyj) / diag_avg

    dlog_w = float(np.clip(math.log(wj / wi), -1.5, 1.5))
    dlog_h = float(np.clip(math.log(hj / hi), -1.5, 1.5))
    ptr_cos = float(np.clip(np.dot(ptr_i, ptr_j), -1.0, 1.0))

    # Zero-parameter bidirectional kinematic score for A3_KIN_LINK_CTRL
    avg_err = 0.5 * (fwd_d_err + bwd_d_err)
    scale_tol = 0.35 + 0.04 * dt_pos
    kin_geo = math.exp(-avg_err / max(scale_tol, 0.25))
    scale_sim = math.exp(-0.5 * (abs(dlog_w) + abs(dlog_h)))
    iou_bonus = 0.5 * (fwd_iou + bwd_iou)
    kin_score = float(0.65 * kin_geo * scale_sim + 0.35 * iou_bonus * math.exp(-dt_pos / 30.0))

    # Base 17 features (3 window-rank/density features filled by caller -> total 20)
    feat17 = np.array([
        dt / 60.0,
        math.copysign(math.log1p(abs(dt)) / 4.2, dt),
        math.log1p(min(fwd_err, 20.0)),
        math.log1p(min(fwd_d_err, 20.0)),
        math.log1p(min(bwd_err, 20.0)),
        math.log1p(min(bwd_d_err, 20.0)),
        fwd_iou,
        bwd_iou,
        end_iou,
        math.log1p(min(end_dist, 20.0)),
        dlog_w,
        dlog_h,
        ptr_cos,
        cfrac_i,
        cfrac_j,
        math.log1p(len(tr_i.frames)) / 6.0,
        math.log1p(j_len_observed) / 6.0,
    ], dtype=np.float32)
    return feat17, kin_score, avg_err


def _is_candidate_plausible(tr_i: Tracklet, end_i: tuple, tr_j: Tracklet, head_j: tuple) -> bool:
    dt = int(tr_j.t_start - tr_i.t_end)
    if dt < MIN_GAP_DT or dt > MAX_GAP_DT:
        return False
    # If small overlap [-3, 0], verify boundary boxes aren't vastly different frames
    anchor_i = end_i[0]
    anchor_j = head_j[0]
    wi = max(2.0, float(anchor_i[2] - anchor_i[0]))
    hi = max(2.0, float(anchor_i[3] - anchor_i[1]))
    wj = max(2.0, float(anchor_j[2] - anchor_j[0]))
    hj = max(2.0, float(anchor_j[3] - anchor_j[1]))
    diag = max(20.0, 0.5 * (math.hypot(wi, hi) + math.hypot(wj, hj)))
    cxi, cyi = 0.5 * (anchor_i[0] + anchor_i[2]), 0.5 * (anchor_i[1] + anchor_i[3])
    cxj, cyj = 0.5 * (anchor_j[0] + anchor_j[2]), 0.5 * (anchor_j[1] + anchor_j[3])
    if max(wi / wj, wj / wi) > 2.4 or max(hi / hj, hj / hi) > 2.4:
        return False
    dist = math.hypot(cxj - cxi, cyj - cyi)
    max_jump = diag * 2.5 + 0.35 * diag * max(dt, 1)
    return dist <= max_jump


class EndpointTemporalEncoder(nn.Module):
    def __init__(self, in_dim: int = TOKEN_DIM, d_model: int = 96, nhead: int = 4):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.role_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, ENDPOINT_LEN, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=192, dropout=0.1, activation="gelu", batch_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.pool_attn = nn.Linear(d_model, 1)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor, role_idx: int) -> torch.Tensor:
        # tokens: (N, 16, 10), valid_mask: (N, 16) bool
        h = self.proj(tokens) + self.pos_emb + self.role_emb.weight[role_idx].view(1, 1, -1)
        kpm = ~valid_mask
        h = self.enc(h, src_key_padding_mask=kpm)
        attn_logits = self.pool_attn(h).squeeze(-1).masked_fill(kpm, -1e4)
        w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        return (h * w).sum(dim=1)  # (N, 96)


class STIDCNet(nn.Module):
    """Compact (~478K params) Spatio-Temporal Tracklet Context Transformer."""

    def __init__(self):
        super().__init__()
        self.endpoint_enc = EndpointTemporalEncoder(in_dim=TOKEN_DIM, d_model=96, nhead=4)
        self.ptr_proj = nn.Sequential(nn.Linear(256, 64), nn.LayerNorm(64))
        edge_in = 96 + 96 + 64 + 1 + BRIDGE_DIM  # 277
        self.edge_proj = nn.Sequential(nn.Linear(edge_in, 128), nn.LayerNorm(128), nn.SiLU())
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.1, activation="gelu", batch_first=True
        )
        self.ctx_enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(
        self,
        tail_tok: torch.Tensor,     # (E, 16, 10)
        tail_mask: torch.Tensor,    # (E, 16)
        tail_ptr: torch.Tensor,     # (E, 256)
        head_tok: torch.Tensor,     # (E, 16, 10)
        head_mask: torch.Tensor,    # (E, 16)
        head_ptr: torch.Tensor,     # (E, 256)
        bridge: torch.Tensor,       # (E, 20)
    ) -> torch.Tensor:
        if len(tail_tok) == 0:
            return torch.zeros((0,), device=tail_tok.device)
        ht = self.endpoint_enc(tail_tok, tail_mask, role_idx=0)
        hh = self.endpoint_enc(head_tok, head_mask, role_idx=1)
        pt = F.normalize(self.ptr_proj(tail_ptr), dim=-1)
        ph = F.normalize(self.ptr_proj(head_ptr), dim=-1)
        p_prod = pt * ph
        p_cos = (p_prod).sum(dim=-1, keepdim=True)
        e_in = torch.cat([ht, hh, p_prod, p_cos, bridge], dim=-1)
        e = self.edge_proj(e_in).unsqueeze(0)  # (1, E, 128)
        e_ctx = self.ctx_enc(e).squeeze(0)     # (E, 128)
        return self.head(e_ctx).squeeze(-1)    # (E,)


def _extract_gt_matched_fragments_and_cutouts(
    seq: str,
    tracklets: list[Tracklet],
    rng: random.Random,
) -> list[dict]:
    """Match A2 tracklets to train40 GT IDs + synthesize MOTIP2-style occlusion cutouts -> training windows."""
    gt_by_fr = _load_gt_with_ids(seq)

    # Frame-level Hungarian match per frame across all tracklets to assign gt_id per frame
    by_fr_obs: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    for t_idx, tr in enumerate(tracklets):
        for k, fr in enumerate(tr.frames):
            by_fr_obs.setdefault(int(fr), []).append((t_idx, k, tr.boxes[k]))

    tr_gids = [np.full(len(tr.frames), -1, dtype=np.int32) for tr in tracklets]
    for fr, items in by_fr_obs.items():
        gt_pair = gt_by_fr.get(fr)
        if gt_pair is None or len(gt_pair[0]) == 0:
            continue
        gids_f, gboxes_f = gt_pair
        tboxes_f = np.stack([it[2] for it in items], axis=0)
        iou = _box_iou_np(tboxes_f, gboxes_f)
        ri, ci = linear_sum_assignment(1.0 - iou)
        for r, c in zip(ri, ci):
            if iou[r, c] >= 0.45:
                t_idx, k, _ = items[r]
                tr_gids[t_idx][k] = int(gids_f[c])

    # Build endpoint-labeled real tracklets (dominant GT at tail & head) + pure-GT fragments for synthetic cutouts
    def dom_gt(arr: np.ndarray) -> int:
        pos = arr[arr > 0]
        if len(pos) < max(2, len(arr) // 3):
            return -1
        vals, cnts = np.unique(pos, return_counts=True)
        best_i = int(np.argmax(cnts))
        return int(vals[best_i]) if cnts[best_i] >= 0.6 * len(pos) else -1

    real_items = []
    pure_pieces: list[tuple[Tracklet, int]] = []
    next_syn_tid = 100000
    for tr, gids in zip(tracklets, tr_gids):
        tg = dom_gt(gids[-min(len(gids), 8):])
        hg = dom_gt(gids[:min(len(gids), 8)])
        real_items.append((tr, tg, hg))

        # Split at pure contiguous GT runs for MOTIP2 synthetic cutout positives + spatial switches
        cur_s = 0
        for k in range(1, len(gids) + 1):
            if k == len(gids) or gids[k] != gids[cur_s]:
                gid_val = int(gids[cur_s])
                if gid_val > 0 and (k - cur_s) >= 12:
                    sub = Tracklet(
                        tid=next_syn_tid,
                        frames=tr.frames[cur_s:k],
                        boxes=tr.boxes[cur_s:k],
                        scores=tr.scores[cur_s:k],
                        nu=tr.nu[cur_s:k],
                        ell=tr.ell[cur_s:k],
                        miou=tr.miou[cur_s:k],
                        obj_ptrs=tr.obj_ptrs[cur_s:k],
                        img_wh=tr.img_wh,
                    )
                    next_syn_tid += 1
                    pure_pieces.append((sub, gid_val))
                cur_s = k

    # Create a synthetic augmented pool by randomly cutting each long pure piece across occlusion gaps dt in [1, 60]
    syn_items = []
    for sub, gid in pure_pieces:
        n = len(sub.frames)
        # 2 random splits per piece (different phases)
        for _ in range(2):
            gap = rng.randint(1, 55)
            max_cut = n - gap - 5
            if max_cut < 6:
                continue
            c = rng.randint(5, max_cut)
            # Perturb 1-2 boundary frames with mild occlusion noise so synthetic matches real occlusion exits
            nu_l = sub.nu[:c].copy()
            miou_l = sub.miou[:c].copy()
            nu_l[-1] = min(float(nu_l[-1]), rng.uniform(0.35, 0.70))
            miou_l[-1] = max(float(miou_l[-1]), rng.uniform(0.20, 0.45))

            nu_r = sub.nu[c + gap:].copy()
            miou_r = sub.miou[c + gap:].copy()
            nu_r[0] = min(float(nu_r[0]), rng.uniform(0.35, 0.70))
            miou_r[0] = max(float(miou_r[0]), rng.uniform(0.20, 0.45))

            left = Tracklet(
                tid=next_syn_tid, frames=sub.frames[:c], boxes=sub.boxes[:c], scores=sub.scores[:c],
                nu=nu_l, ell=sub.ell[:c], miou=miou_l, obj_ptrs=sub.obj_ptrs[:c], img_wh=sub.img_wh,
            )
            right = Tracklet(
                tid=next_syn_tid + 1, frames=sub.frames[c + gap:], boxes=sub.boxes[c + gap:], scores=sub.scores[c + gap:],
                nu=nu_r, ell=sub.ell[c + gap:], miou=miou_r, obj_ptrs=sub.obj_ptrs[c + gap:], img_wh=sub.img_wh,
            )
            next_syn_tid += 2
            syn_items.append((left, gid, gid))
            syn_items.append((right, gid, gid))

    # Build sliding 60-frame training windows for both real tracklet pool & synthetic pool
    windows = []
    for pool in (real_items, syn_items):
        if len(pool) < 2:
            continue
        max_f = max(it[0].t_end for it in pool)
        ends = [_endpoint_kinematics(it[0], True) for it in pool]
        heads = [_endpoint_kinematics(it[0], False) for it in pool]
        t_toks = [_encode_endpoint_tokens(it[0], True) for it in pool]
        h_toks = [_encode_endpoint_tokens(it[0], False) for it in pool]

        for w0 in range(1, max_f + 1, 30):
            w1 = w0 + W_LOOKAHEAD
            cand_i = [idx for idx, it in enumerate(pool) if w0 <= it[0].t_end < w1]
            cand_j = [idx for idx, it in enumerate(pool) if w0 - 3 <= it[0].t_start <= w1 + 20]
            if not cand_i or not cand_j:
                continue
            edges_raw = []
            for ii in cand_i:
                tr_i, tg_i, _ = pool[ii]
                if tg_i <= 0:
                    continue
                for jj in cand_j:
                    if ii == jj:
                        continue
                    tr_j, _, hg_j = pool[jj]
                    if hg_j <= 0:
                        continue
                    if not _is_candidate_plausible(tr_i, ends[ii], tr_j, heads[jj]):
                        continue
                    feat17, _, avg_err = _compute_pair_bridge(tr_i, ends[ii], tr_j, heads[jj], len(tr_j.frames))
                    y = 1.0 if tg_i == hg_j else 0.0
                    edges_raw.append((ii, jj, feat17, avg_err, y))
            if not edges_raw or not any(e[4] > 0.5 for e in edges_raw):
                continue
            if len(edges_raw) > 96:
                # Keep all positives + top-k lowest kinematic error hard negatives
                pos_e = [e for e in edges_raw if e[4] > 0.5]
                neg_e = sorted([e for e in edges_raw if e[4] < 0.5], key=lambda x: x[3])[: max(16, 96 - len(pos_e))]
                edges_raw = pos_e + neg_e
            win = _assemble_window_tensors(edges_raw, ends, heads, t_toks, h_toks, pool=pool)
            windows.append(win)
    return windows


def _assemble_window_tensors(edges_raw, ends, heads, t_toks, h_toks, pool=None) -> dict:
    # Compute window rank & competing degree context features (+3 dims -> 20 dims)
    by_i: dict[int, list[int]] = {}
    by_j: dict[int, list[int]] = {}
    for k, (ii, jj, _, avg_err, _) in enumerate(edges_raw):
        by_i.setdefault(ii, []).append(k)
        by_j.setdefault(jj, []).append(k)

    rank_i = np.zeros(len(edges_raw), dtype=np.float32)
    rank_j = np.zeros(len(edges_raw), dtype=np.float32)
    for ii, ks in by_i.items():
        ks_sorted = sorted(ks, key=lambda idx: edges_raw[idx][3])
        for rk, idx in enumerate(ks_sorted):
            rank_i[idx] = 1.0 / (1.0 + rk)
    for jj, ks in by_j.items():
        ks_sorted = sorted(ks, key=lambda idx: edges_raw[idx][3])
        for rk, idx in enumerate(ks_sorted):
            rank_j[idx] = 1.0 / (1.0 + rk)
    dens = min(len(edges_raw), 24) / 24.0

    bridges = np.stack([
        np.concatenate([e[2], np.array([rank_i[k], rank_j[k], dens], dtype=np.float32)])
        for k, e in enumerate(edges_raw)
    ], axis=0)

    tail_tok = np.stack([t_toks[e[0]][0] for e in edges_raw], axis=0)
    tail_mask = np.stack([t_toks[e[0]][1] for e in edges_raw], axis=0)
    tail_ptr = np.stack([ends[e[0]][2] for e in edges_raw], axis=0)
    head_tok = np.stack([h_toks[e[1]][0] for e in edges_raw], axis=0)
    head_mask = np.stack([h_toks[e[1]][1] for e in edges_raw], axis=0)
    head_ptr = np.stack([heads[e[1]][2] for e in edges_raw], axis=0)

    return {
        "tail_idx": np.array([e[0] for e in edges_raw], dtype=np.int32),
        "head_idx": np.array([e[1] for e in edges_raw], dtype=np.int32),
        "tail_tok": tail_tok,
        "tail_mask": tail_mask,
        "tail_ptr": tail_ptr,
        "head_tok": head_tok,
        "head_mask": head_mask,
        "head_ptr": head_ptr,
        "bridge": bridges,
        "labels": np.array([e[4] for e in edges_raw], dtype=np.float32),
    }


def _focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.5, pos_weight: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    w = torch.where(targets > 0.5, pos_weight, 1.0) * ((1.0 - pt).clamp(min=1e-4) ** gamma)
    return (w * bce).mean()


def _window_infonce_loss(logits: torch.Tensor, labels: torch.Tensor, group_idx: np.ndarray, tau: float = 0.5) -> torch.Tensor:
    losses = []
    pos_mask = labels > 0.5
    for g in np.unique(group_idx):
        m = torch.from_numpy(group_idx == g).to(logits.device)
        if not (m & pos_mask).any() or not (m & (~pos_mask)).any():
            continue
        gl = logits[m] / tau
        gp = labels[m]
        # Log-sum-exp positive vs all in group
        l_pos = torch.logsumexp(gl[gp > 0.5], dim=0)
        l_all = torch.logsumexp(gl, dim=0)
        losses.append(-(l_pos - l_all))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def train_st_idc_model(
    cache_dir: Path,
    amodal_ckpt: Path,
    train_seqs: list[str],
    out_ckpt: Path,
    curve_csv: Path,
    seed: int = 73,
    epochs: int = 24,
    lr: float = 8e-4,
    device: str = "cpu",
) -> dict:
    splits = split_sequences()
    allowed = set(splits["train40"])
    if not set(train_seqs).issubset(allowed):
        raise RuntimeError(f"ST-IDC training split leakage guard triggered: {set(train_seqs) - allowed}")

    from s36_amodal import AmodalRefinerMLP
    a_ckpt = torch.load(amodal_ckpt, map_location="cpu", weights_only=True)
    mlp = AmodalRefinerMLP()
    mlp.load_state_dict(a_ckpt["state_dict"])
    mlp.eval()

    rng = random.Random(seed)
    all_windows = []
    for seq in sorted(train_seqs):
        tracklets, _ = build_a2_tracklets_from_cache(cache_dir / f"{seq}.npz", amodal_mlp=mlp)
        all_windows.extend(_extract_gt_matched_fragments_and_cutouts(seq, tracklets, rng))

    if len(all_windows) < 20:
        raise RuntimeError(f"Too few ST-IDC training windows ({len(all_windows)}) from {train_seqs}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device)
    model = STIDCNet().to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not (250000 <= n_params <= 700000):
        raise RuntimeError(f"ST-IDC param count {n_params} outside compact range [250K, 700K]")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Pre-transfer window tensors to device for fast multi-epoch training
    dev_windows = []
    tot_pos = tot_edges = 0
    for w in all_windows:
        tot_edges += len(w["labels"])
        tot_pos += int((w["labels"] > 0.5).sum())
        dev_windows.append({
            "tail_idx": w["tail_idx"],
            "head_idx": w["head_idx"],
            "tail_tok": torch.from_numpy(w["tail_tok"]).to(dev),
            "tail_mask": torch.from_numpy(w["tail_mask"]).to(dev),
            "tail_ptr": torch.from_numpy(w["tail_ptr"]).to(dev),
            "head_tok": torch.from_numpy(w["head_tok"]).to(dev),
            "head_mask": torch.from_numpy(w["head_mask"]).to(dev),
            "head_ptr": torch.from_numpy(w["head_ptr"]).to(dev),
            "bridge": torch.from_numpy(w["bridge"]).to(dev),
            "labels": torch.from_numpy(w["labels"]).to(dev),
        })

    curve_rows = []
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(dev_windows)))
        rng.shuffle(order)
        sum_loss = sum_bce = sum_nce = 0.0
        opt.zero_grad(set_to_none=True)
        for step_i, wi in enumerate(order):
            w = dev_windows[wi]
            logits = model(
                w["tail_tok"], w["tail_mask"], w["tail_ptr"],
                w["head_tok"], w["head_mask"], w["head_ptr"], w["bridge"]
            )
            l_bce = _focal_bce_with_logits(logits, w["labels"])
            l_nce = 0.5 * (
                _window_infonce_loss(logits, w["labels"], w["tail_idx"])
                + _window_infonce_loss(logits, w["labels"], w["head_idx"])
            )
            loss = l_bce + 0.35 * l_nce
            (loss / 8.0).backward()
            if (step_i + 1) % 8 == 0 or (step_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            sum_loss += float(loss.item())
            sum_bce += float(l_bce.item())
            sum_nce += float(l_nce.item())
        sched.step()
        nw = max(len(dev_windows), 1)
        curve_rows.append(dict(
            epoch=ep,
            lr=float(opt.param_groups[0]["lr"]),
            loss=sum_loss / nw,
            focal_bce=sum_bce / nw,
            infonce=sum_nce / nw,
        ))

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "trainable_params": n_params,
        "seed": seed,
        "train_seqs": sorted(train_seqs),
        "window_count": len(dev_windows),
        "edge_count": tot_edges,
        "positive_edges": tot_pos,
    }, out_ckpt)

    curve_csv.parent.mkdir(parents=True, exist_ok=True)
    with curve_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "lr", "loss", "focal_bce", "infonce"])
        w.writeheader()
        w.writerows(curve_rows)

    summary = dict(
        at=now(),
        seed=seed,
        trainable_params=n_params,
        train_seqs_count=len(train_seqs),
        train_seqs=sorted(train_seqs),
        window_count=len(dev_windows),
        edge_count=tot_edges,
        positive_edges=tot_pos,
        ep1_loss=curve_rows[0]["loss"],
        final_loss=curve_rows[-1]["loss"],
        ep1_focal_bce=curve_rows[0]["focal_bce"],
        final_focal_bce=curve_rows[-1]["focal_bce"],
        ckpt_path=str(out_ckpt),
        curve_csv=str(curve_csv),
    )
    write(out_ckpt.with_suffix(".json"), summary)
    return summary


def link_tracklets_bounded(
    tracklets: list[Tracklet],
    mode: str,
    threshold: float,
    st_idc_model: STIDCNet | None = None,
    device: torch.device = torch.device("cpu"),
    window_lookahead: int = W_LOOKAHEAD,
) -> tuple[list[tuple], dict]:
    """Bounded sliding-window linking (strictly reads frames <= cur_t and resolves expiring tails <= t + W).

    Returns (mot_rows, diag_stats) guaranteed to produce exact prefix parity under max_frames truncation.
    """
    assert window_lookahead <= W_LOOKAHEAD, f"Lookahead violation: {window_lookahead} > {W_LOOKAHEAD}"
    if not tracklets:
        return [], {"links_committed": 0, "max_lookahead_verified": 0, "candidates_scored": 0}

    if mode != "kinematic" and st_idc_model is None:
        raise ValueError("st_idc_model required for ST-IDC mode")

    # Sort tracklets by (t_start, tid)
    trs = sorted(tracklets, key=lambda x: (x.t_start, x.tid))
    id_to_idx = {tr.tid: idx for idx, tr in enumerate(trs)}
    max_frame_all = max(tr.t_end for tr in trs)

    # Disjoint-set / linear chain mapping: link tail idx -> head idx (1-to-1)
    used_tails: set[int] = set()
    used_heads: set[int] = set()
    parent_of: dict[int, int] = {}
    max_lookahead_seen = 0
    links_committed = 0
    candidates_scored = 0
    committed_pairs = []

    # Causal streaming sweep: step cur_t from 1 to max_frame_all + window_lookahead
    # At step cur_t, only observations with frame <= cur_t exist.
    # Any tracklet tail ending at t_end < cur_t can see up to (cur_t - t_end) frames ahead.
    # It MUST resolve by cur_t == t_end + window_lookahead; any tracklet head with t_start == cur_t - window_lookahead
    # MUST also resolve by cur_t so its root ID is known when t_emit = cur_t - window_lookahead is emitted!
    tails_by_end: dict[int, list[int]] = {}
    heads_by_start: dict[int, list[int]] = {}
    for idx, tr in enumerate(trs):
        tails_by_end.setdefault(tr.t_end, []).append(idx)
        heads_by_start.setdefault(tr.t_start, []).append(idx)

    def resolve_root(idx: int) -> int:
        while idx in parent_of:
            idx = parent_of[idx]
        return idx

    emitted_rows: list[tuple] = []
    # Pre-index frame observations per tracklet for fast causal emission
    obs_by_frame: dict[int, list[tuple[int, np.ndarray, float]]] = {}
    for idx, tr in enumerate(trs):
        for k, fr in enumerate(tr.frames):
            obs_by_frame.setdefault(int(fr), []).append((idx, tr.boxes[k], float(tr.scores[k])))

    # Strictly causal tail cache (tail kinematics never change once t_end < cur_t)
    tail_kin_cache: dict[int, tuple] = {}
    tail_tok_cache: dict[int, tuple] = {}

    for cur_t in range(1, max_frame_all + window_lookahead + 1):
        t_emit = cur_t - window_lookahead

        # Check if any unlinked tail is expiring at t_emit (t_end == t_emit AND t_end < cur_t)
        # OR any unlinked head starting at t_emit has an overlapping candidate tail expiring nearby
        expiring_tails = [idx for idx in tails_by_end.get(t_emit, []) if idx not in used_tails] if t_emit >= 1 else []
        expiring_heads = [idx for idx in heads_by_start.get(t_emit, []) if idx not in used_heads] if t_emit >= 1 else []

        if expiring_tails or expiring_heads:
            # Active window of unresolved ended tails (t_end < cur_t and t_end >= t_emit)
            # and unresolved heads (t_start <= cur_t and t_start >= t_emit - MAX_GAP_DT)
            win_tails = [
                idx for idx, tr in enumerate(trs)
                if idx not in used_tails and t_emit <= tr.t_end < cur_t and tr.t_end <= max_frame_all
            ]
            win_heads = [
                idx for idx, tr in enumerate(trs)
                if idx not in used_heads and (t_emit - 3) <= tr.t_start <= cur_t
            ]

            if win_tails and win_heads:
                ends_map = {}
                t_toks_map = {}
                for idx in win_tails:
                    if idx not in tail_kin_cache:
                        tail_kin_cache[idx] = _endpoint_kinematics(trs[idx], True)
                        tail_tok_cache[idx] = _encode_endpoint_tokens(trs[idx], True)
                    ends_map[idx] = tail_kin_cache[idx]
                    t_toks_map[idx] = tail_tok_cache[idx]

                heads_map = {}
                h_toks_map = {}
                h_obs_len = {}
                for idx in win_heads:
                    # STRICT CAUSALITY: slice head observations strictly to frame <= cur_t
                    tr_h = trs[idx]
                    end_pos = int(np.searchsorted(tr_h.frames, cur_t, side="right"))
                    assert end_pos >= 1 and int(tr_h.frames[end_pos - 1]) <= cur_t
                    heads_map[idx] = _endpoint_kinematics(tr_h, False, end_idx=end_pos)
                    h_toks_map[idx] = _encode_endpoint_tokens(tr_h, False, end_idx=end_pos)
                    h_obs_len[idx] = end_pos

                edges_raw = []
                kin_scores = []
                for ii in win_tails:
                    for jj in win_heads:
                        if ii == jj:
                            continue
                        if not _is_candidate_plausible(trs[ii], ends_map[ii], trs[jj], heads_map[jj]):
                            continue
                        # Prevent cycle: jj cannot already be ancestor of ii
                        if resolve_root(ii) == resolve_root(jj):
                            continue
                        feat17, kin_sc, avg_err = _compute_pair_bridge(trs[ii], ends_map[ii], trs[jj], heads_map[jj], h_obs_len[jj])
                        edges_raw.append((ii, jj, feat17, avg_err, 0.0))
                        kin_scores.append(kin_sc)

                if edges_raw:
                    candidates_scored += len(edges_raw)
                    if mode == "kinematic":
                        edge_probs = np.asarray(kin_scores, dtype=np.float32)
                    else:
                        wt = _assemble_window_tensors(edges_raw, ends_map, heads_map, t_toks_map, h_toks_map)
                        with torch.inference_mode():
                            logits = st_idc_model(
                                torch.from_numpy(wt["tail_tok"]).to(device),
                                torch.from_numpy(wt["tail_mask"]).to(device),
                                torch.from_numpy(wt["tail_ptr"]).to(device),
                                torch.from_numpy(wt["head_tok"]).to(device),
                                torch.from_numpy(wt["head_mask"]).to(device),
                                torch.from_numpy(wt["head_ptr"]).to(device),
                                torch.from_numpy(wt["bridge"]).to(device),
                            )
                            edge_probs = torch.sigmoid(logits).detach().cpu().numpy()

                    # Solve 1-to-1 Hungarian over win_tails x win_heads using valid probabilities
                    t_idx_pos = {ii: r for r, ii in enumerate(win_tails)}
                    h_idx_pos = {jj: c for c, jj in enumerate(win_heads)}
                    cost = np.full((len(win_tails), len(win_heads)), 1e6, dtype=np.float64)
                    prob_mat = np.zeros((len(win_tails), len(win_heads)), dtype=np.float64)
                    for k, (ii, jj, _, _, _) in enumerate(edges_raw):
                        p_k = float(edge_probs[k])
                        r, c = t_idx_pos[ii], h_idx_pos[jj]
                        prob_mat[r, c] = p_k
                        if p_k >= threshold:
                            cost[r, c] = 1.0 - p_k

                    ri, ci = linear_sum_assignment(cost)
                    exp_t_set = set(expiring_tails)
                    exp_h_set = set(expiring_heads)
                    for r, c in zip(ri, ci):
                        if cost[r, c] >= 1e5:
                            continue
                        ii, jj = win_tails[r], win_heads[c]
                        # Commit ONLY when tail ii or head jj is expiring at cur_t (maximizes context while guaranteeing causality)
                        # Wait: also allow immediate high-conf commit? Wait: delaying until t_emit == t_end guarantees
                        # the truncated 260f run sees identical window state at every step <= 260!
                        if (ii in exp_t_set) or (jj in exp_h_set):
                            p_val = float(prob_mat[r, c])
                            look = max(0, cur_t - trs[ii].t_end)
                            max_lookahead_seen = max(max_lookahead_seen, look)
                            assert look <= window_lookahead
                            parent_of[jj] = ii
                            used_tails.add(ii)
                            used_heads.add(jj)
                            links_committed += 1
                            committed_pairs.append({
                                "t_commit": cur_t,
                                "tail_tid": trs[ii].tid,
                                "tail_end": trs[ii].t_end,
                                "head_tid": trs[jj].tid,
                                "head_start": trs[jj].t_start,
                                "prob": round(p_val, 4),
                            })

        # Emit finalized frame t_emit = cur_t - window_lookahead
        if t_emit >= 1:
            # Handle rare overlapping frames [-3, 0] after link: keep earliest ancestor box to avoid duplicate IDs per frame
            seen_ids_frame: set[int] = set()
            for tr_idx, box, sc in obs_by_frame.get(t_emit, []):
                root_idx = resolve_root(tr_idx)
                out_tid = trs[root_idx].tid
                if out_tid in seen_ids_frame:
                    continue
                seen_ids_frame.add(out_tid)
                x1, y1, x2, y2 = map(float, box)
                emitted_rows.append((t_emit, out_tid, x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), sc))

    emitted_rows.sort(key=lambda r: (r[0], r[1]))
    diag = {
        "links_committed": links_committed,
        "candidates_scored": candidates_scored,
        "max_lookahead_verified": max_lookahead_seen,
        "sample_links": committed_pairs[:10],
    }
    return emitted_rows, diag


def main():
    import argparse
    import json

    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--amodal-ckpt", required=True)
    p.add_argument("--train-split", required=True, choices=["motion_train32", "train40"])
    p.add_argument("--out-ckpt", required=True)
    p.add_argument("--curve-csv", required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()

    dev = worker_device(args.physical_gpu)
    splits = split_sequences()
    summary = train_st_idc_model(
        cache_dir=Path(args.cache_dir),
        amodal_ckpt=Path(args.amodal_ckpt),
        train_seqs=splits[args.train_split],
        out_ckpt=Path(args.out_ckpt),
        curve_csv=Path(args.curve_csv),
        seed=args.seed,
        epochs=args.epochs,
        device=str(dev),
    )
    print("ST-IDC TRAIN COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
