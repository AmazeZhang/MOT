#!/usr/bin/env python3
"""S36 M3: Lightweight (<50K params) Occlusion-Aware Modal-to-Amodal Box Refiner (trained on S0 rollouts)."""

import csv
from pathlib import Path
import random

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

from s36_common import DANCE_ROOT, now, split_sequences, write


FEAT_DIM = 22
MAX_PARAMS = 50000


class AmodalRefinerMLP(nn.Module):
    """Residual modal-to-amodal box refiner (12,292 params, zero-init head)."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


def build_amodal_feature(
    modal_box: np.ndarray,
    det_box: np.ndarray | None,
    det_conf: float,
    nu_i: float,
    ell_i: float,
    miou_i: float,
    roll_wh: tuple[float, float],
    nbr_box: np.ndarray | None,
    img_wh: tuple[int, int],
) -> np.ndarray:
    """Construct fixed 22-dim occlusion-aware box feature vector."""
    W, H = float(img_wh[0]), float(img_wh[1])
    mx1, my1, mx2, my2 = map(float, modal_box)
    mw = max(mx2 - mx1, 2.0)
    mh = max(my2 - my1, 2.0)
    mcx = 0.5 * (mx1 + mx2)
    mcy = 0.5 * (my1 + my2)

    rw = max(float(roll_wh[0]), mw, 4.0)
    rh = max(float(roll_wh[1]), mh, 4.0)

    has_det = 1.0 if det_box is not None else 0.0
    if det_box is not None:
        dx1, dy1, dx2, dy2 = map(float, det_box)
        dw = max(dx2 - dx1, 2.0)
        dh = max(dy2 - dy1, 2.0)
        dcx = 0.5 * (dx1 + dx2)
        dcy = 0.5 * (dy1 + dy2)
        d_rel = [
            np.clip((dcx - mcx) / rw, -2.0, 2.0),
            np.clip((dcy - mcy) / rh, -2.0, 2.0),
            np.clip(np.log(dw / mw), -1.5, 1.5),
            np.clip(np.log(dh / mh), -1.5, 1.5),
        ]
    else:
        d_rel = [0.0, 0.0, 0.0, 0.0]

    has_nbr = 1.0 if nbr_box is not None else 0.0
    if nbr_box is not None:
        nx1, ny1, nx2, ny2 = map(float, nbr_box)
        nw = max(nx2 - nx1, 2.0)
        nh = max(ny2 - ny1, 2.0)
        ncx = 0.5 * (nx1 + nx2)
        ncy = 0.5 * (ny1 + ny2)
        n_rel = [
            np.clip((ncx - mcx) / rw, -3.0, 3.0),
            np.clip((ncy - mcy) / rh, -3.0, 3.0),
            np.clip(nw / rw, 0.0, 3.0),
            np.clip(nh / rh, 0.0, 3.0),
        ]
    else:
        n_rel = [0.0, 0.0, 0.0, 0.0]

    sig_ell = float(1.0 / (1.0 + np.exp(-np.clip(ell_i / 3.0, -8.0, 8.0))))
    return np.array(
        [
            mcx / W,
            mcy / H,
            mw / W,
            mh / H,
            has_det,
            *d_rel,
            float(np.clip(det_conf, 0.0, 1.0)),
            float(np.clip(nu_i, 0.0, 1.0)),
            sig_ell,
            float(np.clip(miou_i, 0.0, 1.0)),
            rw / W,
            rh / H,
            np.clip(mw / rw, 0.0, 2.0),
            np.clip(mh / rh, 0.0, 2.0),
            has_nbr,
            *n_rel,
        ],
        dtype=np.float32,
    )


def apply_amodal_delta(
    modal_box: np.ndarray,
    delta: np.ndarray,
    nu_i: float,
    miou_i: float,
    img_wh: tuple[int, int],
) -> np.ndarray:
    """Apply bounded residual box refinement with safety clamp on clean frames."""
    W, H = float(img_wh[0]), float(img_wh[1])
    mx1, my1, mx2, my2 = map(float, modal_box)
    mw = max(mx2 - mx1, 2.0)
    mh = max(my2 - my1, 2.0)
    mcx = 0.5 * (mx1 + mx2)
    mcy = 0.5 * (my1 + my2)

    clean_scale = 0.25 if (nu_i >= 0.85 and miou_i < 0.08) else 0.75
    d = np.tanh(np.asarray(delta, dtype=np.float32)) * clean_scale

    cx = mcx + float(d[0]) * mw
    cy = mcy + float(d[1]) * mh
    w = mw * float(np.exp(np.clip(d[2], -0.4, 0.75)))
    h = mh * float(np.exp(np.clip(d[3], -0.4, 0.75)))

    x1 = float(np.clip(cx - 0.5 * w, 0.0, W - 2.0))
    y1 = float(np.clip(cy - 0.5 * h, 0.0, H - 2.0))
    x2 = float(np.clip(cx + 0.5 * w, x1 + 2.0, W))
    y2 = float(np.clip(cy + 0.5 * h, y1 + 2.0, H))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def decode_delta_torch(modal_boxes: torch.Tensor, delta: torch.Tensor, clean_mask: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = modal_boxes.unbind(-1)
    mw = (x2 - x1).clamp(min=2.0)
    mh = (y2 - y1).clamp(min=2.0)
    mcx = 0.5 * (x1 + x2)
    mcy = 0.5 * (y1 + y2)

    scale = torch.where(clean_mask.unsqueeze(-1), 0.25, 0.75)
    d = torch.tanh(delta) * scale
    cx = mcx + d[:, 0] * mw
    cy = mcy + d[:, 1] * mh
    w = mw * torch.exp(d[:, 2].clamp(-0.4, 0.75))
    h = mh * torch.exp(d[:, 3].clamp(-0.4, 0.75))
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def decode_delta_batch_np(
    modal_boxes: np.ndarray,
    deltas: np.ndarray,
    nu_arr: np.ndarray,
    miou_arr: np.ndarray,
    img_wh: tuple[int, int],
) -> np.ndarray:
    """Vectorized numpy equivalent of apply_amodal_delta across all rows in a cached sequence."""
    W, H = float(img_wh[0]), float(img_wh[1])
    mx1, my1, mx2, my2 = modal_boxes[:, 0], modal_boxes[:, 1], modal_boxes[:, 2], modal_boxes[:, 3]
    mw = np.maximum(mx2 - mx1, 2.0)
    mh = np.maximum(my2 - my1, 2.0)
    mcx = 0.5 * (mx1 + mx2)
    mcy = 0.5 * (my1 + my2)

    clean = (nu_arr >= 0.85) & (miou_arr < 0.08)
    scale = np.where(clean, 0.25, 0.75).astype(np.float32)[:, None]
    d = np.tanh(deltas.astype(np.float32)) * scale

    cx = mcx + d[:, 0] * mw
    cy = mcy + d[:, 1] * mh
    w = mw * np.exp(np.clip(d[:, 2], -0.4, 0.75))
    h = mh * np.exp(np.clip(d[:, 3], -0.4, 0.75))

    x1 = np.clip(cx - 0.5 * w, 0.0, W - 2.0)
    y1 = np.clip(cy - 0.5 * h, 0.0, H - 2.0)
    x2 = np.clip(cx + 0.5 * w, x1 + 2.0, W)
    y2 = np.clip(cy + 0.5 * h, y1 + 2.0, H)
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def giou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    px1, py1, px2, py2 = pred.unbind(-1)
    tx1, ty1, tx2, ty2 = target.unbind(-1)
    ix1, iy1 = torch.maximum(px1, tx1), torch.maximum(py1, ty1)
    ix2, iy2 = torch.minimum(px2, tx2), torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_p = (px2 - px1).clamp(min=1e-3) * (py2 - py1).clamp(min=1e-3)
    area_t = (tx2 - tx1).clamp(min=1e-3) * (ty2 - ty1).clamp(min=1e-3)
    union = area_p + area_t - inter + 1e-6
    iou = inter / union
    cx1, cy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    cx2, cy2 = torch.maximum(px2, tx2), torch.maximum(py2, ty2)
    area_c = (cx2 - cx1).clamp(min=1e-3) * (cy2 - cy1).clamp(min=1e-3)
    giou = iou - (area_c - union) / (area_c + 1e-6)
    return (1.0 - giou).mean()


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / (area_a + area_b - inter + 1e-6)


def load_gt_by_frame(seq: str) -> dict[int, np.ndarray]:
    gt_path = DANCE_ROOT / "train" / seq / "gt/gt.txt"
    by_frame: dict[int, list[list[float]]] = {}
    with gt_path.open("r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            fr = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 1.0 or h <= 1.0:
                continue
            by_frame.setdefault(fr, []).append([x, y, x + w, y + h])
    return {fr: np.asarray(rows, dtype=np.float32) for fr, rows in by_frame.items()}


def build_features_from_cache_npz(npz) -> np.ndarray:
    """Compute exact (N, 22) M3 feature matrix from a cached sequence .npz."""
    modals = npz["modal_boxes"].astype(np.float32)
    dets = npz["det_boxes"].astype(np.float32)
    has_det = npz["has_det"].astype(bool)
    det_conf = npz["det_conf"].astype(np.float32)
    nu = npz["nu"].astype(np.float32)
    ell = npz["ell"].astype(np.float32)
    miou = npz["miou"].astype(np.float32)
    roll_wh = npz["roll_wh"].astype(np.float32)
    nbrs = npz["nbr_boxes"].astype(np.float32)
    has_nbr = npz["has_nbr"].astype(bool)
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
            roll_wh=(float(roll_wh[k, 0]), float(roll_wh[k, 1])),
            nbr_box=nbrs[k] if has_nbr[k] else None,
            img_wh=wh,
        )
    return feats


def build_training_arrays(cache_dir: Path, seq_names: list[str]) -> tuple[np.ndarray, ...]:
    feats_list, modals_list, gts_list, clean_list, img_wh_list = [], [], [], [], []
    for seq in sorted(seq_names):
        npz_path = cache_dir / f"{seq}.npz"
        npz = np.load(npz_path)
        frames = npz["frames"]
        modals = npz["modal_boxes"].astype(np.float32)
        nu_arr = npz["nu"].astype(np.float32)
        miou_arr = npz["miou"].astype(np.float32)
        wh = npz["img_wh"].astype(np.float32)
        feats = build_features_from_cache_npz(npz)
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
    train_seqs: list[str],
    out_ckpt: Path,
    curve_csv: Path,
    seed: int = 73,
    epochs: int = 16,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    splits = split_sequences()
    allowed = set(splits["train40"])
    if not set(train_seqs).issubset(allowed):
        raise RuntimeError(f"M3 training split leakage guard triggered: {set(train_seqs) - allowed}")

    feats, modals, gts, clean, img_wh = build_training_arrays(cache_dir, train_seqs)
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
        trainable_params=n_params,
        train_seqs_count=len(train_seqs),
        train_seqs=sorted(train_seqs),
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
