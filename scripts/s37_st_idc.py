#!/usr/bin/env python3
"""S37 ST-IDC trainer & bounded-lookahead linker supporting both DanceTrack (1-based IDs) and SportsMOT (0-based IDs)."""

import csv
import json
from pathlib import Path
import random

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from s36_st_idc import (
    ENDPOINT_LEN,
    STIDCNet,
    Tracklet,
    W_LOOKAHEAD,
    _assemble_window_tensors,
    _box_iou_np,
    _compute_pair_bridge,
    _encode_endpoint_tokens,
    _endpoint_kinematics,
    _focal_bce_with_logits,
    _is_candidate_plausible,
    _window_infonce_loss,
    split_tracklets_on_severe_collision,
)
from s37_amodal import AmodalRefinerMLP, build_amodal_feature, decode_delta_batch_np
from s37_common import DANCE_ROOT, now, split_sequences, worker_device, write


def build_a2_tracklets_from_cache(
    cache_npz_path: Path,
    amodal_mlp: AmodalRefinerMLP | None = None,
    max_frame: int | None = None,
) -> tuple[list[Tracklet], tuple[int, int]]:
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
        idxs = idxs[np.argsort(frames[idxs])]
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


def _load_gt_with_ids_shifted(gt_train_root: Path, seq: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Load GT boxes with IDs shifted by +1 so 0-based SportsMOT IDs are strictly positive."""
    gt_path = gt_train_root / seq / "gt/gt.txt"
    by_frame: dict[int, tuple[list[int], list[list[float]]]] = {}
    with gt_path.open("r") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 6:
                continue
            fr = int(parts[0])
            gid = int(parts[1])
            if gid < 0:
                continue
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 1.0 or h <= 1.0:
                continue
            if fr not in by_frame:
                by_frame[fr] = ([], [])
            by_frame[fr][0].append(gid + 1)
            by_frame[fr][1].append([x, y, x + w, y + h])
    return {
        fr: (np.asarray(gids, dtype=np.int32), np.asarray(boxes, dtype=np.float32))
        for fr, (gids, boxes) in by_frame.items()
    }


def _extract_windows_from_seq(
    gt_train_root: Path,
    seq: str,
    tracklets: list[Tracklet],
    rng: random.Random,
) -> list[dict]:
    gt_by_fr = _load_gt_with_ids_shifted(gt_train_root, seq)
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

    syn_items = []
    for sub, gid in pure_pieces:
        n = len(sub.frames)
        for _ in range(2):
            gap = rng.randint(1, 55)
            max_cut = n - gap - 5
            if max_cut < 6:
                continue
            c = rng.randint(5, max_cut)
            nu_l = sub.nu[:c].copy()
            miou_l = sub.miou[:c].copy()
            nu_l[-1] = min(float(nu_l[-1]), rng.uniform(0.35, 0.70))
            miou_l[-1] = max(float(miou_l[-1]), rng.uniform(0.20, 0.45))
            nu_r = sub.nu[c + gap :].copy()
            miou_r = sub.miou[c + gap :].copy()
            nu_r[0] = min(float(nu_r[0]), rng.uniform(0.35, 0.70))
            miou_r[0] = max(float(miou_r[0]), rng.uniform(0.20, 0.45))

            left = Tracklet(
                tid=next_syn_tid, frames=sub.frames[:c], boxes=sub.boxes[:c], scores=sub.scores[:c],
                nu=nu_l, ell=sub.ell[:c], miou=miou_l, obj_ptrs=sub.obj_ptrs[:c], img_wh=sub.img_wh,
            )
            right = Tracklet(
                tid=next_syn_tid + 1, frames=sub.frames[c + gap :], boxes=sub.boxes[c + gap :], scores=sub.scores[c + gap :],
                nu=nu_r, ell=sub.ell[c + gap :], miou=miou_r, obj_ptrs=sub.obj_ptrs[c + gap :], img_wh=sub.img_wh,
            )
            next_syn_tid += 2
            syn_items.append((left, gid, gid))
            syn_items.append((right, gid, gid))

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
                pos_e = [e for e in edges_raw if e[4] > 0.5]
                neg_e = sorted([e for e in edges_raw if e[4] < 0.5], key=lambda x: x[3])[: max(16, 96 - len(pos_e))]
                edges_raw = pos_e + neg_e
            windows.append(_assemble_window_tensors(edges_raw, ends, heads, t_toks, h_toks, pool=pool))
    return windows


def train_st_idc_model_s37(
    cache_dir: Path,
    gt_train_root: Path,
    amodal_ckpt: Path,
    train_seqs: list[str],
    out_ckpt: Path,
    curve_csv: Path,
    seed: int = 73,
    epochs: int = 24,
    lr: float = 8e-4,
    device: str = "cpu",
) -> dict:
    a_ckpt = torch.load(amodal_ckpt, map_location="cpu", weights_only=True)
    mlp = AmodalRefinerMLP()
    mlp.load_state_dict(a_ckpt["state_dict"])
    mlp.eval()

    rng = random.Random(seed)
    all_windows = []
    for seq in sorted(train_seqs):
        tracklets, _ = build_a2_tracklets_from_cache(cache_dir / f"{seq}.npz", amodal_mlp=mlp)
        all_windows.extend(_extract_windows_from_seq(gt_train_root, seq, tracklets, rng))

    if len(all_windows) < 20:
        raise RuntimeError(f"Too few ST-IDC training windows ({len(all_windows)}) across {len(train_seqs)} seqs")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device)
    model = STIDCNet().to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not (250000 <= n_params <= 700000):
        raise RuntimeError(f"ST-IDC param count {n_params} outside [250K, 700K]")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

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
                w["head_tok"], w["head_mask"], w["head_ptr"], w["bridge"],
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
            epoch=ep, lr=float(opt.param_groups[0]["lr"]),
            loss=sum_loss / nw, focal_bce=sum_bce / nw, infonce=sum_nce / nw,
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
        at=now(), seed=seed, trainable_params=n_params, train_seqs_count=len(train_seqs),
        window_count=len(dev_windows), edge_count=tot_edges, positive_edges=tot_pos,
        ep1_loss=curve_rows[0]["loss"], final_loss=curve_rows[-1]["loss"],
        ep1_focal_bce=curve_rows[0]["focal_bce"], final_focal_bce=curve_rows[-1]["focal_bce"],
        ckpt_path=str(out_ckpt), curve_csv=str(curve_csv),
    )
    write(out_ckpt.with_suffix(".json"), summary)
    return summary


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--gt-root", default=str(DANCE_ROOT / "train"))
    p.add_argument("--amodal-ckpt", required=True)
    p.add_argument("--train-split", required=True)
    p.add_argument("--out-ckpt", required=True)
    p.add_argument("--curve-csv", required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()

    dev = worker_device(args.physical_gpu)
    splits = split_sequences()
    if args.train_split in splits:
        seqs = splits[args.train_split]
    else:
        seqs = [s.strip() for s in args.train_split.split(",") if s.strip()]
    summary = train_st_idc_model_s37(
        cache_dir=Path(args.cache_dir),
        gt_train_root=Path(args.gt_root),
        amodal_ckpt=Path(args.amodal_ckpt),
        train_seqs=seqs,
        out_ckpt=Path(args.out_ckpt),
        curve_csv=Path(args.curve_csv),
        seed=args.seed,
        epochs=args.epochs,
        device=str(dev),
    )
    print("S37 ST-IDC TRAIN COMPLETE:", json.dumps(summary, indent=2))


def link_tracklets_bounded(
    tracklets: list[Tracklet],
    mode: str,
    threshold: float,
    st_idc_model: STIDCNet | None = None,
    device: torch.device = torch.device("cpu"),
    window_lookahead: int = W_LOOKAHEAD,
) -> tuple[list[tuple], dict]:
    """Bounded sliding-window linking with same-batch cycle prevention."""
    assert window_lookahead <= W_LOOKAHEAD, f"Lookahead violation: {window_lookahead} > {W_LOOKAHEAD}"
    if not tracklets:
        return [], {"links_committed": 0, "max_lookahead_verified": 0, "candidates_scored": 0}

    if mode != "kinematic" and st_idc_model is None:
        raise ValueError("st_idc_model required for ST-IDC mode")

    trs = sorted(tracklets, key=lambda x: (x.t_start, x.tid))
    max_frame_all = max(tr.t_end for tr in trs)

    used_tails: set[int] = set()
    used_heads: set[int] = set()
    parent_of: dict[int, int] = {}
    max_lookahead_seen = 0
    links_committed = 0
    candidates_scored = 0
    committed_pairs = []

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
    obs_by_frame: dict[int, list[tuple[int, np.ndarray, float]]] = {}
    for idx, tr in enumerate(trs):
        for k, fr in enumerate(tr.frames):
            obs_by_frame.setdefault(int(fr), []).append((idx, tr.boxes[k], float(tr.scores[k])))

    tail_kin_cache: dict[int, tuple] = {}
    tail_tok_cache: dict[int, tuple] = {}

    for cur_t in range(1, max_frame_all + window_lookahead + 1):
        t_emit = cur_t - window_lookahead
        expiring_tails = [idx for idx in tails_by_end.get(t_emit, []) if idx not in used_tails] if t_emit >= 1 else []
        expiring_heads = [idx for idx in heads_by_start.get(t_emit, []) if idx not in used_heads] if t_emit >= 1 else []

        if expiring_tails or expiring_heads:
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
                    matches = sorted(
                        [(float(prob_mat[r, c]), r, c) for r, c in zip(ri, ci) if cost[r, c] < 1e5],
                        key=lambda x: -x[0],
                    )
                    for p_val, r, c in matches:
                        ii, jj = win_tails[r], win_heads[c]
                        if (ii in exp_t_set) or (jj in exp_h_set):
                            if resolve_root(ii) == resolve_root(jj):
                                continue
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

        if t_emit >= 1:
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


if __name__ == "__main__":
    main()
