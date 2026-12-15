#!/usr/bin/env python3
"""S42 system baselines (anchors + DET/MK3/MK4/MK5), E/S/V training, causal block decoders, and counterfactual replay."""

from collections import Counter
import copy
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from s36_amodal import AmodalRefinerMLP, decode_delta_batch_np
from s36_engine import emit_arm_from_cache, write_mot_txt
from s36_st_idc import (
    STIDCNet,
    Tracklet,
    build_a2_tracklets_from_cache,
    link_tracklets_bounded,
    split_tracklets_on_severe_collision,
)
from s40_controls import apply_mix_np
from s42_common import (
    BLOCK_ARMS,
    CONTROL_POOL,
    S36_CACHE_DIR,
    S36_M3_CKPT,
    S36R2_STIDC_CKPT,
    STD_FLOOR,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LR,
    TRAIN_SEED,
    TRAIN_WD,
    seq_length_ini,
)
from s42_features_and_targets import (
    assign_block_hungarian,
    block_ranges,
    build_block_nodes,
    classify_pair_regime,
    compute_pair_targets,
    extract_pair_feature_vector,
    load_sequence_data,
    match_seq_to_gt,
    summarize_history_causal,
    summarize_node_causal,
)


def _rows_from_arrays(frames: np.ndarray, tids: np.ndarray, boxes_xyxy: np.ndarray, scores: np.ndarray) -> list[tuple]:
    rows = []
    for k in range(len(frames)):
        x1, y1, x2, y2 = map(float, boxes_xyxy[k])
        rows.append((int(frames[k]), int(tids[k]), x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), float(scores[k])))
    return rows


def load_s36_amodal_mlp() -> AmodalRefinerMLP:
    ckpt = torch.load(S36_M3_CKPT, map_location="cpu", weights_only=True)
    mlp = AmodalRefinerMLP()
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    return mlp


def load_s36r2_st_idc() -> STIDCNet:
    ckpt = torch.load(S36R2_STIDC_CKPT, map_location="cpu", weights_only=True)
    net = STIDCNet()
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net


def build_mix_tracklets_from_cache(cache_npz_path: Path, alpha: float, max_frame: int | None = None) -> tuple[list[Tracklet], tuple[int, int]]:
    """Mirror s36_st_idc.build_a2_tracklets_from_cache replacing pre-link boxes with MIX (all else identical)."""
    npz = np.load(cache_npz_path)
    frames = npz["frames"].astype(np.int32)
    mask = frames <= int(max_frame) if max_frame is not None else np.ones(len(frames), dtype=bool)
    frames = frames[mask]
    tids = npz["tids"].astype(np.int32)[mask]
    modals = npz["modal_boxes"].astype(np.float32)[mask]
    dets = npz["det_boxes"].astype(np.float32)[mask]
    has_det = npz["has_det"].astype(bool)[mask]
    scores = npz["scores"].astype(np.float32)[mask]
    nu = npz["nu"].astype(np.float32)[mask]
    ell = npz["ell"].astype(np.float32)[mask]
    miou = npz["miou"].astype(np.float32)[mask]
    ptrs = npz["obj_ptrs"].astype(np.float32)[mask]
    img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

    boxes = apply_mix_np(modals, dets, has_det, float(alpha), img_wh)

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


def run_system_arms(arms: list[str] | tuple[str, ...], seqs: list[str], alpha: float, pred_root: Path) -> dict:
    """Run requested system baseline arms on CPU and record counts, dropped overlaps, and latency."""
    need_m3_trs = any(a in ("K3", "K4", "K5") for a in arms)
    need_mix_trs = any(a in ("MK3", "MK4", "MK5") for a in arms)
    need_st_idc = any(a in ("K4", "K5", "MK4", "MK5") for a in arms)
    mlp_32 = load_s36_amodal_mlp() if (need_m3_trs or "M3" in arms) else None
    st_32 = load_s36r2_st_idc() if need_st_idc else None

    m3_tracklets = {}
    mix_tracklets = {}
    if need_m3_trs:
        for seq in seqs:
            m3_tracklets[seq], _ = build_a2_tracklets_from_cache(S36_CACHE_DIR / f"{seq}.npz", amodal_mlp=mlp_32)
    if need_mix_trs:
        for seq in seqs:
            mix_tracklets[seq], _ = build_mix_tracklets_from_cache(S36_CACHE_DIR / f"{seq}.npz", alpha=alpha)

    stats = {}
    for arm in arms:
        t0 = time.perf_counter()
        rows_total = 0
        input_rows_total = 0
        dropped_overlaps_total = 0
        links_total = 0
        splits_total = 0
        per_seq = {}
        for seq in seqs:
            cnpz = S36_CACHE_DIR / f"{seq}.npz"
            if arm == "M3":
                rows = emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(S36_M3_CKPT))
                inp_cnt = len(rows)
                links = 0
                splits = 0
            elif arm == "MIX":
                sd = load_sequence_data(seq, alpha=alpha, seq_len=seq_length_ini(seq))
                rows = _rows_from_arrays(sd["frames"], sd["tids"], sd["mix_boxes"], sd["scores"])
                inp_cnt = len(rows)
                links = 0
                splits = 0
            elif arm == "DET":
                sd = load_sequence_data(seq, alpha=1.0, seq_len=seq_length_ini(seq))
                rows = _rows_from_arrays(sd["frames"], sd["tids"], sd["mix_boxes"], sd["scores"])
                inp_cnt = len(rows)
                links = 0
                splits = 0
            elif arm in ("K3", "K4", "K5"):
                trs = m3_tracklets[seq]
                inp_cnt = sum(len(t.frames) for t in trs)
                if arm == "K3":
                    rows, d = link_tracklets_bounded(trs, mode="kinematic", threshold=0.35)
                    splits = 0
                elif arm == "K4":
                    rows, d = link_tracklets_bounded(trs, mode="st_idc", threshold=0.40, st_idc_model=st_32)
                    splits = 0
                else:
                    spl_trs, splits = split_tracklets_on_severe_collision(trs)
                    rows, d = link_tracklets_bounded(spl_trs, mode="st_idc", threshold=0.45, st_idc_model=st_32)
                links = int(d["links_committed"])
            elif arm in ("MK3", "MK4", "MK5"):
                trs = mix_tracklets[seq]
                inp_cnt = sum(len(t.frames) for t in trs)
                if arm == "MK3":
                    rows, d = link_tracklets_bounded(trs, mode="kinematic", threshold=0.35)
                    splits = 0
                elif arm == "MK4":
                    rows, d = link_tracklets_bounded(trs, mode="st_idc", threshold=0.40, st_idc_model=st_32)
                    splits = 0
                else:
                    spl_trs, splits = split_tracklets_on_severe_collision(trs)
                    rows, d = link_tracklets_bounded(spl_trs, mode="st_idc", threshold=0.45, st_idc_model=st_32)
                links = int(d["links_committed"])
            else:
                raise ValueError(f"Unknown system arm: {arm}")

            keys = [(r[0], r[1]) for r in rows]
            assert len(set(keys)) == len(keys), f"Duplicate (frame, tid) in {arm}/{seq}"
            write_mot_txt(rows, pred_root / arm / f"{seq}.txt")
            dropped = inp_cnt - len(rows)
            assert dropped >= 0
            rows_total += len(rows)
            input_rows_total += inp_cnt
            dropped_overlaps_total += dropped
            links_total += links
            splits_total += splits
            per_seq[seq] = {
                "input_rows": inp_cnt,
                "emitted_rows": len(rows),
                "dropped_overlaps": dropped,
                "links_committed": links,
                "splits_count": splits,
            }
        stats[arm] = {
            "arm": arm,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "input_rows_total": input_rows_total,
            "emitted_rows_total": rows_total,
            "dropped_overlaps_total": dropped_overlaps_total,
            "links_committed_total": links_total,
            "splits_count_total": splits_total,
            "per_sequence": per_seq,
        }
    return stats


def _update_gt_counts(counts: dict[int, int], matched_gt_slice: np.ndarray) -> None:
    for g in matched_gt_slice:
        gi = int(g)
        if gi >= 0:
            counts[gi] = counts.get(gi, 0) + 1


def build_train32_edge_dataset(train32: list[str], gt_npz_path: Path, alpha: float) -> dict:
    """Build train32 candidate edges on unedited teacher S0_tid prefixes with exact 24-dim features and U/h/y targets."""
    t0 = time.perf_counter()
    gt_npz = np.load(gt_npz_path)

    feats_list: list[np.ndarray] = []
    y_list: list[float] = []
    sign_list: list[float] = []
    u_over_h_list: list[float] = []
    u_list: list[float] = []
    h_list: list[float] = []
    missing_counts = {"endpoint_ptr_cos_zero": 0, "window_mean_ptr_cos_zero": 0, "hist_ptr_early_late_cos_zero": 0}
    regime_counts = Counter()
    seq_edge_counts = {}

    for seq in sorted(train32):
        slen = seq_length_ini(seq)
        sd = load_sequence_data(seq, alpha=alpha, seq_len=slen)
        matched_gt, g_prefix_by_end = match_seq_to_gt(
            sd,
            gt_npz[f"{seq}__frames"],
            gt_npz[f"{seq}__ids"],
            gt_npz[f"{seq}__boxes"],
        )

        # Unedited teacher prefixes grouped by original S0_tid
        teacher_hists: dict[int, dict] = {}
        hist_order: list[int] = []  # creation order = first seen S0_tid order
        cnt_seq = 0

        for b_start, b_end in block_ranges(slen):
            nodes = build_block_nodes(sd, b_start, b_end)
            if not nodes:
                continue
            g_prefix = g_prefix_by_end[b_end]

            # Active teacher histories sorted by creation index
            active_tids = [
                tid for tid in hist_order if 1 <= (b_start - teacher_hists[tid]["last_frame"]) <= 60
            ]
            if active_tids:
                hist_summaries = {tid: summarize_history_causal(sd, np.asarray(teacher_hists[tid]["rows"], dtype=np.int64)) for tid in active_tids}
                node_summaries = {s0_tid: summarize_node_causal(sd, idxs) for s0_tid, idxs in nodes}

                for s0_tid, idxs_b in nodes:
                    ns = node_summaries[s0_tid]
                    counts_b: dict[int, int] = {}
                    _update_gt_counts(counts_b, matched_gt[idxs_b])
                    b_len = len(idxs_b)

                    for h_tid in active_tids:
                        hs = hist_summaries[h_tid]
                        th = teacher_hists[h_tid]
                        fv = extract_pair_feature_vector(hs, ns, missing_counts)
                        tg = compute_pair_targets(th["counts"], len(th["rows"]), counts_b, b_len, g_prefix)
                        reg = classify_pair_regime(th["counts"], len(th["rows"]), counts_b, b_len, g_prefix)
                        regime_counts[reg] += 1

                        feats_list.append(fv)
                        y_list.append(tg["y"])
                        sign_list.append(tg["sign_U"])
                        u_over_h_list.append(tg["U_over_h"])
                        u_list.append(tg["U"])
                        h_list.append(tg["h"])
                        cnt_seq += 1

            # Update teacher histories strictly by original S0_tid grouping (independent of any model choice)
            for s0_tid, idxs_b in nodes:
                if s0_tid not in teacher_hists:
                    teacher_hists[s0_tid] = {"rows": [], "counts": {}, "last_frame": -1}
                    hist_order.append(s0_tid)
                th = teacher_hists[s0_tid]
                th["rows"].extend(idxs_b.tolist())
                th["last_frame"] = int(sd["frames"][idxs_b[-1]])
                _update_gt_counts(th["counts"], matched_gt[idxs_b])

        seq_edge_counts[seq] = cnt_seq

    x_raw = np.asarray(feats_list, dtype=np.float32)
    assert np.all(np.isfinite(x_raw)), "Non-finite training features detected!"
    y_arr = np.asarray(y_list, dtype=np.float32)
    s_arr = np.asarray(sign_list, dtype=np.float32)
    v_arr = np.asarray(u_over_h_list, dtype=np.float32)
    u_arr = np.asarray(u_list, dtype=np.float32)
    h_arr = np.asarray(h_list, dtype=np.float32)
    for arr_name, arr in (("y", y_arr), ("sign_U", s_arr), ("U_over_h", v_arr), ("U", u_arr), ("h", h_arr)):
        assert np.all(np.isfinite(arr)), f"Non-finite target {arr_name} detected!"

    mean64 = x_raw.mean(axis=0, dtype=np.float64)
    raw_std64 = x_raw.std(axis=0, ddof=0, dtype=np.float64)
    std64 = np.maximum(raw_std64, STD_FLOOR)
    x_norm = ((x_raw.astype(np.float64) - mean64) / std64).astype(np.float32)

    return {
        "x_raw": x_raw,
        "x_norm": x_norm,
        "y": y_arr,
        "sign_U": s_arr,
        "U_over_h": v_arr,
        "U": u_arr,
        "h": h_arr,
        "feat_mean": mean64,
        "feat_raw_std": raw_std64,
        "feat_std": std64,
        "n_edges": int(len(x_raw)),
        "missing_cosine_counts": missing_counts,
        "regime_counts": dict(regime_counts),
        "seq_edge_counts": seq_edge_counts,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def build_value_mlp() -> nn.Sequential:
    """Exact 3,713-parameter MLP: Linear(24,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,1)."""
    net = nn.Sequential(
        nn.Linear(24, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n_params == 3713, f"Expected 3713 trainable params, got {n_params}"
    return net


def train_esv_models(dataset: dict, models_dir: Path) -> dict:
    """Train E, S, V with identical init, identical epoch randperm(seed=73), AdamW, MSE, 12 epochs, last ckpt."""
    models_dir.mkdir(parents=True, exist_ok=True)
    x_t = torch.from_numpy(dataset["x_norm"])
    n_edges = int(dataset["n_edges"])

    torch.manual_seed(TRAIN_SEED)
    base_model = build_value_mlp()
    init_state = copy.deepcopy(base_model.state_dict())
    init_ckpt = models_dir / "shared_init.pt"
    torch.save({"state_dict": init_state, "seed": TRAIN_SEED, "trainable_params": 3713}, init_ckpt)

    constant_cols = [i for i, s in enumerate(dataset["feat_raw_std"]) if s < 1e-12]
    scaler_summary = {
        "n_edges": n_edges,
        "constant_input_columns": constant_cols,
        "active_input_columns_count": 24 - len(constant_cols),
        "feat_mean": [float(v) for v in dataset["feat_mean"]],
        "feat_raw_std": [float(v) for v in dataset["feat_raw_std"]],
        "feat_std": [float(v) for v in dataset["feat_std"]],
        "missing_cosine_counts": dataset["missing_cosine_counts"],
        "regime_counts": dataset["regime_counts"],
        "target_stats": {
            k: {
                "mean": float(np.mean(dataset[k])),
                "std": float(np.std(dataset[k])),
                "min": float(np.min(dataset[k])),
                "max": float(np.max(dataset[k])),
                "pos_frac": float(np.mean(dataset[k] > 0.0)),
                "zero_frac": float(np.mean(dataset[k] == 0.0)),
                "neg_frac": float(np.mean(dataset[k] < 0.0)),
            }
            for k in ("y", "sign_U", "U_over_h", "U", "h")
        },
    }
    np.savez_compressed(
        models_dir / "scaler_stats.npz",
        mean=dataset["feat_mean"].astype(np.float64),
        std=dataset["feat_std"].astype(np.float64),
    )

    fits_spec = [
        ("E", "y"),
        ("S", "sign_U"),
        ("V", "U_over_h"),
    ]
    fit_records = {}
    criterion = nn.MSELoss()
    batches_per_epoch = int(math.ceil(n_edges / TRAIN_BATCH_SIZE))
    total_updates = TRAIN_EPOCHS * batches_per_epoch
    total_exposures = TRAIN_EPOCHS * n_edges

    models_out = {}
    for fit_name, target_key in fits_spec:
        t0 = time.perf_counter()
        target_t = torch.from_numpy(dataset[target_key]).unsqueeze(1)
        model = build_value_mlp()
        model.load_state_dict(copy.deepcopy(init_state))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=TRAIN_LR,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=TRAIN_WD,
        )
        perm_gen = torch.Generator().manual_seed(TRAIN_SEED)
        curves = []
        updates_done = 0
        samples_exposed = 0
        nonzero_grad_params = set()

        for epoch in range(1, TRAIN_EPOCHS + 1):
            perm = torch.randperm(n_edges, generator=perm_gen)
            ep_loss_sum = 0.0
            grad_norms = []
            for start in range(0, n_edges, TRAIN_BATCH_SIZE):
                idx = perm[start : start + TRAIN_BATCH_SIZE]
                xb = x_t[idx]
                yb = target_t[idx]
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                assert torch.isfinite(loss), f"Non-finite loss in {fit_name} epoch {epoch}"
                loss.backward()
                sq_sum = 0.0
                for p_name, p in model.named_parameters():
                    if p.grad is not None:
                        assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {fit_name}/{p_name}"
                        gn = float(p.grad.detach().norm(2).item())
                        sq_sum += gn * gn
                        if gn > 0.0:
                            nonzero_grad_params.add(p_name)
                grad_norms.append(math.sqrt(sq_sum))
                optimizer.step()
                bsz = int(len(idx))
                ep_loss_sum += float(loss.item()) * bsz
                samples_exposed += bsz
                updates_done += 1

            w_sq = sum(float(p.detach().norm(2).item()) ** 2 for p in model.parameters())
            curves.append(
                {
                    "epoch": epoch,
                    "mse_loss": ep_loss_sum / float(n_edges),
                    "mean_grad_l2": float(np.mean(grad_norms)),
                    "max_grad_l2": float(np.max(grad_norms)),
                    "weight_l2_norm": math.sqrt(w_sq),
                    "updates_cumulative": updates_done,
                    "samples_exposed_cumulative": samples_exposed,
                }
            )

        assert updates_done == total_updates
        assert samples_exposed == total_exposures
        model.eval()
        active_grad_count = sum(p.numel() for n, p in model.named_parameters() if n in nonzero_grad_params)
        ckpt_path = models_dir / f"model_{fit_name}.pt"
        torch.save(
            {
                "fit_name": fit_name,
                "target_key": target_key,
                "state_dict": model.state_dict(),
                "seed": TRAIN_SEED,
                "epochs": TRAIN_EPOCHS,
                "updates": updates_done,
                "samples_exposed": samples_exposed,
                "trainable_params": 3713,
            },
            ckpt_path,
        )
        fit_records[fit_name] = {
            "fit_name": fit_name,
            "target_key": target_key,
            "nominal_trainable_params": 3713,
            "active_grad_params": int(active_grad_count),
            "constant_input_columns": constant_cols,
            "active_input_columns_count": 24 - len(constant_cols),
            "epochs": TRAIN_EPOCHS,
            "batch_size": TRAIN_BATCH_SIZE,
            "batches_per_epoch": batches_per_epoch,
            "optimizer_steps": updates_done,
            "samples_exposed": samples_exposed,
            "step1_epoch_mse": curves[0]["mse_loss"],
            "final_epoch_mse": curves[-1]["mse_loss"],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "ckpt_path": str(ckpt_path),
            "curve": curves,
        }
        models_out[fit_name] = model

    return {
        "scaler": scaler_summary,
        "fits": fit_records,
        "models": models_out,
        "init_ckpt": str(init_ckpt),
    }


def _score_matrix_for_arm(
    arm: str,
    hist_summaries: list[dict],
    node_summaries: list[dict],
    histories: list[dict],
    nodes: list[tuple[int, np.ndarray]],
    model_bundle: dict | None,
    matched_gt: np.ndarray | None = None,
    g_prefix: dict[int, int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute M x P score matrix for a fixed block state (used by rollout and counterfactual replay)."""
    M = len(nodes)
    P = len(histories)
    miss = {"endpoint_ptr_cos_zero": 0, "window_mean_ptr_cos_zero": 0, "hist_ptr_early_late_cos_zero": 0}
    if P == 0:
        return np.zeros((M, 0), dtype=np.float64), miss

    if arm == "NEW":
        return np.zeros((M, P), dtype=np.float64), miss
    if arm == "CONST":
        return np.ones((M, P), dtype=np.float64), miss
    if arm == "KEEP":
        sc = np.zeros((M, P), dtype=np.float64)
        for r, ns in enumerate(node_summaries):
            for c, hs in enumerate(hist_summaries):
                if hs["last_s0_tid"] == ns["s0_tid"]:
                    sc[r, c] = 1.0
        return sc, miss
    if arm == "ORACLE":
        assert matched_gt is not None and g_prefix is not None
        sc = np.zeros((M, P), dtype=np.float64)
        for r, (_tid_b, idxs_b) in enumerate(nodes):
            counts_b: dict[int, int] = {}
            _update_gt_counts(counts_b, matched_gt[idxs_b])
            b_len = len(idxs_b)
            for c, h in enumerate(histories):
                tg = compute_pair_targets(h["counts"], len(h["rows"]), counts_b, b_len, g_prefix)
                sc[r, c] = tg["U"]
        return sc, miss

    # Learned arms: EDGE (E), LENGTH (h*E), SIGN (h*S), VALUE (h*V)
    assert model_bundle is not None
    mean = model_bundle["feat_mean"]
    std = model_bundle["feat_std"]
    model_key = {"EDGE": "E", "LENGTH": "E", "SIGN": "S", "VALUE": "V"}[arm]
    model = model_bundle["models"][model_key]

    feat_rows = []
    h_vals = np.empty((M, P), dtype=np.float64)
    for r, ns in enumerate(node_summaries):
        b_len = ns["b"]
        for c, hs in enumerate(hist_summaries):
            fv = extract_pair_feature_vector(hs, ns, miss)
            feat_rows.append(fv)
            h_vals[r, c] = (2.0 * hs["a"] * b_len) / float(hs["a"] + b_len)

    x_raw = np.asarray(feat_rows, dtype=np.float64)
    x_norm = ((x_raw - mean[None, :]) / std[None, :]).astype(np.float32)
    with torch.inference_mode():
        raw_pred = model(torch.from_numpy(x_norm)).squeeze(1).numpy().astype(np.float64)
    pred_mat = raw_pred.reshape(M, P)
    if arm == "EDGE":
        return pred_mat, miss
    return pred_mat * h_vals, miss


def rollout_block_decoder(
    seq_data: dict,
    arm: str,
    model_bundle: dict | None = None,
    gt_match_data: tuple[np.ndarray, dict[int, dict[int, int]]] | None = None,
    collect_counterfactual: bool = False,
) -> dict:
    """Strictly causal block decoder rollout for a single sequence."""
    slen = seq_data["seq_len"]
    n_rows = len(seq_data["frames"])
    assigned_uids = np.full(n_rows, -1, dtype=np.int32)
    histories: list[dict] = []
    next_uid = 1

    matched_gt, g_prefix_by_end = gt_match_data if gt_match_data is not None else (None, None)

    decisions_by_block: dict[int, tuple[tuple[int, int], ...]] = {}
    all_real_scores: list[np.ndarray] = []
    pos_edges = 0
    total_edges = 0
    tie_events = 0
    actions_link = 0
    actions_new = 0
    miss_tot = {"endpoint_ptr_cos_zero": 0, "window_mean_ptr_cos_zero": 0, "hist_ptr_early_late_cos_zero": 0}
    counterfactual_blocks = []

    for b_start, b_end in block_ranges(slen):
        nodes = build_block_nodes(seq_data, b_start, b_end)
        if not nodes:
            continue
        active = [h for h in histories if 1 <= (b_start - h["last_frame"]) <= 60]
        hist_summaries = [summarize_history_causal(seq_data, np.asarray(h["rows"], dtype=np.int64)) for h in active]
        node_summaries = [summarize_node_causal(seq_data, idxs) for _tid_b, idxs in nodes]

        g_prefix = g_prefix_by_end[b_end] if g_prefix_by_end is not None else None
        score_mat, miss = _score_matrix_for_arm(
            arm=arm,
            hist_summaries=hist_summaries,
            node_summaries=node_summaries,
            histories=active,
            nodes=nodes,
            model_bundle=model_bundle,
            matched_gt=matched_gt,
            g_prefix=g_prefix,
        )
        for k, v in miss.items():
            miss_tot[k] += v

        M, P = score_mat.shape
        if P > 0 and M > 0:
            flat = score_mat.ravel()
            assert np.all(np.isfinite(flat)), f"Non-finite score matrix in {arm} block [{b_start},{b_end}]"
            all_real_scores.append(flat)
            pos_edges += int(np.sum(flat > 0.0))
            total_edges += int(flat.size)
            for r in range(M):
                pos_vals = score_mat[r][score_mat[r] > 0.0]
                if len(pos_vals) > 1:
                    svals = np.sort(pos_vals)
                    if np.any(np.diff(svals) <= 1e-12):
                        tie_events += 1

        matched_cols = assign_block_hungarian(score_mat)

        # Optional post-lock counterfactual audit at VALUE's pre-decision state
        if collect_counterfactual:
            assert arm == "VALUE" and matched_gt is not None and g_prefix is not None
            # Compute true U matrix (M x P) and regime labels for all candidate pairs + dummy
            u_true_mat = np.zeros((M, P), dtype=np.float64)
            edge_regimes = [[""] * P for _ in range(M)]
            node_counts_list: list[dict[int, int]] = []
            node_regimes: list[str] = []
            node_gts_list: list[set[int]] = []
            for r, (_tid_b, idxs_b) in enumerate(nodes):
                cb: dict[int, int] = {}
                _update_gt_counts(cb, matched_gt[idxs_b])
                node_counts_list.append(cb)
                node_regimes.append(classify_pair_regime(None, 0, cb, len(idxs_b), g_prefix))
                node_gts_list.append(set(cb.keys()))
                for c, h in enumerate(active):
                    tg = compute_pair_targets(h["counts"], len(h["rows"]), cb, len(idxs_b), g_prefix)
                    u_true_mat[r, c] = tg["U"]
                    edge_regimes[r][c] = classify_pair_regime(h["counts"], len(h["rows"]), cb, len(idxs_b), g_prefix)

            ctrl_assigns = {}
            for ctrl_arm in list(CONTROL_POOL) + ["VALUE", "ORACLE"]:
                if ctrl_arm == "VALUE":
                    ctrl_assigns["VALUE"] = list(matched_cols)
                else:
                    sc_c, _ = _score_matrix_for_arm(
                        arm=ctrl_arm,
                        hist_summaries=hist_summaries,
                        node_summaries=node_summaries,
                        histories=active,
                        nodes=nodes,
                        model_bundle=model_bundle,
                        matched_gt=matched_gt,
                        g_prefix=g_prefix,
                    )
                    ctrl_assigns[ctrl_arm] = assign_block_hungarian(sc_c)

            counterfactual_blocks.append(
                {
                    "seq": seq_data["seq"],
                    "block_start": b_start,
                    "block_end": b_end,
                    "node_s0_tids": [int(tid_b) for tid_b, _ in nodes],
                    "active_hist_uids": [int(h["uid"]) for h in active],
                    "active_hist_gts": [sorted(h["counts"].keys()) for h in active],
                    "node_gts": [sorted(gs) for gs in node_gts_list],
                    "u_true_mat": u_true_mat,
                    "edge_regimes": edge_regimes,
                    "node_regimes": node_regimes,
                    "assignments": ctrl_assigns,
                }
            )

        block_dec = []
        for r, (tid_b, idxs_b) in enumerate(nodes):
            c = matched_cols[r]
            if c < P:
                h = active[c]
                uid = int(h["uid"])
                h["rows"].extend(idxs_b.tolist())
                h["last_frame"] = int(seq_data["frames"][idxs_b[-1]])
                if matched_gt is not None:
                    _update_gt_counts(h["counts"], matched_gt[idxs_b])
                actions_link += 1
            else:
                uid = next_uid
                next_uid += 1
                counts_init: dict[int, int] = {}
                if matched_gt is not None:
                    _update_gt_counts(counts_init, matched_gt[idxs_b])
                histories.append(
                    {
                        "uid": uid,
                        "creation_idx": len(histories),
                        "rows": idxs_b.tolist(),
                        "last_frame": int(seq_data["frames"][idxs_b[-1]]),
                        "counts": counts_init,
                    }
                )
                actions_new += 1
            assigned_uids[idxs_b] = uid
            block_dec.append((int(tid_b), int(uid)))
        decisions_by_block[b_end] = tuple(block_dec)

    assert np.all(assigned_uids >= 1), f"Unassigned rows remain in {seq_data['seq']}/{arm}"
    mot_rows = _rows_from_arrays(seq_data["frames"], assigned_uids, seq_data["mix_boxes"], seq_data["scores"])
    # Verify exact row correspondence & unique (frame, uid) per frame
    keys_out = [(r[0], r[1]) for r in mot_rows]
    assert len(set(keys_out)) == len(mot_rows), f"Duplicate (frame, uid) emitted in {seq_data['seq']}/{arm}"

    if all_real_scores:
        cat_sc = np.concatenate(all_real_scores)
        score_stats = {
            "count": int(cat_sc.size),
            "positive_count": pos_edges,
            "positive_frac": float(pos_edges) / float(cat_sc.size),
            "mean": float(np.mean(cat_sc)),
            "std": float(np.std(cat_sc)),
            "min": float(np.min(cat_sc)),
            "q10": float(np.quantile(cat_sc, 0.10)),
            "q50": float(np.quantile(cat_sc, 0.50)),
            "q90": float(np.quantile(cat_sc, 0.90)),
            "max": float(np.max(cat_sc)),
        }
    else:
        score_stats = {"count": 0, "positive_count": 0, "positive_frac": 0.0}

    return {
        "rows": mot_rows,
        "assigned_uids": assigned_uids,
        "decisions_by_block": decisions_by_block,
        "score_stats": score_stats,
        "tie_events": tie_events,
        "actions_link": actions_link,
        "actions_new": actions_new,
        "missing_cosine_counts": miss_tot,
        "counterfactual_blocks": counterfactual_blocks,
    }


def verify_prefix_truncation_parity(seq: str, alpha: float, model_bundle: dict) -> dict:
    """Verify exact decision and trajectory parity at EVERY completed block end on `seq` for all 7 block arms."""
    t0 = time.perf_counter()
    slen = seq_length_ini(seq)
    sd_full = load_sequence_data(seq, alpha=alpha, seq_len=slen)
    b_ends = [b_end for _b_start, b_end in block_ranges(slen)]

    results = {}
    for arm in BLOCK_ARMS:
        full_out = rollout_block_decoder(sd_full, arm=arm, model_bundle=model_bundle)
        full_decs = full_out["decisions_by_block"]
        full_frames = sd_full["frames"]
        full_uids = full_out["assigned_uids"]

        checked_blocks = 0
        for b_end in b_ends:
            sd_trunc = load_sequence_data(seq, alpha=alpha, max_frame=b_end)
            tr_out = rollout_block_decoder(sd_trunc, arm=arm, model_bundle=model_bundle)
            for k, dec in tr_out["decisions_by_block"].items():
                assert full_decs[k] == dec, f"Decision mismatch {arm}/{seq} at block_end={b_end}, k={k}"
            mask = full_frames <= b_end
            assert np.array_equal(tr_out["assigned_uids"], full_uids[mask]), (
                f"UID mismatch {arm}/{seq} at block_end={b_end}"
            )
            checked_blocks += 1
        results[arm] = {"checked_blocks": checked_blocks, "passed": True}

    return {
        "seq": seq,
        "seq_len": slen,
        "total_completed_blocks": len(b_ends),
        "arms": results,
        "passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def run_counterfactual_diagnostics(
    dev8: list[str],
    dev_gt_npz: Path,
    alpha: float,
    model_bundle: dict,
    locked_value_dir: Path,
) -> dict:
    """Post-lock offline counterfactual comparison at VALUE's pre-decision states across all 8 dev sequences."""
    gt_npz = np.load(dev_gt_npz)
    comp_arms = list(CONTROL_POOL) + ["ORACLE"]
    strata = ("mixed", "incomplete", "pure")

    summary_by_ctrl = {
        c: {
            "blocks_total": 0,
            "blocks_identical": 0,
            "blocks_changed": 0,
            "nodes_total": 0,
            "nodes_same_action": 0,
            "nodes_both_link_diff_p": 0,
            "nodes_value_links_ctrl_new": 0,
            "nodes_ctrl_links_value_new": 0,
            "total_delta_U": 0.0,
            "by_stratum": {
                s: {"blocks_changed": 0, "pos_blocks": 0, "neg_blocks": 0, "zero_blocks": 0, "delta_U": 0.0}
                for s in strata
            },
            "cases_pos": [],
            "cases_neg": [],
            "cases_zero": [],
        }
        for c in comp_arms
    }

    priority = {"mixed": 3, "incomplete": 2, "pure": 1}

    for seq in dev8:
        slen = seq_length_ini(seq)
        sd = load_sequence_data(seq, alpha=alpha, seq_len=slen)
        gt_match = match_seq_to_gt(sd, gt_npz[f"{seq}__frames"], gt_npz[f"{seq}__ids"], gt_npz[f"{seq}__boxes"])
        out_val = rollout_block_decoder(sd, arm="VALUE", model_bundle=model_bundle, gt_match_data=gt_match, collect_counterfactual=True)

        # Verify exact identity against locked VALUE .txt predictions before summarizing diagnostics
        locked_lines = (locked_value_dir / f"{seq}.txt").read_text().splitlines()
        assert len(locked_lines) == len(out_val["rows"]), f"Locked VALUE row count mismatch on {seq}"
        for l_line, r in zip(locked_lines, out_val["rows"]):
            fr_s, id_s, *_ = l_line.split(",")
            assert int(fr_s) == r[0] and int(id_s) == r[1], f"Locked VALUE replay mismatch on {seq} frame {r[0]}"

        for blk in out_val["counterfactual_blocks"]:
            M = len(blk["node_s0_tids"])
            P = len(blk["active_hist_uids"])
            val_a = blk["assignments"]["VALUE"]
            u_mat = blk["u_true_mat"]

            for c_arm in comp_arms:
                c_a = blk["assignments"][c_arm]
                st = summary_by_ctrl[c_arm]
                st["blocks_total"] += 1
                st["nodes_total"] += M

                if val_a == c_a:
                    st["blocks_identical"] += 1
                    st["nodes_same_action"] += M
                    continue

                st["blocks_changed"] += 1
                block_delta_u = 0.0
                changed_regs = []
                changed_edges_desc = []
                min_s0_tid = None
                harmed_gts: set[int] = set()

                for r in range(M):
                    vr = val_a[r]
                    cr = c_a[r]
                    u_v = float(u_mat[r, vr]) if vr < P else 0.0
                    u_c = float(u_mat[r, cr]) if cr < P else 0.0
                    du = u_v - u_c
                    block_delta_u += du

                    if vr == cr:
                        st["nodes_same_action"] += 1
                    else:
                        s0_tid_r = blk["node_s0_tids"][r]
                        if min_s0_tid is None or s0_tid_r < min_s0_tid:
                            min_s0_tid = s0_tid_r
                        if vr < P and cr < P:
                            st["nodes_both_link_diff_p"] += 1
                        elif vr < P and cr >= P:
                            st["nodes_value_links_ctrl_new"] += 1
                        else:
                            st["nodes_ctrl_links_value_new"] += 1

                        if vr < P:
                            changed_regs.append(blk["edge_regimes"][r][vr])
                        else:
                            changed_regs.append(blk["node_regimes"][r])
                        if cr < P:
                            changed_regs.append(blk["edge_regimes"][r][cr])
                        else:
                            changed_regs.append(blk["node_regimes"][r])

                        v_lbl = f"uid:{blk['active_hist_uids'][vr]}" if vr < P else "NEW"
                        c_lbl = f"uid:{blk['active_hist_uids'][cr]}" if cr < P else "NEW"
                        # Track any GT IDs touched by changed decisions when delta_U < 0 or != 0
                        ng = blk["node_gts"][r]
                        vg = blk["active_hist_gts"][vr] if vr < P else []
                        cg = blk["active_hist_gts"][cr] if cr < P else []
                        harmed_gts.update(ng)
                        harmed_gts.update(vg)
                        harmed_gts.update(cg)
                        changed_edges_desc.append(
                            {
                                "s0_tid": s0_tid_r,
                                "value_action": v_lbl,
                                "ctrl_action": c_lbl,
                                "U_value": round(u_v, 6),
                                "U_ctrl": round(u_c, 6),
                                "delta_U": round(du, 6),
                                "node_gts": ng,
                                "value_hist_gts": vg,
                                "ctrl_hist_gts": cg,
                            }
                        )

                block_stratum = max(changed_regs, key=lambda s: priority[s])
                st["total_delta_U"] += block_delta_u
                bs = st["by_stratum"][block_stratum]
                bs["blocks_changed"] += 1
                bs["delta_U"] += block_delta_u
                if block_delta_u > 1e-12:
                    bs["pos_blocks"] += 1
                    bucket = "cases_pos"
                elif block_delta_u < -1e-12:
                    bs["neg_blocks"] += 1
                    bucket = "cases_neg"
                else:
                    bs["zero_blocks"] += 1
                    bucket = "cases_zero"

                case_obj = {
                    "locator": f"{seq}:[{blk['block_start']},{blk['block_end']}]:s0_{min_s0_tid}",
                    "seq": seq,
                    "block_start": blk["block_start"],
                    "block_end": blk["block_end"],
                    "min_changed_s0_tid": int(min_s0_tid),
                    "stratum": block_stratum,
                    "delta_U": float(block_delta_u),
                    "num_nodes": M,
                    "num_active_histories": P,
                    "involved_gt_ids": sorted(harmed_gts),
                    "changed_nodes": changed_edges_desc,
                }
                if len(st[bucket]) < 3:
                    st[bucket].append(case_obj)

    return summary_by_ctrl
