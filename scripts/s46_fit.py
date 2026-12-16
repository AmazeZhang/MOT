#!/usr/bin/env python3
"""S46 Stage C labeling from train32_gt.npz, 4-fold L-BFGS-B logistic probe fitting, and Gate C evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from s46_common import (
    ARM_ORDER,
    CHANNELS,
    DECOMP_COLS,
    G_COLS,
    PRODUCT_COLS,
    SHAM_COLS,
    Z_COLS,
    box_iou_matrix_f64,
    sham_sign,
)


def label_queries_from_gt(queries: list[dict[str, Any]], gt_npz: Any) -> list[dict[str, Any]]:
    """Assign labels 1 (a1 owner), 2 (a2 owner), 0 (other/unmatched) via framewise Hungarian IoU>=0.50."""
    # Group needed frames (s and t) per sequence
    needed_by_seq: dict[str, set[int]] = {}
    for q in queries:
        seq = q["seq"]
        st = needed_by_seq.setdefault(seq, set())
        st.add(int(q["s"]))
        st.add(int(q["t"]))

    # Framewise GT matching against ALL retained detections on that frame
    ret_map: dict[tuple[str, int], tuple[list[int], np.ndarray]] = {}
    for q in queries:
        seq = q["seq"]
        t_f, s_f = int(q["t"]), int(q["s"])
        if (seq, t_f) not in ret_map:
            ret_map[(seq, t_f)] = (q["ret_t_indices"], np.asarray(q["ret_t_boxes"], dtype=np.float64).reshape(-1, 4))
        if (seq, s_f) not in ret_map:
            ret_map[(seq, s_f)] = (q["ret_s_indices"], np.asarray(q["ret_s_boxes"], dtype=np.float64).reshape(-1, 4))

    matched_gt: dict[tuple[str, int], dict[int, int]] = {}
    for seq, frame_set in needed_by_seq.items():
        gt_frames = gt_npz[f"{seq}__frames"]
        gt_ids = gt_npz[f"{seq}__ids"]
        gt_boxes = gt_npz[f"{seq}__boxes"]  # Already xyxy float64 from s42_score_helper.py
        gt_by_f: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if len(gt_frames) > 0:
            for fr in np.unique(gt_frames):
                ifr = int(fr)
                if ifr not in frame_set:
                    continue
                m = gt_frames == fr
                g_ids = gt_ids[m].astype(np.int64)
                g_bxs = gt_boxes[m].astype(np.float64)
                ord_g = np.argsort(g_ids, kind="mergesort")
                gt_by_f[ifr] = (g_ids[ord_g], g_bxs[ord_g])

        for fr in sorted(frame_set):
            if fr not in gt_by_f or (seq, fr) not in ret_map:
                matched_gt[(seq, fr)] = {}
                continue
            det_ids, det_boxes = ret_map[(seq, fr)]
            det_ord = np.argsort(np.asarray(det_ids, dtype=np.int64), kind="mergesort")
            det_ids_s = [int(det_ids[idx]) for idx in det_ord]
            det_boxes_s = det_boxes[det_ord]
            g_ids_s, g_bxs_s = gt_by_f[fr]
            iou = box_iou_matrix_f64(det_boxes_s, g_bxs_s)
            ri, ci = np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
            if iou.size > 0:
                from scipy.optimize import linear_sum_assignment
                ri, ci = linear_sum_assignment(-iou)
            f_map: dict[int, int] = {}
            for r, c in zip(ri, ci):
                if float(iou[r, c]) >= 0.50:
                    f_map[det_ids_s[int(r)]] = int(g_ids_s[int(c)])
            matched_gt[(seq, fr)] = f_map

    labeled: list[dict[str, Any]] = []
    for q in queries:
        seq = q["seq"]
        t_f, s_f = int(q["t"]), int(q["s"])
        gt_d = matched_gt[(seq, t_f)].get(int(q["d_index"]))
        gt_a1 = matched_gt[(seq, s_f)].get(int(q["a1_index"]))
        gt_a2 = matched_gt[(seq, s_f)].get(int(q["a2_index"]))
        if gt_d is not None and gt_a1 is not None and gt_d == gt_a1:
            y = 1
        elif gt_d is not None and gt_a2 is not None and gt_d == gt_a2:
            y = 2
        else:
            y = 0
        d_unmatched = gt_d is None
        d_matched_outside = (gt_d is not None) and (y == 0)
        labeled.append(
            {
                "seq": seq,
                "seq_idx": int(q["seq_idx"]),
                "fold": int(q["fold"]),
                "t": t_f,
                "s": s_f,
                "r": int(q["r"]),
                "q_slot": int(q["q_slot"]),
                "d_index": int(q["d_index"]),
                "a1_index": int(q["a1_index"]),
                "a2_index": int(q["a2_index"]),
                "b1_index": int(q["b1_index"]),
                "b2_index": int(q["b2_index"]),
                "y": int(y),
                "gt_d": -1 if gt_d is None else int(gt_d),
                "gt_a1": -1 if gt_a1 is None else int(gt_a1),
                "gt_a2": -1 if gt_a2 is None else int(gt_a2),
                "d_gt_unmatched": bool(d_unmatched),
                "d_gt_matched_outside_pair": bool(d_matched_outside),
            }
        )
    return labeled


def build_feature_matrix(feature_rows: list[dict[str, float | int | str]], arm: str) -> tuple[np.ndarray, list[str]]:
    """Construct raw feature matrix X (float64) and column names for one probe arm."""
    assert arm in ARM_ORDER and arm != "PRIOR"
    g_names = list(G_COLS)
    single_chain_names = [c for c in Z_COLS if not c.startswith("z_grid_")]
    assert len(single_chain_names) == 18
    add_mrc_names = [c for c in DECOMP_COLS if not c.endswith("_I")]
    assert len(add_mrc_names) == 9
    full_i_names = [c for c in DECOMP_COLS if c.endswith("_I")]
    assert len(full_i_names) == 3

    if arm == "BASE":
        names = g_names
    elif arm == "DIRECT":
        names = g_names + single_chain_names
    elif arm == "ADD":
        names = g_names + single_chain_names + add_mrc_names
    elif arm == "PRODUCT":
        names = g_names + single_chain_names + add_mrc_names + list(PRODUCT_COLS)
    elif arm == "SHAM":
        names = g_names + single_chain_names + add_mrc_names + list(SHAM_COLS)
    elif arm == "FULL":
        names = g_names + single_chain_names + add_mrc_names + full_i_names
    else:
        raise ValueError(arm)

    expected_dim = {"BASE": 57, "DIRECT": 75, "ADD": 84, "PRODUCT": 87, "SHAM": 87, "FULL": 87}[arm]
    assert len(names) == expected_dim

    X = np.empty((len(feature_rows), len(names)), dtype=np.float64)
    for idx, r in enumerate(feature_rows):
        X[idx] = [float(r[c]) for c in names]
    assert np.all(np.isfinite(X))
    return X, names


def standardize_fold(
    X_train: np.ndarray, X_eval: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Subtract training mean and divide by population SD; zero entire column if SD < 1e-10."""
    mu = np.mean(X_train, axis=0, dtype=np.float64)
    sd = np.sqrt(np.mean((X_train - mu[None, :]) ** 2, axis=0, dtype=np.float64))
    low_var = [int(i) for i in range(X_train.shape[1]) if sd[i] < 1e-10]
    X_tr_s = np.zeros_like(X_train, dtype=np.float64)
    X_ev_s = np.zeros_like(X_eval, dtype=np.float64)
    keep = sd >= 1e-10
    X_tr_s[:, keep] = (X_train[:, keep] - mu[None, keep]) / sd[None, keep]
    X_ev_s[:, keep] = (X_eval[:, keep] - mu[None, keep]) / sd[None, keep]
    return X_tr_s, X_ev_s, mu, sd, low_var


def _multinomial_obj_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, reg_l2: float = 0.001) -> tuple[float, np.ndarray]:
    """3-class logistic regression with class-0 reference logit 0 and L2 on non-intercept weights only."""
    N, D = X.shape
    w1 = theta[:D]
    b1 = float(theta[D])
    w2 = theta[D + 1 : 2 * D + 1]
    b2 = float(theta[2 * D + 1])

    z1 = X @ w1 + b1
    z2 = X @ w2 + b2
    logits = np.column_stack([np.zeros(N, dtype=np.float64), z1, z2])
    lse = logsumexp(logits, axis=1, keepdims=True)
    log_p = logits - lse
    nll = float(-np.mean(log_p[np.arange(N), y]))
    reg = float(0.5 * reg_l2 * (np.sum(w1 * w1) + np.sum(w2 * w2)))
    obj = nll + reg

    probs = np.exp(log_p)
    e1 = probs[:, 1] - (y == 1).astype(np.float64)
    e2 = probs[:, 2] - (y == 2).astype(np.float64)
    gw1 = (X.T @ e1) / float(N) + reg_l2 * w1
    gb1 = np.array([float(np.mean(e1))], dtype=np.float64)
    gw2 = (X.T @ e2) / float(N) + reg_l2 * w2
    gb2 = np.array([float(np.mean(e2))], dtype=np.float64)
    grad = np.concatenate([gw1, gb1, gw2, gb2])
    return obj, grad


def predict_probs(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute (N, 3) softmax probabilities with class-0 logit 0."""
    N, D = X.shape
    w1 = theta[:D]
    b1 = float(theta[D])
    w2 = theta[D + 1 : 2 * D + 1]
    b2 = float(theta[2 * D + 1])
    logits = np.column_stack([np.zeros(N, dtype=np.float64), X @ w1 + b1, X @ w2 + b2])
    lse = logsumexp(logits, axis=1, keepdims=True)
    return np.exp(logits - lse)


def log_loss_rows(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-300, 1.0)
    return -np.log(p_true)


def fit_single_fold_lbfgs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    reg_l2: float = 0.001,
) -> dict[str, Any]:
    """Standardize on train fold, optimize exact deterministic float64 L-BFGS-B from zero init."""
    X_tr_s, X_ev_s, mu, sd, low_var_cols = standardize_fold(X_train, X_eval)
    D = X_tr_s.shape[1]
    rank = int(np.linalg.matrix_rank(X_tr_s))
    theta0 = np.zeros(2 * (D + 1), dtype=np.float64)

    curve: list[dict[str, float | int]] = []
    f0, g0 = _multinomial_obj_grad(theta0, X_tr_s, y_train, reg_l2=reg_l2)
    curve.append({"iter": 0, "objective": float(f0), "grad_inf_norm": float(np.max(np.abs(g0)))})

    iter_counter = [0]

    def cb(xk: np.ndarray) -> None:
        iter_counter[0] += 1
        fk, gk = _multinomial_obj_grad(xk, X_tr_s, y_train, reg_l2=reg_l2)
        curve.append({"iter": int(iter_counter[0]), "objective": float(fk), "grad_inf_norm": float(np.max(np.abs(gk)))})

    res = minimize(
        lambda th: _multinomial_obj_grad(th, X_tr_s, y_train, reg_l2=reg_l2),
        theta0,
        method="L-BFGS-B",
        jac=True,
        callback=cb,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
    )
    final_obj, final_grad = _multinomial_obj_grad(res.x, X_tr_s, y_train, reg_l2=reg_l2)
    grad_inf = float(np.max(np.abs(final_grad)))
    if (not bool(res.success)) or grad_inf > 1e-5:
        raise RuntimeError(
            f"L-BFGS-B convergence gate failed: success={res.success} status={res.status} msg={res.message} grad_inf={grad_inf}"
        )

    p_tr = predict_probs(res.x, X_tr_s)
    p_ev = predict_probs(res.x, X_ev_s)
    w1 = res.x[:D].tolist()
    b1 = float(res.x[D])
    w2 = res.x[D + 1 : 2 * D + 1].tolist()
    b2 = float(res.x[2 * D + 1])

    return {
        "n_train": int(len(y_train)),
        "n_eval": int(len(X_ev_s)),
        "nominal_dim": int(D),
        "design_matrix_rank": rank,
        "effective_nonzero_sd_cols": int(D - len(low_var_cols)),
        "zero_var_col_indices": low_var_cols,
        "train_mean": mu.tolist(),
        "train_pop_sd": sd.tolist(),
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "nfev": int(res.nfev),
        "nit": int(res.nit),
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "final_objective": float(final_obj),
        "final_train_nll": float(np.mean(log_loss_rows(p_tr, y_train))),
        "final_grad_inf_norm": grad_inf,
        "curve": curve,
        "eval_probs": p_ev,
    }


def run_stage_c_fixtures() -> dict[str, Any]:
    """Verify constant-feature zeroing, train/eval standardization isolation, analytical gradient, and SHAM hash sign."""
    rng = np.random.default_rng(73)
    X_tr = rng.normal(size=(40, 4))
    X_tr[:, 2] = 5.0  # constant column on train ONLY
    X_ev = rng.normal(size=(15, 4))
    X_ev[:, 2] = 999.0  # different value on held-out -> still must be zeroed!
    X_trs, X_evs, mu, sd, low_v = standardize_fold(X_tr, X_ev)
    assert low_v == [2] and np.all(X_trs[:, 2] == 0.0) and np.all(X_evs[:, 2] == 0.0)
    # Changing X_ev must NOT change mu/sd or X_trs
    X_ev2 = X_ev * 10.0 + 50.0
    X_trs2, _, mu2, sd2, _ = standardize_fold(X_tr, X_ev2)
    assert np.allclose(mu, mu2, atol=0.0) and np.allclose(sd, sd2, atol=0.0) and np.allclose(X_trs, X_trs2, atol=0.0)

    # Finite-diff gradient check on exact objective
    y_t = rng.integers(0, 3, size=40, dtype=np.int64)
    th = rng.normal(scale=0.3, size=2 * (4 + 1))
    _, g_ana = _multinomial_obj_grad(th, X_trs, y_t, reg_l2=0.001)
    eps = 1e-7
    max_g_err = 0.0
    for k in range(len(th)):
        tp, tm = th.copy(), th.copy()
        tp[k] += eps
        tm[k] -= eps
        fp, _ = _multinomial_obj_grad(tp, X_trs, y_t, reg_l2=0.001)
        fm, _ = _multinomial_obj_grad(tm, X_trs, y_t, reg_l2=0.001)
        max_g_err = max(max_g_err, abs(g_ana[k] - (fp - fm) / (2.0 * eps)))
    assert max_g_err <= 1e-8

    # Sham sign sanity
    s_set = {sham_sign("dancetrack0001", 31, i) for i in range(16)}
    assert s_set <= {-1, 1}
    return {
        "passed": True,
        "max_grad_fd_err": float(max_g_err),
        "constant_col_and_fold_isolation_verified": True,
    }
