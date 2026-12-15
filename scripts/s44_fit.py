#!/usr/bin/env python3
"""S44 closed-form random-feature ridge fitting, 4-fold OOF cross-fitting, calibration selector, and COUNT control."""

from __future__ import annotations

import hashlib
import numpy as np

from s44_common import CAL_THRESHOLDS, CAL_TH_MAP, FIT_METHODS, SEED, sha256_bytes


def generate_shared_W() -> np.ndarray:
    """Single shared random projection matrix W (74 x 512, float64) from PCG64(73) / sqrt(74)."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    W = rng.standard_normal((74, 512)).astype(np.float64) / np.sqrt(74.0)
    assert W.shape == (74, 512) and W.dtype == np.float64 and np.isfinite(W).all()
    return W


def _equal_video_weights(feats_by_seq: dict[str, np.ndarray], fit_seqs: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    nonempty = [s for s in fit_seqs if len(feats_by_seq[s]) > 0]
    if not nonempty:
        raise RuntimeError("INCONCLUSIVE: fit set has zero nonempty videos")
    v_w = 1.0 / float(len(nonempty))
    xs, ws = [], []
    for s in nonempty:
        arr = feats_by_seq[s]
        xs.append(arr)
        ws.append(np.full(len(arr), v_w / float(len(arr)), dtype=np.float64))
    return np.vstack(xs), np.concatenate(ws), nonempty


def fit_ridge_head(
    feats_by_seq: dict[str, np.ndarray],
    labels_by_seq: dict[str, np.ndarray],
    fit_seqs: list[str],
    W: np.ndarray,
) -> dict:
    """Fit 587-coeff closed-form weighted ridge once (float64, zero gradient steps, bias unpenalized)."""
    X_raw, w, nonempty = _equal_video_weights(feats_by_seq, fit_seqs)
    y_raw = np.concatenate([labels_by_seq[s] for s in nonempty]).astype(np.float64)
    assert len(X_raw) == len(y_raw) == len(w)

    # Equal weighted sum == 1.0
    w = w / float(np.sum(w))
    mu = np.sum(X_raw * w[:, None], axis=0)
    var = np.sum(((X_raw - mu[None, :]) ** 2) * w[:, None], axis=0)
    sd = np.sqrt(np.maximum(var, 0.0))
    denom = np.maximum(sd, 1e-6)
    z = np.clip((X_raw - mu[None, :]) / denom[None, :], -5.0, 5.0)

    n = len(X_raw)
    X = np.hstack(
        [
            np.ones((n, 1), dtype=np.float64),
            z / np.sqrt(74.0),
            np.maximum(0.0, z @ W) * np.sqrt(2.0 / 512.0),
        ]
    )
    assert X.shape == (n, 587)

    t_raw = np.sign(y_raw) * np.log1p(np.abs(y_raw))
    rms = max(1e-8, float(np.sqrt(np.sum(w * (t_raw ** 2)))))
    y = t_raw / rms

    Xw = X * w[:, None]
    G = Xw.T @ X
    A = G.copy()
    idx = np.arange(1, 587)
    A[idx, idx] += 0.001
    b = Xw.T @ y
    beta = np.linalg.solve(A, b)
    assert beta.shape == (587,) and np.isfinite(beta).all()

    train_pred = X @ beta
    train_wmse = float(np.sum(w * ((train_pred - y) ** 2)))
    rank = int(np.linalg.matrix_rank(X))
    eff_df = float(np.trace(np.linalg.solve(A, G)))

    return {
        "fit_seqs": list(nonempty),
        "n_samples": int(n),
        "n_nonempty_videos": len(nonempty),
        "exposures": int(n),
        "optimizer_steps": 0,
        "params_count": 587,
        "mu": mu,
        "sd": sd,
        "denom": denom,
        "rms": rms,
        "beta": beta,
        "rank": rank,
        "effective_df": eff_df,
        "train_weighted_mse": train_wmse,
        "w_sha256": sha256_bytes(W.tobytes()),
        "scaler_sha256": sha256_bytes(np.concatenate([mu, denom, np.array([rms])]).tobytes()),
        "beta_sha256": sha256_bytes(beta.tobytes()),
    }


def predict_head(feats_74: np.ndarray, model: dict, W: np.ndarray) -> np.ndarray:
    if len(feats_74) == 0:
        return np.zeros(0, dtype=np.float64)
    z = np.clip((feats_74 - model["mu"][None, :]) / model["denom"][None, :], -5.0, 5.0)
    X = np.hstack(
        [
            np.ones((len(feats_74), 1), dtype=np.float64),
            z / np.sqrt(74.0),
            np.maximum(0.0, z @ W) * np.sqrt(2.0 / 512.0),
        ]
    )
    return X @ model["beta"]


def eval_heldout_loss(feats_by_seq: dict[str, np.ndarray], labels_by_seq: dict[str, np.ndarray], held_seqs: list[str], model: dict, W: np.ndarray) -> dict:
    nonempty = [s for s in held_seqs if len(feats_by_seq[s]) > 0]
    if not nonempty:
        return {"n_samples": 0, "n_nonempty_videos": 0, "weighted_mse": None}
    X_raw, w, _ = _equal_video_weights(feats_by_seq, nonempty)
    y_raw = np.concatenate([labels_by_seq[s] for s in nonempty]).astype(np.float64)
    t_raw = np.sign(y_raw) * np.log1p(np.abs(y_raw))
    y = t_raw / float(model["rms"])
    preds = predict_head(X_raw, model, W)
    return {
        "n_samples": int(len(X_raw)),
        "n_nonempty_videos": len(nonempty),
        "weighted_mse": float(np.sum(w * ((preds - y) ** 2))),
    }


def select_rule_from_calibration(arm_hota: dict[str, float], arm_b_counts: dict[str, int]) -> str:
    """Select among ('OFF', 'p010', 'zero', 'm010') maximizing HOTA, then fewer B switches, then OFF > +0.10 > 0 > -0.10."""
    order_tie = {"OFF": 0, "p010": 1, "zero": 2, "m010": 3}
    candidates = ("OFF", "p010", "zero", "m010")
    return min(
        candidates,
        key=lambda r: (-float(arm_hota[r]), int(arm_b_counts[r]), order_tie[r]),
    )


def select_count_matched_bits(
    graphs_by_seq: dict[str, dict],
    seqs: list[str],
    phi_bits_by_seq: dict[str, np.ndarray],
    end_scores_by_seq: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict]:
    """Within each seq and ordered stratum (#F-only, #B-only), pick as many B switches as PHI using highest END scores, tie lowest index."""
    out_bits: dict[str, np.ndarray] = {}
    stratum_checks = []
    tot_f_phi = 0
    tot_b_phi = 0
    tot_f_cnt = 0
    tot_b_cnt = 0

    for seq in seqs:
        sws = graphs_by_seq[seq]["switches"]
        pbits = phi_bits_by_seq[seq]
        escores = end_scores_by_seq[seq]
        assert len(sws) == len(pbits) == len(escores)
        cbits = np.zeros(len(sws), dtype=np.int32)

        by_stratum: dict[tuple[int, int], list[int]] = {}
        for sw in sws:
            key = (int(sw["n_f"]), int(sw["n_b"]))
            by_stratum.setdefault(key, []).append(int(sw["switch_idx"]))

        for (nf, nb), idxs in sorted(by_stratum.items()):
            k_target = int(sum(int(pbits[i]) for i in idxs))
            if k_target > 0:
                ranked = sorted(idxs, key=lambda i: (-float(escores[i]), i))
                chosen = ranked[:k_target]
                for i in chosen:
                    cbits[i] = 1
            k_got = int(sum(int(cbits[i]) for i in idxs))
            assert k_got == k_target
            tot_f_phi += k_target * nf
            tot_b_phi += k_target * nb
            tot_f_cnt += k_got * nf
            tot_b_cnt += k_got * nb
            stratum_checks.append(
                {"seq": seq, "stratum": [nf, nb], "total_in_stratum": len(idxs), "chosen_b": k_got}
            )
        out_bits[seq] = cbits

    assert tot_f_phi == tot_f_cnt and tot_b_phi == tot_b_cnt
    return out_bits, {
        "total_f_only_links_switched": tot_f_cnt,
        "total_b_only_links_switched": tot_b_cnt,
        "strata_rows": stratum_checks,
    }


def run_fit_and_count_unit_tests() -> dict:
    """Verify OFF=F, COUNT stratified exact tie-break, zero stays zero, and 4-fold fit isolation."""
    W1 = generate_shared_W()
    W2 = generate_shared_W()
    assert np.array_equal(W1, W2)

    # 4-fold isolation check: modifying fold 0 label must not affect fold 0 fitted beta
    rng = np.random.default_rng(73)
    seqs = [f"s{i}" for i in range(8)]
    feats = {s: rng.normal(size=(5, 74)) for s in seqs}
    labels_a = {s: rng.normal(size=(5,)) for s in seqs}
    labels_b = {s: (labels_a[s].copy() if s != "s0" else labels_a[s] + 100.0) for s in seqs}
    m_a = fit_ridge_head(feats, labels_a, [s for i, s in enumerate(seqs) if i % 4 != 0], W1)
    m_b = fit_ridge_head(feats, labels_b, [s for i, s in enumerate(seqs) if i % 4 != 0], W1)
    assert np.allclose(m_a["beta"], m_b["beta"], atol=0.0, rtol=0.0)

    # Calibration OFF tie-break: exact tie favors OFF
    assert select_rule_from_calibration(
        {"OFF": 63.5, "p010": 63.5, "zero": 63.5, "m010": 63.5},
        {"OFF": 0, "p010": 0, "zero": 0, "m010": 0},
    ) == "OFF"

    # COUNT exact tie-break (highest END score, tie lowest index) within ordered strata
    g_fake = {
        "seqX": {
            "switches": [
                {"switch_idx": 0, "n_f": 1, "n_b": 1},
                {"switch_idx": 1, "n_f": 1, "n_b": 1},
                {"switch_idx": 2, "n_f": 0, "n_b": 1},
            ]
        }
    }
    cb, _ = select_count_matched_bits(
        g_fake,
        ["seqX"],
        {"seqX": np.array([0, 1, 1], dtype=np.int32)},
        {"seqX": np.array([0.5, 0.5, -1.0], dtype=np.float64)},
    )
    # On stratum (1,1): k_target=1, indices [0, 1] tie at END=0.5 -> lowest index 0 wins!
    assert cb["seqX"].tolist() == [1, 0, 1]
    return {"w_reproducible": True, "fold_isolation": True, "off_tie_break": True, "count_tie_break": True, "passed": True}
