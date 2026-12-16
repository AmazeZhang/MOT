#!/usr/bin/env python3
"""S45 300-coeff quadratic weighted ridge regression (float64, 1 BLAS thread, zero gradient steps)."""

from __future__ import annotations

import numpy as np

from s45_common import sha256_bytes

_IU, _IV = np.triu_indices(23)


def _design_300(z: np.ndarray) -> np.ndarray:
    """Construct [1, z_0..z_22, z_u*z_v for 0<=u<=v<23] -> exact 300 columns."""
    n = len(z)
    if n == 0:
        return np.zeros((0, 300), dtype=np.float64)
    quad = z[:, _IU] * z[:, _IV]
    X = np.hstack([np.ones((n, 1), dtype=np.float64), z, quad])
    assert X.shape == (n, 300)
    return X


def _compute_fit_weights(terms_by_seq: dict[str, list[dict]], fit_seqs: list[str]) -> np.ndarray:
    """Normalize masses within each (video, side) to sum to 1 / (2 * N_fit_videos); fail INCONCLUSIVE if empty side."""
    n_v = len(fit_seqs)
    assert n_v > 0
    ws = []
    for seq in fit_seqs:
        tlist = terms_by_seq[seq]
        m_f = sum(float(t["mass"]) for t in tlist if t["side"] == "F")
        m_r = sum(float(t["mass"]) for t in tlist if t["side"] == "R")
        if m_f <= 0.0 or m_r <= 0.0:
            raise RuntimeError(f"INCONCLUSIVE: empty side in fit video {seq} (m_f={m_f}, m_r={m_r})")
        scale_f = 1.0 / (2.0 * float(n_v) * m_f)
        scale_r = 1.0 / (2.0 * float(n_v) * m_r)
        w_seq = np.array(
            [float(t["mass"]) * (scale_f if t["side"] == "F" else scale_r) for t in tlist],
            dtype=np.float64,
        )
        ws.append(w_seq)
    w = np.concatenate(ws)
    w /= float(np.sum(w))
    return w


def fit_s45_quadratic_ridge(
    feats_by_seq: dict[str, np.ndarray],
    terms_by_seq: dict[str, list[dict]],
    targets_y_by_seq: dict[str, np.ndarray],
    fit_seqs: list[str],
) -> dict:
    """Fit single shared 300-coeff quadratic weighted ridge model across both F and R terms."""
    X_raw = np.vstack([feats_by_seq[s] for s in fit_seqs]).astype(np.float64)
    y = np.concatenate([targets_y_by_seq[s] for s in fit_seqs]).astype(np.float64)
    w = _compute_fit_weights(terms_by_seq, fit_seqs)
    assert len(X_raw) == len(y) == len(w)

    mu = np.sum(X_raw * w[:, None], axis=0)
    var = np.sum(((X_raw - mu[None, :]) ** 2) * w[:, None], axis=0)
    sd = np.sqrt(np.maximum(var, 0.0))
    denom = np.maximum(sd, 1e-6)
    z = np.clip((X_raw - mu[None, :]) / denom[None, :], -5.0, 5.0)
    X = _design_300(z)

    Xw = X * w[:, None]
    G = Xw.T @ X
    A = G.copy()
    idx = np.arange(1, 300)
    A[idx, idx] += 0.001
    b = Xw.T @ y
    beta = np.linalg.solve(A, b)
    assert beta.shape == (300,) and np.isfinite(beta).all()

    train_pred = np.clip(X @ beta, 0.0, 1.0)
    train_wmse = float(np.sum(w * ((train_pred - y) ** 2)))
    rank = int(np.linalg.matrix_rank(X))
    eff_df = float(np.trace(np.linalg.solve(A, G)))

    return {
        "fit_seqs": list(fit_seqs),
        "n_samples": int(len(X_raw)),
        "exposures": int(len(X_raw)),
        "optimizer_steps": 0,
        "params_total": 300,
        "params_nonintercept": 299,
        "mu": mu,
        "sd": sd,
        "denom": denom,
        "beta": beta,
        "rank": rank,
        "effective_df": eff_df,
        "train_weighted_mse": train_wmse,
        "scaler_sha256": sha256_bytes(np.concatenate([mu, denom]).tobytes()),
        "beta_sha256": sha256_bytes(beta.tobytes()),
    }


def predict_s45_rewards(feats_23: np.ndarray, masses_M: np.ndarray, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return clipped y_hat in [0, 1] and estimated reward pred_r = M * y_hat."""
    if len(feats_23) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    z = np.clip((feats_23 - model["mu"][None, :]) / model["denom"][None, :], -5.0, 5.0)
    X = _design_300(z)
    y_hat = np.clip(X @ model["beta"], 0.0, 1.0)
    return y_hat, masses_M * y_hat


def eval_s45_heldout_loss(
    feats_by_seq: dict[str, np.ndarray],
    terms_by_seq: dict[str, list[dict]],
    targets_y_by_seq: dict[str, np.ndarray],
    held_seqs: list[str],
    model: dict,
) -> dict:
    X_raw = np.vstack([feats_by_seq[s] for s in held_seqs]).astype(np.float64)
    y = np.concatenate([targets_y_by_seq[s] for s in held_seqs]).astype(np.float64)
    w = _compute_fit_weights(terms_by_seq, held_seqs)
    masses = np.concatenate([np.array([t["mass"] for t in terms_by_seq[s]], dtype=np.float64) for s in held_seqs])
    y_hat, _ = predict_s45_rewards(X_raw, masses, model)
    return {
        "n_samples": int(len(X_raw)),
        "weighted_mse": float(np.sum(w * ((y_hat - y) ** 2))),
    }
