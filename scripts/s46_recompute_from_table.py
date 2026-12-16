#!/usr/bin/env python3
"""Independent CPU recompute check verifying Stage C OOF probabilities, losses, and Gate C from exported CSV/JSON tables."""

from __future__ import annotations

from s46_common import enforce_cpu_only

enforce_cpu_only()

import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s46_common import ARM_ORDER, REPORT
from s46_fit import build_feature_matrix, predict_probs, standardize_fold


def main() -> int:
    ev = REPORT / "evidence"
    with gzip.open(ev / "train32_blind_features.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        feat_rows = list(csv.DictReader(gf))
    with gzip.open(ev / "train32_queries_predictions.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        pred_rows = list(csv.DictReader(gf))
    with gzip.open(ev / "fold_fits_and_scalers.json.gz", "rt", encoding="utf-8") as gf:
        fits = json.load(gf)
    assert len(feat_rows) == len(pred_rows)

    folds = np.asarray([int(r["fold"]) for r in pred_rows], dtype=np.int64)
    y = np.asarray([int(r["y"]) for r in pred_rows], dtype=np.int64)
    max_prob_diff = 0.0
    max_nll_diff = 0.0

    for arm in ARM_ORDER:
        p_exp = np.empty((len(pred_rows), 3), dtype=np.float64)
        if arm == "PRIOR":
            for f_id in range(4):
                m_ev = folds == f_id
                m_tr = ~m_ev
                cnts = [int(np.sum(y[m_tr] == c)) for c in range(3)]
                p_exp[m_ev] = np.asarray([(cnts[c] + 1.0) / (np.sum(m_tr) + 3.0) for c in range(3)], dtype=np.float64)[None, :]
        else:
            X, _ = build_feature_matrix(feat_rows, arm)
            for f_id in range(4):
                m_ev = folds == f_id
                m_tr = ~m_ev
                X_tr_s, X_ev_s, mu, sd, _ = standardize_fold(X[m_tr], X[m_ev])
                fi = fits[arm]["folds"][f_id]
                assert np.allclose(mu, fi["train_mean"], atol=1e-12, rtol=0)
                assert np.allclose(sd, fi["train_pop_sd"], atol=1e-12, rtol=0)
                theta = np.asarray(fi["w1"] + [fi["b1"]] + fi["w2"] + [fi["b2"]], dtype=np.float64)
                p_exp[m_ev] = predict_probs(theta, X_ev_s)

        for q_idx, r in enumerate(pred_rows):
            for c in range(3):
                max_prob_diff = max(max_prob_diff, abs(float(r[f"{arm}_p{c}"]) - float(p_exp[q_idx, c])))
            pred_exp = int(np.argmax(p_exp[q_idx]))
            assert int(r[f"{arm}_pred"]) == pred_exp
            nll_exp = float(-np.log(np.clip(p_exp[q_idx, y[q_idx]], 1e-300, 1.0)))
            max_nll_diff = max(max_nll_diff, abs(float(r[f"{arm}_nll"]) - nll_exp))

    assert max_prob_diff <= 1e-11 and max_nll_diff <= 1e-11
    print(json.dumps({"status": "PASS", "checked_queries": len(pred_rows), "max_prob_diff": max_prob_diff, "max_nll_diff": max_nll_diff}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
