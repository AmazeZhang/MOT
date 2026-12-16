#!/usr/bin/env python3
"""S46 Stage C (CPU-only): label queries from train32_gt.npz, fit 7x4 OOF probes, and evaluate Gate C."""

from __future__ import annotations

from s46_common import enforce_cpu_only

enforce_cpu_only()

import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s46_common import (
    ARM_ORDER,
    RUN,
    S43_TRAIN_GT_NPZ,
    SEED,
    dir_size_bytes,
    load_motion_train32,
    max_rss_mib,
    now,
    read_json,
    sha256_file,
    write_json,
)
from s46_fit import (
    build_feature_matrix,
    fit_single_fold_lbfgs,
    log_loss_rows,
    run_stage_c_fixtures,
    label_queries_from_gt,
)


def _sha_query_key(seq: str, t: int, d_index: int) -> str:
    return hashlib.sha256(f"{seq}|{int(t)}|{int(d_index)}|{SEED}".encode("utf-8")).hexdigest()


def _metrics_for_subset(
    probs: np.ndarray,
    preds: np.ndarray,
    losses: np.ndarray,
    y_true: np.ndarray,
    d_unmatched: np.ndarray,
    d_matched_out: np.ndarray,
) -> dict:
    n = int(len(y_true))
    if n == 0:
        return {"defined": False, "n_queries": 0}
    nll = float(np.mean(losses))
    top1_all = float(np.mean(preds == y_true))
    m12 = (y_true == 1) | (y_true == 2)
    n12 = int(np.sum(m12))
    top1_pos12 = float(np.mean(preds[m12] == y_true[m12])) if n12 > 0 else None

    m0 = y_true == 0
    n0 = int(np.sum(m0))
    for0 = float(np.mean(preds[m0] != 0)) if n0 > 0 else None

    m0_out = m0 & d_matched_out
    n0_out = int(np.sum(m0_out))
    for0_out = float(np.mean(preds[m0_out] != 0)) if n0_out > 0 else None

    m0_unm = m0 & d_unmatched
    n0_unm = int(np.sum(m0_unm))
    for0_unm = float(np.mean(preds[m0_unm] != 0)) if n0_unm > 0 else None

    # 3x3 confusion matrix cm[true][pred]
    cm = [[int(np.sum((y_true == tc) & (preds == pc))) for pc in range(3)] for tc in range(3)]
    return {
        "defined": True,
        "n_queries": n,
        "n_cls0": n0,
        "n_cls1": int(np.sum(y_true == 1)),
        "n_cls2": int(np.sum(y_true == 2)),
        "n_pos12": n12,
        "n_cls0_matched_outside": n0_out,
        "n_cls0_unmatched": n0_unm,
        "mean_nll": nll,
        "top1_acc_all": top1_all,
        "top1_acc_pos12": top1_pos12,
        "false_owner_rate_0": for0,
        "false_owner_rate_0_matched_outside": for0_out,
        "false_owner_rate_0_unmatched": for0_unm,
        "confusion_matrix_3x3": cm,
    }


def _pair_conflict_rate(preds: np.ndarray, event_keys: np.ndarray, a_pairs: np.ndarray) -> dict:
    """Measure events where BOTH detections in an overlapping pair predict the same prior candidate GT box."""
    # Group by (seq, t)
    by_ev: dict[tuple, list[int]] = {}
    for idx, ek in enumerate(event_keys):
        by_ev.setdefault(ek, []).append(idx)
    total_ev = 0
    same_owner_conflict = 0
    both_pos_diff_cands = 0
    for ek, idxs in by_ev.items():
        if len(idxs) != 2:
            continue
        total_ev += 1
        i0, i1 = idxs[0], idxs[1]
        p0, p1 = int(preds[i0]), int(preds[i1])
        if p0 in (1, 2) and p1 in (1, 2):
            chosen0 = int(a_pairs[i0][p0 - 1])
            chosen1 = int(a_pairs[i1][p1 - 1])
            if chosen0 == chosen1:
                same_owner_conflict += 1
            else:
                both_pos_diff_cands += 1
    return {
        "total_events": total_ev,
        "same_a_index_conflict_events": same_owner_conflict,
        "same_a_index_conflict_rate": float(same_owner_conflict / total_ev) if total_ev > 0 else 0.0,
        "both_assigned_distinct_a_events": both_pos_diff_cands,
    }


def main() -> int:
    t0 = time.perf_counter()
    started_at = now()
    st_a = RUN / "stage_a"
    st_b = RUN / "stage_b"
    st_c = RUN / "stage_c"
    st_c.mkdir(parents=True, exist_ok=True)

    # Verify upstream blind locks BEFORE reading train32_gt.npz
    sum_b = read_json(st_b / "stage_b_summary.json")
    assert sum_b["decision"] == "PASS_TO_C", f"Stage B did not pass: {sum_b['decision']}"
    lock_a = read_json(st_a / "stage_a_lock.json")
    lock_b = read_json(st_b / "stage_b_blind_feature_lock.json")
    assert sha256_file(st_a / "train32_blind_events.pkl") == lock_a["blind_bundle_sha256"]
    feat_csv_gz = st_b / "train32_blind_features.csv.gz"
    assert sha256_file(feat_csv_gz) == lock_b["blind_features_csv_gz_sha256"]
    assert sha256_file(S43_TRAIN_GT_NPZ) == lock_a["gt_sha256"]

    fix_c = run_stage_c_fixtures()

    with (st_a / "train32_blind_events.pkl").open("rb") as f:
        bundle = pickle.load(f)
    queries = bundle["queries"]

    feature_rows: list[dict] = []
    with gzip.open(feat_csv_gz, "rt", encoding="utf-8", newline="") as gf:
        reader = csv.DictReader(gf)
        for row in reader:
            feature_rows.append(row)
    assert len(feature_rows) == len(queries)
    for q, fr in zip(queries, feature_rows):
        assert str(q["seq"]) == str(fr["seq"]) and int(q["t"]) == int(fr["t"]) and int(q["d_index"]) == int(fr["d_index"])

    # Open verified S43 GT and label all queries
    gt_npz = np.load(S43_TRAIN_GT_NPZ)
    labeled = label_queries_from_gt(queries, gt_npz)
    y_all = np.asarray([int(r["y"]) for r in labeled], dtype=np.int64)
    folds_all = np.asarray([int(r["fold"]) for r in labeled], dtype=np.int64)
    seqs_all = np.asarray([str(r["seq"]) for r in labeled])
    d_unmatched = np.asarray([bool(r["d_gt_unmatched"]) for r in labeled], dtype=bool)
    d_matched_out = np.asarray([bool(r["d_gt_matched_outside_pair"]) for r in labeled], dtype=bool)
    ev_keys = [(str(r["seq"]), int(r["t"])) for r in labeled]
    a_pairs = np.asarray([(int(r["a1_index"]), int(r["a2_index"])) for r in labeled], dtype=np.int64)

    # Check support rule: >= 25 of EACH true class in held-out fold & >= 1 of EACH in training fold
    fold_class_support = {}
    support_ok = True
    for f_id in range(4):
        m_ev = folds_all == f_id
        m_tr = ~m_ev
        ev_cnt = {str(c): int(np.sum(y_all[m_ev] == c)) for c in range(3)}
        tr_cnt = {str(c): int(np.sum(y_all[m_tr] == c)) for c in range(3)}
        ev_ok = all(ev_cnt[str(c)] >= 25 for c in range(3))
        tr_ok = all(tr_cnt[str(c)] >= 1 for c in range(3))
        if not (ev_ok and tr_ok):
            support_ok = False
        fold_class_support[str(f_id)] = {
            "n_heldout": int(np.sum(m_ev)),
            "n_train": int(np.sum(m_tr)),
            "heldout_counts": ev_cnt,
            "train_counts": tr_cnt,
            "heldout_ge_25_each": ev_ok,
            "train_nonempty_each": tr_ok,
        }

    # Build arm matrices & fit all 7 arms x 4 folds (when train has all classes, else stop INCONCLUSIVE)
    n_q = len(labeled)
    n_arms = len(ARM_ORDER)
    oof_probs = np.zeros((n_arms, n_q, 3), dtype=np.float64)
    oof_preds = np.zeros((n_arms, n_q), dtype=np.int64)
    oof_losses = np.zeros((n_arms, n_q), dtype=np.float64)
    arm_fit_records: dict[str, dict] = {}
    learned_fits_count = 0
    fold_evals_count = 0

    for a_idx, arm in enumerate(ARM_ORDER):
        fold_recs = []
        if arm == "PRIOR":
            for f_id in range(4):
                m_ev = folds_all == f_id
                m_tr = ~m_ev
                n_tr = int(np.sum(m_tr))
                cnts = [int(np.sum(y_all[m_tr] == c)) for c in range(3)]
                p_prior = np.asarray([(cnts[c] + 1.0) / (n_tr + 3.0) for c in range(3)], dtype=np.float64)
                oof_probs[a_idx, m_ev] = p_prior[None, :]
                fold_evals_count += 1
                fold_recs.append(
                    {
                        "fold": f_id,
                        "n_train": n_tr,
                        "n_eval": int(np.sum(m_ev)),
                        "train_counts": cnts,
                        "laplace_probs": p_prior.tolist(),
                    }
                )
            arm_fit_records[arm] = {"nominal_dim": 0, "folds": fold_recs}
        else:
            X_full, col_names = build_feature_matrix(feature_rows, arm)
            for f_id in range(4):
                m_ev = folds_all == f_id
                m_tr = ~m_ev
                fit_res = fit_single_fold_lbfgs(X_full[m_tr], y_all[m_tr], X_full[m_ev], reg_l2=0.001)
                oof_probs[a_idx, m_ev] = fit_res.pop("eval_probs")
                fold_recs.append({"fold": f_id, "col_names": col_names, **fit_res})
                learned_fits_count += 1
                fold_evals_count += 1
            arm_fit_records[arm] = {"nominal_dim": X_full.shape[1], "col_names": col_names, "folds": fold_recs}

        oof_preds[a_idx] = np.argmax(oof_probs[a_idx], axis=1)
        oof_losses[a_idx] = log_loss_rows(oof_probs[a_idx], y_all)

    # Freeze OOF predictions and fit weights BEFORE scoring comparisons and Gate C
    oof_npz = st_c / "oof_predictions.npz"
    np.savez_compressed(oof_npz, probs=oof_probs, preds=oof_preds, losses=oof_losses, y=y_all, folds=folds_all)
    fits_json_gz = st_c / "fold_fits_and_scalers.json.gz"
    with gzip.open(fits_json_gz, "wt", encoding="utf-8") as gf:
        json.dump(arm_fit_records, gf, indent=2, allow_nan=False)
    write_json(
        st_c / "oof_predictions_lock.json",
        {
            "at": now(),
            "n_queries": n_q,
            "learned_fits_count": learned_fits_count,
            "fold_evals_count": fold_evals_count,
            "oof_predictions_npz_sha256": sha256_file(oof_npz),
            "fold_fits_and_scalers_sha256": sha256_file(fits_json_gz),
            "gt_npz_sha256": sha256_file(S43_TRAIN_GT_NPZ),
            "blind_features_csv_gz_sha256": lock_b["blind_features_csv_gz_sha256"],
        },
    )

    # Aggregate, per-fold, per-sequence metrics
    seqs32 = load_motion_train32()
    pooled_by_arm = {}
    eq_video_by_arm = {}
    fold_by_arm = {}
    seq_by_arm = {}

    for a_idx, arm in enumerate(ARM_ORDER):
        pm = _metrics_for_subset(oof_probs[a_idx], oof_preds[a_idx], oof_losses[a_idx], y_all, d_unmatched, d_matched_out)
        pm["pair_conflicts"] = _pair_conflict_rate(oof_preds[a_idx], ev_keys, a_pairs)
        pooled_by_arm[arm] = pm

        f_dict = {}
        for f_id in range(4):
            m_ev = folds_all == f_id
            fm = _metrics_for_subset(oof_probs[a_idx, m_ev], oof_preds[a_idx, m_ev], oof_losses[a_idx, m_ev], y_all[m_ev], d_unmatched[m_ev], d_matched_out[m_ev])
            f_dict[str(f_id)] = fm
        fold_by_arm[arm] = f_dict

        s_dict = {}
        nonempty_nlls = []
        nonempty_acc_all = []
        nonempty_pos12 = []
        nonempty_for0 = []
        empty_videos = []
        for seq in seqs32:
            m_s = seqs_all == seq
            sm = _metrics_for_subset(oof_probs[a_idx, m_s], oof_preds[a_idx, m_s], oof_losses[a_idx, m_s], y_all[m_s], d_unmatched[m_s], d_matched_out[m_s])
            s_dict[seq] = sm
            if sm["defined"]:
                nonempty_nlls.append(sm["mean_nll"])
                nonempty_acc_all.append(sm["top1_acc_all"])
                if sm["top1_acc_pos12"] is not None:
                    nonempty_pos12.append(sm["top1_acc_pos12"])
                if sm["false_owner_rate_0"] is not None:
                    nonempty_for0.append(sm["false_owner_rate_0"])
            else:
                empty_videos.append(seq)
        seq_by_arm[arm] = s_dict
        eq_video_by_arm[arm] = {
            "nonempty_videos": len(nonempty_nlls),
            "empty_videos": empty_videos,
            "mean_nll_equal_video": float(np.mean(nonempty_nlls)) if nonempty_nlls else None,
            "mean_top1_all_equal_video": float(np.mean(nonempty_acc_all)) if nonempty_acc_all else None,
            "mean_top1_pos12_equal_video": float(np.mean(nonempty_pos12)) if nonempty_pos12 else None,
            "mean_for0_equal_video": float(np.mean(nonempty_for0)) if nonempty_for0 else None,
        }

    # Select B* = smallest pooled OOF NLL among non-FULL arms (tie-break in ARM_ORDER[:-1])
    non_full = ARM_ORDER[:-1]
    bstar = min(non_full, key=lambda arm: (pooled_by_arm[arm]["mean_nll"], ARM_ORDER.index(arm)))

    # Compare FULL vs B*
    nll_bstar = pooled_by_arm[bstar]["mean_nll"]
    nll_full = pooled_by_arm["FULL"]["mean_nll"]
    loss_reduction = nll_bstar - nll_full

    folds_full_lower = sum(
        1 for f_id in range(4) if fold_by_arm["FULL"][str(f_id)]["mean_nll"] < fold_by_arm[bstar][str(f_id)]["mean_nll"]
    )
    nonempty_seqs = [seq for seq in seqs32 if seq_by_arm["FULL"][seq]["defined"]]
    videos_full_better = sum(
        1 for seq in nonempty_seqs if seq_by_arm["FULL"][seq]["mean_nll"] < seq_by_arm[bstar][seq]["mean_nll"]
    )
    videos_tied = sum(
        1 for seq in nonempty_seqs if seq_by_arm["FULL"][seq]["mean_nll"] == seq_by_arm[bstar][seq]["mean_nll"]
    )
    videos_full_worse = len(nonempty_seqs) - videos_full_better - videos_tied

    pos12_full = pooled_by_arm["FULL"]["top1_acc_pos12"]
    pos12_bstar = pooled_by_arm[bstar]["top1_acc_pos12"]
    pos12_delta = (pos12_full - pos12_bstar) if (pos12_full is not None and pos12_bstar is not None) else None

    for0_full = pooled_by_arm["FULL"]["false_owner_rate_0"]
    for0_bstar = pooled_by_arm[bstar]["false_owner_rate_0"]
    for0_delta = (for0_full - for0_bstar) if (for0_full is not None and for0_bstar is not None) else None

    gate_checks = {
        "fold_support_ge_25_each_class": bool(support_ok),
        "pooled_nll_reduction_ge_0_010": bool(loss_reduction >= 0.010),
        "fold_wins_ge_3_of_4": bool(folds_full_lower >= 3),
        "video_wins_gt_half_nonempty": bool(videos_full_better > 0.5 * len(nonempty_seqs)) if nonempty_seqs else False,
        "pos12_top1_acc_gain_ge_0_02": bool(pos12_delta is not None and pos12_delta >= 0.02),
        "cls0_false_owner_rate_delta_le_0_005": bool(for0_delta is not None and for0_delta <= 0.005),
    }

    if not support_ok:
        decision = "INCONCLUSIVE"
    elif all(gate_checks.values()):
        decision = "PASS_FOR_RESEARCH_REVIEW"
    else:
        decision = "STOP_CURRENT_METHOD"

    # Build paired query cases sorted by SHA256(seq|t|d_index|73)
    idx_bstar = ARM_ORDER.index(bstar)
    idx_full = ARM_ORDER.index("FULL")
    idx_add = ARM_ORDER.index("ADD")
    by_ev_rows: dict[tuple[str, int], dict[int, int]] = {}
    for q_idx, r in enumerate(labeled):
        by_ev_rows.setdefault((r["seq"], r["t"]), {})[r["d_index"]] = q_idx

    enriched = []
    for q_idx, r in enumerate(labeled):
        partner_d = int(queries[q_idx]["other_d_index"])
        p_idx = by_ev_rows[(r["seq"], r["t"])][partner_d]
        pr = labeled[p_idx]
        yt = int(r["y"])
        pb = int(oof_preds[idx_bstar, q_idx])
        pf = int(oof_preds[idx_full, q_idx])
        lb = float(oof_losses[idx_bstar, q_idx])
        lf = float(oof_losses[idx_full, q_idx])
        enriched.append(
            {
                "sha_key": _sha_query_key(r["seq"], r["t"], r["d_index"]),
                "q_idx": q_idx,
                "seq": r["seq"],
                "fold": r["fold"],
                "t": r["t"],
                "s": r["s"],
                "r": r["r"],
                "d_index": r["d_index"],
                "pair_iou": float(queries[q_idx]["pair_iou"]),
                "y_true": yt,
                "d_gt_unmatched": r["d_gt_unmatched"],
                "d_gt_matched_outside_pair": r["d_gt_matched_outside_pair"],
                "bstar_arm": bstar,
                "bstar_pred": pb,
                "full_pred": pf,
                "add_pred": int(oof_preds[idx_add, q_idx]),
                "bstar_loss": lb,
                "full_loss": lf,
                "loss_delta_full_minus_bstar": lf - lb,
                "bstar_probs": oof_probs[idx_bstar, q_idx].tolist(),
                "full_probs": oof_probs[idx_full, q_idx].tolist(),
                "i_ell": float(feature_rows[q_idx]["g2x2_ell_I"]),
                "i_mean": float(feature_rows[q_idx]["g2x2_mean_I"]),
                "i_siou": float(feature_rows[q_idx]["g2x2_siou_I"]),
                "partner": {
                    "d_index": partner_d,
                    "y_true": int(pr["y"]),
                    "d_gt_unmatched": pr["d_gt_unmatched"],
                    "d_gt_matched_outside_pair": pr["d_gt_matched_outside_pair"],
                    "bstar_pred": int(oof_preds[idx_bstar, p_idx]),
                    "full_pred": int(oof_preds[idx_full, p_idx]),
                    "loss_delta_full_minus_bstar": float(oof_losses[idx_full, p_idx] - oof_losses[idx_bstar, p_idx]),
                },
            }
        )

    cases_selected = []
    sha_sorted = sorted(enriched, key=lambda x: x["sha_key"])
    for tc in (0, 1, 2):
        sub_c = [x for x in sha_sorted if x["y_true"] == tc]
        corr = [x for x in sub_c if x["bstar_pred"] != tc and x["full_pred"] == tc][:3]
        brok = [x for x in sub_c if x["bstar_pred"] == tc and x["full_pred"] != tc][:3]
        unch = [x for x in sub_c if x["bstar_pred"] == x["full_pred"]][:3]
        worst2 = sorted(sub_c, key=lambda x: (-x["loss_delta_full_minus_bstar"], x["sha_key"]))[:2]
        for bucket, items in (("corrected", corr), ("broken", brok), ("unchanged", unch), ("worst_loss_diff", worst2)):
            for item in items:
                cases_selected.append({"true_class": tc, "bucket": bucket, **item})

    # Write per-query full precision CSV.gz
    q_cols = [
        "seq", "seq_idx", "fold", "t", "s", "r", "q_slot", "d_index", "other_d_index",
        "pair_iou", "a1_index", "a2_index", "b1_index", "b2_index", "y",
        "gt_d", "gt_a1", "gt_a2", "d_gt_unmatched", "d_gt_matched_outside_pair",
    ]
    for arm in ARM_ORDER:
        q_cols.extend([f"{arm}_pred", f"{arm}_nll", f"{arm}_p0", f"{arm}_p1", f"{arm}_p2"])

    pred_csv_gz = st_c / "train32_queries_predictions.csv.gz"
    tmp_gz = pred_csv_gz.with_suffix(".gz.tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8", newline="") as gf:
        wc = csv.DictWriter(gf, fieldnames=q_cols, lineterminator="\n")
        wc.writeheader()
        for q_idx, r in enumerate(labeled):
            row = {
                **r,
                "other_d_index": int(queries[q_idx]["other_d_index"]),
                "pair_iou": float(queries[q_idx]["pair_iou"]),
            }
            for a_idx, arm in enumerate(ARM_ORDER):
                row[f"{arm}_pred"] = int(oof_preds[a_idx, q_idx])
                row[f"{arm}_nll"] = float(oof_losses[a_idx, q_idx])
                row[f"{arm}_p0"] = float(oof_probs[a_idx, q_idx, 0])
                row[f"{arm}_p1"] = float(oof_probs[a_idx, q_idx, 1])
                row[f"{arm}_p2"] = float(oof_probs[a_idx, q_idx, 2])
            wc.writerow(row)
    tmp_gz.replace(pred_csv_gz)

    wall_sec = time.perf_counter() - t0
    summary_c = {
        "at": now(),
        "started_at": started_at,
        "stage": "C",
        "decision": decision,
        "passed": decision == "PASS_FOR_RESEARCH_REVIEW",
        "gpu_probed": False,
        "gpu_hours": 0.0,
        "wall_seconds": round(wall_sec, 4),
        "new_disk_gib": round(dir_size_bytes(st_c) / (1024 ** 3), 6),
        "max_rss_mib": round(max_rss_mib(), 2),
        "fixtures": fix_c,
        "n_queries": n_q,
        "n_events": len(set(ev_keys)),
        "learned_fits_count": learned_fits_count,
        "fold_evals_count": fold_evals_count,
        "fold_class_support": fold_class_support,
        "bstar_arm": bstar,
        "pooled_by_arm": pooled_by_arm,
        "equal_video_by_arm": eq_video_by_arm,
        "fold_by_arm": fold_by_arm,
        "seq_by_arm": seq_by_arm,
        "full_vs_bstar": {
            "bstar_arm": bstar,
            "nll_bstar": nll_bstar,
            "nll_full": nll_full,
            "nll_reduction_bstar_minus_full": loss_reduction,
            "folds_full_strictly_lower_loss": folds_full_lower,
            "nonempty_videos": len(nonempty_seqs),
            "videos_full_strictly_lower_loss": videos_full_better,
            "videos_tied": videos_tied,
            "videos_full_higher_loss": videos_full_worse,
            "pos12_acc_bstar": pos12_bstar,
            "pos12_acc_full": pos12_full,
            "pos12_acc_delta": pos12_delta,
            "cls0_for_bstar": for0_bstar,
            "cls0_for_full": for0_full,
            "cls0_for_delta": for0_delta,
        },
        "gate_checks": gate_checks,
        "cases_selected": cases_selected,
        "train32_queries_predictions_csv_gz_sha256": sha256_file(pred_csv_gz),
    }
    write_json(st_c / "stage_c_summary.json", summary_c)
    print(json.dumps({
        "stage": "C",
        "decision": decision,
        "bstar_arm": bstar,
        "pooled_nlls": {a: round(pooled_by_arm[a]["mean_nll"], 6) for a in ARM_ORDER},
        "full_vs_bstar": summary_c["full_vs_bstar"],
        "gate_checks": gate_checks,
        "wall_seconds": round(wall_sec, 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
