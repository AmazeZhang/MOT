#!/usr/bin/env python3
"""Standalone CPU HOTA alignment matcher, strict-switch auditor, and stability certifier.

Implements TrackEval HOTA linear-assignment equations from first principles without importing
`trackeval.metrics.hota`. Used for B1 controls, B2 19-threshold parity, and B3 prefix audit.
"""

import time
import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = float(np.finfo(float).eps)
ALPHAS = np.arange(0.05, 0.99, 0.05)  # 19 native thresholds 0.05..0.95
ALPHA_050_IDX = 9
assert abs(float(ALPHAS[ALPHA_050_IDX]) - 0.50) < 1e-12
STRICT_GAP_TOL = 1e-10


def validate_frame_unique_ids(gt_ids_seq: list, trk_ids_seq: list) -> None:
    """Ensure no duplicate IDs occur within any single frame."""
    for t, (g_t, p_t) in enumerate(zip(gt_ids_seq, trk_ids_seq)):
        if len(g_t) != len(set(int(x) for x in g_t)):
            raise ValueError(f"Duplicate GT ID in frame index {t}: {list(g_t)}")
        if len(p_t) != len(set(int(x) for x in p_t)):
            raise ValueError(f"Duplicate tracker ID in frame index {t}: {list(p_t)}")


def _empty_seq_eval(num_gt_dets: int, num_trk_dets: int) -> dict:
    n_a = len(ALPHAS)
    res = {
        "HOTA_TP": np.zeros(n_a, dtype=np.float32),
        "HOTA_FN": np.zeros(n_a, dtype=np.float32),
        "HOTA_FP": np.zeros(n_a, dtype=np.float32),
        "AssA": np.zeros(n_a, dtype=np.float32),
        "DetA": np.zeros(n_a, dtype=np.float32),
        "HOTA": np.zeros(n_a, dtype=np.float32),
        "LocA": np.ones(n_a, dtype=np.float32),
    }
    if num_trk_dets == 0:
        res["HOTA_FN"] = num_gt_dets * np.ones(n_a, dtype=np.float32)
    elif num_gt_dets == 0:
        res["HOTA_FP"] = num_trk_dets * np.ones(n_a, dtype=np.float32)
    res["DetA"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FN"] + res["HOTA_FP"])
    res["HOTA"] = np.sqrt(res["DetA"] * res["AssA"])
    return res


def compute_global_alignment(
    gt_ids_seq: list,
    trk_ids_seq: list,
    sim_seq: list,
    num_gt_ids: int,
    num_trk_ids: int,
    *,
    frame_end: int | None = None,
) -> dict:
    """Compute potential matches U, counts (g, p), global matrix G, and prefix u sum P."""
    validate_frame_unique_ids(gt_ids_seq, trk_ids_seq)
    T = len(gt_ids_seq) if frame_end is None else frame_end
    U = np.zeros((num_gt_ids, num_trk_ids), dtype=np.float64)
    g_cnt = np.zeros((num_gt_ids, 1), dtype=np.float64)
    p_cnt = np.zeros((1, num_trk_ids), dtype=np.float64)

    for t in range(T):
        g_t = np.asarray(gt_ids_seq[t], dtype=np.int64)
        p_t = np.asarray(trk_ids_seq[t], dtype=np.int64)
        S = np.asarray(sim_seq[t])
        if len(g_t) > 0 and len(p_t) > 0:
            denom = S.sum(0)[np.newaxis, :] + S.sum(1)[:, np.newaxis] - S
            u_t = np.zeros_like(S)
            mask = denom > (0.0 + EPS)
            u_t[mask] = S[mask] / denom[mask]
            U[g_t[:, np.newaxis], p_t[np.newaxis, :]] += u_t
        if len(g_t) > 0:
            g_cnt[g_t, 0] += 1.0
        if len(p_t) > 0:
            p_cnt[0, p_t] += 1.0

    union = g_cnt + p_cnt - U
    G = np.zeros_like(U, dtype=np.float64)
    nz = union > 0.0
    G[nz] = U[nz] / union[nz]
    return {"U": U, "g_cnt": g_cnt, "p_cnt": p_cnt, "G": G}


def solve_frame_assignment(score_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve rectangular maximum-weight assignment and return (rows, cols, total_weight)."""
    r, c = linear_sum_assignment(-score_mat)
    w = float(score_mat[r, c].sum()) if len(r) > 0 else 0.0
    return r, c, w


def forbid_edge_and_resolve(score_mat: np.ndarray, forbid_r: int, forbid_c: int, opt_weight: float) -> tuple[float, bool]:
    """Forbid edge (forbid_r, forbid_c) keeping cardinality min(R, C); return (gap, infeasible)."""
    cost = (-np.asarray(score_mat, dtype=np.float64)).copy()
    cost[forbid_r, forbid_c] = np.inf
    try:
        r_ex, c_ex = linear_sum_assignment(cost)
    except ValueError:
        return float("inf"), True
    ex_weight = float(score_mat[r_ex, c_ex].sum())
    return float(opt_weight - ex_weight), False


def eval_sequence_independent(
    data: dict,
    *,
    override_G: np.ndarray | None = None,
    frame_end: int | None = None,
) -> dict:
    """Evaluate single sequence across all 19 thresholds independently from TrackEval HOTA."""
    T = int(data["num_timesteps"]) if frame_end is None else frame_end
    gt_ids = data["gt_ids"][:T]
    trk_ids = data["tracker_ids"][:T]
    sims = data["similarity_scores"][:T]
    num_gt_dets = sum(len(x) for x in gt_ids)
    num_trk_dets = sum(len(x) for x in trk_ids)

    if num_gt_dets == 0 or num_trk_dets == 0:
        res = _empty_seq_eval(num_gt_dets, num_trk_dets)
        res["frame_assignments"] = [None] * T
        res["G"] = np.zeros((int(data["num_gt_ids"]), int(data["num_tracker_ids"])), dtype=np.float64)
        res["g_cnt"] = np.zeros((int(data["num_gt_ids"]), 1), dtype=np.float64)
        res["p_cnt"] = np.zeros((1, int(data["num_tracker_ids"])), dtype=np.float64)
        return res

    ga = compute_global_alignment(
        gt_ids, trk_ids, sims, int(data["num_gt_ids"]), int(data["num_tracker_ids"]), frame_end=T
    )
    G = ga["G"] if override_G is None else override_G
    n_a = len(ALPHAS)
    tp = np.zeros(n_a, dtype=np.float32)
    fn = np.zeros(n_a, dtype=np.float32)
    fp = np.zeros(n_a, dtype=np.float32)
    loca = np.zeros(n_a, dtype=np.float32)
    matches_counts = [np.zeros((int(data["num_gt_ids"]), int(data["num_tracker_ids"])), dtype=np.float64) for _ in range(n_a)]
    frame_assignments = []

    for t in range(T):
        g_t = np.asarray(gt_ids[t], dtype=np.int64)
        p_t = np.asarray(trk_ids[t], dtype=np.int64)
        S = np.asarray(sims[t])
        if len(g_t) == 0:
            fp += len(p_t)
            frame_assignments.append({"rows": np.array([], dtype=np.int64), "cols": np.array([], dtype=np.int64), "score_mat": None, "opt_weight": 0.0})
            continue
        if len(p_t) == 0:
            fn += len(g_t)
            frame_assignments.append({"rows": np.array([], dtype=np.int64), "cols": np.array([], dtype=np.int64), "score_mat": None, "opt_weight": 0.0})
            continue

        score_mat = G[g_t[:, np.newaxis], p_t[np.newaxis, :]] * S
        rows, cols, opt_w = solve_frame_assignment(score_mat)
        frame_assignments.append({"rows": rows, "cols": cols, "score_mat": score_mat, "opt_weight": opt_w})

        matched_sims = S[rows, cols]
        for a, alpha in enumerate(ALPHAS):
            mask = matched_sims >= float(alpha) - EPS
            ar, ac = rows[mask], cols[mask]
            nm = len(ar)
            tp[a] += nm
            fn[a] += len(g_t) - nm
            fp[a] += len(p_t) - nm
            if nm > 0:
                loca[a] += float(S[ar, ac].sum())
                matches_counts[a][g_t[ar], p_t[ac]] += 1.0

    assa = np.zeros(n_a, dtype=np.float32)
    g_cnt, p_cnt = ga["g_cnt"], ga["p_cnt"]
    for a in range(n_a):
        mc = matches_counts[a]
        per_pair = mc / np.maximum(1.0, g_cnt + p_cnt - mc)
        assa[a] = np.float32(np.sum(mc * per_pair) / np.maximum(1.0, float(tp[a])))

    deta = tp / np.maximum(1, tp + fn + fp)
    hota = np.sqrt(deta * assa)
    loca_out = np.maximum(1e-10, loca) / np.maximum(1e-10, tp)
    return {
        "HOTA_TP": tp,
        "HOTA_FN": fn,
        "HOTA_FP": fp,
        "DetA": deta,
        "AssA": assa,
        "HOTA": hota,
        "LocA": loca_out,
        "G": G,
        "g_cnt": g_cnt,
        "p_cnt": p_cnt,
        "frame_assignments": frame_assignments,
    }


def combine_sequences_independent(seq_results: dict[str, dict]) -> dict:
    """Combine sequence-level HOTA results matching TrackEval HOTA.combine_sequences."""
    tp = sum(r["HOTA_TP"] for r in seq_results.values())
    fn = sum(r["HOTA_FN"] for r in seq_results.values())
    fp = sum(r["HOTA_FP"] for r in seq_results.values())
    assa_w = sum(r["AssA"] * r["HOTA_TP"] for r in seq_results.values())
    assa = np.zeros_like(tp, dtype=np.float32)
    nz = tp > 0
    assa[nz] = assa_w[nz] / tp[nz]
    deta = tp / np.maximum(1, tp + fn + fp)
    hota = np.sqrt(deta * assa)
    return {"HOTA_TP": tp, "HOTA_FN": fn, "HOTA_FP": fp, "DetA": deta, "AssA": assa, "HOTA": hota}


def _prefix_counts_and_assa(
    data: dict,
    assigns: list,
    k: int,
    alpha_idx: int,
) -> tuple[float, float, int]:
    """Compute diagnostic prefix-only AssA numerator, denominator (sum m = prefix TP), and numerator sum(m^2/(g+p-m))."""
    alpha = float(ALPHAS[alpha_idx])
    num_gt, num_trk = int(data["num_gt_ids"]), int(data["num_tracker_ids"])
    g_pre = np.zeros((num_gt, 1), dtype=np.float64)
    p_pre = np.zeros((1, num_trk), dtype=np.float64)
    m_pre = np.zeros((num_gt, num_trk), dtype=np.float64)
    tp_pre = 0

    for t in range(k):
        g_t = np.asarray(data["gt_ids"][t], dtype=np.int64)
        p_t = np.asarray(data["tracker_ids"][t], dtype=np.int64)
        if len(g_t) > 0:
            g_pre[g_t, 0] += 1.0
        if len(p_t) > 0:
            p_pre[0, p_t] += 1.0
        if len(g_t) == 0 or len(p_t) == 0:
            continue
        S = np.asarray(data["similarity_scores"][t])
        asg = assigns[t]
        rows, cols = asg["rows"], asg["cols"]
        mask = S[rows, cols] >= alpha - EPS
        for r_i, c_i in zip(rows[mask], cols[mask]):
            m_pre[g_t[r_i], p_t[c_i]] += 1.0
            tp_pre += 1

    nz_mask = m_pre > 0.0
    if not np.any(nz_mask):
        return 0.0, 0, 0.0
    union = g_pre + p_pre - m_pre
    terms = np.zeros_like(m_pre)
    terms[nz_mask] = (m_pre[nz_mask] ** 2) / union[nz_mask]
    num_sum = float(terms.sum())
    assa_pct = (100.0 * num_sum / tp_pre) if tp_pre > 0 else float("nan")
    return num_sum, tp_pre, assa_pct


def audit_pair_sequence(
    seq: str,
    k: int,
    data_ref: dict,
    res_ref: dict,
    orig_gt_ids: list[int],
    orig_trk_ids: list[int],
    data_intv: dict,
    res_intv: dict,
) -> dict:
    """Compare full-video prefix assignments between ref and intv across all 19 thresholds for one sequence."""
    # Precompute exclusion gaps once per prefix frame on diff_id edges!
    # Wait: the Hungarian matching M_ref[t] and M_intv[t] do NOT depend on alpha!
    # So we compute the Hungarian match map and any diff_id exclusion gaps cleanly across t < k.
    prefix_frame_records = []
    for t in range(k):
        g_t = np.asarray(data_ref["gt_ids"][t], dtype=np.int64)
        p_t = np.asarray(data_ref["tracker_ids"][t], dtype=np.int64)
        # Validate parity between ref and intv prefix preprocessed frames
        assert np.array_equal(g_t, np.asarray(data_intv["gt_ids"][t], dtype=np.int64))
        assert np.array_equal(p_t, np.asarray(data_intv["tracker_ids"][t], dtype=np.int64))
        S = np.asarray(data_ref["similarity_scores"][t])
        assert np.array_equal(S, np.asarray(data_intv["similarity_scores"][t]))

        asg_ref = res_ref["frame_assignments"][t]
        asg_intv = res_intv["frame_assignments"][t]
        ref_by_r = {int(r): int(c) for r, c in zip(asg_ref["rows"], asg_ref["cols"])} if len(g_t) and len(p_t) else {}
        intv_by_r = {int(r): int(c) for r, c in zip(asg_intv["rows"], asg_intv["cols"])} if len(g_t) and len(p_t) else {}

        # Cache exclusion gaps per frame row r if ref_by_r[r] != intv_by_r[r]
        ex_cache = {}
        for r in range(len(g_t)):
            cr = ref_by_r.get(r)
            ci = intv_by_r.get(r)
            if cr is not None and ci is not None and cr != ci:
                gap_ref, inf_ref = forbid_edge_and_resolve(asg_ref["score_mat"], r, cr, asg_ref["opt_weight"])
                gap_intv, inf_intv = forbid_edge_and_resolve(asg_intv["score_mat"], r, ci, asg_intv["opt_weight"])
                strict = (gap_ref > STRICT_GAP_TOL) and (gap_intv > STRICT_GAP_TOL)
                ex_cache[r] = {
                    "gap_ref": gap_ref,
                    "inf_ref": inf_ref,
                    "gap_intv": gap_intv,
                    "inf_intv": inf_intv,
                    "strict": strict,
                }
        prefix_frame_records.append((t, g_t, p_t, S, ref_by_r, intv_by_r, ex_cache))

    total_gt_prefix = sum(len(rec[1]) for rec in prefix_frame_records)
    per_alpha = []
    cases_at_050 = {"strict_switch": None, "non_strict_diff_id": None, "entrant": None, "exit": None, "unchanged_same_id": None}

    for a_idx, alpha_val in enumerate(ALPHAS):
        alpha = float(alpha_val)
        same_id = 0
        diff_id = 0
        strict_diff = 0
        ambig_diff = 0
        ref_only = 0
        int_only = 0
        both_unmatched = 0
        near_ties = 0
        min_gap_diff = None

        # Track sorted candidates at alpha = 0.50 if we haven't picked them yet (t ascending, orig_gid ascending)
        for (t, g_t, p_t, S, ref_by_r, intv_by_r, ex_cache) in prefix_frame_records:
            row_items = []
            for r in range(len(g_t)):
                g_int = int(g_t[r])
                orig_gid = int(orig_gt_ids[g_int])
                cr = ref_by_r.get(r)
                ci = intv_by_r.get(r)
                sr = float(S[r, cr]) if cr is not None else 0.0
                si = float(S[r, ci]) if ci is not None else 0.0
                acc_r = (cr is not None) and (sr >= alpha - EPS)
                acc_i = (ci is not None) and (si >= alpha - EPS)

                if acc_r and acc_i:
                    if cr == ci:
                        same_id += 1
                        cat = "unchanged_same_id"
                    else:
                        diff_id += 1
                        ex = ex_cache[r]
                        mg = min(ex["gap_ref"], ex["gap_intv"])
                        min_gap_diff = mg if min_gap_diff is None else min(min_gap_diff, mg)
                        if ex["strict"]:
                            strict_diff += 1
                            cat = "strict_switch"
                        else:
                            ambig_diff += 1
                            near_ties += 1
                            cat = "non_strict_diff_id"
                elif acc_r and not acc_i:
                    ref_only += 1
                    cat = "exit"
                elif not acc_r and acc_i:
                    int_only += 1
                    cat = "entrant"
                else:
                    both_unmatched += 1
                    cat = None

                if a_idx == ALPHA_050_IDX and cat is not None and cases_at_050[cat] is None:
                    row_items.append((orig_gid, r, g_int, cr, ci, sr, si, acc_r, acc_i, cat))

            if a_idx == ALPHA_050_IDX and row_items:
                for orig_gid, r, g_int, cr, ci, sr, si, acc_r, acc_i, cat in sorted(row_items, key=lambda x: x[0]):
                    if cases_at_050[cat] is None:
                        asg_ref = res_ref["frame_assignments"][t]
                        asg_intv = res_intv["frame_assignments"][t]
                        g_tr_r = float(res_ref["G"][g_int, int(p_t[cr])]) if cr is not None else None
                        g_tr_i = float(res_intv["G"][g_int, int(p_t[ci])]) if ci is not None else None
                        gap_info = ex_cache.get(r)
                        if gap_info is None and cr is not None and asg_ref["score_mat"] is not None:
                            gr_val, gr_inf = forbid_edge_and_resolve(asg_ref["score_mat"], r, cr, asg_ref["opt_weight"])
                        else:
                            gr_val, gr_inf = (gap_info["gap_ref"], gap_info["inf_ref"]) if gap_info else (None, False)
                        if gap_info is None and ci is not None and asg_intv["score_mat"] is not None:
                            gi_val, gi_inf = forbid_edge_and_resolve(asg_intv["score_mat"], r, ci, asg_intv["opt_weight"])
                        else:
                            gi_val, gi_inf = (gap_info["gap_intv"], gap_info["inf_intv"]) if gap_info else (None, False)

                        cases_at_050[cat] = {
                            "sequence": seq,
                            "frame": t + 1,
                            "original_gt_id": orig_gid,
                            "gt_box_xywh": [float(v) for v in data_ref["gt_dets"][t][r].tolist()],
                            "ref": {
                                "matched_accepted": bool(acc_r),
                                "assigned_tracker_id": int(orig_trk_ids[int(p_t[cr])]) if cr is not None else None,
                                "accepted_tracker_id": int(orig_trk_ids[int(p_t[cr])]) if acc_r else None,
                                "assigned_pred_box_xywh": [float(v) for v in data_ref["tracker_dets"][t][cr].tolist()] if cr is not None else None,
                                "local_iou": float(sr) if cr is not None else None,
                                "global_G": g_tr_r,
                                "weighted_GS": (g_tr_r * float(sr)) if (g_tr_r is not None) else None,
                                "exclusion_gap": None if gr_val is None else ("+inf" if gr_inf else float(gr_val)),
                                "infeasible_exclusion": bool(gr_inf),
                            },
                            "intv": {
                                "matched_accepted": bool(acc_i),
                                "assigned_tracker_id": int(orig_trk_ids[int(p_t[ci])]) if ci is not None else None,
                                "accepted_tracker_id": int(orig_trk_ids[int(p_t[ci])]) if acc_i else None,
                                "assigned_pred_box_xywh": [float(v) for v in data_intv["tracker_dets"][t][ci].tolist()] if ci is not None else None,
                                "local_iou": float(si) if ci is not None else None,
                                "global_G": g_tr_i,
                                "weighted_GS": (g_tr_i * float(si)) if (g_tr_i is not None) else None,
                                "exclusion_gap": None if gi_val is None else ("+inf" if gi_inf else float(gi_val)),
                                "infeasible_exclusion": bool(gi_inf),
                            },
                        }

        assert (same_id + diff_id + ref_only + int_only + both_unmatched) == total_gt_prefix
        both_acc = same_id + diff_id
        num_r, tp_r, assa_r = _prefix_counts_and_assa(data_ref, res_ref["frame_assignments"], k, a_idx)
        num_i, tp_i, assa_i = _prefix_counts_and_assa(data_intv, res_intv["frame_assignments"], k, a_idx)
        per_alpha.append({
            "alpha_idx": a_idx,
            "alpha": round(alpha, 2),
            "gt_frames_prefix": total_gt_prefix,
            "same_id": same_id,
            "diff_id": diff_id,
            "strict_diff_id": strict_diff,
            "ambiguous_diff_id": ambig_diff,
            "ref_only_matched": ref_only,
            "int_only_matched": int_only,
            "both_unmatched": both_unmatched,
            "both_accepted": both_acc,
            "rate_per_1000": (1000.0 * strict_diff / both_acc) if both_acc > 0 else None,
            "near_tie_diff_id_count": near_ties,
            "min_exclusion_gap_diff_id": min_gap_diff,
            "ref_prefix_AssA_num": num_r,
            "ref_prefix_TP": tp_r,
            "ref_prefix_AssA": assa_r,
            "intv_prefix_AssA_num": num_i,
            "intv_prefix_TP": tp_i,
            "intv_prefix_AssA": assa_i,
            "delta_prefix_AssA": (assa_i - assa_r) if (tp_r > 0 and tp_i > 0) else None,
        })

    return {"sequence": seq, "k": k, "per_alpha": per_alpha, "cases_at_050": cases_at_050}


def certify_prefix_edges(
    seq: str,
    k: int,
    data_ref: dict,
    res_ref: dict,
    orig_gt_ids: list[int],
    orig_trk_ids: list[int],
    data_intv: dict,
    res_intv: dict,
) -> dict:
    """Certify stability of all alpha=0.50 accepted ref edges under arbitrary suffix box changes."""
    t0 = time.perf_counter()
    alpha = 0.50
    num_gt, num_trk = int(data_ref["num_gt_ids"]), int(data_ref["num_tracker_ids"])
    T = int(data_ref["num_timesteps"])

    # Prefix u accumulation P[g, p] and suffix co-occurrence count K[g, p]
    P = compute_global_alignment(
        data_ref["gt_ids"], data_ref["tracker_ids"], data_ref["similarity_scores"],
        num_gt, num_trk, frame_end=k
    )["U"]
    K = np.zeros((num_gt, num_trk), dtype=np.float64)
    for t in range(k, T):
        g_t = np.asarray(data_ref["gt_ids"][t], dtype=np.int64)
        p_t = np.asarray(data_ref["tracker_ids"][t], dtype=np.int64)
        if len(g_t) > 0 and len(p_t) > 0:
            K[g_t[:, np.newaxis], p_t[np.newaxis, :]] += 1.0

    g_cnt, p_cnt = res_ref["g_cnt"], res_ref["p_cnt"]
    denom_all = g_cnt + p_cnt
    f_low = np.zeros((num_gt, num_trk), dtype=np.float64)
    d_low = denom_all - P
    m_low = d_low > 0.0
    f_low[m_low] = P[m_low] / d_low[m_low]

    P_plus_K = P + K
    f_high = np.zeros((num_gt, num_trk), dtype=np.float64)
    d_high = denom_all - P_plus_K
    m_high = d_high > 0.0
    f_high[m_high] = P_plus_K[m_high] / d_high[m_high]

    stats = {
        "ref_accepted_edges": 0,
        "certified": 0,
        "uncertified": 0,
        "changed_edges": 0,
        "switched_edges": 0,
        "lost_match_edges": 0,
        "violations": 0,
        "s1_total": 0, "s1_certified": 0, "s1_uncertified": 0, "s1_changed": 0, "s1_violations": 0,
        "s2_total": 0, "s2_certified": 0, "s2_uncertified": 0, "s2_changed": 0, "s2_violations": 0,
    }
    certified_edge_map = {}

    for t in range(k):
        g_t = np.asarray(data_ref["gt_ids"][t], dtype=np.int64)
        p_t = np.asarray(data_ref["tracker_ids"][t], dtype=np.int64)
        if len(g_t) == 0 or len(p_t) == 0:
            continue
        S = np.asarray(data_ref["similarity_scores"][t])
        asg_ref = res_ref["frame_assignments"][t]
        asg_intv = res_intv["frame_assignments"][t]
        intv_by_r = {int(r): int(c) for r, c in zip(asg_intv["rows"], asg_intv["cols"])}

        # Construct interval weight matrix W_t: L on M_ref edges, H off M_ref
        L_t = S * f_low[g_t[:, np.newaxis], p_t[np.newaxis, :]]
        H_t = S * f_high[g_t[:, np.newaxis], p_t[np.newaxis, :]]
        W_t = H_t.copy()
        for r_m, c_m in zip(asg_ref["rows"], asg_ref["cols"]):
            W_t[r_m, c_m] = L_t[r_m, c_m]
        w_M = float(sum(W_t[r_m, c_m] for r_m, c_m in zip(asg_ref["rows"], asg_ref["cols"])))

        for r_m, c_m in zip(asg_ref["rows"], asg_ref["cols"]):
            r_i, c_i = int(r_m), int(c_m)
            if S[r_i, c_i] < alpha - EPS:
                continue
            cand_cnt = int((S[r_i, :] >= alpha - EPS).sum())
            gap, inf_ex = forbid_edge_and_resolve(W_t, r_i, c_i, w_M)
            is_cert = (inf_ex or (gap > STRICT_GAP_TOL))

            ci = intv_by_r.get(r_i)
            acc_i = (ci is not None) and (S[r_i, ci] >= alpha - EPS)
            switched = acc_i and (ci != c_i)
            lost = not acc_i
            changed = switched or lost
            violated = is_cert and changed

            stats["ref_accepted_edges"] += 1
            stats["certified"] += int(is_cert)
            stats["uncertified"] += int(not is_cert)
            stats["changed_edges"] += int(changed)
            stats["switched_edges"] += int(switched)
            stats["lost_match_edges"] += int(lost)
            stats["violations"] += int(violated)

            prefix_k = "s1" if cand_cnt == 1 else "s2"
            stats[f"{prefix_k}_total"] += 1
            stats[f"{prefix_k}_certified"] += int(is_cert)
            stats[f"{prefix_k}_uncertified"] += int(not is_cert)
            stats[f"{prefix_k}_changed"] += int(changed)
            stats[f"{prefix_k}_violations"] += int(violated)

            orig_gid = int(orig_gt_ids[int(g_t[r_i])])
            certified_edge_map[(t + 1, orig_gid)] = bool(is_cert)

    stats["certificate_seconds"] = round(time.perf_counter() - t0, 4)
    stats["sequence"] = seq
    stats["certified_edge_map"] = certified_edge_map
    return stats


def clear_prefix_replay(data: dict, k: int, orig_gt_ids: list[int], orig_trk_ids: list[int], threshold: float = 0.5) -> dict:
    """Sequential CLEAR matching over prefix frames 0..k-1 mapping (frame, orig_gid) -> orig_tid or None."""
    num_gt = int(data["num_gt_ids"])
    prev_timestep_trk = np.full(num_gt, np.nan)
    out = {}
    for t in range(k):
        g_t = np.asarray(data["gt_ids"][t], dtype=np.int64)
        p_t = np.asarray(data["tracker_ids"][t], dtype=np.int64)
        S = np.asarray(data["similarity_scores"][t], dtype=np.float64)
        matched = {}
        if len(g_t) > 0 and len(p_t) > 0:
            smat = 1000.0 * (p_t[np.newaxis, :] == prev_timestep_trk[g_t[:, np.newaxis]]) + S
            smat[S < threshold - EPS] = 0.0
            rows, cols = linear_sum_assignment(-smat)
            keep = smat[rows, cols] > EPS
            for r, c in zip(rows[keep], cols[keep]):
                matched[int(g_t[r])] = int(p_t[c])
        prev_timestep_trk[:] = np.nan
        for g_int in g_t:
            g_v = int(g_int)
            orig_gid = int(orig_gt_ids[g_v])
            if g_v in matched:
                t_v = matched[g_v]
                prev_timestep_trk[g_v] = t_v
                out[(t + 1, orig_gid)] = int(orig_trk_ids[t_v])
            else:
                out[(t + 1, orig_gid)] = None
    return out
