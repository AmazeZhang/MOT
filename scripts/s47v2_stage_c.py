#!/usr/bin/env python3
"""S47 v2 Stage C (CPU-only): verify all 272+88+88 B hashes BEFORE GT, TrackEval once on 34 conditions, anchor parity, gates, effects, residuals & export."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47r_common import enforce_cpu_only

enforce_cpu_only()

from s47r_common import (
    EXECUTION_ORDER,
    FLOAT_METRICS,
    INT_METRICS,
    ROOT,
    SCORE_PY,
    VIEWS,
    load_motion_dev8,
    max_rss_mib,
    now,
    read_csv_dicts,
    read_json,
    run_subproc,
    select_winner_and_evaluate_gates,
    sha256_file,
    write_csv,
    write_json,
)
from s47v2_runtime import RUN, check_sources, check_wall_disk
from s47v2_report import score_views, verify_b_lock
import s47r_residuals
from s47r_residuals import (
    build_uniform_det_gt_maps,
    compute_common_detection_and_pairs,
    compute_coverage_and_k_tables,
    compute_residual_profile_and_cases,
)


def _check_historical_parity(scores: dict, dev8: list[str]) -> tuple[list[dict], bool]:
    s40_agg = {r["condition"]: r for r in read_csv_dicts(ROOT / "reports/diagnostics/s40_m3_output_controls_v1_20261215/aggregate_metrics.csv")}
    s40_seq = {(r["condition"], r["sequence"]): r for r in read_csv_dicts(ROOT / "reports/diagnostics/s40_m3_output_controls_v1_20261215/per_sequence_metrics.csv")}
    s42_agg = {r["condition"]: r for r in read_csv_dicts(ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/aggregate_metrics.csv")}
    s42_seq = {(r["condition"], r["sequence"]): r for r in read_csv_dicts(ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/per_sequence_metrics.csv")}

    pairs = [
        ("S0_RAW", "A0", s40_agg["A0"], {s: s40_seq[("A0", s)] for s in dev8}),
        ("S0_MIX", "MIX", s42_agg["MIX"], {s: s42_seq[("MIX", s)] for s in dev8}),
        ("S0_DET", "DET", s42_agg["DET"], {s: s42_seq[("DET", s)] for s in dev8}),
        ("REF_MK3", "MK3", s42_agg["MK3"], {s: s42_seq[("MK3", s)] for s in dev8}),
    ]
    rows = []
    all_ok = True
    for cond_new, hist_name, h_agg, h_seqs in pairs:
        for scope_seq in ["COMBINED_SEQ", *dev8]:
            obs = scores[cond_new]["COMBINED_SEQ"] if scope_seq == "COMBINED_SEQ" else scores[cond_new]["per_sequence"][scope_seq]
            ref = h_agg if scope_seq == "COMBINED_SEQ" else h_seqs[scope_seq]
            max_fdiff = max(abs(float(obs[m]) - float(ref[m])) for m in FLOAT_METRICS)
            int_eq = all(int(obs[m]) == int(ref[m]) for m in INT_METRICS)
            passed = (max_fdiff <= 1e-5) and int_eq
            if not passed:
                all_ok = False
            rows.append(
                {
                    "condition": cond_new,
                    "historical_anchor": hist_name,
                    "sequence": scope_seq,
                    "obs_hota": repr(float(obs["HOTA"])),
                    "ref_hota": repr(float(ref["HOTA"])),
                    "max_float_abs_diff": max_fdiff,
                    "exact_int_counts": int_eq,
                    "passed": passed,
                }
            )
    return rows, all_ok


def main() -> int:
    check_sources()
    # All inherited diagnostic path lookups are confined to this process and v2 run.
    s47r_residuals.RUN = RUN
    t0 = time.perf_counter()
    started_at = now()
    st_b = RUN / "stage_b"
    st_c = RUN / "stage_c"
    if st_c.exists():
        raise FileExistsError(f"Stage C directory already exists (no silent overwrite): {st_c}")
    st_c.mkdir(parents=True, exist_ok=False)

    sum_b = read_json(st_b / "stage_b_summary.json")
    assert sum_b["decision"] == "PASS_TO_C"
    lock_b = read_json(st_b / "prediction_lock.json")
    assert sha256_file(st_b / "prediction_lock.json") == sum_b["prediction_lock_sha256"]

    # MANDATORY BEFORE FIRST GT ACCESS: verify all 272 predictions + 88 caches + 88 ledgers & uniqueness
    pre_gt_check = verify_b_lock(st_b, lock_b)
    write_json(st_c / "pre_gt_lock_verification.json", pre_gt_check)

    dev8 = load_motion_dev8()
    all_34_conds = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]
    assert len(all_34_conds) == 34

    # 1. Run TrackEval official scoring ONCE across all 34 locked conditions
    raw_scores_json = st_c / "scores_all_34.json"
    write_json(st_c / "gt_phase_opened.json", {"gt_role": "official evaluation and post-lock diagnostics", "at": now(), "lock_sha256": sum_b["prediction_lock_sha256"]})
    att_score = run_subproc(
        "stage_c_trackeval_34",
        [
            str(SCORE_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "score",
            "--tracker-root",
            str(st_b / "predictions"),
            "--conditions",
            ",".join(all_34_conds),
            "--seqs",
            ",".join(dev8),
            "--eval-dir",
            str(st_c / "eval_dev8_34"),
            "--out-json",
            str(raw_scores_json),
        ],
        RUN / "attempts",
    )
    assert att_score["exit_code"] == 0, f"TrackEval failed: {att_score}"
    raw = read_json(raw_scores_json)
    scores = raw["scores"]
    assert raw["conditions"] == all_34_conds and raw["seqs"] == dev8
    agg_by_cond, seq_by_cond = score_views(scores)
    assert set(agg_by_cond) == set(all_34_conds) and set(seq_by_cond) == set(all_34_conds)
    assert all(set(rows) == set(dev8) for rows in seq_by_cond.values())

    # 2. Export dev8 official pedestrian GT (only after prediction locks passed!)
    dev8_gt_npz = st_c / "dev8_gt.npz"
    att_gt = run_subproc(
        "stage_c_export_dev8_gt",
        [
            str(SCORE_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "export-gt",
            "--seqs",
            ",".join(dev8),
            "--out-npz",
            str(dev8_gt_npz),
            "--tmp-dir",
            str(st_c / "_tmp_gt_dev8"),
        ],
        RUN / "attempts",
    )
    assert att_gt["exit_code"] == 0, f"dev8 GT export failed: {att_gt}"

    # 3. Verify 4 historical anchor conditions BEFORE winner selection
    parity_rows, parity_ok = _check_historical_parity(scores, dev8)
    write_csv(st_c / "anchor_parity.csv", list(parity_rows[0].keys()), parity_rows)
    if not parity_ok:
        write_json(st_c / "stage_c_summary.json", {"stage": "C", "decision": "INCONCLUSIVE", "reason": "HISTORICAL_PARITY_FAILED", "historical_parity_ok": False, "attempts": [att_score, att_gt]})
        raise RuntimeError("Stage C aborted: historical anchor parity check failed!")

    # 4. Select unique W on MIX ONLY + evaluate 18 conjunctive gates
    w_arm, gate_rows, all_18_pass = select_winner_and_evaluate_gates(agg_by_cond, seq_by_cond, dev8)
    w_cond = f"{w_arm}_MIX"
    w_comb = scores[w_cond]["COMBINED_SEQ"]

    # 5. Inactive mechanism disclosures & coverage tables
    cov_rows, k_rows = compute_coverage_and_k_tables(dev8)
    inactive_disclosures = []
    cov_by_arm: dict[str, dict[str, int]] = {}
    for cr in cov_rows:
        ca = cov_by_arm.setdefault(cr["arm"], {"acm_promotions": 0, "acm_extra_reads": 0, "motion_suppressions": 0, "negative_points": 0, "same_frame_rechecks": 0, "reprompted": 0})
        for k in ca:
            ca[k] += int(cr[k])
    for arm, cs in cov_by_arm.items():
        if arm in ("S2", "S4", "S6", "S7") and cs["acm_extra_reads"] == 0:
            inactive_disclosures.append(f"{arm} had 0 acm_extra_reads")
        if arm in ("S3", "S5", "S6", "S7") and cs["motion_suppressions"] == 0:
            inactive_disclosures.append(f"{arm} had 0 motion_suppressions")
        if arm in ("S1", "S4", "S5", "S7") and cs["negative_points"] == 0:
            inactive_disclosures.append(f"{arm} had 0 negative_points")

    # 7. Residual diagnostics on MIX ONLY (unique(S0, S7, W))
    gt_npz = np.load(dev8_gt_npz)
    uniform_maps = build_uniform_det_gt_maps(gt_npz, dev8)
    common_rows, pair_events = compute_common_detection_and_pairs(dev8, uniform_maps)

    profile_arms = []
    for cand in ("S0", "S7", w_arm):
        if cand not in profile_arms:
            profile_arms.append(cand)
    arm_hota_deltas_vs_s0 = {
        arm: {
            seq: float(scores[f"{arm}_MIX"]["per_sequence"][seq]["HOTA"]) - float(scores["S0_MIX"]["per_sequence"][seq]["HOTA"])
            for seq in dev8
        }
        for arm in profile_arms
    }
    residual_rows, idsw_flag_rows, case_rows = compute_residual_profile_and_cases(
        profile_arms=profile_arms,
        dev8=dev8,
        uniform_maps=uniform_maps,
        pair_events=pair_events,
        arm_hota_deltas_vs_s0=arm_hota_deltas_vs_s0,
        official_seq_scores=scores,
    )

    write_csv(st_c / "gates.csv", list(gate_rows[0].keys()), gate_rows)
    write_csv(st_c / "coverage.csv", list(cov_rows[0].keys()), cov_rows)
    write_csv(st_c / "k_age_and_recovery_crosstab.csv", list(k_rows[0].keys()), k_rows)
    write_csv(st_c / "common_detection.csv", list(common_rows[0].keys()), common_rows)
    write_csv(st_c / "residual_counts.csv", list(residual_rows[0].keys()), residual_rows)

    idsw_cols = [
        "arm", "sequence", "frame", "gt_id", "previous_frame", "previous_tid", "current_tid", "gap",
        "gap_bin", "candidate_available", "birth_rejected", "duplicate_birth", "raw_collision",
        "reciprocal_swap", "prior_write_disagreement", "unclassified", "trace_key",
    ]
    idsw_gz = st_c / "idsw_flags.csv.gz"
    tmp_gz = idsw_gz.with_suffix(".gz.tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8", newline="") as gf:
        wi = csv.DictWriter(gf, fieldnames=idsw_cols, lineterminator="\n")
        wi.writeheader()
        for r in idsw_flag_rows:
            wi.writerow(r)
    tmp_gz.replace(idsw_gz)

    with (st_c / "pair_cases.jsonl").open("w", encoding="utf-8") as cf:
        for item in case_rows:
            cf.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")

    decision = "ELIGIBLE_FOR_SEPARATE_CONFIRMATION" if all_18_pass else "STOP_LIFECYCLE_V1"
    wall_s = time.perf_counter() - t0
    disk_gib = check_wall_disk("C")

    summary = {
        "at": now(),
        "started_at": started_at,
        "stage": "C",
        "decision": decision,
        "passed_all_18_gates": all_18_pass,
        "gates_passed_count": sum(1 for g in gate_rows if g["passed"]),
        "historical_parity_ok": parity_ok,
        "pre_gt_lock_verified": pre_gt_check,
        "gpu_probed": False,
        "gpu_hours": 0.0,
        "wall_seconds": round(wall_s, 4),
        "raw_wall_seconds": wall_s,
        "new_disk_gib": round(disk_gib, 6),
        "max_rss_mib": round(max_rss_mib(), 2),
        "winner_arm": w_arm,
        "winner_cond": w_cond,
        "winner_combined_seq": w_comb,
        "profile_arms": profile_arms,
        "inactive_disclosures": inactive_disclosures,
        "attempts": [att_score, att_gt],
    }
    write_json(st_c / "stage_c_summary.json", summary)

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
