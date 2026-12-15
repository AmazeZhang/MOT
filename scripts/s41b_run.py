#!/usr/bin/env python3
"""S41-B Master Orchestrator: B0 -> B1 -> B2 -> B3 -> B4 EXPORT (CPU-only, stops unconditionally after export)."""

import argparse
import csv
import importlib.metadata as importlib_md
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

from s41b_common import (
    CONDITIONS,
    COND_SPEC,
    ID,
    METRICS,
    PAIRS,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S01_PY,
    S40_ID,
    S40_TRACKEVAL,
    S41A_BUNDLE,
    SEQS,
    SPLIT,
    enforce_cpu_only,
    git_info,
    now,
    read_json,
    sha256_file,
    spec,
    write_csv,
    write_json,
)


def _cpu_env() -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[v] = "4"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def _run_attempt(
    attempt_id: str,
    cmd: list[str],
    log_dir: Path,
    *,
    parent_attempt_id: str | None = None,
    supersedes: str | None = None,
    reused_artifacts: list[str] | None = None,
) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_p = log_dir / "stdout.log"
    t0 = time.perf_counter()
    started = now()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=_cpu_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    ended = now()
    stdout_p.write_text(proc.stdout, encoding="utf-8")
    rec = {
        "run_id": ID,
        "attempt_id": attempt_id,
        "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
        "started_at": started,
        "ended_at": ended,
        "command": " ".join(cmd),
        "cwd": str(ROOT),
        "exit_code": int(proc.returncode),
        "elapsed_seconds": elapsed,
        "failure_reason": None if proc.returncode == 0 else proc.stdout[-2000:],
        "parent_attempt_id": parent_attempt_id,
        "supersedes": supersedes,
        "reused_artifacts": list(reused_artifacts or []),
    }
    write_json(log_dir / "result.json", rec)
    return rec


def _env_packages() -> dict:
    pkgs = sorted(((d.metadata.get("Name") or d.name or ""), d.version) for d in importlib_md.distributions())
    key_pkgs = {n: v for n, v in pkgs if n.lower() in ("numpy", "scipy", "pyyaml", "torch", "motmetrics", "pytest")}
    return {
        "python_path": sys.executable,
        "python_version": platform.python_version(),
        "package_count": len(pkgs),
        "key_packages": key_pkgs,
    }


def _export_b4(run_started_at: str, wall_t0: float, attempts: list[dict], *, export_attempt_id: str = "s41b_b4_export_r1", supersedes_export: str | None = None) -> None:
    b4_t0 = time.perf_counter()
    b4_started = now()
    proto = spec()
    seq_lengths = {str(k): int(v) for k, v in proto["source"]["sequence_lengths"].items()}
    REPORT.mkdir(parents=True, exist_ok=True)

    b0 = read_json(RUN / "b0_summary.json") if (RUN / "b0_summary.json").exists() else None
    b1 = read_json(RUN / "b1_summary.json") if (RUN / "b1_summary.json").exists() else None
    b2 = read_json(RUN / "b2_summary.json") if (RUN / "b2_summary.json").exists() else None
    b2_th = read_json(RUN / "b2_threshold_parity.json") if (RUN / "b2_threshold_parity.json").exists() else None
    b3 = read_json(RUN / "b3_summary.json") if (RUN / "b3_summary.json").exists() else None
    b3_tbl = read_json(RUN / "b3_tables.json") if (RUN / "b3_tables.json").exists() else None

    superseded_ids = {a.get("supersedes") for a in attempts if a.get("supersedes")}
    active_attempts = [a for a in attempts if a["attempt_id"] not in superseded_ids]
    all_stages_ok = all(a["status"] == "COMPLETED" for a in active_attempts) and bool(b0 and b0.get("passed")) and bool(b1 and b1.get("passed")) and bool(b2 and b2.get("passed")) and bool(b3 and b3.get("passed_integrity"))
    decision = b3["decision"] if (all_stages_ok and b3) else proto["B"]["missing_or_parity_failure"]
    status_str = "COMPLETED" if all_stages_ok else "FAILED_OR_INCONCLUSIVE"

    # 1. Official TrackEval aggregate_metrics.csv (4 rows) and per_sequence_metrics.csv (32 rows)
    agg_cols = ["run_id", "condition", "seed", "scope_id", "sequence", "status", "num_frames", *METRICS, "source_artifact_id", "source_locator", "missing_reason"]
    agg_rows, pseq_rows = [], []
    if b2:
        for cond in CONDITIONS:
            seed = COND_SPEC[cond]["seed"]
            m = b2["official_scores"][cond]["COMBINED_SEQ"]
            agg_rows.append({
                "run_id": ID, "condition": cond, "seed": seed, "scope_id": "motion_dev8",
                "sequence": "COMBINED_SEQ", "status": "COMPLETED", "num_frames": 7565,
                **{k: m[k] for k in METRICS},
                "source_artifact_id": "b2_summary", "source_locator": f"official_scores.{cond}.COMBINED_SEQ", "missing_reason": "",
            })
            for seq in SEQS:
                sm = b2["official_scores"][cond]["per_sequence"][seq]
                pseq_rows.append({
                    "run_id": ID, "condition": cond, "seed": seed, "scope_id": "motion_dev8",
                    "sequence": seq, "status": "COMPLETED", "num_frames": seq_lengths[seq],
                    **{k: sm[k] for k in METRICS},
                    "source_artifact_id": "b2_summary", "source_locator": f"official_scores.{cond}.per_sequence.{seq}", "missing_reason": "",
                })
    else:
        for cond in CONDITIONS:
            seed = COND_SPEC[cond]["seed"]
            agg_rows.append({
                "run_id": ID, "condition": cond, "seed": seed, "scope_id": "motion_dev8",
                "sequence": "COMBINED_SEQ", "status": "NOT_RUN", "num_frames": 7565,
                **{k: "" for k in METRICS},
                "source_artifact_id": "b2_summary", "source_locator": "", "missing_reason": "B2 not completed",
            })
            for seq in SEQS:
                pseq_rows.append({
                    "run_id": ID, "condition": cond, "seed": seed, "scope_id": "motion_dev8",
                    "sequence": seq, "status": "NOT_RUN", "num_frames": seq_lengths[seq],
                    **{k: "" for k in METRICS},
                    "source_artifact_id": "b2_summary", "source_locator": "", "missing_reason": "B2 not completed",
                })
    write_csv(REPORT / "aggregate_metrics.csv", agg_rows, agg_cols)
    write_csv(REPORT / "per_sequence_metrics.csv", pseq_rows, agg_cols)

    # 2. threshold_parity.csv (4 x 9 x 19 = 684)
    if b2_th:
        th_cols = ["condition", "sequence", "alpha", "official_TP", "ind_TP", "diff_TP", "official_FN", "ind_FN", "diff_FN", "official_FP", "ind_FP", "diff_FP", "official_DetA", "ind_DetA", "diff_DetA", "official_AssA", "ind_AssA", "diff_AssA", "official_HOTA", "ind_HOTA", "diff_HOTA", "passed"]
        write_csv(REPORT / "threshold_parity.csv", b2_th["rows"], th_cols)

    # 3. prefix_pairs.csv (2 x 9 x 19 = 342), certificates.csv (2 x 9 = 18), leave_one_out.csv (2 x 8 = 16), controls.json, cases.jsonl
    if b3 and b3_tbl:
        pp_cols = ["pair", "ref", "intv", "sequence", "cutoff_k", "alpha", "gt_frames_prefix", "same_id", "diff_id", "strict_diff_id", "ambiguous_diff_id", "ref_only_matched", "int_only_matched", "both_unmatched", "both_accepted", "rate_per_1000", "ref_prefix_AssA", "intv_prefix_AssA", "delta_prefix_AssA", "ref_prefix_TP", "intv_prefix_TP"]
        write_csv(REPORT / "prefix_pairs.csv", b3_tbl["prefix_pairs_rows"], pp_cols)

        cert_cols = ["pair", "ref", "intv", "sequence", "ref_accepted_edges", "certified", "uncertified", "certified_rate", "changed_edges", "switched_edges", "lost_match_edges", "violations", "s1_total", "s1_certified", "s1_uncertified", "s1_changed", "s1_violations", "s2_total", "s2_certified", "s2_uncertified", "s2_changed", "s2_violations", "certificate_seconds"]
        write_csv(REPORT / "certificates.csv", b3_tbl["certificates_rows"], cert_cols)

        loo_cols = ["pair", "held_out_sequence", "strict_diff_id", "both_accepted", "rate_per_1000", "seqs_with_strict_change_of_7", "ref_prefix_AssA", "intv_prefix_AssA", "delta_prefix_AssA", "abs_delta_prefix_AssA"]
        write_csv(REPORT / "leave_one_out.csv", b3_tbl["leave_one_out_rows"], loo_cols)

        with (REPORT / "cases.jsonl").open("w", encoding="utf-8") as cf:
            for cobj in b3_tbl["cases"]:
                cf.write(json.dumps(cobj, ensure_ascii=False, allow_nan=False) + "\n")

        write_json(REPORT / "controls.json", {
            "schema_version": "mot-report-v1",
            "positive_witness_and_unit_controls_b1": b1["checks"] if b1 else None,
            "negative_controls_b3": b3["negative_controls"],
        })

    # 4. diagnostics.json
    stats = []
    pseq_stats = []
    if b3 and b3_tbl:
        for pair_id in ("R0_vs_X0", "R3_vs_X3"):
            ps = b3["pair_summaries_alpha_050"][pair_id]
            stats.extend([
                {
                    "name": f"{pair_id}_strict_switch_rate_per_1000",
                    "definition": "1000 * strict_diff_id / both_accepted across prefix frames at alpha=0.50",
                    "value": ps["rate_per_1000"],
                    "unit": "per_1000_both_accepted",
                    "numerator": ps["strict_diff_id"],
                    "denominator": ps["both_accepted"],
                    "scope": "motion_dev8_prefix",
                    "gt_role": "offline_hota_prefix_audit_only",
                    "source": f"prefix_pairs_csv:pair={pair_id},sequence=COMBINED_SEQ,alpha=0.50",
                },
                {
                    "name": f"{pair_id}_sequences_with_strict_change",
                    "definition": "Count of sequences in motion_dev8 with >=1 strict prefix switch at alpha=0.50",
                    "value": ps["sequences_with_strict_change"],
                    "unit": "sequences",
                    "numerator": ps["sequences_with_strict_change"],
                    "denominator": 8,
                    "scope": "motion_dev8_prefix",
                    "gt_role": "offline_hota_prefix_audit_only",
                    "source": f"prefix_pairs_csv:pair={pair_id},alpha=0.50",
                },
                {
                    "name": f"{pair_id}_delta_prefix_AssA_points",
                    "definition": "intv_prefix_AssA - ref_prefix_AssA using prefix-only lengths/TPs and full-video prefix assignments at alpha=0.50",
                    "value": ps["delta_prefix_AssA"],
                    "unit": "percentage_points",
                    "numerator": None,
                    "denominator": None,
                    "scope": "motion_dev8_prefix",
                    "gt_role": "offline_hota_prefix_audit_only",
                    "source": f"prefix_pairs_csv:pair={pair_id},sequence=COMBINED_SEQ,alpha=0.50",
                },
            ])
        for row in b3_tbl["prefix_pairs_rows"]:
            if row["sequence"] != "COMBINED_SEQ" and row["alpha"] == "0.50":
                pseq_stats.append({
                    "sequence": row["sequence"],
                    "name": f"{row['pair']}_strict_switches_alpha050",
                    "definition": "Strict prefix switches (both optimal-exclusion gaps > 1e-10) over both_accepted at alpha=0.50",
                    "value": row["rate_per_1000"],
                    "unit": "per_1000_both_accepted",
                    "numerator": row["strict_diff_id"],
                    "denominator": row["both_accepted"],
                    "scope": "motion_dev8_prefix",
                    "gt_role": "offline_hota_prefix_audit_only",
                    "source": f"prefix_pairs_csv:pair={row['pair']},sequence={row['sequence']},alpha=0.50",
                })

    write_json(REPORT / "diagnostics.json", {
        "schema_version": "mot-report-v1",
        "status": status_str,
        "decision": decision,
        "comparison_type": "fixed_prefix_suffix_geometry_intervention_hota_audit",
        "unit_of_analysis": "per_sequence_and_COMBINED_SEQ_prefix_GT_object_frames",
        "gate_checks_R0_vs_X0": b3["gate_checks_R0_vs_X0"] if b3 else None,
        "scientific_gate_passed": b3["scientific_gate_passed"] if b3 else None,
        "pair_summaries_alpha_050": b3["pair_summaries_alpha_050"] if b3 else None,
        "zero_strata_at_050": b3["zero_strata_at_050"] if b3 else None,
        "statistics": stats,
        "per_sequence_statistics": pseq_stats,
        "limitations": [
            "motion_dev8 was repeatedly inspected in S35-S40 and overlaps YOLOX-X train40 fine-tuning; SAM 2.1 pretraining overlap unknown.",
            "R0/X0 and R3/X3 share identical upstream SAM 2.1 tracking IDs rather than independent tracker families.",
            "Diagnostic prefix_AssA isolates prefix-only length and match effects under full-video matching and does not replace official TrackEval COMBINED_SEQ.",
            "Stability certificates use interval bounds [P, P+K] per pair independently of simultaneous feasibility constraints and may be conservative.",
        ],
    })

    # 5. environment_summary.json & dirty_source_record.json
    write_json(REPORT / "environment_summary.json", {
        "at": now(),
        "cuda_visible_devices": "",
        "cpu_only_enforced": True,
        "gpu_probed": False,
        "max_total_cpu_threads": 8,
        "s01_motip_env": _env_packages(),
    })

    ginfo = git_info(ROOT)
    s41b_scripts = [
        ROOT / "scripts/s41b_common.py",
        ROOT / "scripts/s41b_matcher.py",
        ROOT / "scripts/s41b_stages.py",
        ROOT / "scripts/s41b_run.py",
        PROTOCOL,
        SPLIT,
    ]
    write_json(REPORT / "dirty_source_record.json", {
        "at": now(),
        **ginfo,
        "files": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in s41b_scripts},
    })

    # 6. CSV parity verification & checks.json
    max_csv_diff = 0.0
    csv_cov_ok = bool(b2)
    if b2:
        for r in agg_rows:
            src = b2["official_scores"][r["condition"]]["COMBINED_SEQ"]
            for k in METRICS:
                max_csv_diff = max(max_csv_diff, abs(float(r[k]) - float(src[k])))
        for r in pseq_rows:
            src = b2["official_scores"][r["condition"]]["per_sequence"][r["sequence"]]
            for k in METRICS:
                max_csv_diff = max(max_csv_diff, abs(float(r[k]) - float(src[k])))

    prior_s = sum(float(a.get("elapsed_seconds") or 0.0) for a in attempts if a.get("attempt_id") in ("s41b_b0_r1", "s41b_b1_r1", "s41b_b2_r1", "s41b_b4_export_r1"))
    wall_s = round((prior_s + (time.perf_counter() - wall_t0)) if supersedes_export else (time.perf_counter() - wall_t0), 3)
    disk_bytes = sum(f.stat().st_size for f in RUN.rglob("*") if f.is_file() and not f.is_symlink())
    disk_gib = disk_bytes / (1024 ** 3)
    stage_peaks = {
        "B0": b0.get("peak_ram_gib") if b0 else None,
        "B1": b1.get("peak_ram_gib") if b1 else None,
        "B2": b2.get("peak_ram_gib") if b2 else None,
        "B3": b3.get("peak_ram_gib") if b3 else None,
        "B4": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 4),
    }
    max_peak_gib = max((v for v in stage_peaks.values() if v is not None), default=0.0)

    checks_list = [
        {"name": "b0_source_hashes_and_prefix_preproc_parity", "status": "PASS" if (b0 and b0.get("passed")) else "FAIL", "command": "Verify S41-A receipt, 24 S40 files, lock 32 files, verify ID remap/GT/prefix similarity parity", "evidence": ["run_manifest.json"], "scope": "motion_dev8"},
        {"name": "b1_unit_and_two_frame_positive_witness", "status": "PASS" if (b1 and b1.get("passed")) else "FAIL", "command": "Empty frame, tie, 2x3/3x2, duplicate ID error, 1x1 +inf exclusion, 2-frame strict witness", "evidence": ["controls.json"], "scope": "synthetic_fixtures"},
        {"name": "b2_s40_parity_and_684_threshold_parity", "status": "PASS" if (b2 and b2["s40_parity"]["passed"] and b2["threshold_parity_684"]["passed"]) else "FAIL", "command": f"S40 max_diff={b2['s40_parity']['max_ratio_abs_diff'] if b2 else 'NA'}, 684-row max_diff={b2['threshold_parity_684']['max_ratio_diff_points'] if b2 else 'NA'}", "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv", "threshold_parity.csv"], "scope": "motion_dev8_19_alphas"},
        {"name": "b3_negative_controls_and_zero_cert_violations", "status": "PASS" if (b3 and b3.get("passed_integrity")) else "FAIL", "command": "identity_copy, prefix_only, frozen_global_alignment, clear_prefix, 0 certificate violations", "evidence": ["controls.json", "certificates.csv"], "scope": "motion_dev8_prefix"},
        {"name": "csv_export_matches_source", "status": "PASS" if (csv_cov_ok and max_csv_diff < 1e-9) else "FAIL", "command": f"agg={len(agg_rows)}/4 pseq={len(pseq_rows)}/32 max_abs_diff={max_csv_diff:.3e}", "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv"], "scope": "motion_dev8"},
        {"name": "cpu_only_resource_bounds", "status": "PASS" if (wall_s <= 14400.0 and max_peak_gib <= 16.0 and disk_gib <= 3.0) else "FAIL", "command": f"wall={wall_s}s <= 14400s, max_peak_ram={max_peak_gib} GiB <= 16.0, new_disk={disk_gib:.4f} GiB <= 3.0", "evidence": ["environment_summary.json", "run_manifest.json"], "scope": "all_stages"},
    ]
    write_json(REPORT / "checks.json", {
        "schema_version": "mot-report-v1",
        "status": "PASS" if all(c["status"] == "PASS" for c in checks_list) else "FAIL",
        "executed_at": now(),
        "reviewer_or_process": "scripts/s41b_run.py",
        "checks": checks_list,
    })

    # Record B4 export attempt right before writing final run_manifest.json
    b4_rec = {
        "run_id": ID,
        "attempt_id": export_attempt_id,
        "status": "COMPLETED",
        "started_at": b4_started,
        "ended_at": now(),
        "command": " ".join(sys.argv),
        "cwd": str(ROOT),
        "exit_code": 0,
        "elapsed_seconds": round(time.perf_counter() - b4_t0, 3),
        "failure_reason": None,
        "parent_attempt_id": supersedes_export,
        "supersedes": supersedes_export,
        "reused_artifacts": ["b0_summary", "b1_summary", "b2_summary", "b3_summary"],
    }
    write_json(RUN / "attempts" / export_attempt_id / "result.json", b4_rec)
    all_attempts = [*attempts, b4_rec]

    # 7. run_manifest.json
    write_json(REPORT / "run_manifest.json", {
        "schema_version": "mot-report-v1",
        "experiment_id": ID,
        "status": status_str,
        "stage": "B4_EXPORT_STOP",
        "created_at": now(),
        "decision": decision,
        "decision_reason": (
            f"R0_vs_X0 prefix strict switch rate={b3['pair_summaries_alpha_050']['R0_vs_X0']['rate_per_1000']:.4f}/1000 "
            f"({b3['pair_summaries_alpha_050']['R0_vs_X0']['strict_diff_id']}/{b3['pair_summaries_alpha_050']['R0_vs_X0']['both_accepted']}), "
            f"seqs_with_strict_change={b3['pair_summaries_alpha_050']['R0_vs_X0']['sequences_with_strict_change']}/8, "
            f"|delta_prefix_AssA|={b3['pair_summaries_alpha_050']['R0_vs_X0']['abs_delta_prefix_AssA']:.4f}, "
            f"gates={b3['gate_checks_R0_vs_X0']}, integrity_ok={b3['passed_integrity']}."
        ) if (b3 and all_stages_ok) else "Stage failed or parity check did not pass; exported INCONCLUSIVE diagnostics.",
        "protocol": {
            "path": str(PROTOCOL.relative_to(ROOT)),
            "sha256": sha256_file(PROTOCOL),
            "frozen_at": "2026-12-15",
            "known_results_at_freeze": ["S35", "S36", "S36-rev2", "S37", "S38", "S39", "S40", "S41-A"],
            "deviations": [],
        },
        "code": {
            "commit": ginfo["head_commit"],
            "dirty": ginfo["dirty"],
            "source_index_artifact_id": "dirty_source_record",
            "dirty_patch_artifact_id": None,
            "untracked_source_artifact_ids": ["s41b_common", "s41b_matcher", "s41b_stages", "s41b_run"],
            "third_party_locks": [b0["evaluator_resolution"] if b0 else "unresolved"],
            "evaluator": f"{S40_TRACKEVAL} (MOTIP TrackEval MotChallenge2DBox + HOTA/CLEAR/Identity)",
            "independent_auditor": "scripts/s41b_matcher.py",
        },
        "inputs": {
            "dataset": "DanceTrack",
            "dataset_revision": "a0ba42ac690c41e9850a20e76a0b9450a6fb6a47",
            "split_manifest": str(SPLIT.relative_to(ROOT)),
            "split_sha256": sha256_file(SPLIT),
            "s41a_receipt_sha256": sha256_file(S41A_BUNDLE / "artifacts.json"),
            "s40_source_dir": f"/media/imc/data/mot-data/runs/{S40_ID}/predictions",
            "weights": [],
            "gt_usage": "GT accessed offline strictly after locking all 32 condition files for B0 preprocessing check, B2 official TrackEval, and B3 prefix audit.",
        },
        "scopes": [
            {
                "scope_id": "motion_dev8",
                "dataset_split": "train_subset_8",
                "sequences": list(SEQS),
                "frame_ranges": "1..seqLength (prefix 1..floor(T/2), suffix floor(T/2)+1..T)",
                "purpose": "offline fixed-prefix suffix-geometry HOTA alignment audit",
                "previous_use": "S35-S40 repeated dev set",
                "weight_overlap_status": "in_yolox_train40_no_fresh_holdout_claim",
                "evaluator_config_artifact_id": "b0_summary",
            }
        ],
        "conditions": [
            {
                "condition": c,
                "description": f"prefix={COND_SPEC[c]['prefix']} (1..floor(T/2)), suffix={COND_SPEC[c]['suffix']} (floor(T/2)+1..T)",
                "config_artifact_id": "b0_summary",
                "baseline_condition": "R0" if c in ("R0", "X0") else "R3",
                "changed_factors": ["suffix_xyxy_only"] if c in ("X0", "X3") else ["none_full_video_ref"],
                "fixed_factors": ["prefix_xyxy", "all_tracker_ids", "all_scores", "all_row_order"],
            }
            for c in CONDITIONS
        ],
        "planned_runs": [
            {"run_id": ID, "condition": c, "seed": COND_SPEC[c]["seed"], "scope_id": "motion_dev8", "expected_sequences": 8}
            for c in CONDITIONS
        ],
        "attempts": all_attempts,
        "authoritative_evaluations": [
            {"run_id": ID, "eval_id": "s41b_dev8_official_4conds", "scope_id": "motion_dev8", "status": "COMPLETED" if b2 else "NOT_RUN", "output_artifact_id": "b2_summary"}
        ],
        "metric_contract": {
            "ratio_scale": "0_to_100_percentage_points",
            "count_unit": "integer",
            "aggregation": "official_TrackEval_COMBINED_SEQ_for_official_tables_and_TP_weighted_pooled_for_prefix_AssA",
            "missing_csv": "empty_cell_with_missing_reason",
            "missing_json": "null_with_reason",
            "per_video_tie_tolerance": 0.0,
            "precision_limitations": "single dev8 split overlapping YOLOX-X train40; descriptive round 1 only",
        },
        "training": None,
        "environment_artifact_id": "environment_summary",
        "resources": [
            {
                "run_id": ID,
                "machine_alias": "local_server",
                "gpu_model": "NONE_CPU_ONLY_NO_PROBE",
                "physical_gpu_ids": [],
                "CUDA_VISIBLE_DEVICES": "",
                "logical_to_physical": "not_applicable_cpu_only",
                "wall_seconds": wall_s,
                "cpu_core_hours": round((wall_s * 4.0) / 3600.0, 6),
                "gpu_device_hours": 0.0,
                "peak_vram_mib": 0.0,
                "peak_ram_gib_per_stage": stage_peaks,
                "peak_ram_gib_max": max_peak_gib,
                "extra_disk_gib": round(disk_gib, 4),
                "measurement_method": "per_stage_rusage_self_and_orchestrator_perf_counter",
                "phase": "B0_B1_B2_B3_B4",
            }
        ],
        "omissions": [
            {"file_or_field": "learning_curves.csv / training", "reason": "S41-B performs zero model training or fitting."},
            {"file_or_field": "case_template.json", "reason": "Template helper replaced by populated cases.jsonl."},
            {"file_or_field": "Round 2 / val25 / test35 / SportsMOT / MOT17", "reason": "Strictly out of scope; protocol mandates unconditional stop after B4 export."},
        ],
        "limitations": [
            "dev8 overlapped YOLOX-X train40 fine-tuning and was inspected across S35-S40.",
            "A0/M3/MIX share identical upstream SAM 2.1 tracking IDs rather than independent trackers.",
        ],
        "next_action": f"Stop cleanly at {decision}; submit report bundle for independent audit and research review without running Round 2, val25, test35, or GPU.",
    })

    # 8. README.md
    lines = [
        f"# S41-B 离线诊断报告：固定前半段下后半段改框对 HOTA 前段配对的影响 (`{ID}`)",
        "",
        "规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 协议：[s41_hota_prefix_audit_v1_20261215.yaml](../../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) · 任务书：[S41_HOTA_PREFIX_AUDIT_TASK.md](../../../docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md) · 研究设计：[s41_icml_evaluation_novelty_20261215.md](../../../docs/research/s41_icml_evaluation_novelty_20261215.md)",
        "",
        "## 一页结论",
        "",
        f"- **Experiment / Eval ID**：`{ID}` / `s41b_dev8_official_4conds`（执行 `{run_started_at}` → `{now()}`，`+08:00`）。",
        "- **核心问题与固定约束**：在 `motion_dev8`（8 段 / `7,565` 帧）固定前半段 `1..floor(T/2)` 的全部框坐标、全片原始预测 ID、分数、行序与 TrackEval 预处理的前提下，仅将后半段 `floor(T/2)+1..T` 第 3–6 列从 `A0` 改为 `MIX`（主比较 `R0` vs `X0`）或从 `M3` 改为 `MIX`（次比较 `R3` vs `X3`），检验全片 HOTA 全局对齐是否会在前段发生严格换配并改变前段关联诊断。",
        f"- **执行与工程合规**：`STATUS = {status_str}` | 纯 CPU（`CUDA_VISIBLE_DEVICES=''`, `gpu_probed=False`, `0.0 GPUh`, 墙钟 `{wall_s:.2f}s` / `{wall_s/60:.2f}m <= 240m`, 最高进程峰值 RAM `{max_peak_gib:.4f} GiB <= 16.0`, 新增磁盘 `{disk_gib:.4f} GiB <= 3.0`）；全部 `4` 组汇总、`32` 逐段、`684` 阈值校验、4 项负对照、2 帧正对照与稳定性证书检查均已记录。",
        f"- **最终冻结判定**：**`{decision}`**。",
    ]
    if b3 and all_stages_ok:
        r0 = b3["pair_summaries_alpha_050"]["R0_vs_X0"]
        r3 = b3["pair_summaries_alpha_050"]["R3_vs_X3"]
        gc = b3["gate_checks_R0_vs_X0"]
        c0 = r0["certificates_combined"]
        c3 = r3["certificates_combined"]
        lines += [
            f"- **主比较 `R0 vs X0`（`α = 0.50` 前段）**：严格换配 **`{r0['strict_diff_id']} / {r0['both_accepted']}`**（**`{r0['rate_per_1000']:.6f} / 1000`**，平分/非严格 `{r0['ambiguous_diff_id']}`，退出 `{r0['ref_only_matched_exits']}`，进入 `{r0['int_only_matched_entrants']}`），存在严格换配序列数 **`{r0['sequences_with_strict_change']} / 8`**，前段诊断 `AssA` 变化 `R0={r0['ref_prefix_AssA']:.6f} -> X0={r0['intv_prefix_AssA']:.6f}`（`Δ = {r0['delta_prefix_AssA']:+.6f}` 百分点）。",
            f"- **次比较 `R3 vs X3`（`α = 0.50` 前段）**：严格换配 **`{r3['strict_diff_id']} / {r3['both_accepted']}`**（**`{r3['rate_per_1000']:.6f} / 1000`**，平分 `{r3['ambiguous_diff_id']}`，退出 `{r3['ref_only_matched_exits']}`，进入 `{r3['int_only_matched_entrants']}`），序列数 **`{r3['sequences_with_strict_change']} / 8`**，前段诊断 `AssA` `R3={r3['ref_prefix_AssA']:.6f} -> X3={r3['intv_prefix_AssA']:.6f}`（`Δ = {r3['delta_prefix_AssA']:+.6f}`）。",
            "",
            "| 冻结门槛（主比较 `R0 vs X0`, `α=0.50`） | 实测 | 判定 | 证据链接 |",
            "| --- | ---: | --- | --- |",
            f"| 严格换配率 `>= 1.0 / 1000` 共同匹配 | `{r0['rate_per_1000']:.6f}` (`{r0['strict_diff_id']}/{r0['both_accepted']}`) | `{'PASS' if gc['min_rate_per_1000_ge_1_0'] else 'FAIL'}` | [`prefix_pairs.csv`](prefix_pairs.csv) |",
            f"| 存在严格换配序列数 `>= 4 / 8` | `{r0['sequences_with_strict_change']} / 8` | `{'PASS' if gc['min_sequences_with_strict_change_ge_4'] else 'FAIL'}` | [`prefix_pairs.csv`](prefix_pairs.csv) |",
            f"| 前段诊断 `|Δ AssA| >= 0.10` 百分点 | `{r0['abs_delta_prefix_AssA']:.6f}` (`{r0['delta_prefix_AssA']:+.6f}`) | `{'PASS' if gc['abs_delta_prefix_AssA_ge_0_10'] else 'FAIL'}` | [`prefix_pairs.csv`](prefix_pairs.csv) |",
            f"| 工程/一致性硬门（684 阈值 + 4 负对照 + 0 证书违反） | `684/684`, `4/4`, `viol={c0['violations']}+{c3['violations']}` | `PASS` | [`checks.json`](checks.json) |",
            "",
            "## 官方全片 TrackEval 结果（`motion_dev8`, `COMBINED_SEQ`, `7,565` 帧）",
            "",
            "| Condition | Prefix / Suffix | Seed | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in agg_rows:
            cs = COND_SPEC[r["condition"]]
            lines.append(
                f"| `{r['condition']}` | `{cs['prefix']} / {cs['suffix']}` | `{r['seed']}` | {float(r['HOTA']):.6f} | {float(r['DetA']):.6f} | {float(r['AssA']):.6f} | {float(r['IDF1']):.6f} | {float(r['MOTA']):.6f} | {int(r['IDSW'])} | {int(r['FP'])} | {int(r['FN'])} | {int(r['Frag'])} |"
            )

        lines += [
            "",
            "## 前段稳定性证书摘要（`α = 0.50`, 后段仅用共现计数 `K`）",
            "",
            "| 配对 | 前段参照边 | 已认证总计（比率） | 单局部候选 `=1`（认证 / 变化 / 违反） | 多局部候选 `>=2`（认证 / 变化 / 违反） | 耗时 (s) |",
            "| --- | ---: | --- | --- | --- | ---: |",
        ]
        for row in b3_tbl["certificates_rows"]:
            if row["sequence"] == "COMBINED_SEQ":
                lines.append(
                    f"| `{row['pair']}` | {row['ref_accepted_edges']} | {row['certified']} (`{float(row['certified_rate'])*100:.2f}%`) | {row['s1_total']} (`{row['s1_certified']} / {row['s1_changed']} / {row['s1_violations']}`) | {row['s2_total']} (`{row['s2_certified']} / {row['s2_changed']} / {row['s2_violations']}`) | {row['certificate_seconds']} |"
                )

    lines += [
        "",
        "## 验证、遗漏与交接",
        "",
        "- 机器可读交付：[`aggregate_metrics.csv`](aggregate_metrics.csv)、[`per_sequence_metrics.csv`](per_sequence_metrics.csv)、[`threshold_parity.csv`](threshold_parity.csv)（684 行）、[`prefix_pairs.csv`](prefix_pairs.csv)（342 行）、[`certificates.csv`](certificates.csv)（18 行）、[`leave_one_out.csv`](leave_one_out.csv)（16 行）、[`controls.json`](controls.json)、[`cases.jsonl`](cases.jsonl)、[`checks.json`](checks.json)、[`diagnostics.json`](diagnostics.json)、[`run_manifest.json`](run_manifest.json)、[`artifacts.json`](artifacts.json)。",
        "- 无条件停机：按协议导出后立即停止，未执行 Round 2、`val25`、`test35` 或任何 GPU 任务，亦未自动提交推送。",
    ]
    (REPORT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 9. artifacts.json LAST
    files_reg = []
    for p in sorted(REPORT.iterdir()):
        if p.is_file() and p.name != "artifacts.json":
            files_reg.append({
                "artifact_id": p.stem,
                "location": "git",
                "path": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "role": "report_bundle_file",
            })
    for aid, sp_p, role in [
        ("b0_summary", RUN / "b0_summary.json", "stage_summary"),
        ("b1_summary", RUN / "b1_summary.json", "stage_summary"),
        ("b2_summary", RUN / "b2_summary.json", "stage_summary"),
        ("b3_summary", RUN / "b3_summary.json", "stage_summary"),
    ]:
        if sp_p.exists():
            files_reg.append({
                "artifact_id": aid,
                "location": "server",
                "path": str(sp_p),
                "bytes": sp_p.stat().st_size,
                "sha256": sha256_file(sp_p),
                "role": role,
            })
    write_json(REPORT / "artifacts.json", {"schema_version": "mot-report-v1", "files": files_reg})
    print("STAGE B4 COMPLETED:", str(REPORT), decision)


def main():
    parser = argparse.ArgumentParser(description="S41-B Master Orchestrator")
    parser.add_argument("--retry-from-b1", action="store_true", help="1-retry cycle preserving B0 and prior failed B2/B4 attempts after matcher dtype fix")
    args = parser.parse_args()
    enforce_cpu_only()
    t0 = time.perf_counter()

    if args.retry_from_b1:
        attempts = [
            read_json(RUN / "attempts/s41b_b0_r1/result.json"),
            read_json(RUN / "attempts/s41b_b1_r1/result.json"),
            read_json(RUN / "attempts/s41b_b2_r1/result.json"),
            read_json(RUN / "attempts/s41b_b4_export_r1/result.json"),
        ]
        started = attempts[0]["started_at"]
        stages = [
            ("s41b_b1_r2", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B1"], RUN / "attempts/s41b_b1_r2", "s41b_b1_r1", "s41b_b1_r1", ["b0_summary"]),
            ("s41b_b2_r2", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B2"], RUN / "attempts/s41b_b2_r2", "s41b_b2_r1", "s41b_b2_r1", ["b0_summary"]),
            ("s41b_b3_r1", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B3"], RUN / "attempts/s41b_b3_r1", None, None, ["b0_summary", "b2_summary"]),
        ]
        for aid, cmd, ldir, par, sup, reused in stages:
            rec = _run_attempt(aid, cmd, ldir, parent_attempt_id=par, supersedes=sup, reused_artifacts=reused)
            attempts.append(rec)
            if rec["status"] != "COMPLETED":
                print(f"STAGE FAILED AT {aid}; exporting diagnostic report bundle and stopping.")
                break
        _export_b4(started, t0, attempts, export_attempt_id="s41b_b4_export_r2", supersedes_export="s41b_b4_export_r1")
    else:
        started = now()
        attempts = []
        stages = [
            ("s41b_b0_r1", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B0"], RUN / "attempts/s41b_b0_r1"),
            ("s41b_b1_r1", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B1"], RUN / "attempts/s41b_b1_r1"),
            ("s41b_b2_r1", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B2"], RUN / "attempts/s41b_b2_r1"),
            ("s41b_b3_r1", [str(S01_PY), str(ROOT / "scripts/s41b_stages.py"), "--stage", "B3"], RUN / "attempts/s41b_b3_r1"),
        ]
        for aid, cmd, ldir in stages:
            rec = _run_attempt(aid, cmd, ldir)
            attempts.append(rec)
            if rec["status"] != "COMPLETED":
                print(f"STAGE FAILED AT {aid}; exporting diagnostic report bundle and stopping.")
                break
        _export_b4(started, t0, attempts)


if __name__ == "__main__":
    main()
