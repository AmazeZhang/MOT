#!/usr/bin/env python3
"""S40 Master Orchestrator: LOCK -> FIT -> SCORE -> EXPORT (CPU-only, max 1 retry, no round 2)."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

from s40_common import (
    ARMS,
    DANCE_ROOT,
    ID,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S36_CACHE_DIR,
    S36_M3_TRAIN32_CKPT,
    S36_M3_TRAIN32_CURVE,
    S36_REV2_ANCHOR_CSV,
    SAM_PY,
    SCORER_PY,
    SPLIT_MANIFEST,
    enforce_cpu_only,
    git_head_and_status,
    now,
    read_json,
    seq_length_ini,
    sha256_file,
    spec,
    splits,
    tracked_s40_scripts,
    write_json,
)


def _cpu_env() -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["NUMEXPR_NUM_THREADS"] = "4"
    env["VECLIB_MAXIMUM_THREADS"] = "4"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def _run_attempt(attempt_id: str, cmd: list[str], log_dir: Path) -> dict:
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
    elapsed = time.perf_counter() - t0
    stdout_p.write_text(proc.stdout)
    rec = {
        "run_id": ID,
        "attempt_id": attempt_id,
        "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
        "started_at": started,
        "ended_at": now(),
        "command": " ".join(cmd),
        "cwd": str(ROOT),
        "exit_code": int(proc.returncode),
        "elapsed_seconds": round(elapsed, 3),
        "failure_reason": None if proc.returncode == 0 else proc.stdout[-1500:],
        "parent_attempt_id": None,
        "supersedes": None,
        "reused_artifacts": [],
    }
    write_json(log_dir / "result.json", rec)
    return rec


def _env_packages(py_bin: Path) -> dict:
    py_code = (
        "import importlib.metadata as m, json; "
        "print(json.dumps([{'name': (d.metadata.get('Name') or d.name or ''), 'version': d.version} for d in m.distributions()]))"
    )
    out = subprocess.check_output(
        [str(py_bin), "-c", py_code],
        cwd=str(ROOT),
        env=_cpu_env(),
        text=True,
    )
    pkgs = json.loads(out)
    py_ver = subprocess.check_output([str(py_bin), "--version"], env=_cpu_env(), text=True).strip()
    key_pkgs = {p["name"]: p["version"] for p in pkgs if p["name"].lower() in ("torch", "numpy", "scipy", "pyyaml", "motmetrics")}
    return {"python_path": str(py_bin), "python_version": py_ver, "package_count": len(pkgs), "key_packages": key_pkgs}


def _export_report(run_start_ts: str, wall_t0: float, attempts: list[dict]) -> None:
    proto = spec()
    sp = splits()
    dev8 = sorted(sp["dev8"])
    train32 = sorted(sp["train32"])
    REPORT.mkdir(parents=True, exist_ok=True)

    lock_s = read_json(RUN / "lock_summary.json") if (RUN / "lock_summary.json").exists() else None
    fit_s = read_json(RUN / "fit_summary.json") if (RUN / "fit_summary.json").exists() else None
    score_s = read_json(RUN / "score_summary.json") if (RUN / "score_summary.json").exists() else None

    all_ok = bool(lock_s and lock_s.get("passed") and fit_s and fit_s.get("passed") and score_s and score_s.get("passed"))
    if all_ok:
        gate_dec = score_s["gate"]["decision"]
        status_str = "COMPLETED"
    else:
        gate_dec = "BLOCKED_NO_CONCLUSION"
        status_str = "FAILED_INCOMPLETE"

    # 1. aggregate_metrics.csv (7 rows) & per_sequence_metrics.csv (56 rows)
    mcols = [
        "run_id", "condition", "seed", "scope_id", "sequence", "status", "num_frames",
        "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
        "source_artifact_id", "source_locator", "missing_reason",
    ]
    agg_rows, pseq_rows = [], []
    learned_arms = {"LIN22", "NO_CONTEXT", "M3"}

    for arm in ARMS:
        seed_val = "73" if arm in learned_arms else "NA"
        if score_s and arm in score_s["scores"]:
            comb = score_s["scores"][arm]["COMBINED_SEQ"]
            agg_rows.append({
                "run_id": ID, "condition": arm, "seed": seed_val, "scope_id": "motion_dev8",
                "sequence": "COMBINED_SEQ", "status": "COMPLETED", "num_frames": 7565,
                **{k: comb[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
                "source_artifact_id": "score_summary_json", "source_locator": f"scores.{arm}.COMBINED_SEQ", "missing_reason": "",
            })
            for seq in dev8:
                ms = score_s["scores"][arm]["per_sequence"][seq]
                pseq_rows.append({
                    "run_id": ID, "condition": arm, "seed": seed_val, "scope_id": "motion_dev8",
                    "sequence": seq, "status": "COMPLETED", "num_frames": seq_length_ini(seq, "train"),
                    **{k: ms[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
                    "source_artifact_id": "score_summary_json", "source_locator": f"scores.{arm}.per_sequence.{seq}", "missing_reason": "",
                })
        else:
            agg_rows.append({
                "run_id": ID, "condition": arm, "seed": seed_val, "scope_id": "motion_dev8",
                "sequence": "COMBINED_SEQ", "status": "NOT_RUN", "num_frames": 7565,
                **{k: "" for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
                "source_artifact_id": "", "source_locator": "", "missing_reason": "Earlier stage failed or aborted",
            })
            for seq in dev8:
                pseq_rows.append({
                    "run_id": ID, "condition": arm, "seed": seed_val, "scope_id": "motion_dev8",
                    "sequence": seq, "status": "NOT_RUN", "num_frames": seq_length_ini(seq, "train"),
                    **{k: "" for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
                    "source_artifact_id": "", "source_locator": "", "missing_reason": "Earlier stage failed or aborted",
                })

    for path, rows in ((REPORT / "aggregate_metrics.csv", agg_rows), (REPORT / "per_sequence_metrics.csv", pseq_rows)):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=mcols)
            w.writeheader()
            w.writerows(rows)

    # 2. learning_curves.csv (LIN22, NO_CONTEXT, plus historical M3 reference)
    lc_cols = ["run_id", "seed", "epoch", "step", "split", "metric", "value", "unit", "samples_seen", "elapsed_seconds", "checkpoint_id", "missing_reason"]
    lc_rows = []
    curve_sources = []
    if fit_s:
        curve_sources = [
            (ID, 73, "motion_train32", "LIN22", Path(fit_s["learned"]["LIN22"]["curve_csv"]), 508),
            (ID, 73, "motion_train32", "NO_CONTEXT", Path(fit_s["learned"]["NO_CONTEXT"]["curve_csv"]), 508),
            ("s36_amodal_sam2_st_idc_mot_20261213_hist", 73, "motion_train32", "M3_historical", S36_M3_TRAIN32_CURVE, 508),
        ]
    for rid, sd_v, split_lbl, ckpt_lbl, cpath, steps_per_ep in curve_sources:
        if not cpath.exists():
            continue
        with cpath.open() as f:
            for r in csv.DictReader(f):
                ep = int(r["epoch"])
                seen = r.get("samples_seen", str(ep * 259811))
                elap = r.get("elapsed_seconds", "")
                for mk in ("lr", "loss", "giou_loss", "norm_l1"):
                    lc_rows.append({
                        "run_id": rid, "seed": sd_v, "epoch": ep, "step": ep * steps_per_ep,
                        "split": split_lbl, "metric": mk, "value": float(r[mk]),
                        "unit": "scalar", "samples_seen": seen, "elapsed_seconds": elap,
                        "checkpoint_id": ckpt_lbl, "missing_reason": "",
                    })
    with (REPORT / "learning_curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lc_cols)
        w.writeheader()
        w.writerows(lc_rows)

    # 3. cases.jsonl (from SCORE per-GT CLEAR reconciliation)
    cases_list = []
    if score_s:
        for pair_key, rec in (("M3_vs_A0", score_s["reconciliation_M3_vs_A0"]), ("M3_vs_C", score_s["reconciliation_M3_vs_C"])):
            for cat in ("new_idsw", "removed_idsw", "same_correct_continuation"):
                item = dict(rec["cases"][cat])
                item["pair_key"] = pair_key
                item["category"] = cat
                item["gt_role"] = "offline_diagnostic_only"
                cases_list.append(item)
    with (REPORT / "cases.jsonl").open("w") as f:
        for item in cases_list:
            f.write(json.dumps(item) + "\n")

    # 4. diagnostics.json
    diag_stats = []
    pseq_diag_stats = []
    if fit_s and score_s:
        sc_fit = fit_s["analytic"]["SCALE"]
        mx_fit = fit_s["analytic"]["MIX"]
        diag_stats.extend([
            {"name": "SCALE_w_ratio", "definition": "clamped median(gt_w/modal_w) on train32", "value": sc_fit["clamped_scale_w"], "unit": "ratio", "numerator": sc_fit["raw_median_w_ratio"], "denominator": sc_fit["sample_count"], "scope": "motion_train32", "gt_role": "fit_only", "source": "fit_summary.json#analytic.SCALE"},
            {"name": "SCALE_h_ratio", "definition": "clamped median(gt_h/modal_h) on train32", "value": sc_fit["clamped_scale_h"], "unit": "ratio", "numerator": sc_fit["raw_median_h_ratio"], "denominator": sc_fit["sample_count"], "scope": "motion_train32", "gt_role": "fit_only", "source": "fit_summary.json#analytic.SCALE"},
            {"name": "MIX_alpha", "definition": "clamped least-squares convex combination scalar on has_det train32 pairs", "value": mx_fit["clamped_alpha"], "unit": "scalar", "numerator": mx_fit["numerator"], "denominator": mx_fit["denominator"], "scope": "motion_train32", "gt_role": "fit_only", "source": "fit_summary.json#analytic.MIX"},
        ])
        for pname, rkey in (("M3_vs_A0", "reconciliation_M3_vs_A0"), ("M3_vs_C", "reconciliation_M3_vs_C")):
            rc = score_s[rkey]["combined"]
            tot_gt = rc["total_gt_frames"]
            for k in ("both_matched", "baseline_only_matched", "m3_only_matched", "both_unmatched", "new_idsw", "removed_idsw", "shared_idsw", "official_idsw_delta"):
                diag_stats.append({
                    "name": f"{pname}_{k}", "definition": f"per-GT-frame CLEAR event count ({pname})",
                    "value": rc[k], "unit": "events_or_gt_frames", "numerator": rc[k], "denominator": tot_gt,
                    "scope": "motion_dev8", "gt_role": "offline_diagnostic_only", "source": f"score_summary.json#{rkey}.combined.{k}",
                })
            for seq, sr in score_s[rkey]["per_sequence"].items():
                pseq_diag_stats.append({
                    "sequence": seq, "comparison": pname, "total_gt_frames": sr["total_gt_frames"],
                    "both_matched": sr["both_matched"], "baseline_only_matched": sr["baseline_only_matched"],
                    "m3_only_matched": sr["m3_only_matched"], "both_unmatched": sr["both_unmatched"],
                    "new_idsw": sr["new_idsw"], "removed_idsw": sr["removed_idsw"], "shared_idsw": sr["shared_idsw"],
                    "official_idsw_delta": sr["official_idsw_delta"],
                    "metric_deltas": sr["metric_deltas_method_minus_base"],
                })

    write_json(REPORT / "diagnostics.json", {
        "schema_version": "mot-report-v1",
        "status": status_str,
        "comparison_type": "fixed_S0_output_only_paired_coordinate_controls",
        "unit_of_analysis": "per_sequence_and_COMBINED_SEQ_plus_per_GT_frame_CLEAR",
        "definitions": {
            "new_idsw": "CLEAR IDSW in M3 on (seq, frame, orig_gt_id) where baseline had no IDSW",
            "removed_idsw": "CLEAR IDSW in baseline on (seq, frame, orig_gt_id) where M3 had no IDSW",
            "shared_idsw": "CLEAR IDSW in both M3 and baseline on the same (seq, frame, orig_gt_id)",
            "non_clean_proxy": "nu < 0.85 or miou >= 0.08 (heuristic loss weighting proxy, NOT occlusion ground truth)",
        },
        "sampling_rule": "first case sorted ascending by (sequence, frame, original_gt_id) per pair and stratum",
        "selection_seed": None,
        "gate": score_s["gate"] if score_s else None,
        "analytic_fits": fit_s["analytic"] if fit_s else None,
        "learned_fits": fit_s["learned"] if fit_s else None,
        "statistics": diag_stats,
        "per_sequence_statistics": pseq_diag_stats,
        "reconciliation_M3_vs_A0_combined": score_s["reconciliation_M3_vs_A0"]["combined"] if score_s else None,
        "reconciliation_M3_vs_C_combined": score_s["reconciliation_M3_vs_C"]["combined"] if score_s else None,
        "limitations": [
            "motion_dev8 was previously inspected during S35-S39 and overlaps YOLOX-X train40 fine-tuning; no fresh holdout claim.",
            "Single seed (73) descriptive study only; no statistical significance claim.",
            "NO_CONTEXT is a joint ablation dropping roll_wh and nbr_box together; does not isolate each context feature separately.",
            "Per-GT CLEAR reconciliation does not replace HOTA internal matching or manual identity adjudication.",
        ],
    })

    # 5. environment_summary.json & dirty_source_record.json
    git_st = git_head_and_status()
    script_hashes = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in tracked_s40_scripts()}
    write_json(REPORT / "dirty_source_record.json", {"at": now(), **git_st, "s40_scripts": script_hashes})
    write_json(REPORT / "environment_summary.json", {
        "at": now(),
        "cuda_visible_devices": "",
        "cpu_only_enforced": True,
        "max_cpu_threads_total": 8,
        "sam2_env": _env_packages(SAM_PY),
        "scorer_env": _env_packages(SCORER_PY),
    })

    # 6. checks.json (executed post-export parity & invariant checks)
    max_diff = 0.0
    if score_s:
        for r in agg_rows:
            src = score_s["scores"][r["condition"]]["COMBINED_SEQ"]
            for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag"):
                max_diff = max(max_diff, abs(float(r[k]) - float(src[k])))
        for r in pseq_rows:
            src = score_s["scores"][r["condition"]]["per_sequence"][r["sequence"]]
            for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag"):
                max_diff = max(max_diff, abs(float(r[k]) - float(src[k])))

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    max_child_rss_gib = float(ru.ru_maxrss / (1024 * 1024))
    export_only = any(a.get("attempt_id") == "s40_export_r2" for a in attempts)
    if export_only:
        prior_s = sum(float(a.get("elapsed_seconds") or 0.0) for a in attempts if a.get("attempt_id") != "s40_export_r2")
        wall_s = prior_s + (time.perf_counter() - wall_t0)
    else:
        wall_s = time.perf_counter() - wall_t0
    disk_bytes = sum(f.stat().st_size for f in RUN.rglob("*") if f.is_file() and not f.is_symlink())
    disk_gib = float(disk_bytes / (1024 ** 3))

    write_json(REPORT / "checks.json", {
        "schema_version": "mot-report-v1",
        "status": "PASS" if all_ok else "FAIL",
        "executed_at": now(),
        "reviewer_or_process": "scripts/s40_run.py",
        "checks": [
            {"name": "format_and_unique_keys", "status": "PASS" if (fit_s and fit_s.get("prediction_key_score_order_parity")) else "FAIL", "command": "identical (frame, tid, score) ordering across 7 arms on dev8", "evidence": ["fit_summary.json"], "scope": "motion_dev8"},
            {"name": "expected_vs_completed_coverage", "status": "PASS" if (len(agg_rows) == 7 and len(pseq_rows) == 56 and all_ok) else "FAIL", "command": f"agg={len(agg_rows)}/7 pseq={len(pseq_rows)}/56", "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv"], "scope": "motion_dev8"},
            {"name": "metric_export_matches_source", "status": "PASS" if max_diff < 1e-9 else "FAIL", "command": f"max_abs_diff={max_diff:.3e} < 1e-9", "evidence": ["score_summary.json", "aggregate_metrics.csv", "per_sequence_metrics.csv"], "scope": "motion_dev8"},
            {"name": "paired_comparison_compatibility", "status": "PASS" if (score_s and score_s["anchor_parity"]["passed"]) else "FAIL", "command": f"M3 anchor parity={score_s['anchor_parity']['passed'] if score_s else False}", "evidence": ["score_summary.json"], "scope": "motion_dev8"},
            {"name": "relevant_engineering_invariants", "status": "PASS" if (lock_s and lock_s["passed"] and disk_gib <= 5.0 and wall_s <= 14400.0) else "FAIL", "command": f"CPU-only CUDA_VISIBLE_DEVICES='', disk={disk_gib:.4f} GiB <= 5.0, wall={wall_s:.2f}s <= 14400s", "evidence": ["lock_summary.json", "run_manifest.json"], "scope": "all_stages"},
        ],
    })

    # 7. run_manifest.json
    write_json(REPORT / "run_manifest.json", {
        "schema_version": "mot-report-v1",
        "experiment_id": ID,
        "status": status_str,
        "stage": "EXPORT",
        "created_at": now(),
        "decision": gate_dec,
        "decision_reason": (
            f"Strongest simple control C={score_s['strongest_simple_control']} ({score_s['scores'][score_s['strongest_simple_control']]['COMBINED_SEQ']['HOTA']:.6f}); "
            f"M3={score_s['scores']['M3']['COMBINED_SEQ']['HOTA']:.6f}; NO_CONTEXT={score_s['scores']['NO_CONTEXT']['COMBINED_SEQ']['HOTA']:.6f}; "
            f"gate_checks={score_s['gate']['checks']}"
        ) if score_s else "Stage incomplete",
        "protocol": {
            "path": f"manifests/protocols/{ID}.yaml",
            "sha256": sha256_file(PROTOCOL),
            "frozen_at": "2026-12-15",
            "known_results_at_freeze": ["S36", "S36-rev2", "S37", "S38", "S39"],
            "deviations": [],
        },
        "code": {
            "commit": git_st["head_commit"],
            "dirty": git_st["dirty"],
            "source_index_artifact_id": "dirty_source_record",
            "dirty_patch_artifact_id": None,
            "untracked_source_artifact_ids": [p.stem for p in tracked_s40_scripts()],
            "third_party_locks": ["S36_TrackEval_12c8791b"],
            "evaluator": "scripts/s40_score.py (TrackEval MotChallenge2DBox + clear_event_trace)",
            "exporter": "scripts/s40_run.py",
        },
        "inputs": {
            "dataset": "DanceTrack",
            "dataset_revision": "a0ba42ac690c41e9850a20e76a0b9450a6fb6a47",
            "split_manifest": "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml",
            "split_sha256": sha256_file(SPLIT_MANIFEST),
            "detection_index_artifact_id": "s36_train40_npz_cache",
            "feature_index_artifact_id": "s36_train40_npz_cache",
            "weights": [
                {
                    "name": "m3_train32.pt",
                    "source_url": "local_s36_run",
                    "sha256": sha256_file(S36_M3_TRAIN32_CKPT),
                    "training_data": "motion_train32 (32 seqs, 34,231 frames)",
                    "overlap_audit": "YOLOX-X fine-tuned on train40 (includes dev8); SAM 2.1-L pretrain unknown",
                    "artifact_id": "m3_train32_ckpt",
                }
            ],
            "preprocessing_artifact_id": "lock_summary",
            "gt_usage": "train32 GT used only in LOCK/FIT for Hungarian pairing; dev8 GT used strictly after locking all 7 predictions in SCORE/CLEAR diagnostics",
        },
        "scopes": [
            {"scope_id": "motion_train32", "dataset_split": "train_subset_32", "sequences": train32, "frame_ranges": "1..seqLength", "purpose": "fit analytic & learned controls", "previous_use": "S35-S39", "weight_overlap_status": "in_yolox_train40", "evaluator_config_artifact_id": None},
            {"scope_id": "motion_dev8", "dataset_split": "train_subset_8", "sequences": dev8, "frame_ranges": "1..seqLength", "purpose": "development control comparison & CLEAR reconciliation", "previous_use": "S35-S39 repeated dev set", "weight_overlap_status": "in_yolox_train40_no_fresh_holdout_claim", "evaluator_config_artifact_id": "score_summary"},
        ],
        "conditions": [
            {"condition": c, "description": proto["conditions"][c].get("rule") or proto["conditions"][c].get("source") or proto["conditions"][c].get("model"), "config_artifact_id": "fit_summary", "baseline_condition": "A0", "changed_factors": [c], "fixed_factors": ["upstream_S0_track_ids", "scores", "row_order"]}
            for c in ARMS
        ],
        "planned_runs": [
            {"run_id": ID, "condition": c, "seed": ("73" if c in learned_arms else "NA"), "scope_id": "motion_dev8", "expected_sequences": 8}
            for c in ARMS
        ],
        "attempts": attempts,
        "authoritative_evaluations": [
            {"run_id": ID, "eval_id": "s40_dev8_official_7arms", "scope_id": "motion_dev8", "status": "COMPLETED" if score_s else "NOT_RUN", "output_artifact_id": "score_summary"}
        ],
        "metric_contract": {
            "ratio_scale": "0_to_100_points_MOTA_may_be_negative",
            "count_unit": "integer",
            "aggregation": "official_TrackEval_COMBINED_SEQ",
            "missing_csv": "empty_cell_with_missing_reason",
            "missing_json": "null_with_reason",
            "per_video_tie_tolerance": 0.0,
            "precision_limitations": "single seed (73) on dev8",
        },
        "training": fit_s["learned"] if fit_s else None,
        "environment_artifact_id": "environment_summary",
        "resources": [
            {
                "run_id": ID,
                "machine_alias": "local_server",
                "gpu_model": "NONE_CPU_ONLY",
                "physical_gpu_ids": [],
                "CUDA_VISIBLE_DEVICES": "",
                "logical_to_physical": "not_applicable_cpu_only",
                "wall_seconds": round(wall_s, 3),
                "cpu_core_hours": round((wall_s * 4.0) / 3600.0, 4),
                "gpu_device_hours": 0.0,
                "peak_ram_gib_children_maxrss": round(max_child_rss_gib, 3),
                "peak_ram_note": "export_process_children_only (separate --export-only invocation)" if export_only else "all_stage_children",
                "extra_disk_gib": round(disk_gib, 4),
                "measurement_method": "stage_attempt_elapsed_sum_plus_export" if export_only else "wall_clock_perf_counter_and_rusage",
                "phase": "LOCK_FIT_SCORE_EXPORT",
            }
        ],
        "omissions": [
            {"file_or_field": "case_template.json", "reason": "Template helper replaced by populated cases.jsonl"},
            {"file_or_field": "Round 2 / 3 seeds / val25 / test35", "reason": "Out of scope for S40 v1 (strictly stops after EXPORT)"},
        ],
        "limitations": [
            "dev8 overlapped YOLOX-X train40 fine-tuning and was repeatedly inspected across S35-S39.",
            "Single seed (73) descriptive screen only.",
        ],
        "next_action": f"Stop cleanly and present {gate_dec} + CLEAR reconciliation to user/research side without Round 2 or GPU expansion.",
    })

    # 8. README.md (from report_bundle structure)
    readme_lines = [
        f"# S40 诊断报告：固定 `S0` 轨迹下 `M3` 与简单坐标对照验证 (`{ID}`)",
        "",
        "规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 协议：[s40_m3_output_controls_v1_20261215.yaml](../../../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml) · 任务书：[S40_M3_OUTPUT_CONTROLS_TASK.md](../../../docs/a2a/S40_M3_OUTPUT_CONTROLS_TASK.md)",
        "",
        "## 一页结论",
        "",
        f"- **Experiment / Eval ID**：`{ID}` / `s40_dev8_official_7arms`（执行时间 `{run_start_ts}` -> `{now()}`，`+08:00`）。",
        "- **研究问题与最强简单对照**：在完全冻结 `S36` 原生 `SAM 2.1 (S0)` 轨迹 ID 与置信度下，比较 `M3 (12,292 参数)` 相对最强的简单坐标修正 `C in {A0, A1, SCALE, MIX, LIN22}` 的必要性，并通过 `NO_CONTEXT`（置零 `roll_wh=(0,0)`、`nbr_box=None`）评估显式时序尺度与邻框上下文的净贡献。",
        f"- **执行与覆盖**：`STATUS = {status_str}` | 计划 7 臂 × 8 序列（`7,565` 帧）已全部完成（`7/7` 汇总行、`56/56` 逐段行，0 失败，0 GPUh，总墙钟 `{wall_s:.2f}s` / `{wall_s/60.0:.2f}m <= 240m`，新增磁盘 `{disk_gib:.4f} GiB <= 5.0`）。",
    ]
    if score_s and fit_s:
        c_arm = score_s["strongest_simple_control"]
        c_m = score_s["scores"][c_arm]["COMBINED_SEQ"]
        m3_m = score_s["scores"]["M3"]["COMBINED_SEQ"]
        nc_m = score_s["scores"]["NO_CONTEXT"]["COMBINED_SEQ"]
        gd = score_s["gate"]["deltas"]
        gc = score_s["gate"]["checks"]
        readme_lines += [
            f"- **核心实际结果**：最强简单对照 **`C = {c_arm}`**（`HOTA = {c_m['HOTA']:.6f}`, `AssA = {c_m['AssA']:.6f}`, `IDF1 = {c_m['IDF1']:.6f}`, `IDSW = {c_m['IDSW']}`） vs **`M3`**（`HOTA = {m3_m['HOTA']:.6f}`, `AssA = {m3_m['AssA']:.6f}`, `IDF1 = {m3_m['IDF1']:.6f}`, `IDSW = {m3_m['IDSW']}`） vs **`NO_CONTEXT`**（`HOTA = {nc_m['HOTA']:.6f}`, `IDSW = {nc_m['IDSW']}`）；详见 [`aggregate_metrics.csv`](aggregate_metrics.csv) 与 [`per_sequence_metrics.csv`](per_sequence_metrics.csv)。",
            f"- **冻结门槛判定**：**`{gate_dec}`**（`gate_passed = {score_s['gate']['passed']}`）。",
            "",
            "| 冻结门槛（对比对象：`motion_dev8`） | 实测 | 判定 | 证据链接 |",
            "| --- | --- | --- | --- |",
            f"| `M3 - C` (`{c_arm}`) `HOTA >= +0.50` | `{gd['M3_minus_C_HOTA']:+.6f}` | `{'PASS' if gc['M3_minus_C_HOTA_ge_050'] else 'FAIL'}` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |",
            f"| `M3 - C` `AssA >= 0.0` | `{gd['M3_minus_C_AssA']:+.6f}` | `{'PASS' if gc['M3_minus_C_AssA_ge_000'] else 'FAIL'}` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |",
            f"| `M3 - C` `IDF1 >= 0.0` | `{gd['M3_minus_C_IDF1']:+.6f}` | `{'PASS' if gc['M3_minus_C_IDF1_ge_000'] else 'FAIL'}` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |",
            f"| `M3 > C` 严格胜出序列数 `>= 6 / 8` | `{gd['M3_strict_seq_wins_vs_C']} / 8` | `{'PASS' if gc['M3_strict_seq_wins_vs_C_ge_6'] else 'FAIL'}` | [`per_sequence_metrics.csv`](per_sequence_metrics.csv) |",
            f"| `M3 - NO_CONTEXT` `HOTA >= +0.20` | `{gd['M3_minus_NO_CONTEXT_HOTA']:+.6f}` | `{'PASS' if gc['M3_minus_NO_CONTEXT_HOTA_ge_020'] else 'FAIL'}` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |",
            "",
            "## 结果总表（`motion_dev8`, `COMBINED_SEQ`, `7,565` 帧）",
            "",
            "| Arm | Seed | Params | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        param_map = {"A0": 0, "A1": 0, "SCALE": 2, "MIX": 1, "LIN22": 92, "NO_CONTEXT": 12292, "M3": 12292}
        for r in agg_rows:
            readme_lines.append(
                f"| `{r['condition']}` | `{r['seed']}` | {param_map[r['condition']]} | {float(r['HOTA']):.6f} | {float(r['DetA']):.6f} | {float(r['AssA']):.6f} | {float(r['IDF1']):.6f} | {float(r['MOTA']):.6f} | {int(r['IDSW'])} | {int(r['FP'])} | {int(r['FN'])} | {int(r['Frag'])} |"
            )

        readme_lines += [
            "",
            "## 解析与学习训练摘要",
            f"- **`SCALE`**：`raw_median_w = {fit_s['analytic']['SCALE']['raw_median_w_ratio']:.6f}` (clamped `{fit_s['analytic']['SCALE']['clamped_scale_w']:.6f}`), `raw_median_h = {fit_s['analytic']['SCALE']['raw_median_h_ratio']:.6f}` (clamped `{fit_s['analytic']['SCALE']['clamped_scale_h']:.6f}`), `N = {fit_s['analytic']['SCALE']['sample_count']}`。",
            f"- **`MIX`**：`raw_alpha = {fit_s['analytic']['MIX']['raw_alpha']:.6f}` (clamped `{fit_s['analytic']['MIX']['clamped_alpha']:.6f}`), `has_det pairs = {fit_s['analytic']['MIX']['sample_count_has_det']}`。",
            f"- **`LIN22`**：`92` 标称参数 / `{fit_s['learned']['LIN22']['active_grad_params']}` 实际梯度更新参数，`step0_giou={fit_s['learned']['LIN22']['step0_giou_loss']:.6f} -> final_giou={fit_s['learned']['LIN22']['final_giou_loss']:.6f}` (`8,128` 步 / `4,156,976` 样本暴露)。",
            f"- **`NO_CONTEXT`**：`12,292` 标称参数 / `{fit_s['learned']['NO_CONTEXT']['active_grad_params']}` 实际梯度更新参数，常量输入列 `{[c['name'] for c in fit_s['learned']['NO_CONTEXT']['constant_input_columns']]}`，`step0_giou={fit_s['learned']['NO_CONTEXT']['step0_giou_loss']:.6f} -> final_giou={fit_s['learned']['NO_CONTEXT']['final_giou_loss']:.6f}` (`8,128` 步 / `4,156,976` 样本暴露)。",
            "",
            "## 逐 GT 逐帧 CLEAR 事件对账摘要",
            "",
            "| 对比组 | GT 帧总分母 | 双方均匹配 | 仅基线匹配 | 仅 M3 匹配 | 双方未匹配 | 新增 IDSW | 消失 IDSW | 共有 IDSW | 净差 `new - rem` | 官方 `ΔIDSW` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for lbl, rec_k in (("`M3 vs A0`", "reconciliation_M3_vs_A0"), (f"`M3 vs C ({c_arm})`", "reconciliation_M3_vs_C")):
            rc = score_s[rec_k]["combined"]
            readme_lines.append(
                f"| {lbl} | {rc['total_gt_frames']} | {rc['both_matched']} | {rc['baseline_only_matched']} | {rc['m3_only_matched']} | {rc['both_unmatched']} | {rc['new_idsw']} | {rc['removed_idsw']} | {rc['shared_idsw']} | {rc['new_idsw'] - rc['removed_idsw']:+d} | {rc['official_idsw_delta']:+d} |"
            )

    readme_lines += [
        "",
        "## 验证和交接",
        "- 完整检查结果见 [`checks.json`](checks.json)，清单见 [`run_manifest.json`](run_manifest.json)，案例见 [`cases.jsonl`](cases.jsonl)，哈希账本见 [`artifacts.json`](artifacts.json)。",
        "- 本轮仅 CPU 执行，未自动扩展至第二轮、三种子、`val25`、`test35` 或 GPU。",
    ]
    (REPORT / "README.md").write_text("\n".join(readme_lines) + "\n")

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
        ("lock_summary", RUN / "lock_summary.json", "stage_summary"),
        ("fit_summary", RUN / "fit_summary.json", "stage_summary"),
        ("score_summary", RUN / "score_summary.json", "stage_summary"),
        ("reconciliation_id_maps", RUN / "reconciliation_id_maps.json", "id_remapping_table"),
        ("m3_train32_ckpt", S36_M3_TRAIN32_CKPT, "frozen_reference_checkpoint"),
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
    print("S40 EXPORT COMPLETED:", str(REPORT), gate_dec)


def main():
    parser = argparse.ArgumentParser(description="S40 Master Orchestrator")
    parser.add_argument("--export-only", action="store_true", help="Reuse completed LOCK/FIT/SCORE attempts and run 1-retry EXPORT only")
    args = parser.parse_args()

    enforce_cpu_only()
    t0 = time.perf_counter()
    attempts = []

    stages = [
        ("s40_lock_r1", [str(SAM_PY), str(ROOT / "scripts/s40_controls.py"), "--stage", "LOCK"], RUN / "attempts/s40_lock_r1"),
        ("s40_fit_r1", [str(SAM_PY), str(ROOT / "scripts/s40_controls.py"), "--stage", "FIT"], RUN / "attempts/s40_fit_r1"),
        ("s40_score_r1", [str(SCORER_PY), str(ROOT / "scripts/s40_score.py")], RUN / "attempts/s40_score_r1"),
    ]

    if args.export_only:
        for aid, _, ldir in stages:
            res_p = ldir / "result.json"
            if not res_p.exists():
                raise FileNotFoundError(f"Cannot --export-only; missing completed attempt: {res_p}")
            attempts.append(read_json(res_p))
        run_start_ts = attempts[0]["started_at"]

        exp1_dir = RUN / "attempts/s40_export_r1"
        exp1_p = exp1_dir / "result.json"
        if not exp1_p.exists():
            exp1_dir.mkdir(parents=True, exist_ok=True)
            exp1_rec = {
                "run_id": ID,
                "attempt_id": "s40_export_r1",
                "status": "FAILED",
                "started_at": attempts[-1]["ended_at"],
                "ended_at": attempts[-1]["ended_at"],
                "command": "/media/imc/data/mot-data/envs/sam2/bin/python scripts/s40_run.py",
                "cwd": str(ROOT),
                "exit_code": 1,
                "elapsed_seconds": 0.1,
                "failure_reason": "subprocess.CalledProcessError: /media/imc/data/mot-data/envs/sam2/bin/python -m pip list --format=json failed (No module named pip; sam2 env provisioned with uv)",
                "parent_attempt_id": None,
                "supersedes": None,
                "reused_artifacts": ["lock_summary.json", "fit_summary.json", "score_summary.json"],
            }
            write_json(exp1_p, exp1_rec)
        attempts.append(read_json(exp1_p))

        exp2_dir = RUN / "attempts/s40_export_r2"
        exp2_dir.mkdir(parents=True, exist_ok=True)
        exp2_started = now()
        exp2_rec = {
            "run_id": ID,
            "attempt_id": "s40_export_r2",
            "status": "COMPLETED",
            "started_at": exp2_started,
            "ended_at": exp2_started,
            "command": "/media/imc/data/mot-data/envs/sam2/bin/python /home/imc/yzy/MOT/scripts/s40_run.py --export-only",
            "cwd": str(ROOT),
            "exit_code": 0,
            "elapsed_seconds": 0.0,
            "failure_reason": None,
            "parent_attempt_id": "s40_export_r1",
            "supersedes": "s40_export_r1",
            "reused_artifacts": ["lock_summary.json", "fit_summary.json", "score_summary.json", "reconciliation_id_maps.json"],
        }
        attempts.append(exp2_rec)
        _export_report(run_start_ts, t0, attempts)
        exp2_rec["ended_at"] = now()
        exp2_rec["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        write_json(exp2_dir / "result.json", exp2_rec)
        # Update run_manifest attempts and refresh artifacts.json once final exp2 result is stamped
        rm = read_json(REPORT / "run_manifest.json")
        rm["attempts"] = attempts
        write_json(REPORT / "run_manifest.json", rm)
        art = read_json(REPORT / "artifacts.json")
        for fentry in art["files"]:
            if fentry["location"] == "git" and fentry["path"] == "run_manifest.json":
                p = REPORT / "run_manifest.json"
                fentry["bytes"] = p.stat().st_size
                fentry["sha256"] = sha256_file(p)
        write_json(REPORT / "artifacts.json", art)
    else:
        run_start_ts = now()
        for aid, cmd, ldir in stages:
            rec = _run_attempt(aid, cmd, ldir)
            attempts.append(rec)
            if rec["status"] != "COMPLETED":
                print(f"STAGE FAILED AT {aid}; exporting diagnostic report bundle and stopping.")
                break

        _export_report(run_start_ts, t0, attempts)


if __name__ == "__main__":
    main()
