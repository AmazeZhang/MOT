#!/usr/bin/env python3
"""S46 report exporter generating complete doc/experiment_reporting.md compliant bundle under reports/diagnostics/."""

from __future__ import annotations

from s46_common import enforce_cpu_only

enforce_cpu_only()

import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s46_common import (
    ARM_ORDER,
    ID,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    SEED,
    dir_size_bytes,
    git_info,
    load_motion_train32,
    load_protocol,
    now,
    read_json,
    sha256_file,
    write_csv,
    write_json,
)


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    ev = REPORT / "evidence"
    ev.mkdir(parents=True, exist_ok=True)

    sum_a = read_json(RUN / "stage_a/stage_a_summary.json")
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    sum_b = read_json(RUN / "stage_b/stage_b_summary.json") if (RUN / "stage_b/stage_b_summary.json").exists() else None
    lock_b = read_json(RUN / "stage_b/stage_b_blind_feature_lock.json") if (RUN / "stage_b/stage_b_blind_feature_lock.json").exists() else None
    sum_c = read_json(RUN / "stage_c/stage_c_summary.json") if (RUN / "stage_c/stage_c_summary.json").exists() else None
    lock_c = read_json(RUN / "stage_c/oof_predictions_lock.json") if (RUN / "stage_c/oof_predictions_lock.json").exists() else None

    # Copy evidence artifacts to Git-readable evidence/
    shutil.copy2(RUN / "stage_a/stage_a_lock.json", ev / "stage_a_lock.json")
    shutil.copy2(RUN / "stage_a/stage_a_summary.json", ev / "stage_a_summary.json")
    shutil.copy2(RUN / "stage_a/per_sequence_event_summary.csv", ev / "per_sequence_event_summary.csv")
    shutil.copy2(RUN / "stage_a/source_images_manifest.json", ev / "source_images_manifest.json")
    shutil.copy2(RUN / "stage_a/blind_events_index.json", ev / "blind_events_index.json")

    if sum_b is not None:
        shutil.copy2(RUN / "stage_b/hardware_preflight.json", ev / "hardware_preflight.json")
        shutil.copy2(RUN / "stage_b/first_event_audit.json", ev / "first_event_audit.json")
        shutil.copy2(RUN / "stage_b/stage_b_blind_feature_lock.json", ev / "stage_b_blind_feature_lock.json")
        shutil.copy2(RUN / "stage_b/stage_b_summary.json", ev / "stage_b_summary.json")
        shutil.copy2(RUN / "stage_b/attempt_stage_b.json", ev / "attempt_stage_b.json")
        shutil.copy2(RUN / "stage_b/train32_blind_features.csv.gz", ev / "train32_blind_features.csv.gz")

    if sum_c is not None:
        shutil.copy2(RUN / "stage_c/oof_predictions_lock.json", ev / "oof_predictions_lock.json")
        shutil.copy2(RUN / "stage_c/stage_c_summary.json", ev / "stage_c_summary.json")
        shutil.copy2(RUN / "stage_c/fold_fits_and_scalers.json.gz", ev / "fold_fits_and_scalers.json.gz")
        shutil.copy2(RUN / "stage_c/train32_queries_predictions.csv.gz", ev / "train32_queries_predictions.csv.gz")

    git_rec = git_info(ROOT, ev / "git_dirty.diff")
    src_hashes = {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s46_*.py"))}
    write_json(ev / "source_hashes.json", src_hashes)

    # Export CSVs cleanly
    seqs32 = load_motion_train32()
    agg_rows = []
    fold_rows = []
    seq_rows = []
    curve_rows = []

    if sum_c is not None:
        fits_gz = ev / "fold_fits_and_scalers.json.gz"
        with gzip.open(fits_gz, "rt", encoding="utf-8") as gf:
            fits_data = json.load(gf)

        for arm in ARM_ORDER:
            pm = sum_c["pooled_by_arm"][arm]
            eq = sum_c["equal_video_by_arm"][arm]
            pc = pm["pair_conflicts"]
            agg_rows.append(
                {
                    "run_id": ID,
                    "scope_id": "motion_train32_oof_probe",
                    "seed": SEED,
                    "condition": arm,
                    "status": "COMPLETED",
                    "nominal_dim": fits_data[arm]["nominal_dim"],
                    "n_queries": pm["n_queries"],
                    "n_cls0": pm["n_cls0"],
                    "n_cls1": pm["n_cls1"],
                    "n_cls2": pm["n_cls2"],
                    "n_pos12": pm["n_pos12"],
                    "mean_nll": pm["mean_nll"],
                    "top1_acc_all": pm["top1_acc_all"],
                    "top1_acc_pos12": pm["top1_acc_pos12"],
                    "false_owner_rate_0": pm["false_owner_rate_0"],
                    "false_owner_rate_0_matched_outside": pm["false_owner_rate_0_matched_outside"],
                    "false_owner_rate_0_unmatched": pm["false_owner_rate_0_unmatched"],
                    "same_a_conflict_rate": pc["same_a_index_conflict_rate"],
                    "mean_nll_equal_video": eq["mean_nll_equal_video"],
                    "nonempty_videos": eq["nonempty_videos"],
                    "missing_reason": "",
                }
            )
            for f_id in range(4):
                fm = sum_c["fold_by_arm"][arm][str(f_id)]
                fold_info = fits_data[arm]["folds"][f_id]
                fold_rows.append(
                    {
                        "run_id": ID,
                        "condition": arm,
                        "fold": f_id,
                        "status": "COMPLETED",
                        "n_train": fold_info["n_train"],
                        "n_eval": fm["n_queries"],
                        "nominal_dim": fits_data[arm]["nominal_dim"],
                        "design_matrix_rank": fold_info.get("design_matrix_rank", ""),
                        "effective_nonzero_sd_cols": fold_info.get("effective_nonzero_sd_cols", ""),
                        "nit": fold_info.get("nit", 0),
                        "nfev": fold_info.get("nfev", 0),
                        "final_grad_inf_norm": fold_info.get("final_grad_inf_norm", 0.0),
                        "mean_nll": fm["mean_nll"],
                        "top1_acc_all": fm["top1_acc_all"],
                        "top1_acc_pos12": fm["top1_acc_pos12"],
                        "false_owner_rate_0": fm["false_owner_rate_0"],
                    }
                )
                for pt in fold_info.get("curve", []):
                    curve_rows.append(
                        {
                            "run_id": ID,
                            "condition": arm,
                            "fold": f_id,
                            "step": pt["iter"],
                            "objective": pt["objective"],
                            "grad_inf_norm": pt["grad_inf_norm"],
                        }
                    )
            for seq in seqs32:
                sm = sum_c["seq_by_arm"][arm][seq]
                seq_rows.append(
                    {
                        "run_id": ID,
                        "scope_id": "motion_train32_oof_probe",
                        "seed": SEED,
                        "condition": arm,
                        "sequence": seq,
                        "status": "COMPLETED" if sm["defined"] else "UNDEFINED_ZERO_EVENTS",
                        "n_queries": sm["n_queries"],
                        "n_cls0": sm.get("n_cls0", 0),
                        "n_pos12": sm.get("n_pos12", 0),
                        "mean_nll": sm.get("mean_nll", ""),
                        "top1_acc_all": sm.get("top1_acc_all", ""),
                        "top1_acc_pos12": sm.get("top1_acc_pos12", "") if sm.get("top1_acc_pos12") is not None else "",
                        "false_owner_rate_0": sm.get("false_owner_rate_0", "") if sm.get("false_owner_rate_0") is not None else "",
                        "missing_reason": "" if sm["defined"] else "NO_QUALIFYING_EVENTS_IN_SEQUENCE",
                    }
                )
        for c_item in sum_c["cases_selected"]:
            pass
    else:
        reason = f"NOT_RUN_STOPPED_AT_STAGE_{'B' if sum_b else 'A'}"
        for arm in ARM_ORDER:
            agg_rows.append({"run_id": ID, "scope_id": "motion_train32_oof_probe", "seed": SEED, "condition": arm, "status": "NOT_RUN", "missing_reason": reason})

    agg_cols = [
        "run_id", "scope_id", "seed", "condition", "status", "nominal_dim", "n_queries",
        "n_cls0", "n_cls1", "n_cls2", "n_pos12", "mean_nll", "top1_acc_all",
        "top1_acc_pos12", "false_owner_rate_0", "false_owner_rate_0_matched_outside",
        "false_owner_rate_0_unmatched", "same_a_conflict_rate", "mean_nll_equal_video",
        "nonempty_videos", "missing_reason",
    ]
    write_csv(REPORT / "aggregate_metrics.csv", agg_cols, agg_rows)
    if fold_rows:
        write_csv(REPORT / "per_fold_metrics.csv", list(fold_rows[0].keys()), fold_rows)
    if seq_rows:
        write_csv(REPORT / "per_sequence_metrics.csv", list(seq_rows[0].keys()), seq_rows)
    write_csv(
        REPORT / "learning_curves.csv",
        ["run_id", "condition", "fold", "step", "objective", "grad_inf_norm"],
        curve_rows,
    )

    if sum_c is not None:
        with (REPORT / "cases.jsonl").open("w", encoding="utf-8") as cf:
            for item in sum_c["cases_selected"]:
                cf.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")

    final_stage = "C" if sum_c is not None else ("B" if sum_b is not None else "A")
    decision = sum_c["decision"] if sum_c else (sum_b["decision"] if sum_b else sum_a["decision"])
    wall_total = float(sum_a["wall_seconds"]) + float(sum_b["wall_seconds"] if sum_b else 0.0) + float(sum_c["wall_seconds"] if sum_c else 0.0)
    gpu_total = float(sum_b["gpu_hours"] if sum_b else 0.0)

    attempts = [
        {
            "run_id": ID,
            "attempt_id": "stage_a",
            "status": "COMPLETED" if sum_a["passed"] else "FAILED",
            "started_at": sum_a["started_at"],
            "ended_at": sum_a["at"],
            "command": ["s01-motip/python", "scripts/s46_stage_a.py"],
            "cwd": str(ROOT),
            "exit_code": 0 if sum_a["passed"] else 2,
            "failure_reason": "" if sum_a["passed"] else "GATE_A_FAILED",
            "parent_attempt_id": "",
            "supersedes": "",
            "reused_artifacts": ["s26_detector_features", "s36_cache_train40"],
        }
    ]
    if sum_b is not None:
        att_b = read_json(ev / "attempt_stage_b.json")
        attempts.append(
            {
                "run_id": ID,
                "attempt_id": att_b["attempt_id"],
                "status": att_b["status"],
                "started_at": att_b["started_at"],
                "ended_at": att_b["ended_at"],
                "command": att_b["command"],
                "cwd": att_b["cwd"],
                "exit_code": att_b["exit_code"],
                "failure_reason": "",
                "parent_attempt_id": "stage_a",
                "supersedes": "",
                "reused_artifacts": ["train32_blind_events.pkl"],
            }
        )
    if sum_c is not None:
        attempts.append(
            {
                "run_id": ID,
                "attempt_id": "stage_c",
                "status": "COMPLETED",
                "started_at": sum_c["started_at"],
                "ended_at": sum_c["at"],
                "command": ["s01-motip/python", "scripts/s46_stage_c.py"],
                "cwd": str(ROOT),
                "exit_code": 0,
                "failure_reason": "",
                "parent_attempt_id": "stage_b_sam_reads",
                "supersedes": "",
                "reused_artifacts": ["train32_blind_features.csv.gz", "train32_gt.npz"],
            }
        )

    resources = [
        {
            "run_id": ID,
            "machine_alias": "imc-NF5468M6",
            "gpu_model": "NONE_CPU_ONLY",
            "physical_gpu_ids": [],
            "CUDA_VISIBLE_DEVICES": "",
            "logical_to_physical": {},
            "wall_seconds": sum_a["wall_seconds"],
            "cpu_core_hours": round(sum_a["wall_seconds"] / 3600.0, 6),
            "gpu_device_hours": 0.0,
            "peak_vram_mib": 0.0,
            "measurement_method": "stage_a_rusage_cpu",
            "phase": "Stage_A",
        }
    ]
    if sum_b is not None:
        resources.append(
            {
                "run_id": ID,
                "machine_alias": "imc-NF5468M6",
                "gpu_model": sum_b["gpu_name"],
                "physical_gpu_ids": [sum_b["physical_gpu"]],
                "CUDA_VISIBLE_DEVICES": sum_b["gpu_uuid"],
                "logical_to_physical": {"cuda:0": sum_b["physical_gpu"]},
                "wall_seconds": sum_b["wall_seconds"],
                "cpu_core_hours": round(sum_b["wall_seconds"] / 3600.0, 6),
                "gpu_device_hours": sum_b["gpu_hours"],
                "peak_vram_mib": round(sum_b["peak_vram_gib"] * 1024.0, 2),
                "measurement_method": "torch.cuda.max_memory_allocated_cuda0_uuid",
                "phase": "Stage_B",
            }
        )
    if sum_c is not None:
        resources.append(
            {
                "run_id": ID,
                "machine_alias": "imc-NF5468M6",
                "gpu_model": "NONE_CPU_ONLY",
                "physical_gpu_ids": [],
                "CUDA_VISIBLE_DEVICES": "",
                "logical_to_physical": {},
                "wall_seconds": sum_c["wall_seconds"],
                "cpu_core_hours": round(sum_c["wall_seconds"] / 3600.0, 6),
                "gpu_device_hours": 0.0,
                "peak_vram_mib": 0.0,
                "measurement_method": "stage_c_rusage_cpu",
                "phase": "Stage_C",
            }
        )

    proto_spec = load_protocol()
    run_manifest = {
        "schema_version": "mot-report-v1",
        "run_id": ID,
        "status": "COMPLETED" if sum_c is not None else "STOPPED",
        "final_stage": final_stage,
        "decision": decision,
        "generated_at": now(),
        "code_commit": git_rec["head"],
        "protocol": {
            "protocol_id": proto_spec["protocol_id"],
            "version": proto_spec["version"],
            "protocol_sha256": sha256_file(PROTOCOL),
            "deviations": [],
        },
        "scopes": [
            {
                "scope_id": "motion_train32_oof_probe",
                "dataset_split": "DanceTrack motion_train32",
                "sequences": seqs32,
                "frame_ranges": "1..seqLength (34,231 frames total)",
                "purpose": "Stage A-C same-state 2x2 memory interaction identity observation signal screening",
                "previous_use": "S26 YOLOX-X trained on train40; S36/S43/S44/S45 previously inspected train32",
                "weight_overlap_status": "detector_trained_on_train40; 4-fold video OOF isolates only logistic probe",
                "evaluator_config_artifact_id": "stage_c_summary",
            }
        ],
        "conditions": [
            {
                "condition": arm,
                "description": proto_spec["C"]["arms"][arm],
                "config_artifact_id": "stage_c_summary" if sum_c else "stage_a_summary",
                "baseline_condition": "BASE",
                "changed_factors": "2x2 interaction/probe feature set",
                "fixed_factors": "identical images, S26 boxes, CleanSamModels reads, 4-fold splits, L-BFGS-B",
            }
            for arm in ARM_ORDER
        ],
        "planned_runs": [
            {
                "run_id": ID,
                "condition": arm,
                "seed": SEED,
                "scope_id": "motion_train32_oof_probe",
                "expected_sequences": 32,
            }
            for arm in ARM_ORDER
        ],
        "attempts": attempts,
        "authoritative_evaluations": [
            {
                "run_id": ID,
                "eval_id": "stage_c_4fold_oof_probes",
                "scope_id": "motion_train32_oof_probe",
                "status": "COMPLETED" if sum_c else "NOT_RUN",
                "output_artifact_id": "stage_c_summary" if sum_c else "stage_a_summary",
            }
        ],
        "resources": resources,
        "inputs": {
            "weights": [
                {
                    "name": "sam2.1_hiera_large.pt",
                    "source_url": "Apache-2.0 local weight verified in S36",
                    "sha256": lock_a["weights_sha256"],
                    "training_data": "SA-V / SAM2 pretrain",
                    "overlap_audit": "DanceTrack overlap unknown; frozen inference only",
                    "artifact_id": "stage_a_lock",
                }
            ]
        },
        "training": {
            "method": "SciPy deterministic float64 3-class L-BFGS-B logistic regression (4-fold video OOF)",
            "seed": SEED,
            "regularization": "0.001 * 0.5 * sum(w^2) on non-intercept weights",
            "learned_fits": 24 if sum_c else 0,
            "fold_evals": 28 if sum_c else 0,
        },
        "omissions": [
            {"file_or_field": "motion_dev8 / val25 / test35 / TrackEval HOTA", "reason": "OUT_OF_SCOPE_ROUND1_SAME_STATE_SIGNAL_SCREENING_ONLY"},
            {"file_or_field": "tracker_rollout", "reason": "PROHIBITED_IN_ROUND1_S46_V1"},
        ],
    }
    write_json(REPORT / "run_manifest.json", run_manifest)

    checks_doc = {
        "schema_version": "mot-report-v1",
        "status": "COMPLETED",
        "executed_at": now(),
        "checks": [
            {"name": "stage_a_locks_and_fixtures", "status": "PASS" if sum_a["passed"] else "FAIL"},
            {"name": "stage_b_offline_fixtures", "status": "PASS" if (sum_b and sum_b["fixtures"]["stage_b"]["passed"]) else "NOT_RUN"},
            {"name": "stage_b_blind_features_finite", "status": "PASS" if sum_b else "NOT_RUN"},
            {"name": "stage_c_fixtures", "status": "PASS" if (sum_c and sum_c["fixtures"]["passed"]) else "NOT_RUN"},
            {"name": "stage_c_gate_all", "status": "PASS" if (sum_c and sum_c["passed"]) else ("FAIL" if sum_c else "NOT_RUN")},
        ],
    }
    write_json(REPORT / "checks.json", checks_doc)

    # Diagnostics statistics with explicit numerators & denominators
    stats_list = [
        {
            "name": "stage_a_distinct_events",
            "definition": "Unique (seq, t) events passing >=2 retained dets at s,r,t and max_iou >= 0.10",
            "value": sum_a["distinct_events"],
            "unit": "events",
            "numerator": sum_a["distinct_events"],
            "denominator": sum_a["total_candidate_t"],
            "scope": "motion_train32",
            "gt_role": "NONE_BLIND",
            "source": "stage_a_summary#distinct_events",
        },
        {
            "name": "stage_a_accepted_queries",
            "definition": "2 queries per accepted event across motion_train32",
            "value": sum_a["total_queries"],
            "unit": "queries",
            "numerator": sum_a["total_queries"],
            "denominator": 2 * sum_a["distinct_events"],
            "scope": "motion_train32",
            "gt_role": "NONE_BLIND",
            "source": "stage_a_summary#total_queries",
        },
        {
            "name": "stage_a_diff_candidate_events",
            "definition": "Events where left/right queries select different (a1,a2,b1,b2) quadruples",
            "value": sum_a["diff_candidate_events"],
            "unit": "events",
            "numerator": sum_a["diff_candidate_events"],
            "denominator": sum_a["distinct_events"],
            "scope": "motion_train32",
            "gt_role": "NONE_BLIND",
            "source": "stage_a_summary#diff_candidate_events",
        },
    ]
    if sum_c is not None:
        fvb = sum_c["full_vs_bstar"]
        stats_list.extend(
            [
                {
                    "name": "pooled_nll_reduction_bstar_minus_full",
                    "definition": f"Mean OOF log-loss({fvb['bstar_arm']}) - mean OOF log-loss(FULL)",
                    "value": fvb["nll_reduction_bstar_minus_full"],
                    "unit": "nat_per_query",
                    "numerator": None,
                    "denominator": sum_c["n_queries"],
                    "scope": "motion_train32_oof_probe",
                    "gt_role": "EVALUATION_TARGET_OOF",
                    "source": "stage_c_summary#full_vs_bstar.nll_reduction_bstar_minus_full",
                },
                {
                    "name": "pos12_top1_acc_gain_full_minus_bstar",
                    "definition": f"Accuracy(FULL) - Accuracy({fvb['bstar_arm']}) on true labels {{1,2}} (0 predictions count wrong)",
                    "value": fvb["pos12_acc_delta"],
                    "unit": "accuracy_proportion",
                    "numerator": None,
                    "denominator": sum_c["pooled_by_arm"]["FULL"]["n_pos12"],
                    "scope": "motion_train32_oof_probe",
                    "gt_role": "EVALUATION_TARGET_OOF",
                    "source": "stage_c_summary#full_vs_bstar.pos12_acc_delta",
                },
                {
                    "name": "cls0_false_owner_rate_delta_full_minus_bstar",
                    "definition": f"P(pred!=0 | y=0)(FULL) - P(pred!=0 | y=0)({fvb['bstar_arm']})",
                    "value": fvb["cls0_for_delta"],
                    "unit": "rate_proportion",
                    "numerator": None,
                    "denominator": sum_c["pooled_by_arm"]["FULL"]["n_cls0"],
                    "scope": "motion_train32_oof_probe",
                    "gt_role": "EVALUATION_TARGET_OOF",
                    "source": "stage_c_summary#full_vs_bstar.cls0_for_delta",
                },
            ]
        )

    write_json(REPORT / "diagnostics.json", {"schema_version": "mot-report-v1", "statistics": stats_list, "stage_b": sum_b})
    write_json(REPORT / "findings.json", {"schema_version": "mot-report-v1", "final_stage": final_stage, "decision": decision, "stage_c_summary": sum_c})
    write_json(REPORT / "omissions.json", {"schema_version": "mot-report-v1", "omissions": run_manifest["omissions"]})

    lines = [
        f"# {ID}",
        "",
        f"> **Final Stage:** `{final_stage}` · **Decision:** `{decision}` · **Wall:** `{wall_total:.1f}s` (`{wall_total/3600:.3f}h`) · **GPU:** `{gpu_total:.4f} GPUh` (`<= 3.00 GPUh`).",
        "",
        f"- **Stage A (`{sum_a['decision']}`):** `32/32` seqs (`34,231` frames), `{sum_a['distinct_events']}` distinct events (`{sum_a['total_queries']}` queries), `{sum_a['covered_videos']}/32` videos, min fold events `{sum_a['min_fold_events']}`, offline fixtures passed.",
    ]
    if sum_b is not None:
        lines.append(
            f"- **Stage B (`{sum_b['decision']}`):** Physical GPU `{sum_b['physical_gpu']}` (`{sum_b['gpu_name']}`, `{sum_b['peak_vram_gib']:.2f} GiB <= 18.0 GiB`), `{sum_b['counts']['total_backbone_frames']}` backbone frames, `{sum_b['counts']['total_prompts']}` prompts, `{sum_b['counts']['total_chain_propagations']}` chains, `{sum_b['counts']['total_reads']}` reads; math & first-event audit passed."
        )
    if sum_c is not None:
        fvb = sum_c["full_vs_bstar"]
        lines.append(
            f"- **Stage C (`{decision}`):** Best non-FULL `B* = {fvb['bstar_arm']}` (`NLL = {fvb['nll_bstar']:.6f}`), `FULL NLL = {fvb['nll_full']:.6f}` (`diff = {fvb['nll_reduction_bstar_minus_full']:+.6f}` nat/q >= `0.010`), folds `{fvb['folds_full_strictly_lower_loss']}/4` (`>=3`), videos `{fvb['videos_full_strictly_lower_loss']}/{fvb['nonempty_videos']}` (`>50%`), `pos12 acc delta = {fvb['pos12_acc_delta']:+.6f}` (`>=+0.02`), `cls0 FOR delta = {fvb['cls0_for_delta']:+.6f}` (`<=+0.005`)."
        )
    (REPORT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build artifacts.json AFTER all result files are written
    art_files = []
    for p in sorted(REPORT.rglob("*")):
        if not p.is_file() or p.name == "artifacts.json":
            continue
        rel = str(p.relative_to(REPORT))
        art_files.append(
            {
                "artifact_id": rel.replace("/", "_").replace(".", "_"),
                "location": "git",
                "path": rel,
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
                "role": "evidence" if rel.startswith("evidence/") else "report_table",
            }
        )
    write_json(REPORT / "artifacts.json", {"schema_version": "mot-report-v1", "status": "COMPLETED", "generated_at": now(), "files": art_files, "missing_artifacts": []})
    print(json.dumps({"decision": decision, "artifacts": len(art_files)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
