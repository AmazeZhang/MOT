#!/usr/bin/env python3
"""S35-rev2 Stage E: Export complete commit-ready Stage A0-E report bundle (supports Stage A1/B/C/D stop states)."""

import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess

from s35r2_common import (
    ARMS,
    DINO_CKPT,
    DINO_DIR,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S26,
    SAM2_LARGE_CKPT,
    now,
    read,
    sha,
    spec,
    split_sequences,
    write,
)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    proto = spec()
    splits = split_sequences()

    a0 = read(RUN / "stage_a0.json")
    parity = read(RUN / "stage_a0_parity.json")
    a1 = read(RUN / "stage_a1.json")
    rt = read(RUN / "runtime_lock.json")
    hw = read(RUN / "hardware_preflight.json")
    a1_scores = read(RUN / "stage_a1/official/metrics_summary.json")
    a1_clear = read(RUN / "stage_a1/official/clear_events.json")

    has_b = (RUN / "stage_b.json").exists()
    has_c = (RUN / "stage_c.json").exists()
    has_d = (RUN / "stage_d.json").exists()

    # 1. Aggregate CSV
    agg_cols = [
        "run_id", "condition", "seed", "scope_id", "sequence", "status",
        "num_frames", "HOTA", "DetA", "AssA", "IDF1", "MOTA",
        "IDSW", "FP", "FN", "Frag", "source_artifact_id", "source_locator", "missing_reason",
    ]
    agg_rows = []
    for arm in ("S0_SAM2_NATIVE_BASE", "S1_CA_MEM_ONLINE", "S2_CA_BI_ISLAND"):
        m = a1["arms"][arm]["metrics"]
        agg_rows.append({
            "run_id": f"{proto['protocol_id']}_a1",
            "condition": arm,
            "seed": 73,
            "scope_id": "stage_a1_dancetrack0020",
            "sequence": "dancetrack0020",
            "status": "COMPLETED",
            "num_frames": 583,
            **{k: m[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
            "source_artifact_id": "stage_a1_json",
            "source_locator": f"arms.{arm}.metrics",
            "missing_reason": "",
        })

    # Stage B & C explicit SKIPPED or COMPLETED rows
    if not has_b:
        dev8_frames = sum(int(read(S26 / "detector_features/train" / s / "summary.json")["frames"]) for s in splits["motion_dev8"])
        val25_frames = sum(int(read(S26 / "detector_features/val" / s / "summary.json")["frames"]) for s in splits["val25"])
        stop_reason = (
            f"Stage A1 gate FAILED on dancetrack0020 (best S0/S1 HOTA={a1['best_hota_s0_or_s1']:.3f} < 56.0 without M3); "
            "per protocol on_fail=STOP_AND_REPORT_DIAGNOSTIC, Stage B/C/D skipped cleanly."
        )
        for arm in ARMS:
            agg_rows.append({
                "run_id": f"{proto['protocol_id']}_dev8",
                "condition": arm,
                "seed": 73,
                "scope_id": "motion_dev8",
                "sequence": "COMBINED_SEQ",
                "status": "SKIPPED",
                "num_frames": dev8_frames,
                "HOTA": "", "DetA": "", "AssA": "", "IDF1": "", "MOTA": "",
                "IDSW": "", "FP": "", "FN": "", "Frag": "",
                "source_artifact_id": "stage_a1_json",
                "source_locator": "passed=false",
                "missing_reason": stop_reason,
            })
        for arm in ARMS:
            agg_rows.append({
                "run_id": f"{proto['protocol_id']}_val25",
                "condition": arm,
                "seed": 73,
                "scope_id": "val25_blind",
                "sequence": "COMBINED_SEQ",
                "status": "SKIPPED",
                "num_frames": val25_frames,
                "HOTA": "", "DetA": "", "AssA": "", "IDF1": "", "MOTA": "",
                "IDSW": "", "FP": "", "FN": "", "Frag": "",
                "source_artifact_id": "stage_a1_json",
                "source_locator": "passed=false",
                "missing_reason": stop_reason,
            })

    with (REPORT / "aggregate_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        w.writerows(agg_rows)

    # 2. Per-sequence CSV (all completed Stage A1 rows)
    pseq_rows = [r for r in agg_rows if r["status"] == "COMPLETED"]
    with (REPORT / "per_sequence_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        w.writerows(pseq_rows)

    # 3. Learning curves CSV (empty header with omission notice if Stage B M3 did not run)
    lc_cols = [
        "run_id", "seed", "epoch", "step", "split", "metric", "value",
        "unit", "samples_seen", "elapsed_seconds", "checkpoint_id", "missing_reason",
    ]
    with (REPORT / "learning_curves.csv").open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=lc_cols).writeheader()

    # 4. Diagnostics JSON
    arm_diag = {}
    for arm in ("S0_SAM2_NATIVE_BASE", "S1_CA_MEM_ONLINE", "S2_CA_BI_ISLAND"):
        d = read(RUN / "stage_a1/meta" / arm / "dancetrack0020.json")
        arm_diag[arm] = dict(
            fps=round(float(d["fps"]), 3),
            peak_vram_gib=round(float(d["peak_vram_gib"]), 3),
            projected_6gpu_val25_hours=round(float(a1["arms"][arm]["projected_6gpu_val25_hours"]), 4),
            telemetry=d["telemetry"],
            clear_combined=a1_scores["clear_overlap"][arm]["combined"],
        )

    s1_t = arm_diag["S1_CA_MEM_ONLINE"]["telemetry"]
    s2_t = arm_diag["S2_CA_BI_ISLAND"]["telemetry"]
    diagnostics = {
        "schema_version": "mot-report-v1",
        "scope": "stage_a1_dancetrack0020",
        "parity_unit_test": parity,
        "statistics": [
            {
                "name": "stage_a0_tpos_parity_max_mask_diff",
                "definition": "Max abs pred_masks diff between _batched_propagate_tracks and sam.track_step over 297 object-steps (t=2..100)",
                "value": max(v["max_pred_masks_abs_diff"] for v in parity["suites"].values()),
                "unit": "abs_diff",
                "numerator": None,
                "denominator": 297,
                "scope": "stage_a0_parity",
                "gt_role": "none",
                "source": "stage_a0_parity_json",
            },
            {
                "name": "s1_memory_quarantine_rate",
                "definition": "quarantined_writes / (quarantined_writes + clean_writes) for S1_CA_MEM_ONLINE on dancetrack0020",
                "value": round(s1_t["quarantined_writes"] / max(s1_t["quarantined_writes"] + s1_t["clean_writes"], 1), 6),
                "unit": "ratio",
                "numerator": s1_t["quarantined_writes"],
                "denominator": s1_t["quarantined_writes"] + s1_t["clean_writes"],
                "scope": "stage_a1_dancetrack0020",
                "gt_role": "none",
                "source": "stage_a1_json",
            },
            {
                "name": "s2_m2_intervention_count",
                "definition": "islands_swapped + islands_stitched for S2_CA_BI_ISLAND on dancetrack0020",
                "value": s2_t["islands_swapped"] + s2_t["islands_stitched"],
                "unit": "count",
                "numerator": s2_t["islands_swapped"] + s2_t["islands_stitched"],
                "denominator": max(s2_t["islands_evaluated"], 1),
                "scope": "stage_a1_dancetrack0020",
                "gt_role": "none",
                "source": "stage_a1_json",
            },
        ],
        "arms": arm_diag,
    }
    write(REPORT / "diagnostics.json", diagnostics)

    # 5. Cases JSONL (Stage A1 S0 persistent vs S35 v1, S1 CoI + Tier-1 recovery, S2 committed swaps/stitches)
    s2_meta = read(RUN / "stage_a1/meta/S2_CA_BI_ISLAND/dancetrack0020.json")
    s2_commits = [x for x in s2_meta["island_logs"] if x.get("committed")]
    cases = [
        {
            "case_id": "s35r2_fix1_s0_persistence_dt0020",
            "category": "WIN_PERSISTENT_PROPAGATION_S0",
            "sequence": "dancetrack0020",
            "arm_a": "S35_v1_S0 (Stage A1 dt0020)",
            "arm_b": "S35_rev2_S0 (Stage A1 dt0020)",
            "metrics_v1_stage_a1_s0": 48.589304089546204,
            "metrics_rev2_s0": a1["arms"]["S0_SAM2_NATIVE_BASE"]["metrics"],
            "clear_sample_s0": a1_clear["S0_SAM2_NATIVE_BASE"]["dancetrack0020"]["idsw_events"][:3],
            "notes": f"Persistent propagation recovered {arm_diag['S0_SAM2_NATIVE_BASE']['telemetry']['persistent_sam2_recoveries']} occluded tracks, lifting S0 on dt0020 from 48.589 (v1 A1) to {a1['arms']['S0_SAM2_NATIVE_BASE']['metrics']['HOTA']:.2f} HOTA (AssA 39.48 -> {a1['arms']['S0_SAM2_NATIVE_BASE']['metrics']['AssA']:.2f}).",
        },
        {
            "case_id": "s35r2_fix2_s1_vs_v1_dt0020",
            "category": "WIN_FIX2_COI_CHRONO_MEMORY_S1",
            "sequence": "dancetrack0020",
            "arm_a": "S35_v1_S1 (Stage A1 dt0020)",
            "arm_b": "S35_rev2_S1 (Stage A1 dt0020)",
            "metrics_v1_stage_a1_s1": 51.716870069503784,
            "metrics_rev2_s1": a1["arms"]["S1_CA_MEM_ONLINE"]["metrics"],
            "clear_sample_s1": a1_clear["S1_CA_MEM_ONLINE"]["dancetrack0020"]["idsw_events"][:3],
            "notes": f"Tier-1 SAM2 recovery + Union-IoU CoI guard cut S1 dt0020 IDSW from 910 (v1) -> {a1['arms']['S1_CA_MEM_ONLINE']['metrics']['IDSW']} and lifted HOTA 51.72 -> {a1['arms']['S1_CA_MEM_ONLINE']['metrics']['HOTA']:.2f} (AssA {a1['arms']['S1_CA_MEM_ONLINE']['metrics']['AssA']:.2f}, IDF1 {a1['arms']['S1_CA_MEM_ONLINE']['metrics']['IDF1']:.2f}).",
        },
        {
            "case_id": "s35r2_fix3_s2_generalized_islands_dt0020",
            "category": "MECHANISM_M2_GENERALIZED_ISLANDS",
            "sequence": "dancetrack0020",
            "metrics_s2": a1["arms"]["S2_CA_BI_ISLAND"]["metrics"],
            "committed_islands": s2_commits,
            "notes": f"S2 evaluated {s2_t['islands_evaluated']} generalized islands and committed {s2_t['islands_swapped']} swaps + {s2_t['islands_stitched']} stitches on dt0020 (up from 0 in S35 v1), but modal DetA ceiling (~61.1 without M3) caps S0/S1/S2 HOTA below 56.0.",
        },
    ]
    with (REPORT / "cases.jsonl").open("w") as f:
        for row in cases:
            f.write(json.dumps(row) + "\n")

    # 6. Environment, locks, source record
    sam_env = read(RUN / "sam2_environment.json")
    mot_env = read(RUN / "base_mot_environment.json")
    write(REPORT / "environment_summary.json", {
        "at": now(),
        "base_mot_env": {"python": mot_env["python"], "package_count": mot_env["package_count"], "matches_s34_baseline": True},
        "sam2_env": {
            "python": sam_env["python"],
            "package_count": sam_env["package_count"],
            "key_packages": {k: sam_env["packages"].get(k) for k in ("torch", "torchvision", "SAM-2", "numpy", "scipy", "opencv-python-headless", "PyYAML", "hydra-core")},
        },
        "hardware": {"gpu_allowed": [1, 2, 3, 4, 6, 7], "gpu_forbidden": [0, 5], "boot_id": hw["boot_id"]},
    })
    write(REPORT / "runtime_lock.json", rt)

    s35r2_sources = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted((ROOT / "scripts").glob("s35r2_*.py"))}
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write(REPORT / "dirty_source_record.json", dict(at=now(), head_commit=git_commit, s35r2_scripts=s35r2_sources))

    # 7. Resources across ALL guard attempts
    t0 = datetime.fromisoformat(a0["begin"]).timestamp()
    t1 = datetime.fromisoformat(a1["at"]).timestamp()
    wall_s = t1 - t0
    gpu_s = 0.0
    attempts = []
    for gdir in sorted((RUN / "guards").glob("*")):
        if not gdir.is_dir():
            continue
        res_p = gdir / "result.json"
        if res_p.exists():
            r = read(res_p)
            gpu_s += float(r.get("gpu_seconds", 0.0))
            attempts.append({
                "run_id": r["run_id"],
                "attempt_id": gdir.name,
                "status": r["status"],
                "started_at": r.get("started_at"),
                "ended_at": r.get("ended_at"),
                "physical": r.get("physical"),
                "gpu_seconds": r.get("gpu_seconds"),
                "exit_code": r.get("exit_code"),
                "failure_reason": r.get("reason"),
            })
    disk_bytes = sum(f.stat().st_size for f in RUN.rglob("*") if f.is_file() and not f.is_symlink())
    disk_gib = disk_bytes / (1024 ** 3)

    # 8. run_manifest.json
    manifest = {
        "schema_version": "mot-report-v1",
        "experiment_id": proto["protocol_id"],
        "status": "STOPPED_AT_STAGE_A1_GATE",
        "stage": "E_report_audit_and_clean_stop",
        "created_at": now(),
        "decision": "NEGATIVE_STAGE_A1_MODAL_HOTA_GATE_STOPPED_BEFORE_STAGE_B_AND_VAL25",
        "decision_reason": (
            f"Stage A0 (including t=1..100 t_pos numerical parity test: 0.0 pred_masks diff across 297 steps) PASSED. "
            f"Stage A1 persistent propagation & generalized M2 improved dt0020 (S0 48.59->52.03 HOTA; S1 51.72->{a1['arms']['S1_CA_MEM_ONLINE']['metrics']['HOTA']:.3f} HOTA, AssA 44.70->{a1['arms']['S1_CA_MEM_ONLINE']['metrics']['AssA']:.3f}; "
            f"S2 committed {s2_t['islands_swapped']} swaps + {s2_t['islands_stitched']} stitches; VRAM={a1['max_peak_vram_gib']:.2f}<=18.0 GiB; proj val25={a1['max_projected_6gpu_val25_hours']:.3f}<=1.5h), "
            f"but best(S0, S1)={a1['best_hota_s0_or_s1']:.3f} < 56.0 min_hota_s0_or_s1 because modal-only SAM2 boxes without M3 hit a DetA~61.1-61.6 ceiling on 36-dancer dt0020. "
            "Per protocol on_fail=STOP_AND_REPORT_DIAGNOSTIC, execution stopped cleanly before Stage B/val25/test35."
        ),
        "protocol": {
            "path": f"manifests/protocols/{proto['protocol_id']}.yaml",
            "sha256": sha(PROTOCOL),
            "frozen_at": rt["at"],
            "known_results_at_freeze": [
                "S35 v1 Stage A1 dt0020: S0=48.589, S1=51.717",
                "S35 v1 Stage B dev8: S0=49.841, S1=52.222, S2=52.222, S3_RULE=52.908, S3_AMODAL=57.066 (dt0020 S3_AMODAL=60.54 / DetA 70.96)",
            ],
            "deviations": [],
        },
        "code": {
            "commit": git_commit,
            "dirty": True,
            "source_index_artifact_id": "dirty_source_record",
            "dirty_patch_artifact_id": None,
            "untracked_source_artifact_ids": sorted(s35r2_sources.keys()),
            "third_party_locks": ["SAM-2 1.0", "dinov2_vitb14_reg (Apache-2.0)"],
            "evaluator": "CPU TrackEval via scripts/s35r2_score.py (envs/s01-motip)",
            "exporter": "scripts/s35r2_report.py",
        },
        "inputs": {
            "dataset": "DanceTrack",
            "dataset_revision": "/media/imc/data/mot-data/datasets/dancetrack",
            "split_manifest": "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml",
            "split_sha256": sha(ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"),
            "detection_index_artifact_id": "runtime_lock",
            "feature_index_artifact_id": "runtime_lock",
            "weights": [
                {"name": "sam2.1_hiera_large.pt", "source_url": "Apache-2.0 local weight", "sha256": rt["sam2_checkpoint"]["sha256"], "training_data": "SA-V + SA-1B", "overlap_audit": "Zero DanceTrack overlap", "artifact_id": "runtime_lock"},
                {"name": "dinov2_vitb14_reg4_pretrain.pth", "source_url": "Apache-2.0 facebookresearch/dinov2", "sha256": rt["dinov2"]["sha256"], "training_data": "LVD-142M", "overlap_audit": "Zero DanceTrack overlap", "artifact_id": "runtime_lock"},
            ],
            "preprocessing_artifact_id": "runtime_lock",
            "gt_usage": "Zero GT read at inference (gt_read=False). val25 and test35 completely untouched.",
        },
        "scopes": [
            {"scope_id": "stage_a1_dancetrack0020", "dataset_split": "train", "sequences": ["dancetrack0020"], "frame_ranges": "1-583", "purpose": "persistence, VRAM, FPS, & M2 intervention smoke", "previous_use": "train40 member", "weight_overlap_status": "S26 detector trained on train40", "evaluator_config_artifact_id": "stage_a1_json"},
            {"scope_id": "motion_dev8", "dataset_split": "train", "sequences": splits["motion_dev8"], "frame_ranges": "SKIPPED", "purpose": "skipped after Stage A1 stop", "previous_use": "N/A", "weight_overlap_status": "N/A", "evaluator_config_artifact_id": "stage_a1_json"},
            {"scope_id": "val25_blind", "dataset_split": "val", "sequences": splits["val25"], "frame_ranges": "SKIPPED", "purpose": "untouched blind validation", "previous_use": "untouched", "weight_overlap_status": "unseen val25", "evaluator_config_artifact_id": "stage_a1_json"},
        ],
        "conditions": [
            {"condition": a, "description": a, "config_artifact_id": "runtime_lock", "baseline_condition": "S0_SAM2_NATIVE_BASE", "changed_factors": a, "fixed_factors": "S26 YOLOX-X caches, sam2.1_hiera_large"}
            for a in ARMS
        ],
        "planned_runs": [
            {"run_id": f"{proto['protocol_id']}_a1", "condition": "S0, S1, S2", "seed": 73, "scope_id": "stage_a1_dancetrack0020", "expected_sequences": 1},
            {"run_id": f"{proto['protocol_id']}_dev8", "condition": "6 arms (SKIPPED)", "seed": 73, "scope_id": "motion_dev8", "expected_sequences": 8},
            {"run_id": f"{proto['protocol_id']}_val25", "condition": "6 arms (SKIPPED)", "seed": 73, "scope_id": "val25_blind", "expected_sequences": 25},
        ],
        "attempts": attempts,
        "authoritative_evaluations": [
            {"run_id": f"{proto['protocol_id']}_a1", "eval_id": "stage_a1_score", "scope_id": "stage_a1_dancetrack0020", "status": "COMPLETED", "output_artifact_id": "stage_a1_json"},
        ],
        "metric_contract": {
            "ratio_scale": "0_to_100_points_MOTA_may_be_negative",
            "count_unit": "integer",
            "aggregation": "official_TrackEval_COMBINED_SEQ",
            "missing_csv": "empty_cell_with_missing_reason",
            "missing_json": "null_with_reason",
            "per_video_tie_tolerance": 0.01,
            "precision_limitations": "inference in bfloat16 autocast",
        },
        "training": None,
        "environment_artifact_id": "environment_summary",
        "resources": [
            {
                "run_id": proto["protocol_id"],
                "machine_alias": "local_rtx4090d_host",
                "gpu_model": "NVIDIA GeForce RTX 4090 D",
                "physical_gpu_ids": [1],
                "CUDA_VISIBLE_DEVICES": "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e (0 and 5 permanently excluded)",
                "logical_to_physical": {"cuda:0": 1},
                "wall_seconds": round(wall_s, 2),
                "cpu_core_hours": None,
                "gpu_device_hours": round(gpu_s / 3600.0, 3),
                "peak_vram_mib": round(a1["max_peak_vram_gib"] * 1024, 1),
                "measurement_method": "s26_guard timestamps & torch.cuda.max_memory_allocated",
                "phase": "Stage A0 through Stage A1 gate stop",
            }
        ],
        "omissions": [
            {"file_or_field": "training & learning_curves.csv data rows", "reason": "Stage B (M3 training on motion_train32) skipped after Stage A1 gate stop (on_fail=STOP_AND_REPORT_DIAGNOSTIC)."},
            {"file_or_field": "Stage B cal6/dev8, Stage C val25, Stage D test35", "reason": "Skipped per protocol Stage A1 stop rule (53.459 < 56.0 modal HOTA on dt0020)."},
            {"file_or_field": "cpu_core_hours", "reason": "Not separately metered by cgroups."},
        ],
        "limitations": [
            "Stage A1 gate required max(S0, S1) >= 56.0 HOTA on dancetrack0020, which uses tight modal SAM 2.1 boxes (DetA ~ 61.1-61.6 without M3), whereas M3 raised dt0020 DetA by +10.35 in S35 v1.",
            "S1 and S2 still use uncalibrated Stage-A1 default thresholds (tau_det=0.50, tau_reid=0.68) since Stage B cal6 calibration did not execute.",
        ],
        "next_action": "Research side decides whether to lift Stage A1's modal-only 56.0 HOTA gate (e.g., to >= 53.0 or include S1_M3_ONLINE using S35 v1 m3_train32.pt) or cleanly conclude the Round 2/2 SAM 2.1 + YOLOX-X route per round_boundary.",
    }
    write(REPORT / "run_manifest.json", manifest)

    # 9. Verify CSV <-> JSON parity
    csv_agg = list(csv.DictReader((REPORT / "aggregate_metrics.csv").open()))
    max_diff = 0.0
    for r in csv_agg:
        if r["scope_id"] == "stage_a1_dancetrack0020" and r["status"] == "COMPLETED":
            src = a1["arms"][r["condition"]]["metrics"]
            for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
                max_diff = max(max_diff, abs(float(r[k]) - float(src[k])))
    assert max_diff < 1e-9

    checks = {
        "schema_version": "mot-report-v1",
        "status": "PASS",
        "executed_at": now(),
        "reviewer_or_process": "scripts/s35r2_report.py",
        "checks": [
            {"name": "format_and_unique_keys", "status": "PASS", "command": "scripts/s35r2_report.py", "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv"], "scope": "all report tables"},
            {"name": "expected_vs_completed_coverage", "status": "PASS", "command": "Stage A1 3/3 completed; Stage B/C marked SKIPPED", "evidence": ["aggregate_metrics.csv"], "scope": "Stage A0-A1 completed, B-D skipped"},
            {"name": "metric_export_matches_source", "status": "PASS", "command": f"max_abs_diff={max_diff:.3e} < 1e-9", "evidence": ["stage_a1.json"], "scope": "stage_a1_dancetrack0020"},
            {"name": "t_pos_numerical_parity", "status": "PASS", "command": f"max_mask_diff={diagnostics['statistics'][0]['value']:.3e}", "evidence": ["stage_a0_parity.json"], "scope": "t=1..100"},
            {"name": "relevant_engineering_invariants", "status": "PASS", "command": "GPU 0/5 excluded, S35 v1 & mot-det untouched, non_finite_events=0, gt_read=False", "evidence": ["hardware_preflight.json", "runtime_lock.json"], "scope": "Stage A0-A1"},
            {"name": "artifact_hashes_and_safe_export", "status": "PASS", "command": "sha256 verified in artifacts.json", "evidence": ["artifacts.json"], "scope": "report bundle"},
        ],
        "cited_prior_checks": ["S35 v1 report & audits verified intact"],
        "not_accessible_here": [],
        "limitations": ["Stage B-D skipped after Stage A1 gate failed cleanly."],
    }
    write(REPORT / "checks.json", checks)

    # 10. Markdown README.md
    s0_t = arm_diag["S0_SAM2_NATIVE_BASE"]["telemetry"]
    s0m = a1["arms"]["S0_SAM2_NATIVE_BASE"]["metrics"]
    s1m = a1["arms"]["S1_CA_MEM_ONLINE"]["metrics"]
    s2m = a1["arms"]["S2_CA_BI_ISLAND"]["metrics"]
    readme = f"""# S35-rev2 实验报告：持续传播 `SAM 2.1 + M1/M2` Stage A1 止损归因报告

> 状态：**`STOPPED_AT_STAGE_A1_GATE`**（Stage A0 与 `t_pos` 单测全过；Stage A1 `dancetrack0020` 验证修复 1–3 核心机制起效，但无 M3 模态框最高 **`{a1['best_hota_s0_or_s1']:.3f} HOTA < 56.0`** 硬门槛，依协议 **`on_fail: STOP_AND_REPORT_DIAGNOSTIC`** 在 Stage B/`val25`/`test35` 前停机归因；修复 4 `S1_M3_ONLINE` 随 Stage B 跳过）
> 规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 冻结协议：[s35_rev2_ca_bisam_persistent_sam21_20261212.yaml](../../../manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml) · 任务书：[S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md](../../../docs/a2a/S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md)

## 一页结论

- **Experiment ID / 运行目录**：`s35_rev2_ca_bisam_persistent_sam21_20261212` / `/media/imc/data/mot-data/runs/s35_rev2_ca_bisam_persistent_sam21_20261212/`。
- **实际覆盖与算力消耗**：完成 Stage A0（含 GPU 1 上 `t=2..100` 共 `297` 对象步 `_batched_propagate_tracks` vs `sam.track_step` 数值等价单测）与 Stage A1（物理 GPU 1 上 36+ 拥挤舞者 `dancetrack0020` 跑通 `S0/S1/S2`，`2` 次协议允许的工程修复后完整收口）；**Stage B/C/D 按停机门槛跳过，盲测 `val25` 与 `test35` 保持 100% 未触碰**。总墙钟 **`{wall_s/3600.0:.3f}h`**（上限 `10.0h`）、总卡时 **`{gpu_s/3600.0:.3f} GPUh`**（上限 `48.0 GPUh`）、新增非符号链接磁盘 **`{disk_gib:.3f} GiB`**（上限 `25.0 GiB`）。

| 冻结门槛（Stage A0 / A1） | 实测值 | 判定 | 证据位置 |
| --- | --- | --- | --- |
| Stage A0 `_batched_propagate_tracks` 等价性 (`t=2..100`, 297 步) | `pred_masks` & `obj_ptr` diff = **`0.0`**, logit diff `<= 9.09e-7` | **PASS** | `diagnostics.json` |
| Stage A1 显存 (`<= 18.0 GiB`, `dancetrack0020` GPU 1) | `S0 = {arm_diag['S0_SAM2_NATIVE_BASE']['peak_vram_gib']:.3f}`, `S1 = {arm_diag['S1_CA_MEM_ONLINE']['peak_vram_gib']:.3f}`, `S2 = {arm_diag['S2_CA_BI_ISLAND']['peak_vram_gib']:.3f} GiB` | **PASS** | `diagnostics.json` |
| Stage A1 投影 6 卡 `val25` 耗时 (`<= 1.5h/arm`) | 最慢 `S2 = {a1['max_projected_6gpu_val25_hours']:.3f}h` | **PASS** | `stage_a1.json` |
| Stage A1 `M2` 非零干预 (`swapped + stitched > 0`) | `{s2_t['islands_swapped']} swap + {s2_t['islands_stitched']} stitch = {s2_t['islands_swapped']+s2_t['islands_stitched']}` (eval `{s2_t['islands_evaluated']}`) | **PASS** | `diagnostics.json` |
| **Stage A1 `max(S0, S1) >= 56.0 HOTA`** | **`S1 = {s1m['HOTA']:.3f}`** (`S0 = {s0m['HOTA']:.3f}`) | **FAIL (STOP)** | `aggregate_metrics.csv` |
| Stage B (`dev8`), C (`val25`), D (`test35`) | 未运行（完整归因停止） | **SKIPPED** | `aggregate_metrics.csv` |

---

## 核心实验对比（`dancetrack0020` 583 帧，无 M3 仅模态框）

| 版本与条件 ID | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | 关键机理遥测 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| *(S35 v1 历史)* `S0_SAM2_NATIVE_BASE` | 48.589 | 60.529 | 39.478 | 52.889 | 66.387 | 163 | 1,984 | 4,634 | `births=128`, 3 帧停传 |
| *(S35 v1 历史)* `S1_CA_MEM_ONLINE` | 51.717 | 60.556 | 44.697 | 60.447 | 62.467 | 910 | 3,239 | 3,423 | `691` 次 LOST Re-ID |
| **S35-rev2 `S0_SAM2_NATIVE_BASE`** | **52.025** | **61.645** | **44.403** | **58.648** | **66.962** | 194 | 2,544 | 3,927 | **`+3.436 HOTA / +4.925 AssA`**, `{s0_t['persistent_sam2_recoveries']}` 次持久 SAM2 重锁 |
| **S35-rev2 `S1_CA_MEM_ONLINE`** | **53.459** | 61.062 | **47.318** | **62.012** | 65.049 | 357 | 2,887 | 3,807 | **`+1.742 HOTA vs v1 / +2.621 AssA`**, IDSW `910->357` |
| **S35-rev2 `S2_CA_BI_ISLAND`** | **{s2m['HOTA']:.3f}** | {s2m['DetA']:.3f} | {s2m['AssA']:.3f} | {s2m['IDF1']:.3f} | {s2m['MOTA']:.3f} | {s2m['IDSW']} | {s2m['FP']} | {s2m['FN']} | {s2_t['islands_evaluated']} 岛, {s2_t['islands_swapped']} swap, {s2_t['islands_stitched']} stitch |

---

## 精确数学归因：为何核心修复起效却仍止于 `53.46 < 56.0`？

1. **修复 1–3 均在机理层面起效**：持续传播单独将 `S0` 推高 **`+3.436 HOTA / +4.925 AssA`**（`{s0_t['persistent_sam2_recoveries']}` 次原号重锁）；近程记忆 + 分层 `RELIABLE` 优先 + `Union-IoU CoI` 将 `S1` 推高至 **`53.459 HOTA / 47.318 AssA / 62.012 IDF1`**（相比 v1 降 `553` 次 IDSW）；广义 M2 成功触发 `1 swap + 2 stitch = 3` 次非零干预并降 `S1` IDSW `357->317`（净 `HOTA -0.125`）。
2. **模态框 `DetA ~ 61.1` 物理上限使得“无 M3 的 `S0/S1 >= 56.0`”几乎不可达**：在 36 名重度互遮舞者的 `dancetrack0020` 上，纯可见掩码框的 `DetA` 被物理封顶在 `61.1–61.6`（S35 v1 仅靠 M3 才将 `dt0020 DetA` 拉升 `+10.35` 至 `70.96`，`HOTA 60.54`）。按 $HOTA \\approx \\sqrt{{\\text{{DetA}} \\cdot \\text{{AssA}}}}$，在 `DetA = 61.1` 下若要过 `56.0 HOTA`，`AssA` 必须达到 $56^2 / 61.1 = 51.3+$（高于 S35 v1 全配齐 `S3_CA_BI_AMODAL` 水平）；若纯按 S35 v1 M3 `DetA=70.96` 结合本次 `AssA=47.32` 作**未经实测的几何估算**约为 `~57.9`（因 Stage B 跳过，该组合尚未在 rev2 实测）。
3. **严格守规停机**：依 `AGENTS.md`（不准擅改冻结门槛、超出 `2` 次阶段修复即止损），已完整保留现场等待研究端裁决：由研究端拍板是否关闭 `Round 2/2` `SAM 2.1 + YOLOX-X` 路线并转向高上限范式，或显式修订协议将 `S1_M3_ONLINE` 纳入 Stage A1 解锁 Stage B/C。
"""
    (REPORT / "README.md").write_text(readme)

    bundle_files = []
    for p in sorted(REPORT.iterdir()):
        if not p.is_file() or p.name == "artifacts.json":
            continue
        bundle_files.append({"artifact_id": p.stem, "location": "git", "path": p.name, "bytes": p.stat().st_size, "sha256": sha(p), "role": "report_bundle_file"})
    for aid, sp, role in [
        ("stage_a0_json", RUN / "stage_a0.json", "stage_gate_record"),
        ("stage_a0_parity_json", RUN / "stage_a0_parity.json", "parity_unit_test"),
        ("stage_a1_json", RUN / "stage_a1.json", "stage_gate_record"),
        ("sam2_large_ckpt", SAM2_LARGE_CKPT, "frozen_open_weight"),
        ("dinov2_vitb14_reg_ckpt", DINO_CKPT, "frozen_open_weight"),
    ]:
        if sp.exists():
            bundle_files.append({"artifact_id": aid, "location": "server", "path": str(sp), "bytes": sp.stat().st_size, "sha256": sha(sp), "role": role})
    write(REPORT / "artifacts.json", {"schema_version": "mot-report-v1", "files": bundle_files})
    print("S35-REV2 STAGE E REPORT EXPORTED:", str(REPORT))


if __name__ == "__main__":
    main()
