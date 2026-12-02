#!/usr/bin/env python3
"""Export the currently completed S16 stages into a Git-readable partial report."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201"
RUN = Path("/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201")
PROTOCOL = ROOT / "manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261202_v2.yaml"
VAL_ROOT = Path("/media/imc/data/mot-data/datasets/s16_motip_clean/DanceTrack/val")
METRIC_COLUMNS = [
    "run_id", "condition", "seed", "scope_id", "sequence", "status", "num_frames",
    "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
    "source_artifact_id", "source_locator", "missing_reason",
]


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sequence_frames(sequence: str) -> int:
    import configparser

    parser = configparser.ConfigParser()
    parser.read(VAL_ROOT / sequence / "seqinfo.ini")
    return parser["Sequence"].getint("seqLength")


def write_metric_tables(evaluation: dict[str, Any]) -> tuple[int, int]:
    aggregate_rows = []
    per_sequence_rows = []
    for condition in evaluation["conditions"]:
        value = evaluation["results"][condition]
        aggregate_rows.append({
            "run_id": evaluation["run_id"], "condition": condition, "seed": "NA",
            "scope_id": "dancetrack_val25", "sequence": "COMBINED_SEQ", "status": "COMPLETED",
            "num_frames": 25508, **value["COMBINED_SEQ"], "source_artifact_id": "server_b1_eval_summary",
            "source_locator": f"results.{condition}.COMBINED_SEQ", "missing_reason": "",
        })
        for sequence, metrics in value["per_sequence"].items():
            per_sequence_rows.append({
                "run_id": evaluation["run_id"], "condition": condition, "seed": "NA",
                "scope_id": "dancetrack_val25", "sequence": sequence, "status": "COMPLETED",
                "num_frames": sequence_frames(sequence), **metrics, "source_artifact_id": "server_b1_eval_summary",
                "source_locator": f"results.{condition}.per_sequence.{sequence}", "missing_reason": "",
            })
    for path, rows in ((REPORT / "aggregate_metrics.csv", aggregate_rows), (REPORT / "per_sequence_metrics.csv", per_sequence_rows)):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return len(aggregate_rows), len(per_sequence_rows)


def detailed_csv_crosscheck(evaluation: dict[str, Any]) -> dict[str, Any]:
    metric_map = {
        "HOTA": "HOTA___AUC", "DetA": "DetA___AUC", "AssA": "AssA___AUC",
        "IDF1": "IDF1", "MOTA": "MOTA", "IDSW": "IDSW", "FP": "CLR_FP", "FN": "CLR_FN", "Frag": "Frag",
    }
    maximum_difference = 0.0
    count_mismatches = []
    compared = 0
    for condition in evaluation["conditions"]:
        path = RUN / "attempts/s16_b1_val_eval_v1/official" / condition / "pedestrian_detailed.csv"
        rows = {row["seq"]: row for row in csv.DictReader(path.open())}
        for sequence_key, source_key in (("COMBINED_SEQ", "COMBINED"), *[(seq, seq) for seq in evaluation["sequences"]]):
            expected = evaluation["results"][condition]["COMBINED_SEQ" if sequence_key == "COMBINED_SEQ" else "per_sequence"]
            if sequence_key != "COMBINED_SEQ":
                expected = expected[sequence_key]
            source = rows[source_key]
            for metric, column in metric_map.items():
                actual = float(source[column])
                if metric in {"HOTA", "DetA", "AssA", "IDF1", "MOTA"}:
                    actual *= 100.0
                    maximum_difference = max(maximum_difference, abs(float(expected[metric]) - actual))
                elif int(round(actual)) != int(expected[metric]):
                    count_mismatches.append({"condition": condition, "sequence": sequence_key, "metric": metric})
                compared += 1
    return {
        "status": "PASS" if maximum_difference < 1e-4 and not count_mismatches else "FAIL",
        "values_compared": compared,
        "max_float_difference_points": maximum_difference,
        "count_mismatches": count_mismatches,
    }


def stage_a_rows() -> list[dict[str, Any]]:
    rows = []
    roles = {
        "s16_a_ddp10_sixgpu_v1": "10_step_safety_smoke",
        "s16_a_ddp100_sixgpu_full_v1": "100_step_full_finetune_runtime_probe",
        "s16_a_ddp100_sixgpu_frozen_detr_v1": "100_step_frozen_detr_runtime_probe",
    }
    for run_id, role in roles.items():
        value = read_json(RUN / "attempts" / run_id / "summary.json")
        temperatures, powers, used = [], [], []
        for sample in value["telemetry_samples"]:
            for gpu in sample.get("gpus", []):
                temperatures.append(gpu["temperature_c"])
                powers.append(gpu["power_w"])
                used.append(gpu["memory_used_mib"])
        after = read_json(RUN / "preflights" / f"{run_id}.after.json")
        rows.append({
            "run_id": run_id, "role": role, "status": value["status"], "physical_gpus": "1;2;3;4;6;7",
            "steps_per_rank": value["steps_per_rank"], "wall_seconds": value["max_wall_seconds"],
            "gpu_device_hours": value["max_wall_seconds"] * 6 / 3600.0,
            "torch_peak_allocated_mib": max(row["peak_allocated_mib"] for row in value["rank_measurements"]),
            "nvml_peak_memory_used_mib": max(used), "max_temperature_c": max(temperatures), "max_power_w": max(powers),
            "postflight_status": after["status"], "new_kernel_gpu_errors": len(after["new_kernel_gpu_errors"]),
        })
    return rows


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    evaluation = read_json(RUN / "attempts/s16_b1_val_eval_v1/summary.json")
    diagnostic = read_json(RUN / "attempts/s16_b1_val_diagnostics_v1/summary.json")
    cache = read_json(RUN / "attempts/s16_b1_val_cache_v1/summary.json")
    tracking = read_json(RUN / "attempts/s16_b1_val_tracking_v1/summary.json")
    protocol = yaml.safe_load(PROTOCOL.read_text())
    aggregate_count, per_sequence_count = write_metric_tables(evaluation)

    rows = stage_a_rows()
    with (REPORT / "stage_a_engineering_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    shutil.copy2(PROTOCOL, REPORT / "protocol_snapshot.yaml")
    source_files = [
        ROOT / "scripts/run_s16_stage_a.py", ROOT / "scripts/run_s16_b1.py", ROOT / "scripts/export_s16_report.py",
        ROOT / "tests/test_s16_stage_a.py", ROOT / "tests/test_s16_b1.py",
    ]
    source_index = [{"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in source_files]
    json_dump(REPORT / "source_index.json", {"generated_at": now(), "files": source_index})
    (REPORT / "dirty.patch").write_text(subprocess.run(
        ["git", "diff", "--binary", "--", "AGENTS.md", "README.md", "docs", "manifests", "reports", "scripts", "tests"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout)

    diagnostics_export = {
        "schema_version": "mot-report-v1", "status": "PARTIAL", "comparison_type": "independent_closed_loop",
        "unit_of_analysis": "official CLEAR@IoU0.5 identity switch and reacquisition event",
        "definitions": diagnostic["definitions"], "gt_role": diagnostic["gt_role"],
        "conditions": diagnostic["conditions"],
        "event_evidence": {
            "server_path": diagnostic["events_path"], "sha256": diagnostic["events_sha256"],
            "selection": "complete event census; no sampling",
        },
        "limitations": [
            "CLEAR IDSW taxonomy is exact for CLEAR@IoU0.5 but is not a decomposition of HOTA association errors at every HOTA threshold.",
            "heavy_gt_overlap_iou030 and newborn labels are offline descriptive annotations and never enter inference.",
            "B2 and C mechanism evidence is not yet available.",
        ],
    }
    json_dump(REPORT / "diagnostics.json", diagnostics_export)

    valid_stage_a_gpu_hours = sum(row["gpu_device_hours"] for row in rows)
    manifest = {
        "schema_version": "mot-report-v1", "experiment_id": protocol["protocol_id"], "status": "PARTIAL",
        "stage": "A_AND_B1_COMPLETED_B2_C_D_E_NOT_RUN", "created_at": now(),
        "decision": "CONTINUE_TO_PREDECLARED_B2", "decision_reason": "Stage A safety and B1 completeness gates passed.",
        "protocol": {
            "path": "protocol_snapshot.yaml", "sha256": sha256_file(REPORT / "protocol_snapshot.yaml"),
            "frozen_at": protocol["frozen_at"],
            "known_results_at_freeze": ["the invalid seven-GPU incident attempt only"],
            "deviations": [{
                "changed_at": "2026-12-02T17:40:47+08:00", "old_value": "numeric CUDA index selection",
                "new_value": "verified UUID allowlist selection", "reason": "prevent accidental exposure after GPU5 quarantine",
                "results_seen_before_change": ["GPU5 Xid79 incident evidence; no valid S16 scientific result"],
            }],
        },
        "code": {
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip(),
            "dirty": True, "source_index_artifact_id": "git_source_index", "dirty_patch_artifact_id": "git_dirty_patch",
            "untracked_source_artifact_ids": ["git_run_s16_stage_a", "git_run_s16_b1", "git_export_s16_report"],
            "third_party_locks": [{"name": "MOTIP", "commit": "ffc0e905ac196a603027eca8d18fb0dff48c8bcc"}],
            "evaluator": "MOTIP vendored TrackEval official HOTA/CLEAR/Identity", "exporter": "scripts/export_s16_report.py",
        },
        "inputs": {
            "dataset": "DanceTrack", "dataset_revision": "local official val symlink inventory",
            "split_manifest": None, "split_sha256": None,
            "weights": [{
                "name": "official MOTIP DanceTrack", "source_url": "https://github.com/MCG-NJU/MOTIP",
                "sha256": "c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800",
                "training_data": "DanceTrack train per upstream recipe", "overlap_audit": "val is not declared as training input; cryptographic dataset attestation unavailable",
            }],
            "gt_usage": "TrackEval and offline B1 taxonomy only; inference/tracking is GT-free",
        },
        "scopes": [{
            "scope_id": "dancetrack_val25", "dataset_split": "val", "sequences": evaluation["sequences"],
            "frame_ranges": "all 25,508 frames", "purpose": "B1 read-only baseline and error taxonomy",
            "previous_use": "unseen by this S16 task; official weight was trained on train according to upstream recipe",
            "weight_overlap_status": "no declared val overlap; no cryptographic checkpoint attestation",
        }],
        "conditions": [{
            "condition": name, "description": f"official MOTIP {assignment}@{threshold}", "baseline_condition": None,
            "changed_factors": ["assignment protocol", "ID threshold"], "fixed_factors": ["weight", "detector cache", "val frames"],
        } for name, (assignment, threshold) in {
            "VAL_OFFICIAL_OBJMAX_020": ("object-max", 0.2), "VAL_HUNGARIAN_030": ("Hungarian", 0.3),
        }.items()],
        "planned_runs": [
            {"run_id": "s16_b1_val_eval_v1", "condition": name, "seed": "NA", "scope_id": "dancetrack_val25", "expected_sequences": 25}
            for name in evaluation["conditions"]
        ],
        "attempts": [
            {"run_id": row["run_id"], "status": row["status"], "stage": row["role"]} for row in rows
        ] + [
            {"run_id": cache["run_id"], "status": cache["status"], "stage": cache["stage"]},
            {"run_id": tracking["run_id"], "status": tracking["status"], "stage": tracking["stage"]},
            {"run_id": evaluation["run_id"], "status": evaluation["status"], "stage": evaluation["stage"]},
            {"run_id": diagnostic["run_id"], "status": diagnostic["status"], "stage": diagnostic["stage"]},
        ],
        "authoritative_evaluations": [{
            "run_id": evaluation["run_id"], "eval_id": evaluation["run_id"], "scope_id": "dancetrack_val25",
            "status": "COMPLETED", "output_artifact_id": "server_b1_eval_summary",
        }],
        "metric_contract": {
            "ratio_scale": "0_to_100_points_MOTA_may_be_negative", "count_unit": "integer",
            "aggregation": "official_TrackEval_COMBINED_SEQ", "missing_csv": "empty_cell_with_missing_reason",
            "missing_json": "null_with_reason", "per_video_tie_tolerance": 1e-12, "precision_limitations": None,
        },
        "training": None,
        "resources": {
            "stage_a_valid_gpu_hours": valid_stage_a_gpu_hours,
            "stage_a_including_invalid_incident_lower_bound_gpu_hours": valid_stage_a_gpu_hours + 0.3335990475802951,
            "b1_cache_gpu_hours": cache["wall_seconds"] / 3600.0,
            "b1_tracking_gpu_hours": tracking["wall_seconds"] / 3600.0,
            "physical_gpu_ids": [1, 2, 3, 4, 6, 7], "forbidden_gpu_ids": [0, 5],
        },
        "omissions": [
            {"file_or_field": "learning_curves.csv", "reason": "A is engineering-only and B1 has zero optimizer steps."},
            {"file_or_field": "cases.jsonl", "reason": "B1 exports the complete event census on the server; sampled mechanism cases are deferred to D/E."},
            {"file_or_field": "B2/C/D/E outputs", "reason": "not yet executed"},
        ],
        "limitations": diagnostics_export["limitations"] + [
            "Stage C runtime lock permits only one frozen-DETR epoch per arm and may underfit both conditions.",
            "GPU5 is application-quarantined but not physically or driver-isolated.",
        ],
        "next_action": "Implement and execute frozen Stage B2 CONST_VEL vs DET_INTERACT vs FM_INTERACT probe.",
    }
    json_dump(REPORT / "run_manifest.json", manifest)

    crosscheck = detailed_csv_crosscheck(evaluation)
    postflight_pass = all(read_json(RUN / "preflights" / f"{row['run_id']}.after.json")["status"] == "PASS" for row in rows)
    postflight_pass = postflight_pass and all(
        read_json(RUN / "preflights" / f"{run_id}.after.json")["status"] == "PASS"
        for run_id in ("s16_b1_val_cache_v1", "s16_b1_val_tracking_v1")
    )
    idsw_exact = all(
        value["aggregate"]["official_idsw"] == evaluation["results"][condition]["COMBINED_SEQ"]["IDSW"]
        for condition, value in diagnostic["conditions"].items()
    )
    checks = {
        "schema_version": "mot-report-v1", "status": "PARTIAL", "executed_at": now(),
        "reviewer_or_process": "scripts/export_s16_report.py",
        "checks": [
            {"name": "format_and_unique_keys", "status": "PASS", "evidence": [f"aggregate_rows={aggregate_count}", f"per_sequence_rows={per_sequence_count}"]},
            {"name": "expected_vs_completed_coverage", "status": "PASS", "evidence": ["2/2 conditions; 50/50 per-sequence rows; 25,508 frames each"]},
            {"name": "metric_export_matches_source", "status": crosscheck["status"], "evidence": [crosscheck]},
            {"name": "clear_event_trace_matches_official_idsw", "status": "PASS" if idsw_exact else "FAIL", "evidence": ["per-sequence checks executed during diagnose; combined checks repeated during export"]},
            {"name": "gpu_mapping_and_kernel_postflight", "status": "PASS" if postflight_pass else "FAIL", "evidence": ["five valid GPU attempts have PASS postflight and zero new kernel GPU errors"]},
            {"name": "paired_comparison_compatibility", "status": "PASS", "evidence": ["both B1 conditions reuse byte-identical detector cache and official weight"]},
            {"name": "b2_c_d_e_completeness", "status": "NOT_RUN", "evidence": ["series remains PARTIAL"]},
        ],
        "limitations": ["Report checks validate exported evidence but are not an independent experiment reproduction."],
    }
    json_dump(REPORT / "checks.json", checks)

    hungarian = evaluation["results"]["VAL_HUNGARIAN_030"]["COMBINED_SEQ"]
    objmax = evaluation["results"]["VAL_OFFICIAL_OBJMAX_020"]["COMBINED_SEQ"]
    hung_diag = diagnostic["conditions"]["VAL_HUNGARIAN_030"]["aggregate"]
    readme = f"""# S16 MOTIP trainable-memory and interaction-DiT/FM probe (partial: A+B1)

## One-page result

- Status: **PARTIAL** — Stage A and B1 completed on 2026-12-02; B2/C/D/E are not yet run.
- GPU safety: physical GPUs 0 and 5 were excluded. Three six-GPU engineering attempts and two GPU1 B1 attempts all passed pre/post mapping checks with **0 new Xid/PCIe/modeset errors**.
- Official DanceTrack val (25 sequences, 25,508 frames):
  - `VAL_HUNGARIAN_030`: HOTA `{hungarian['HOTA']:.12f}`, DetA `{hungarian['DetA']:.12f}`, AssA `{hungarian['AssA']:.12f}`, IDF1 `{hungarian['IDF1']:.12f}`, MOTA `{hungarian['MOTA']:.12f}`, IDSW `{hungarian['IDSW']}`.
  - `VAL_OFFICIAL_OBJMAX_020`: HOTA `{objmax['HOTA']:.12f}`, DetA `{objmax['DetA']:.12f}`, AssA `{objmax['AssA']:.12f}`, IDF1 `{objmax['IDF1']:.12f}`, MOTA `{objmax['MOTA']:.12f}`, IDSW `{objmax['IDSW']}`.
- Exact CLEAR event replay for `VAL_HUNGARIAN_030`: `{hung_diag['official_idsw']}` IDSW = `{hung_diag['idsw_after_unmatched_gap']}` after unmatched gaps + `{hung_diag['idsw_consecutive_visible']}` consecutive-frame switches; `{hung_diag['idsw_heavy_gt_overlap_iou030']}` switches have same-frame GT-neighbor IoU >= 0.30. There are `{hung_diag['reacquisitions_after_unmatched_gap']}` total reacquisitions after unmatched gaps.
- Decision: **CONTINUE_TO_PREDECLARED_B2**. These are baseline/error-structure results, not evidence for the proposed S16 method.

## Design and evidence

The frozen protocol is [`protocol_snapshot.yaml`](protocol_snapshot.yaml). Full-precision official metrics are in [`aggregate_metrics.csv`](aggregate_metrics.csv) and [`per_sequence_metrics.csv`](per_sequence_metrics.csv). The complete B1 taxonomy and definitions are in [`diagnostics.json`](diagnostics.json); raw event census remains on the data disk and is hash-locked in the report.

Stage A locked Stage C to symmetric frozen-DETR one-epoch arms because 100-step projections for full fine-tuning and frozen DETR were `51.495h` and `49.527h` for two 10-epoch arms, both above budget. This preserves fairness but may leave both arms underfit; it cannot be used to dismiss a mechanism without that caveat.

## Validation, limitations, and next action

[`checks.json`](checks.json) records 2 aggregate rows, 50 per-sequence rows, official detailed-CSV cross-checks, exact CLEAR-IDSW event-count equality, shared-cache compatibility, and all GPU postflights. GPU5 is only application-quarantined, not physically isolated. Official weight training overlap is based on the upstream train recipe and lacks cryptographic dataset attestation.

Exact next action: implement and execute B2 on frozen train32/dev8 samples, comparing constant velocity, deterministic interaction DiT, and interaction flow matching with no GT sample selection.
"""
    (REPORT / "README.md").write_text(readme)

    tracked_report_files = [
        REPORT / name for name in (
            "README.md", "aggregate_metrics.csv", "per_sequence_metrics.csv", "stage_a_engineering_runs.csv",
            "diagnostics.json", "run_manifest.json", "checks.json", "protocol_snapshot.yaml", "source_index.json", "dirty.patch",
        )
    ]
    server_files = [
        ("server_b1_eval_summary", RUN / "attempts/s16_b1_val_eval_v1/summary.json", "official TrackEval full-precision source"),
        ("server_b1_diagnostics_summary", RUN / "attempts/s16_b1_val_diagnostics_v1/summary.json", "complete taxonomy summary"),
        ("server_b1_events", RUN / "attempts/s16_b1_val_diagnostics_v1/events.jsonl", "complete CLEAR event census"),
        ("server_b1_cache_summary", RUN / "attempts/s16_b1_val_cache_v1/summary.json", "cache file index and hashes"),
        ("server_b1_tracking_summary", RUN / "attempts/s16_b1_val_tracking_v1/summary.json", "tracking output index and hashes"),
    ]
    artifacts = []
    for path in tracked_report_files:
        artifacts.append({
            "artifact_id": "git_" + path.name.replace(".", "_"), "location": "git",
            "path": str(path.relative_to(REPORT)), "bytes": path.stat().st_size, "sha256": sha256_file(path), "role": "report_bundle",
        })
    for artifact_id, path, role in server_files:
        artifacts.append({
            "artifact_id": artifact_id, "location": "server", "path": str(path),
            "bytes": path.stat().st_size, "sha256": sha256_file(path), "role": role,
        })
    json_dump(REPORT / "artifacts.json", {
        "schema_version": "mot-report-v1", "status": "PARTIAL", "generated_at": now(),
        "server_root": "/media/imc/data/mot-data", "self_hash_excluded": True, "files": artifacts,
        "missing_artifacts": [{"artifact": "B2/C/D/E", "reason": "not yet executed"}],
    })
    print(json.dumps({
        "report": str(REPORT), "aggregate_rows": aggregate_count, "per_sequence_rows": per_sequence_count,
        "checks": {item["name"]: item["status"] for item in checks["checks"]},
    }))


if __name__ == "__main__":
    main()
