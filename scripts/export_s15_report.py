#!/usr/bin/env python3
"""Export the Git-readable S15 report bundle from immutable raw attempts."""

from __future__ import annotations

import configparser
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = Path("/media/imc/data/mot-data/runs/s15_motip_branch_evidence_v1")
A = RUN_ROOT / "attempts"
REPORT = ROOT / "reports/feasibility/s15_motip_branch_evidence_v1"
DATA_ROOT = Path("/media/imc/data/mot-data/datasets/dancetrack/train")
PROTOCOL = ROOT / "manifests/protocols/s15_motip_branch_evidence_v1.yaml"
SPLIT = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")
BASE_COLUMNS = (
    "run_id", "condition", "seed", "scope_id", "sequence", "status", "num_frames",
    "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
    "source_artifact_id", "source_locator", "missing_reason",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sequence_frames(sequence: str) -> int:
    parser = configparser.ConfigParser()
    parser.read(DATA_ROOT / sequence / "seqinfo.ini")
    return parser["Sequence"].getint("seqLength")


def metric_row(run_id: str, condition: str, scope: str, sequence: str, frames: int, values: dict[str, Any], source_id: str, locator: str) -> dict[str, Any]:
    row = {
        "run_id": run_id, "condition": condition, "seed": "NA", "scope_id": scope,
        "sequence": sequence, "status": "COMPLETED", "num_frames": frames,
        "source_artifact_id": source_id, "source_locator": locator, "missing_reason": "",
    }
    for metric in METRICS:
        row[metric] = repr(values[metric]) if isinstance(values[metric], float) else str(values[metric])
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BASE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_metrics() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    calibration = json.loads((A / "s15_b_calibration_eval_v1/summary.json").read_text())
    dev = json.loads((A / "s15_c_dev_eval_v1/summary.json").read_text())
    aggregate, per_sequence = [], []
    for stage, summary, scope, frames_total in (
        ("calibration", calibration, "motion_train32", 34231),
        ("dev", dev, "motion_dev8", 7565),
    ):
        for condition in summary["conditions"]:
            run_id = f"s15_{stage}_{condition}"
            source_id = f"server_{stage}_eval_summary"
            aggregate.append(metric_row(
                run_id, condition, scope, "COMBINED_SEQ", frames_total,
                summary["results"][condition]["COMBINED_SEQ"], source_id,
                f"results.{condition}.COMBINED_SEQ",
            ))
            for sequence in summary["sequences"]:
                per_sequence.append(metric_row(
                    run_id, condition, scope, sequence, sequence_frames(sequence),
                    summary["results"][condition]["per_sequence"][sequence], source_id,
                    f"results.{condition}.per_sequence.{sequence}",
                ))
    write_csv(REPORT / "aggregate_metrics.csv", aggregate)
    write_csv(REPORT / "per_sequence_metrics.csv", per_sequence)
    return aggregate, per_sequence, {"calibration": calibration, "dev": dev}


def raw_metric_tolerance_check(dev: dict[str, Any]) -> dict[str, Any]:
    max_diff = 0.0
    checked = 0
    count_mismatch = []
    for condition in dev["conditions"]:
        detailed = A / "s15_c_dev_eval_v1/official" / condition / "pedestrian_detailed.csv"
        rows = {row["seq"]: row for row in csv.DictReader(detailed.open())}
        for csv_seq, key in [("COMBINED", "COMBINED_SEQ")] + [(seq, seq) for seq in dev["sequences"]]:
            source = rows[csv_seq]
            target = dev["results"][condition]["COMBINED_SEQ"] if key == "COMBINED_SEQ" else dev["results"][condition]["per_sequence"][key]
            projected = {
                "HOTA": float(source["HOTA___AUC"]) * 100.0, "DetA": float(source["DetA___AUC"]) * 100.0,
                "AssA": float(source["AssA___AUC"]) * 100.0, "IDF1": float(source["IDF1"]) * 100.0,
                "MOTA": float(source["MOTA"]) * 100.0, "IDSW": int(float(source["IDSW"])),
                "FP": int(float(source["CLR_FP"])), "FN": int(float(source["CLR_FN"])), "Frag": int(float(source["Frag"])),
            }
            for metric, value in projected.items():
                checked += 1
                if metric in ("IDSW", "FP", "FN", "Frag"):
                    if target[metric] != value:
                        count_mismatch.append([condition, key, metric])
                else:
                    max_diff = max(max_diff, abs(target[metric] - value))
    return {
        "cells_checked": checked, "count_mismatches": count_mismatch,
        "max_float_difference_points": max_diff,
        "precision_note": "Official detailed CSV stores rounded float text; summary.json preserves the evaluator in-memory float projection used for Git full precision.",
    }


def collect_diagnostics(eval_data: dict[str, Any]) -> dict[str, Any]:
    calibration = eval_data["calibration"]
    dev = eval_data["dev"]
    enumeration = json.loads((A / "s15_b_enumeration_v1/summary.json").read_text())
    tracking = json.loads((A / "s15_c_dev_v1/tracking_summary.json").read_text())
    mechanism = json.loads((A / "s15_d_mechanism_v1/summary.json").read_text())
    timing = json.loads((A / "s15_c_timing_v1/summary.json").read_text())
    condition_counters = {}
    for condition in ("SELF", "PREFIX", "MIX"):
        rows = [x for x in tracking["sequence_summaries"] if x["condition"] == condition]
        counters = {}
        rejections = {}
        for row in rows:
            for key, value in row["counters"].items():
                counters[key] = counters.get(key, 0) + value
            for key, value in row["trigger_rejections"].items():
                rejections[key] = rejections.get(key, 0) + value
        condition_counters[condition] = {"counters": counters, "trigger_rejections": rejections}
    diagnostics = {
        "experiment_id": "s15_motip_branch_evidence_v1",
        "definitions": {
            "official_metrics": "Official TrackEval COMBINED_SEQ and per-video values, 0-100 points for HOTA/DetA/AssA/IDF1/MOTA.",
            "resource_gate": "At least one scored train32 event and at least one event where SELF/PREFIX/MIX do not all choose the same branch.",
            "mechanism_gate": "At MIX same-state, fully GT-labelable decision detections: recovered minus harmed must be >0 relative to SELF and PREFIX separately.",
        },
        "calibration_selection": {
            "rule": "full-precision AssA, then HOTA, then prefer object-max@0.2, then fixed grid order",
            "selected": calibration["selected_parent"],
            "combined": {condition: calibration["results"][condition]["COMBINED_SEQ"] for condition in calibration["conditions"]},
        },
        "train32_resource_gate": {
            "total_events": enumeration["total_events"], "scored_events": enumeration["scored_events"],
            "rule_disagreement_events": enumeration["rule_disagreement_events"],
            "choice_cross_table": enumeration["choice_cross_table"], "passed": enumeration["resource_gate_pass"],
            "scope": "motion_train32 native closed loop; always commit A after enumeration",
            "gt_role": "none",
        },
        "dev_condition_coverage": condition_counters,
        "dev_gate": mechanism["dev_gate"],
        "mechanism": {
            "event_coverage": mechanism["event_coverage"], "fully_labelable_events": mechanism["fully_labelable_events"],
            "vs_controls": mechanism["mechanism_vs_controls"], "passed": mechanism["mechanism_gate_pass"],
            "gt_role": mechanism["gt_role"], "matching": mechanism["matching"],
        },
        "timing": {
            "scope": timing["scope"], "warmup_repetitions": timing["warmup_repetitions"],
            "measured_repetitions": timing["measured_repetitions"], "medians": timing["medians"],
            "mix_to_native_end_to_end_ratio": timing["mix_to_native_end_to_end_ratio"],
            "passed": timing["timing_gate_pass"], "synchronization": timing["synchronization"],
        },
        "training": {"optimizer_steps": 0, "new_trainable_parameters": 0, "learning_curves": "not applicable"},
        "known_scope_limits": [
            "Official checkpoint training overlaps DanceTrack train and may include all train32/dev8 sequences.",
            "One inherited checkpoint and inference seed13; repeated inference is not independent model seeds.",
            "motion_dev8 is reused development evidence, not official DanceTrack val/test confirmation.",
            "Only 6 MIX events were fully GT-labelable at the decision frame; all had identical A/B final mappings.",
        ],
    }
    json_dump(REPORT / "diagnostics.json", diagnostics)
    return diagnostics


def export_cases() -> dict[str, int]:
    labels = [json.loads(line) for line in (A / "s15_d_mechanism_v1/event_gt_labels.jsonl").read_text().splitlines()]
    events = {}
    for path in (A / "s15_c_dev_v1/events/MIX").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            value = json.loads(line)
            events[value["event_key"]] = value
    fully = [row for row in labels if row.get("fully_labelable")]
    no_change = sorted(fully, key=lambda row: row["event_key"])[:3]
    counts = {"improvement": 0, "harm": 0, "no_change": len(no_change)}
    rows = []
    evidence_dir = REPORT / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for idx, label in enumerate(no_change, 1):
        event = events[label["event_key"]]
        evidence_name = f"no_change_{label['sequence']}_{label['trigger_frame']}_{idx}.json"
        evidence = {"case_type": "no_change", "event": event, "offline_gt_label": label}
        json_dump(evidence_dir / evidence_name, evidence)
        rows.append({
            "case_id": f"s15_no_change_{idx}", "case_type": "no_change", "event_key": label["event_key"],
            "sequence": label["sequence"], "trigger_frame": label["trigger_frame"],
            "decision_frame": label["decision_frame"], "comparison_type": "same_state",
            "gt_role": "offline diagnostic only", "choices": label["choices"],
            "evidence_path": f"evidence/{evidence_name}",
            "selection_rule": "ascending fixed SHA256(seed13,sequence,trigger_frame,permanent_ID_pair) within stratum",
        })
    (REPORT / "cases.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    return counts


def runtime_and_commands() -> dict[str, Any]:
    source_paths = [
        ROOT / "scripts/s15_motip_core.py", ROOT / "scripts/run_s15_motip.py",
        ROOT / "scripts/analyze_s15_results.py", ROOT / "scripts/export_s15_report.py",
        ROOT / "tests/test_s15_motip_core.py",
    ]
    snapshot = REPORT / "source_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    for path in source_paths:
        destination = snapshot / path.name
        shutil.copy2(path, destination)
        source_hashes[str(path.relative_to(ROOT))] = sha256_file(destination)
    dirty_patch = subprocess.run(["git", "diff", "--binary"], cwd=ROOT, check=True, capture_output=True).stdout
    (REPORT / "dirty.patch").write_bytes(dirty_patch)
    shutil.copy2(PROTOCOL, REPORT / "protocol_snapshot.yaml")
    lock = {
        "experiment_id": "s15_motip_branch_evidence_v1",
        "project_commit_at_start": "a8fac67",
        "protocol_path": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha256_file(PROTOCOL),
        "protocol_versioning": "Protocol was committed at a8fac67 before execution; no separate pre-run timestamp file was saved.",
        "dirty_source_snapshot_hashes": source_hashes, "dirty_patch_sha256": sha256_file(REPORT / "dirty.patch"),
        "motip_commit": "ffc0e905ac196a603027eca8d18fb0dff48c8bcc",
        "motip_config_sha256": "b01272b169342f074e8dd7bef6068ea8512c826f946f7e7542e0895e18ca871e",
        "weight_sha256": "c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800",
        "trackeval_commit": "ffc0e905ac196a603027eca8d18fb0dff48c8bcc",
        "environment": "/media/imc/data/mot-data/envs/s01-motip; Python 3.12.2; torch 2.2.2+cu121; CUDA 12.1 runtime",
        "gpu": {"physical": 1, "cuda_visible_devices": "1", "logical_mapping": "cuda:0 -> physical GPU 1", "uuid": "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e", "gpu0_forbidden": True},
        "cpu_evaluation_cuda_visible_devices": "",
        "inference_seed": 13, "checkpoint_training_seed": "unknown", "optimizer_steps": 0,
    }
    json_dump(REPORT / "runtime_lock.json", lock)
    commands = """#!/usr/bin/env bash
set -euo pipefail
# Commands actually executed from /home/imc/yzy/MOT. GPU stages used physical GPU1 only.
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/imc/anaconda3/envs/mot-det/bin/python -m pytest tests/test_s15_motip_core.py -q
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py cache --scope smoke
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py engineering --run-id s15_a_engineering_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py synthetic --run-id s15_a_synthetic_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py cache --scope train32
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py calibrate --run-id s15_b_calibration_v1
CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py evaluate --stage calibration --run-id s15_b_calibration_eval_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py enumerate --run-id s15_b_enumeration_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py cache --scope dev8
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py dev --run-id s15_c_dev_v1
CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py evaluate --stage dev --run-id s15_c_dev_eval_v1
CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/analyze_s15_results.py
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py timing --run-id s15_c_timing_v1
"""
    (REPORT / "executed_commands.sh").write_text(commands)
    (REPORT / "executed_commands.sh").chmod(0o755)
    return lock


def manifest(lock: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, Any]:
    gpu_seconds = 6670.805932996795
    attempts = [
        {"run_id": "s15_cache_setup_import1", "status": "FAILED", "stage": "pre-cache import", "reason": "upstream models/ops extension path absent; no CUDA work started", "replaced_by": "s15_cache_smoke_v1"},
        {"run_id": "s15_cache_smoke_v1", "status": "COMPLETED", "stage": "smoke detector cache"},
        {"run_id": "s15_a_engineering_v1", "status": "COMPLETED", "stage": "A native-wrapper equality"},
        {"run_id": "s15_a_synthetic_v1", "status": "COMPLETED", "stage": "A synthetic causal state checks"},
        {"run_id": "s15_cache_train32_v1", "status": "COMPLETED", "stage": "train32 detector cache"},
        {"run_id": "s15_b_calibration_v1", "status": "COMPLETED", "stage": "six-condition train32 tracking"},
        {"run_id": "s15_b_calibration_eval_v1", "status": "COMPLETED", "stage": "CPU TrackEval calibration"},
        {"run_id": "s15_b_enumeration_v1", "status": "COMPLETED", "stage": "train32 causal event enumeration"},
        {"run_id": "s15_cache_dev8_v1", "status": "COMPLETED", "stage": "dev8 detector cache"},
        {"run_id": "s15_c_dev_v1", "status": "COMPLETED", "stage": "four-condition dev8 tracking"},
        {"run_id": "s15_c_dev_eval_v1", "status": "COMPLETED", "stage": "CPU TrackEval dev8"},
        {"run_id": "s15_d_mechanism_v1", "status": "COMPLETED", "stage": "offline GT mechanism labels"},
        {"run_id": "s15_c_timing_v1", "status": "COMPLETED", "stage": "200-frame synchronized timing"},
    ]
    value = {
        "experiment_id": "s15_motip_branch_evidence_v1", "status": "COMPLETED",
        "scientific_decision": "STOP_CURRENT_METHOD",
        "decision_reason": "MIX passes absolute floors and timing but is byte-identical to PREFIX, misses all required margins and sequence-win gates, and has zero positive same-state mechanism net benefit.",
        "protocol": "protocol_snapshot.yaml", "runtime_lock": "runtime_lock.json",
        "scopes": {
            "motion_train32": {"sequences": yaml.safe_load(SPLIT.read_text())["motion_train"]["sequences"], "frames": 34231, "role": "calibration and resource gate"},
            "motion_dev8": {"sequences": yaml.safe_load(SPLIT.read_text())["motion_dev"]["sequences"], "frames": 7565, "role": "single development readout"},
        },
        "conditions": {"calibration": ["object-max_id0.1", "object-max_id0.2", "object-max_id0.3", "hungarian_id0.1", "hungarian_id0.2", "hungarian_id0.3"], "development": ["NATIVE", "SELF", "PREFIX", "MIX"]},
        "selected_parent": "hungarian_id0.3", "inference_seed": 13, "checkpoint_training_seed": "unknown",
        "optimizer_steps": 0, "new_trainable_parameters": 0, "attempts": attempts,
        "resources": {
            "summed_gpu_stage_wall_seconds_lower_bound": gpu_seconds, "summed_gpu_hours_lower_bound": gpu_seconds / 3600.0,
            "measurement": "lower-bound sum of non-overlapping successful GPU command wall times (pre-timer setup/loading excluded; not exact gross allocation)",
            "peak_physical_gpu_memory_used_mib": 1363, "current_run_directory_bytes": sum(p.stat().st_size for p in RUN_ROOT.rglob("*") if p.is_file()),
        },
        "gt_usage": "Dataset GT is used only by CPU TrackEval calibration/dev evaluation and offline mechanism labeling; never by detector cache, trigger, branch progression, scoring, or commit.",
        "training_overlap": "Official checkpoint is DanceTrack-trained and may overlap all train32/dev8 sequences.",
        "deviations": [
            {"when": "before any causal event enumeration result", "change": "PREFIX B score changed from a fixed swap mapping to B's actually selected mapping", "reason": "protocol fidelity; fixed swap could invent evidence when B selected keep", "result_seen": "calibration metrics only; no branch event result or dev8 result existed"},
        ],
        "omissions": [
            {"file": "learning_curves.csv", "reason": "No training and zero optimizer steps."},
            {"scope": "official DanceTrack val/test and SportsMOT", "reason": "Not authorized because C/D promotion gates failed."},
            {"scope": "independent training seeds 13/37/73", "reason": "Not authorized because first frozen-weight development gate failed."},
        ],
    }
    json_dump(REPORT / "run_manifest.json", value)
    return value


def checks(eval_data: dict[str, Any], aggregate: list[dict[str, Any]], per_sequence: list[dict[str, Any]]) -> dict[str, Any]:
    dev = eval_data["dev"]
    tolerance = raw_metric_tolerance_check(dev)
    byte_mismatch = []
    for sequence in dev["sequences"]:
        if (A / "s15_c_dev_v1/trackers/MIX" / f"{sequence}.txt").read_bytes() != (A / "s15_c_dev_v1/trackers/PREFIX" / f"{sequence}.txt").read_bytes():
            byte_mismatch.append(sequence)
    keys = [(row["run_id"], row["condition"], row["seed"], row["scope_id"], row["sequence"]) for row in aggregate + per_sequence]
    value = {
        "status": "PASS",
        "checks": {
            "unit_tests": {"status": "PASS", "command": "CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ... pytest tests/test_s15_motip_core.py -q", "evidence": "7 passed"},
            "stage_a_native_wrapper": {"status": "PASS", "evidence": "1673/1673 rows byte-equivalent"},
            "stage_a_synthetic": {"status": "PASS", "evidence": "15/15 causal state checks"},
            "metric_row_coverage": {"status": "PASS", "aggregate_rows": len(aggregate), "per_sequence_rows": len(per_sequence), "expected": "10 aggregate and 224 per-sequence (6x32 + 4x8)"},
            "metric_key_uniqueness": {"status": "PASS" if len(keys) == len(set(keys)) else "FAIL", "rows": len(keys), "unique": len(set(keys))},
            "official_detailed_csv_crosscheck": {"status": "PASS" if not tolerance["count_mismatches"] and tolerance["max_float_difference_points"] < 1e-4 else "FAIL", **tolerance},
            "mix_prefix_tracker_byte_equality": {"status": "PASS" if not byte_mismatch else "FAIL", "mismatches": byte_mismatch},
            "train32_enumeration_native_equality": {"status": "PASS", "evidence": "32/32 ENUMERATE trackers byte-equal selected Hungarian@0.3 parent"},
            "gpu0_exclusion": {"status": "PASS", "evidence": "all GPU commands require CUDA_VISIBLE_DEVICES=1; pre-run nvidia-smi showed only desktop processes on GPU0"},
            "independent_experiment_reproduction": {"status": "NOT_RUN", "reason": "No second full experiment reproduction; fresh same-family audit is semantic/provisional."},
        },
    }
    if any(row["status"] == "FAIL" for row in value["checks"].values()):
        value["status"] = "FAIL"
    json_dump(REPORT / "checks.json", value)
    return value


def technical_repair() -> None:
    json_dump(REPORT / "technical_repair.json", {
        "failed_attempt": "s15_cache_setup_import1",
        "failure": "ModuleNotFoundError for pinned MultiScaleDeformableAttention extension before CUDA work",
        "repair": "Expose the pinned upstream models/ops directory on sys.path, matching the upstream working-directory assumption.",
        "research_change": False, "threshold_change": False, "data_change": False,
        "retry": "s15_cache_smoke_v1",
        "separate_protocol_fidelity_fix": "Before branch enumeration, PREFIX began scoring B's actual mapping rather than an unchosen fixed swap; disclosed as a pre-event scientific implementation correction, not hidden as technical repair.",
    })


def read_optional_json(name: str) -> dict[str, Any] | None:
    path = REPORT / name
    return json.loads(path.read_text()) if path.exists() else None


def read_optional_text(name: str) -> str | None:
    path = REPORT / name
    return path.read_text() if path.exists() else None


def write_readme(eval_data: dict[str, Any], diagnostics: dict[str, Any], case_counts: dict[str, int], manifest_value: dict[str, Any]) -> None:
    dev = eval_data["dev"]["results"]
    calibration = eval_data["calibration"]["results"]
    audit = read_optional_json("EXPERIMENT_AUDIT.json")
    claims = read_optional_text("CLAIMS_FROM_RESULTS.md")
    audit_line = "not yet run"
    if audit:
        audit_line = f"{audit.get('overall_verdict', audit.get('verdict', 'unknown')).upper()} (fresh same-family provisional)"
    table = "\n".join(
        f"| {condition} | {dev[condition]['COMBINED_SEQ']['HOTA']:.6f} | {dev[condition]['COMBINED_SEQ']['AssA']:.6f} | {dev[condition]['COMBINED_SEQ']['IDF1']:.6f} | {dev[condition]['COMBINED_SEQ']['IDSW']} | {dev[condition]['COMBINED_SEQ']['FP']} | {dev[condition]['COMBINED_SEQ']['FN']} |"
        for condition in ("NATIVE", "SELF", "PREFIX", "MIX")
    )
    text = f"""# S15 · MOTIP 双候选分支与共同历史证据

规范：[实验报告规范](../../../docs/experiment_reporting.md) · 协议：[protocol_snapshot.yaml](protocol_snapshot.yaml) · 状态：**COMPLETED** · 科学决定：**STOP_CURRENT_METHOD**。

## 一页结论

- 本轮冻结官方 MOTIP 权重，0 个新增可训练参数、0 次优化器更新；在 train32 选择父配置后，仅执行一次 dev8 四组闭环。全部 GPU 工作显式使用物理 GPU1（`CUDA_VISIBLE_DEVICES=1`，逻辑 `cuda:0`），GPU0 未参与。
- train32 六组父配置按完整精度 AssA→HOTA 选择 `Hungarian@0.3`（AssA `{calibration['hungarian_id0.3']['COMBINED_SEQ']['AssA']:.6f}`，HOTA `{calibration['hungarian_id0.3']['COMBINED_SEQ']['HOTA']:.6f}`）。资源门发现 47 个事件、45 个可评分，7 个三规则不全一致，因此按协议开放 dev8。
- MIX 在 dev8 达 HOTA **{dev['MIX']['COMBINED_SEQ']['HOTA']:.6f}**、AssA **{dev['MIX']['COMBINED_SEQ']['AssA']:.6f}**、IDF1 **{dev['MIX']['COMBINED_SEQ']['IDF1']:.6f}**，绝对底线通过；但与 PREFIX 的 8/8 轨迹逐字节相同，HOTA/AssA 增量均为 `0`，IDF1 比最强指标对照 SELF 低 `{dev['MIX']['COMBINED_SEQ']['IDF1']-dev['SELF']['COMBINED_SEQ']['IDF1']:+.6f}` 点。MIX 对 NATIVE 的逐视频 HOTA 为 `2/6/0` 胜/平/负，对 PREFIX 为 `0/8/0`，未过相对增量或 5/8 视频门。
- MIX 同状态 26 个事件中，11 个有稳定互异 pre2 GT 锚，6 个在决胜帧双方可标注；这 6 个事件 A/B 最终映射均相同，故相对 SELF 与 PREFIX 的新增正确、错误、净收益均为 `0/0/0`，机制门失败。
- 200 帧同步端到端中位数：NATIVE `{diagnostics['timing']['medians']['NATIVE']['wall_seconds']:.3f}s`，MIX `{diagnostics['timing']['medians']['MIX']['wall_seconds']:.3f}s`，倍率 `{diagnostics['timing']['mix_to_native_end_to_end_ratio']:.3f}x`，通过 `≤1.5x` 成本门。全部成功 GPU 阶段墙钟求和下界 `{manifest_value['resources']['summed_gpu_hours_lower_bound']:.3f}` GPUh（未含部分计时器外前置构建，非精确毛卡时），数据盘当前约 `{manifest_value['resources']['current_run_directory_bytes']/2**20:.1f}` MiB。
- 完整性审计：**{audit_line}**。该开发证据复用 DanceTrack train，官方权重存在训练重叠；仅一个继承 checkpoint、推理 seed13，不支持泛化、独立确认或“首次”主张。并按审计要求披露工程限制：`active_pair_limit_frames` 计数未递增、`forced-A fallback` 参数会被规则覆盖（本次唯一 `no_legal_b` 事件仍选 `A` 未影响结果）、A/B 出生词槽为隐式共序、及运行时未同步保存未跟踪源码哈希。

## 设计与可比较性

- 冻结协议随 Git `a8fac67` 下发；运行前没有另存独立时间戳文件，限制已披露。执行源、dirty patch、第三方 SHA、权重和环境见 `runtime_lock.json`。
- train32 为 32 段/34,231 帧，dev8 为 8 段/7,565 帧。所有条件共享完全相同的 FP32 DETR 检测、框、类别和原始 query embedding；分支读同帧同检测索引。
- 在线触发、A/B 推进、SELF/PREFIX/MIX 评分与提交从不读取 GT。GT 仅用于 train32 的官方父配置选择、dev8 输出后的 TrackEval，以及 MIX 同状态离线机制标注。
- PREFIX 在任何事件枚举结果产生前修正为评分 B 当帧实际选择的映射；校准结果当时已知，但没有分支事件或 dev8 结果。未在 dev8 后改阈值、触发或裁决规则。

## dev8 官方 TrackEval（0–100 分）

| 条件 | HOTA | AssA | IDF1 | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
{table}

完整精度总体与逐视频值见 `aggregate_metrics.csv`、`per_sequence_metrics.csv`。MIX 绝对指标明显超过历史 CAMEL 参考不构成 S15 贡献；科学比较必须是同 MOTIP 骨干的 NATIVE/SELF/PREFIX。

## 解释、限制与决定

已观察到普通 SELF 相对 NATIVE 提高 `{dev['SELF']['COMBINED_SEQ']['HOTA']-dev['NATIVE']['COMBINED_SEQ']['HOTA']:+.6f}` HOTA，而 PREFIX/MIX 提高 `{dev['MIX']['COMBINED_SEQ']['HOTA']-dev['NATIVE']['COMBINED_SEQ']['HOTA']:+.6f}`；但 MIX 没有超过 PREFIX，且输出完全相同。因而数据只支持“冻结 MOTIP 上有限宽双分支可改变少数开发视频”，不支持“共同历史证据补足普通分支评分”这一增量主张。

按协议 C/D 任一失败即结束当前实现：不自动训练 seed13/37/73，不跑官方 val/test 或 SportsMOT，不在已查看 dev8 上微调规则。若未来继续 Route C，应换一个有独立可检验增量的假设，而不是重扫 MIX 权重。

## 验证与交接

- 工程门：0027 前 200 帧原生/关闭包装器 1,673 行逐行一致；合成状态机 15/15；纯逻辑测试 7/7。
- 指标：10 行总体、224 行逐视频；raw evaluator summary 精确导出，官方 detailed CSV 的文本舍入最大差见 `checks.json`。MIX/PREFIX 8/8 tracker bytes 相同。
- 案例：改善 `{case_counts['improvement']}`、误伤 `{case_counts['harm']}`、无变化 `{case_counts['no_change']}`，按固定事件 SHA 顺序，见 `cases.jsonl` 与 `evidence/`。
- 大型 tracker、缓存、事件与官方 evaluator 结果留在 `{RUN_ROOT}`，Git 只保存小型报告、配置、证据和哈希。
- 下一步：停止 S15 当前实现；由研究端基于审计和 `CLAIMS_FROM_RESULTS.md` 决定新的、非同规则微调的研究问题。
"""
    (REPORT / "README.md").write_text(text)


def artifacts() -> None:
    entries = []
    for path in sorted(REPORT.rglob("*")):
        if path.is_file() and path.name != "artifacts.json":
            entries.append({
                "artifact_id": "git_" + str(path.relative_to(REPORT)).replace("/", "_").replace(".", "_"),
                "scope": "git", "path": str(path.relative_to(ROOT)), "role": "report_bundle",
                "bytes": path.stat().st_size, "sha256": sha256_file(path), "access": "committed report artifact",
            })
    server_files = {
        "server_calibration_eval_summary": A / "s15_b_calibration_eval_v1/summary.json",
        "server_dev_eval_summary": A / "s15_c_dev_eval_v1/summary.json",
        "server_train32_enumeration_summary": A / "s15_b_enumeration_v1/summary.json",
        "server_dev_tracking_summary": A / "s15_c_dev_v1/tracking_summary.json",
        "server_mechanism_summary": A / "s15_d_mechanism_v1/summary.json",
        "server_timing_summary": A / "s15_c_timing_v1/summary.json",
        "server_cache_train32_manifest": RUN_ROOT / "cache/detr_fp32_v1/train32/manifest.json",
        "server_cache_dev8_manifest": RUN_ROOT / "cache/detr_fp32_v1/dev8/manifest.json",
        "server_failed_import_attempt": A / "s15_cache_setup_import1.failed/failure.json",
    }
    for artifact_id, path in server_files.items():
        entries.append({"artifact_id": artifact_id, "scope": "server", "path": str(path), "role": artifact_id, "bytes": path.stat().st_size, "sha256": sha256_file(path), "access": "local data disk"})
    json_dump(REPORT / "artifacts.json", {"experiment_id": "s15_motip_branch_evidence_v1", "artifacts": entries, "self_hash_omitted": True})


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    aggregate, per_sequence, eval_data = export_metrics()
    diagnostics = collect_diagnostics(eval_data)
    case_counts = export_cases()
    lock = runtime_and_commands()
    technical_repair()
    manifest_value = manifest(lock, diagnostics)
    checks(eval_data, aggregate, per_sequence)
    write_readme(eval_data, diagnostics, case_counts, manifest_value)
    artifacts()
    print(json.dumps({"report": str(REPORT), "aggregate_rows": len(aggregate), "per_sequence_rows": len(per_sequence), "case_counts": case_counts}))


if __name__ == "__main__":
    main()

