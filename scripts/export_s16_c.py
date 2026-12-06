#!/usr/bin/env python3
"""Export the fixed Stage C dev8 comparison and offline Stage D diagnostics."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
from pathlib import Path

import yaml

from export_s16_report import METRIC_COLUMNS, REPORT
from run_s16_b1 import clear_event_trace
from run_s16_c import CONDITIONS, PROTOCOL
from run_s16_stage_a import DATA_ROOT, MOTIP_ROOT, PHYSICAL_GPUS, ROOT, RUN_ROOT, SPLIT_PATH, json_dump, now, sha256_file
from s16_c_pipeline import EVAL_IDS, STAGE_ROOT, TRAIN_IDS, read_json, successful_guard
import run_s15_motip as native


def write_csv(path, rows, columns=None):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def official_eval(tracker_root, sequences):
    native.DATA_ROOT = DATA_ROOT / "DanceTrack" / "dev8"
    result_directory = STAGE_ROOT / "official_dev8"
    results = native.evaluate_trackers(tracker_root, CONDITIONS, sequences, result_directory)
    json_dump(result_directory / "summary.json", results)
    return result_directory, results


def trackeval_dataset(tracker_root, evaluation_dir, *, data_root=None, conditions=CONDITIONS):
    sys.path.insert(0, str(MOTIP_ROOT / "TrackEval"))
    import trackeval

    config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    config.update(
        GT_FOLDER=str(native.DATA_ROOT if data_root is None else data_root), TRACKERS_FOLDER=str(tracker_root),
        TRACKERS_TO_EVAL=conditions, TRACKER_DISPLAY_NAMES=conditions, TRACKER_SUB_FOLDER="",
        BENCHMARK="MOT17", SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True,
        SEQMAP_FILE=str(evaluation_dir / "seqmap.txt"), GT_LOC_FORMAT="{gt_folder}/{seq}/gt/gt.txt",
        DO_PREPROC=True, PRINT_CONFIG=False,
    )
    return trackeval.datasets.MotChallenge2DBox(config)


def taxonomy(tracker_root, evaluation_dir, results, sequences, crowd, *, data_root=None, conditions=CONDITIONS):
    dataset = trackeval_dataset(tracker_root, evaluation_dir, data_root=data_root, conditions=conditions)
    paired, diagnostics = {}, {}
    for condition in conditions:
        paired[condition], diagnostics[condition] = {}, {}
        for seq in sequences:
            preprocessed = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(condition, seq), "pedestrian")
            trace = clear_event_trace(preprocessed)
            actual = trace["idsw_events"]
            reference = results[condition]["per_sequence"][seq]
            if len(actual) != reference["IDSW"]:
                raise RuntimeError(f"CLEAR trace does not match {condition}/{seq}")
            paired[condition].update({(seq, event["frame"], event["gt_internal_id"]): event for event in actual})
            diagnostics[condition][seq] = {
                "idsw": len(actual),
                "idsw_after_gap": sum(event["gap_unmatched_frames"] > 0 for event in actual),
                "newborn_splits_after_gap": sum(event["gap_unmatched_frames"] > 0 and event["tracker_first_seen_this_frame"] for event in actual),
                "crowd_neighbor_iou_ge_030": sum(event["heavy_gt_overlap_iou030"] for event in actual),
                "reacquisitions_after_gap": len(trace["reacquisition_events"]),
            }
    case_candidates = {"base_only": [], "tier1_only": [], "both": []}
    for key in sorted(paired[conditions[0]].keys() | paired[conditions[1]].keys()):
        before, after = [paired[condition].get(key) for condition in conditions]
        label = "both" if before and after else "base_only" if before else "tier1_only"
        order = hashlib.sha256(f"13:{label}:{key}".encode()).hexdigest()
        case_candidates[label].append((order, key, before, after))
    cases = [
        {"case_id": order, "stratum": label, "seq": key[0], "frame": key[1], "gt_internal_id": key[2],
         "matching": "independent native closed loops aligned by frame and GT ID; absence denotes no IDSW at this key",
         "gt_usage": "offline CLEAR diagnostics", "base_event": before, "tier1_event": after}
        for label, candidates in case_candidates.items() for order, key, before, after in sorted(candidates)[:5]
    ]
    return {
        "gt_role": "TrackEval preprocessing and post-inference CLEAR replay only",
        "newborn_definition": "official IDSW after at least one unmatched frame, to a tracker ID first seen on the switch frame",
        "case_strata_counts": {label: len(rows) for label, rows in case_candidates.items()},
        "comparison_scope": "event presence at same GT/frame in independent rollouts, not same-state causal change",
        "metric_units": {"video_metrics": "TrackEval points 0–100", "IDSW": "events", "newborn_splits_after_gap": "events"},
        "per_sequence": diagnostics,
        "strata": {
            name: {
                cond: {key: sum(diagnostics[cond][seq][key] for seq in members) for key in next(iter(diagnostics[cond].values()))}
                for cond in conditions
            } for name, members in (("crowd_three", crowd), ("other_five", [seq for seq in sequences if seq not in crowd]))
        },
    }, cases


def training_check_and_curves(
    lock, *, run_root=RUN_ROOT, conditions=CONDITIONS, train_ids=TRAIN_IDS,
    checkpoints=None, extra_metrics=("nce_loss", "occ_loss", "nce_anchors", "drops", "suppress_edges"),
):
    exposure = []
    for condition, run_id in zip(conditions, train_ids):
        stage = run_root / "attempts" / run_id
        summary = read_json(stage / "summary.json")
        config = read_json(stage / "launch_config.json")
        exposure.append([row["unsharded_sample_sha256"] for row in summary["epochs"]])
        epochs = config["config"]["EPOCHS"]
        steps = 5551 * epochs
        if ([row["global_step_per_rank"] for row in summary["epochs"]] != [5551*n for n in range(1, epochs+1)]
                or config["shared_initial_parameter_sha256"] != lock["cpu_acceptance"]["shared_initial_parameter_sha256"]):
            raise RuntimeError(f"training exposure mismatch for {condition}")
        schedule = config["config"]["SCHEDULER_MILESTONES"]
        gamma = config["config"]["SCHEDULER_GAMMA"]
        for epoch in range(1, epochs):
            prior = summary["epochs"][epoch-1]["lr_groups"]
            current = summary["epochs"][epoch]["lr_groups"]
            multiplier = gamma if epoch in schedule else 1
            if len(prior) != len(current) or any(not math.isclose(a*multiplier,b) for a,b in zip(prior,current)):
                raise RuntimeError("actual learning rates disagree with the frozen scheduler")
        rows_by_step = {}
        for rank in range(6):
            log = stage / f"rank{rank}.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            if [row["step"] for row in rows] != list(range(1, steps+1)):
                raise RuntimeError(f"incomplete training rank {rank} for {run_id}")
            for row in rows:
                if not all(math.isfinite(row[key]) for key in ("loss", "detr_grad_norm", "tracking_grad_norm")):
                    raise RuntimeError("nonfinite training history")
                rows_by_step.setdefault(row["step"], []).append(row)
        for step, rank_rows in rows_by_step.items():
            if len(rank_rows) != 6:
                raise RuntimeError("rank coverage mismatch")
            if step % 100 != 0 and step % 5551 != 0 and step != 1:
                continue
            epoch = rank_rows[0]["epoch"]
            available = ("loss", "detr_grad_norm", "tracking_grad_norm", "lr")
            if condition == conditions[1]:
                available += tuple(extra_metrics)
            checkpoint = step % 5551 == 0 and (checkpoints is None or epoch in checkpoints)
            for metric in available:
                yield {
                    "run_id": run_id, "seed": 13, "epoch": epoch, "step": step, "split": "motion_train32",
                    "metric": metric, "value": statistics.mean(row[metric] for row in rank_rows),
                    "unit": "mean_of_six_rank_values", "samples_seen": step * 6,
                    "elapsed_seconds": max(row["elapsed_seconds"] for row in rank_rows),
                    "checkpoint_id": f"{run_id}/epoch{epoch}" if checkpoint else "",
                    "missing_reason": "" if checkpoint else "checkpoints only at scheduled epoch ends",
                }
    if exposure[0] != exposure[1]:
        raise RuntimeError("arms saw different unsharded clips")


def verify_csv(path, expected):
    rows = list(csv.DictReader(path.open()))
    if len(rows) != len(expected):
        raise RuntimeError("metric CSV row count differs from source")
    for actual, reference in zip(rows, expected):
        for field in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag"):
            if float(actual[field]) != float(reference[field]):
                raise RuntimeError(f"full-precision export mismatch: {actual['condition']}/{actual['sequence']}/{field}")


def run_export(recovery_lock=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Stage D/E exporter requires CPU only")
    lock = read_json(STAGE_ROOT / "runtime_lock.json")
    protocol = yaml.safe_load(PROTOCOL.read_text())
    if lock["status"] != "PASS" or lock["protocol_sha256"] != sha256_file(PROTOCOL):
        raise RuntimeError("Stage C runtime lock mismatch")
    retry = None
    eval_ids = EVAL_IDS
    if recovery_lock is not None:
        retry = read_json(recovery_lock)
        if retry["original_runtime_lock_sha256"] != sha256_file(STAGE_ROOT / "runtime_lock.json"):
            raise RuntimeError("evaluation retry cannot be linked to the original training lock")
        eval_ids = tuple(retry["authoritative_eval_ids"])
        if len(eval_ids) != 2 or len(set(eval_ids)) != 2:
            raise RuntimeError("need exactly one successful final eval per arm")
    scope = yaml.safe_load(SPLIT_PATH.read_text())["motion_dev"]
    sequences = scope["sequences"]
    crowd = protocol["evaluation_and_gates"]["stratum_breakdown_required"]["crowd_three_seqs"]
    source = STAGE_ROOT / "joint_tracker_tree"
    source.mkdir()
    output = REPORT / "c_v3"
    output.mkdir()
    resources, manifests = {}, {}
    for condition, train_id, eval_id in zip(CONDITIONS, TRAIN_IDS, eval_ids):
        train_guard = successful_guard(train_id, PHYSICAL_GPUS)
        eval_guard = successful_guard(eval_id, [1])
        summary = read_json(RUN_ROOT / "attempts" / eval_id / "summary.json")
        frames = {row["sequence"]: row["frames"] for row in summary["sequence_rows"]}
        if set(frames) != set(sequences) or sum(frames.values()) != 7565 or summary["checkpoint_reload_max_abs_difference"] != 0:
            raise RuntimeError(f"dev8 result coverage or reload failure: {condition}")
        tracker_path = RUN_ROOT / "attempts" / eval_id / "trackers" / condition
        for row in summary["sequence_rows"]:
            if sha256_file(tracker_path / f"{row['sequence']}.txt") != row["mot_sha256"]:
                raise RuntimeError("MOT output hash mismatch")
        (source / condition).symlink_to(tracker_path, target_is_directory=True)
        resources[condition] = {
            "training_guard": train_guard, "evaluation_guard": eval_guard,
            "training_gpu_hours": train_guard["elapsed_seconds"] * 6 / 3600,
            "evaluation_gpu_hours": eval_guard["elapsed_seconds"] / 3600,
        }
        cfg = read_json(RUN_ROOT / "attempts" / train_id / "launch_config.json")
        manifests[condition] = {
            "training_config": cfg, "expected_steps_per_rank": 16653, "global_sample_exposures": 99918,
            "checkpoint_policy": "epoch 3 only", "checkpoint_sha256": summary["checkpoint_sha256"],
            "evaluation": summary,
        }
    eval_dir, results = official_eval(source, sequences)
    diagnostic, cases = taxonomy(source, eval_dir, results, sequences, crowd)
    aggregate, per_sequence = [], []
    for condition, eval_id in zip(CONDITIONS, eval_ids):
        summary = manifests[condition]["evaluation"]
        for seq in ("COMBINED_SEQ", *sequences):
            is_combo = seq == "COMBINED_SEQ"
            selected = summary["sequence_rows"] if is_combo else [row for row in summary["sequence_rows"] if row["sequence"] == seq]
            frames = sum(row["frames"] for row in selected)
            metrics = results[condition]["COMBINED_SEQ"] if is_combo else results[condition]["per_sequence"][seq]
            row = {
                "run_id": eval_id, "condition": condition, "seed": 13, "scope_id": "motion_dev8",
                "sequence": seq, "status": "COMPLETED", "num_frames": frames, **metrics,
                "source_artifact_id": "authoritative_trackeval", "source_locator": f"{condition}/{seq}",
                "missing_reason": "", "ms_per_frame": 1000 * sum(item["wall_seconds"] for item in selected) / frames,
                "extra_params": (manifests[condition]["training_config"]["total"] -
                                 manifests[CONDITIONS[0]]["training_config"]["total"]),
            }
            (aggregate if is_combo else per_sequence).append(row)
    columns = [*METRIC_COLUMNS, "ms_per_frame", "extra_params"]
    write_csv(output / "aggregate_metrics.csv", aggregate, columns)
    write_csv(output / "per_sequence_metrics.csv", per_sequence, columns)
    verify_csv(output / "aggregate_metrics.csv", aggregate)
    verify_csv(output / "per_sequence_metrics.csv", per_sequence)
    write_csv(output / "learning_curves.csv", list(training_check_and_curves(lock)))
    with (output / "cases.jsonl").open("x") as handle:
        for case in cases:
            handle.write(json.dumps(case, allow_nan=False) + "\n")
    json_dump(output / "diagnostics.json", diagnostic)
    deltas = {metric: aggregate[1][metric] - aggregate[0][metric] for metric in ("HOTA", "AssA", "IDF1", "IDSW")}
    wins = sum(results[CONDITIONS[1]]["per_sequence"][seq]["HOTA"] > results[CONDITIONS[0]]["per_sequence"][seq]["HOTA"]
               for seq in sequences)
    crowd_totals = diagnostic["strata"]["crowd_three"]
    first, second = [crowd_totals[condition]["idsw"] for condition in CONDITIONS]
    reduction = 100 * (first - second) / first if first else None
    gating = {
        "delta_hota_ge_1p5": deltas["HOTA"] >= 1.5, "delta_assa_ge_2p0": deltas["AssA"] >= 2,
        "delta_idf1_positive": deltas["IDF1"] > 0, "hota_wins_ge_5": wins >= 5,
        "crowd_idsw_reduction_ge_15_pct": reduction is not None and reduction >= 15,
    }
    decision = "PASS_WHOLE_PACKAGE_GATE" if all(gating.values()) else "STOP_CURRENT_PACKAGE_AT_FROZEN_GATE"
    guard_paths = [RUN_ROOT / "guarded_attempts" / key / "result.json" for key in [*TRAIN_IDS, *eval_ids]]
    if retry:
        guard_paths.append(RUN_ROOT / "guarded_attempts" / retry["supersedes_failed_eval"] / "result.json")
    json_dump(output / "run_manifest.json", {
        "status": "COMPLETED", "stage": "S16_C_through_E", "rendered_at": now(),
        "runtime_lock": lock, "evaluation_recovery": retry, "protocol_sha256": sha256_file(PROTOCOL), "conditions": manifests,
        "resources": resources, "data_scope": scope, "evaluation": "official TrackEval COMBINED_SEQ per final checkpoint",
        "decision": decision, "gate": gating, "deltas": deltas, "sequence_hota_wins": wins,
        "crowd_idsw_reduction_pct": reduction, "external_reference_hota_noncomparison": 57.571535,
        "limitations": ["one seed and previously used dev8", "whole-package comparison", "no GT at inference",
                        "ms/frame includes image loading, detection, tracking and output writing",
                        "formal independent research review pending"],
    })
    json_dump(output / "checks.json", {
        "status": "PASS", "coverage": {"conditions": 2, "aggregate_rows": len(aggregate), "sequence_rows": len(per_sequence)},
        "checked": ["final checkpoint hashes and bitwise reload", "GT-free inference entry", "rank and sampler parity",
                    "mapping before and after all guarded attempts", "exact CSV/evaluation metric values",
                    "official IDSW replay equality and crowd coverage"],
        "limitations": ["raw result and engineering checks; independent experiment review pending"],
    })
    shutil.copy2(PROTOCOL, output / "protocol_snapshot.yaml")
    def row(path, location, artifact_id):
        return {"artifact_id": artifact_id, "location": location,
                "path": str(path.relative_to(output) if location == "git" else path),
                "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    summary_line = f"{decision}，HOTA {deltas['HOTA']:+.3f}，AssA {deltas['AssA']:+.3f}，IDF1 {deltas['IDF1']:+.3f}，逐视频 HOTA 胜出 {wins}/8"
    (output / "README.md").write_text(
        f"# S16 Stage C v3 双臂闭环对照\n\n{summary_line}。完整精度见[总表](aggregate_metrics.csv)和[逐序列表](per_sequence_metrics.csv)。"
        "\n\n两臂在 train32 执行 3 epochs，取固定最终权重评估 dev8。对照只识别整包增量，归因和多 seed 由研究端另行决定。"
        "正式审阅待补。\n\n[门禁与资源](run_manifest.json) · [验收检查](checks.json) · [离线诊断](diagnostics.json)\n"
    )
    all_artifacts = [row(path, "git", path.stem) for path in sorted(output.iterdir())]
    all_artifacts.extend(row(path, "server", f"guard_{path.parent.name}") for path in guard_paths)
    all_artifacts.append(row(eval_dir / "summary.json", "server", "authoritative_trackeval"))
    json_dump(output / "artifacts.json", {"files": all_artifacts})
    for item in all_artifacts:
        path = output / item["path"] if item["location"] == "git" else Path(item["path"])
        if sha256_file(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise RuntimeError("artifact index verification failed")
    update_handoff(summary_line, output)
    print(summary_line, flush=True)


def update_handoff(summary_line, output):
    relative = output.relative_to(ROOT)
    latest = ROOT / "docs/a2a/LATEST.md"
    original = latest.read_text()
    heading, _, tail = original.partition("\n---\n")
    if "Stage C v3" not in heading or not tail:
        raise RuntimeError("current latest handoff changed while the experiment ran")
    latest.write_text(
        f"# Latest Experiment Handoff (`a2a/LATEST`)\n\nS16 Stage C–E 已执行并导出。{summary_line}。"
        f" [Stage C–E 报告](../../{relative}/README.md)\n"
        "\n当前已到 Stage E 停止点。下一步由研究端审阅整包结果和独立复核。\n"
        + "\n---\n" + tail
    )
    with (ROOT / "docs/progress_log.md").open("a") as log:
        log.write(f"\n## {now()} · S16 Stage C–E 执行与回传\n\n{summary_line}。已验证全精度导出、IDSW 复算和产物哈希。"
                  f" 下一步审阅固定对照结果。[权威报告](../{relative}/README.md)\n")
    with (ROOT / "reports/README.md").open("a") as index:
        index.write(f"\n- S16 C–E 三 epoch 整包对照。{summary_line}。[报告]({relative.relative_to('reports')}/README.md)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recovery-lock", type=Path)
    run_export(parser.parse_args().recovery_lock)
