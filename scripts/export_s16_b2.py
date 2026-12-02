#!/usr/bin/env python3
"""Recompute and export the completed S16 B2 offline probe."""

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from export_s16_report import REPORT, RUN, json_dump, now, read_json, sha256_file


PREFIX = "s16_b2_"
EVALUATION = PREFIX + "eval_v1"
TRAINING = [PREFIX + kind + "_seed13_v1" for kind in ("det", "fm")]
PROTOCOL = Path("manifests/protocols/s16_b2_interaction_dit_fm_runtime_20261202.yaml")
CONDITIONS = (
    "B2_CONST_VEL", "B2_DET_INTERACT", "B2_FM_INTERACT_STEP2_K8", "B2_FM_INTERACT_STEP4_K8",
)
BUCKETS = ("short_2_4", "medium_5_8", "long_9_15")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    positives = sorted(row["true_score"] for row in rows)
    negatives = sorted(row["distractor_score"] for row in rows)
    from bisect import bisect_left, bisect_right

    auc_area = sum((bisect_left(negatives, value) + bisect_right(negatives, value)) / 2 for value in positives)
    margins = [row["true_score"] - row["distractor_score"] for row in rows]
    count = len(rows)
    return {
        "samples": count, "top1_true_candidate_accuracy_pct": 100 * sum(m > 0 for m in margins) / count,
        "score_ties": sum(m == 0 for m in margins), "mean_true_minus_distractor_margin": statistics.mean(margins),
        "candidate_score_auroc_pct": 100 * auc_area / count**2,
        "normalized_center_ade": statistics.mean(row["center_ade"] for row in rows),
        "endpoint_box_iou": statistics.mean(row["box_iou"] for row in rows),
    }


def source_entry(artifact_id, path, location):
    return {
        "artifact_id": artifact_id, "location": location,
        "path": str(path.relative_to(REPORT)) if location == "git" else str(path),
        "bytes": path.stat().st_size, "sha256": sha256_file(path), "role": artifact_id,
    }


def main():
    output = REPORT / "b2"
    if output.exists():
        raise FileExistsError(output)
    dataset_path = RUN / "attempts" / (PREFIX + "dataset_v1") / "summary.json"
    dataset = read_json(dataset_path)
    assert sha256_file(Path(dataset["cache_path"])) == dataset["cache_sha256"]
    assert sha256_file(PROTOCOL) == dataset["protocol_sha256"]
    assert all(dataset["causal_checks"].values())
    dev = dataset["scopes"]["dev8"]
    train = dataset["scopes"]["train32"]
    assert not set(dev["per_sequence_counts"]) & set(train["per_sequence_counts"])
    eval_path = RUN / "attempts" / EVALUATION / "summary.json"
    evaluation = read_json(eval_path)
    events_path = Path(evaluation["per_event_path"])
    assert sha256_file(events_path) == evaluation["per_event_sha256"]
    events = defaultdict(dict)
    for line in events_path.read_text().splitlines():
        row = json.loads(line)
        condition = row.pop("condition")
        index = row["sample_index"]
        assert index not in events[condition] and row["sequence"] in dev["per_sequence_counts"]
        events[condition][index] = row
    assert set(events) == set(CONDITIONS)
    fields = ("sequence", "bucket", "target_id", "last_frame", "gap")
    counts, metrics, worst_difference = [], [], 0.0
    for condition in CONDITIONS:
        value = events[condition]
        assert set(value) == set(range(dev["samples"]))
        for index, row in value.items():
            assert all(row[field] == events[CONDITIONS[0]][index][field] for field in fields)
        for sequence in ("ALL", *dev["per_sequence_counts"]):
            for bucket in ("all", *BUCKETS):
                selected = [
                    row for row in value.values()
                    if (sequence == "ALL" or row["sequence"] == sequence)
                    and (bucket == "all" or row["bucket"] == bucket)
                ]
                selected_metrics = summarize(selected)
                expected_counts = dev["bucket_counts"] if sequence == "ALL" else dev["per_sequence_counts"][sequence]
                assert len(selected) == (sum(expected_counts.values()) if bucket == "all" else expected_counts[bucket])
                if sequence == "ALL":
                    source = evaluation["results"][condition][bucket]
                    worst_difference = max(worst_difference, *(abs(v - source[k]) for k, v in selected_metrics.items()))
                    selected_metrics = source
                metrics.append({
                    "condition": condition, "training_seed": "NA" if condition == CONDITIONS[0] else 13,
                    "sequence": sequence, "bucket": bucket, **selected_metrics,
                })
    assert worst_difference < 1e-8
    assert evaluation["no_gt_sample_selection"] and evaluation["sample_count_per_fm_event"] == 8
    gains = evaluation["fm_gains_over_deterministic"]
    computed_gate = any(
        max(gain["top1_gain_points"], gain["auroc_gain_points"]) >= 3 and gain["endpoint_box_iou_gain"] > 0
        for gain in gains.values()
    )
    assert computed_gate == evaluation["gate_pass"]
    curves, resources = [], []
    source_artifacts = [source_entry("b2_dataset", dataset_path, "server"), source_entry("b2_eval", eval_path, "server"),
                        source_entry("b2_per_event", events_path, "server")]
    source_hashes = set()
    for run_id in [*TRAINING, EVALUATION]:
        summary_path = RUN / "attempts" / run_id / "summary.json"
        summary = read_json(summary_path)
        before_path = RUN / "preflights" / f"{run_id}.before.json"
        guard_path = RUN / "guarded_attempts" / run_id / "result.json"
        after_path = RUN / "preflights" / f"{run_id}.after.json"
        before, after, guard = map(read_json, (before_path, after_path, guard_path))
        assert before["physical_gpus"] == [1] and before["cuda_visible_devices_planned"] == summary["cuda_visible_devices"]
        assert before["status"] == after["status"] == "PASS" and after["new_kernel_gpu_errors"] == []
        assert summary["status"] == guard["status"] == "COMPLETED" and guard["exit_code"] == 0
        resources.append({"run_id": run_id, **guard, "nvidia_telemetry": summary["gpu_monitor"]})
        for key, path in (("before", before_path), ("after", after_path), ("guard", guard_path), ("summary", summary_path)):
            source_artifacts.append(source_entry(f"{run_id}_{key}", path, "server"))
        if run_id in TRAINING:
            assert summary["optimizer_steps"] == math.ceil(train["samples"] / 128) * 40
            assert len(summary["curves"]) == 40 and summary["nonfinite_steps"] == 0
            assert summary["batch_size"] == 128 and summary["trainable_parameter_count"] == 1_289_796
            assert summary["checkpoint_rule"] == "final_epoch_only_no_dev_selection"
            source_hashes.add(guard["source_hashes"]["scripts/run_s16_b2.py"])
            checkpoint = Path(summary["checkpoint"])
            assert sha256_file(checkpoint) == summary["checkpoint_sha256"]
            source_artifacts.append(source_entry(f"{run_id}_checkpoint", checkpoint, "server"))
            curves.extend({
                "run_id": run_id, "seed": 13, "epoch": row["epoch"], "step": row["global_step"], "split": "train32",
                "metric": "train_loss", "value": row["train_loss"], "unit": "objective_units",
                "samples_seen": row["epoch"] * train["samples"], "elapsed_seconds": row["elapsed_seconds"],
                "checkpoint_id": summary["checkpoint_sha256"] if row["epoch"] == 40 else "",
                "missing_reason": "" if row["epoch"] == 40 else "final_epoch_checkpoint_only",
            } for row in summary["curves"])
    assert len(source_hashes) == 1
    training_snapshot = RUN / "guarded_attempts" / TRAINING[0] / "executed_source.py"
    assert sha256_file(training_snapshot) in source_hashes
    source_artifacts.append(source_entry("exact_training_source", training_snapshot, "server"))
    output.mkdir()
    write_csv(output / "offline_metrics.csv", metrics)
    write_csv(output / "learning_curves.csv", curves)
    # The paired comparison uses each fixed solver against DET. No GT is used to select FM samples.
    cases = []
    for condition in CONDITIONS[2:]:
        strata = defaultdict(list)
        for index, det in events[CONDITIONS[1]].items():
            fm = events[condition][index]
            det_win = det["true_score"] > det["distractor_score"]
            fm_win = fm["true_score"] > fm["distractor_score"]
            outcome = "improved" if fm_win and not det_win else "worsened" if det_win and not fm_win else "unchanged"
            strata[outcome].append((hashlib.sha256(f"13:{condition}:{index}".encode()).hexdigest(), index))
        for stratum, records in sorted(strata.items()):
            counts.append({"condition": condition, "stratum": stratum, "count": len(records)})
            for rank_key, index in sorted(records)[:3]:
                cases.append({"condition": condition, "baseline": CONDITIONS[1], "stratum": stratum, "rank_key": rank_key,
                              "det": events[CONDITIONS[1]][index], "fm": events[condition][index],
                              "comparison_type": "paired_offline_candidate_scores", "gt_role": "offline_reference"})
    with (output / "cases.jsonl").open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case, allow_nan=False) + "\n")
    json_dump(output / "run_manifest.json", {
        "status": "COMPLETED", "created_at": now(), "protocol_path": str(PROTOCOL),
        "protocol_sha256": sha256_file(PROTOCOL), "cache": dataset, "resources": resources,
        "conditions": list(CONDITIONS), "optimizer_seed": 13, "inference_noise_seed": evaluation["inference_noise_seed"],
        "inference_ms_per_event": evaluation["inference_ms_per_event"], "inference_timing_note": evaluation["inference_timing_note"],
        "gate_pass": computed_gate, "fm_gains_over_deterministic": gains, "decision": evaluation["decision"],
        "paired_decision_counts": counts, "case_sampling": "first three per solver and stratum by SHA-256 order",
        "omissions": ["Official TrackEval metrics do not apply to the offline B2 task."],
    })
    json_dump(output / "checks.json", {
        "status": "PASS", "max_difference_after_recalculation": worst_difference,
        "coverage": {"conditions": len(CONDITIONS), "samples_per_condition": dev["samples"], "rows": len(metrics)},
        "checks": ["cache and checkpoint SHA-256", "common event coverage", "paired ID and gap equality",
                   "offline metric recomputation and gate", "identical training source and capacity",
                   "zero recorded nonfinite steps", "three GPU preflights and postflights"],
    })
    files = [source_entry(path.stem, path, "git") for path in sorted(output.iterdir())]
    json_dump(output / "artifacts.json", {
        "files": files + source_artifacts, "self_hash_excluded": True,
    })
    print(json.dumps({"gate_pass": computed_gate, "rows": len(metrics), "cases": len(cases), "max_difference": worst_difference}))


if __name__ == "__main__":
    main()
