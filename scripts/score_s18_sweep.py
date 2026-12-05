#!/usr/bin/env python3
"""Score the five diagnostic thresholds offline from one A1 prediction set."""

import csv
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from export_s17 import extract, frame_metrics
from s18_protocol import (
    DATA_ROOT, MOTIP_ROOT, RUN_ROOT, SPEC, SWEEP_ID, guarded_result, json_dump, read, sha256_file,
)


def matches_at_half(sim):
    # This is the pinned TrackEval HOTA assignment on one-frame identities.
    denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
    soft = np.divide(sim, denom, out=np.zeros_like(sim), where=denom > np.finfo(float).eps)
    weights = soft / (2 - soft)
    row, col = linear_sum_assignment(-weights * sim)
    keep = sim[row, col] >= 0.5 - np.finfo(float).eps
    return row[keep], col[keep]


def score():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("S18 sweep scoring requires CUDA hidden")
    sys.path.insert(0, str(MOTIP_ROOT/"TrackEval"))
    import trackeval

    guard = guarded_result(SWEEP_ID, [1])
    if guard["elapsed_seconds"] > SPEC["budgets"]["stage_a1_sweep_gpu_hours_max"]*3600:
        raise RuntimeError("Stage A1 exceeded its separate GPU allocation")
    stage = RUN_ROOT/"attempts"/SWEEP_ID
    summary = read(stage/"summary.json")
    inv = read(stage/"inputs.json")["dev8"]
    frames = {s: v["frames"] for s, v in summary["sequences"].items()}
    if (summary["gt_in_forward"] or sorted(frames) != inv["sequences"] or sum(frames.values()) != inv["frame_count"]):
        raise RuntimeError("A1 coverage or inference input mismatch")
    thresholds = SPEC["stage_a1_quick_detector_sweep"]["thresholds"]
    names = [f"threshold_{threshold:.2f}" for threshold in thresholds]
    output = RUN_ROOT/"a1_sweep"
    output.mkdir()
    for seq, values in summary["sequences"].items():
        source = stage/f"{seq}.txt"
        if sha256_file(source) != values["sha256"]:
            raise RuntimeError(f"sweep prediction hash mismatch: {seq}")
        lines = source.read_text().splitlines(keepends=True)
        if len(lines) != values["detections"]:
            raise RuntimeError(f"prediction row count mismatch: {seq}")
        confidences = [float(line.split(",")[6]) for line in lines]
        for threshold, name in zip(thresholds, names):
            folder = output/name
            folder.mkdir(exist_ok=True)
            with (folder/f"{seq}.txt").open("x") as handle:
                handle.writelines(line for line, conf in zip(lines, confidences) if conf > float(np.float32(threshold)))
    dataset = trackeval.datasets.MotChallenge2DBox(dict(
        GT_FOLDER=str(DATA_ROOT/"DanceTrack"/"dev8"), TRACKERS_FOLDER=str(output),
        TRACKERS_TO_EVAL=names, TRACKER_SUB_FOLDER="", BENCHMARK="MOT17", SPLIT_TO_EVAL="train",
        SKIP_SPLIT_FOL=True, SEQ_INFO=frames, DO_PREPROC=True, PRINT_CONFIG=False,
    ))
    metric = trackeval.metrics.HOTA()
    crowd = SPEC["stage_c_and_d_evaluation_and_gates"]["stratum_breakdown_required"]["crowd_three_seqs"]
    scopes = {seq: [seq] for seq in frames} | {
        "COMBINED_SEQ": list(frames), "crowd_three": crowd, "other_five": sorted(set(frames)-set(crowd)),
    }
    target = {"dancetrack0020", "dancetrack0044"}
    frame_details = {}
    rows = []
    for threshold, name in zip(thresholds, names):
        seq_metrics = {}
        for seq in frames:
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name, seq), "pedestrian")
            sims = data["similarity_scores"]
            per_frame = {i: frame_metrics(metric, si) for i,si in enumerate(sims)}
            seq_metrics[seq] = metric.combine_sequences(per_frame)
            if seq not in target or threshold not in {0.15, 0.30}:
                continue
            entries = []
            for similarity, confidence, true_ids in zip(sims, data["tracker_confidences"], data["gt_ids"]):
                hit, det = matches_at_half(similarity)
                matched = set(det.tolist())
                entries.append((
                    {int(true_ids[h]): float(confidence[d]) for h,d in zip(hit,det)},
                    set(true_ids.tolist())-set(true_ids[hit].tolist()),
                    [float(conf) for k,conf in enumerate(confidence) if k not in matched],
                ))
            frame_details[seq,threshold] = entries
        for scope, seqs in scopes.items():
            scored = seq_metrics[scope] if scope in seq_metrics else metric.combine_sequences({seq: seq_metrics[seq] for seq in seqs})
            count = sum(frames[seq] for seq in seqs)
            values = extract(metric, scored, count, 0, 0)
            values.pop("ms_per_frame")
            values.pop("trainable_params")
            rows.append(dict(threshold=threshold, scope=scope, num_frames=count, **values))
    with (output/"stage_a_det_threshold_sweep.csv").open("x",newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    details = {}
    for seq in sorted(target):
        low, ref = frame_details[seq,0.15], frame_details[seq,0.30]
        missed, fp = 0, 0
        recovered = {"matched_to_low_score_at_015": 0, "matched_to_high_score_after_assignment_changed": 0, "still_unmatched_at_015":0}
        fp_bands = {"gt_030_le_040":0, "gt_040":0}
        for (lower, _, _), (_, fn, false_scores) in zip(low,ref):
            missed += len(fn)
            fp += len(false_scores)
            for gt in fn:
                if gt not in lower:
                    recovered["still_unmatched_at_015"] += 1
                elif lower[gt] <= float(np.float32(0.30)):
                    recovered["matched_to_low_score_at_015"] += 1
                else:
                    recovered["matched_to_high_score_after_assignment_changed"] += 1
            for conf in false_scores:
                fp_bands["gt_030_le_040" if conf <= float(np.float32(0.40)) else "gt_040"] += 1
        ref_row = next(row for row in rows if row["threshold"] == .30 and row["scope"] == seq)
        if (missed, fp) != (ref_row["FN"],ref_row["FP"]):
            raise RuntimeError("confidence-band diagnostic differs from TrackEval at IoU 0.50")
        details[seq] = {"fn_at_030": missed, "fn_outcomes_at_015":recovered, "fp_at_030":fp, "fp_at_030_by_score":fp_bands}
    json_dump(output/"summary.json", {
        "status":"COMPLETED", "prediction_run_id":SWEEP_ID, "seconds_gpu1":guard["elapsed_seconds"],
        "gt_role":"offline TrackEval MOT pedestrian preprocessing and framewise scoring",
        "covered_sequences":len(frames), "frames":sum(frames.values()), "rows":len(rows),
        "diagnostics_iou":0.50, "target_sequence_score_bands":details,
        "stage_c_score_threshold":0.30, "stage_c_newborn_threshold":0.60, "used_for_threshold_selection":False,
    })
    print(details, flush=True)


if __name__ == "__main__":
    score()
