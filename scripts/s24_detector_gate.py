#!/usr/bin/env python3
"""Compute the frozen COCO-person DetA selection on SportsMOT val45."""

import csv
import os
from pathlib import Path
import sys


from export_s17 import extract, frame_metrics
from export_s20 import cache_arrays
from run_s16_stage_a import MOTIP_ROOT, json_dump
from s24_assets import RUN, SPEC, external_root, metadata, read, sha256_file


def evaluate():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("detector gate uses CPU only")
    sys.path.insert(0, str(MOTIP_ROOT / "TrackEval"))
    import trackeval

    scope = "sports_val"
    images = metadata(scope)
    source = external_root(scope, "coco") / "detections"
    tx = RUN / "sports_detector_probe"
    group = "COCO_PERSON_DETA"
    trackers = tx / group
    trackers.mkdir(parents=True)
    gt_root = Path(images[min(images)]["path"]).parent
    idx = {}
    for name, item in images.items():
        receipt = read(source / name / "summary.json")
        p = Path(receipt["path"])
        if (
            sha256_file(p) != receipt["sha256"]
            or receipt["gt_read"]
            or receipt["detector"] != "coco"
        ):
            raise RuntimeError("COCO detector probe provenance mismatch")
        frames = cache_arrays(p, receipt)
        with (trackers / f"{name}.txt").open("x") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            identity = 0
            for f, rows in frames.items():
                for x1, y1, x2, y2, confidence in rows:
                    identity += 1
                    writer.writerow(
                        [
                            f,
                            identity,
                            float(x1),
                            float(y1),
                            float(x2 - x1),
                            float(y2 - y1),
                            float(confidence),
                            -1,
                            -1,
                            -1,
                        ]
                    )
        gt = gt_root / name / "gt/gt.txt"
        if sha256_file(gt) != item["gt_sha256"]:
            raise RuntimeError("SportsMOT official validation GT changed")
        idx[name] = receipt
    dataset = trackeval.datasets.MotChallenge2DBox(
        dict(
            GT_FOLDER=str(gt_root),
            TRACKERS_FOLDER=str(tx),
            TRACKERS_TO_EVAL=[group],
            TRACKER_SUB_FOLDER="",
            BENCHMARK="MOT17",
            SPLIT_TO_EVAL="train",
            SKIP_SPLIT_FOL=True,
            SEQ_INFO={seq: item["frames"] for seq, item in images.items()},
            DO_PREPROC=True,
            PRINT_CONFIG=False,
        )
    )
    metric = trackeval.metrics.HOTA(dict(PRINT_CONFIG=False))
    all_raw = {}
    rows = {}
    for seq, item in images.items():
        raw = dataset.get_preprocessed_seq_data(
            dataset.get_raw_seq_data(group, seq), "pedestrian"
        )
        scores = raw["similarity_scores"]
        if len(scores) != item["frames"]:
            raise RuntimeError("detector gate video frame coverage failed")
        all_raw[seq] = metric.combine_sequences(
            {i: frame_metrics(metric, match) for i, match in enumerate(scores)}
        )
        rows[seq] = extract(
            metric, all_raw[seq], item["frames"], idx[seq]["elapsed_seconds"], None
        )
    total = sum(row["frames"] for row in images.values())
    overall = extract(
        metric,
        metric.combine_sequences(all_raw),
        total,
        sum(x["elapsed_seconds"] for x in idx.values()),
        None,
    )
    gate = SPEC["phase2_stage_d_sportsmot_policy"]["detector_selection_rule"][
        "val45_deta_threshold_min"
    ]
    choice = "coco" if overall["DetA"] >= gate else "s21"
    json_dump(
        RUN / "sports_detector_gate.json",
        dict(
            selected=choice,
            threshold=gate,
            coco=overall,
            per_sequence=rows,
            frames=total,
            gt_role="prespecified validation detector-family selection only",
            provenance="COCO_ONLY"
            if choice == "coco"
            else "CROSS_TRACKING_DETECTOR_TRANSFER",
        ),
    )
    print("SportsMOT detector gate", overall["DetA"], choice, flush=True)


if __name__ == "__main__":
    evaluate()
