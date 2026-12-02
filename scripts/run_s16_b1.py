#!/usr/bin/env python3
"""S16 Stage B1: official MOTIP DanceTrack-val baseline and CLEAR event taxonomy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
MOTIP_ROOT = Path("/media/imc/data/mot-data/third_party/MOTIP")
VAL_ROOT = Path("/media/imc/data/mot-data/datasets/s16_motip_clean/DanceTrack/val")
RUN_ROOT = Path("/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201")
CACHE_ROOT = RUN_ROOT / "cache" / "b1_val_detr_fp32_v1"
WEIGHT = Path("/media/imc/data/mot-data/weights/motip/r50_deformable_detr_motip_dancetrack.pth")
CONFIG = MOTIP_ROOT / "configs/r50_deformable_detr_motip_dancetrack.yaml"
PROTOCOL = ROOT / "manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261202_v2.yaml"
EXPECTED_MOTIP_COMMIT = "ffc0e905ac196a603027eca8d18fb0dff48c8bcc"
EXPECTED_WEIGHT_SHA256 = "c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800"
PHYSICAL_GPU = 1
GPU_UUID = "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e"
CONDITIONS = {
    "VAL_OFFICIAL_OBJMAX_020": ("object-max", 0.2),
    "VAL_HUNGARIAN_030": ("hungarian", 0.3),
}

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(MOTIP_ROOT))
sys.path.insert(0, str(MOTIP_ROOT / "models" / "ops"))

import run_s15_motip as s15  # noqa: E402


# Reuse the already-tested S15 MOTIP inference primitives, but bind every path
# and safety guard to the S16 val-only task.
s15.DATA_ROOT = VAL_ROOT
s15.RUN_ROOT = RUN_ROOT
s15.CACHE_ROOT = CACHE_ROOT
s15.WEIGHT = WEIGHT
s15.CONFIG = CONFIG
s15.PROTOCOL = PROTOCOL
s15.PHYSICAL_GPU = PHYSICAL_GPU
s15.GPU_UUID = GPU_UUID


def _s16_cache_path(scope: str, sequence: str) -> Path:
    if scope != "val":
        raise ValueError(f"S16 B1 only permits the val cache, got {scope!r}")
    return CACHE_ROOT / f"{sequence}.pt"


s15.cache_path = _s16_cache_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def require_gpu1_uuid() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != GPU_UUID:
        raise RuntimeError(f"B1 GPU stages require CUDA_VISIBLE_DEVICES={GPU_UUID}, got {visible!r}")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("B1 GPU stages require CUDA_DEVICE_ORDER=PCI_BUS_ID")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one allowlisted CUDA device")
    if "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"unexpected logical cuda:0 device: {torch.cuda.get_device_name(0)}")


def require_cpu() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU evaluation/diagnostics require CUDA_VISIBLE_DEVICES='' ")


s15.require_gpu1 = require_gpu1_uuid
s15.require_cpu = require_cpu


def val_sequences() -> list[str]:
    sequences = sorted(path.name for path in VAL_ROOT.iterdir() if path.is_dir())
    if len(sequences) != 25:
        raise RuntimeError(f"expected 25 DanceTrack val sequences, got {len(sequences)}")
    frames = sum(s15.sequence_info(sequence)["length"] for sequence in sequences)
    if frames != 25508:
        raise RuntimeError(f"expected 25,508 val frames, got {frames}")
    return sequences


def source_lock() -> dict[str, Any]:
    motip_commit = subprocess.run(
        ["git", "-C", str(MOTIP_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
    ).stdout.strip()
    if motip_commit != EXPECTED_MOTIP_COMMIT:
        raise RuntimeError(f"MOTIP commit changed: {motip_commit}")
    weight_sha = sha256_file(WEIGHT)
    if weight_sha != EXPECTED_WEIGHT_SHA256:
        raise RuntimeError(f"official weight changed: {weight_sha}")
    return {
        "motip_commit": motip_commit,
        "motip_status": subprocess.run(
            ["git", "-C", str(MOTIP_ROOT), "status", "--short"], check=True, capture_output=True, text=True,
        ).stdout.splitlines(),
        "weight_path": str(WEIGHT),
        "weight_sha256": weight_sha,
        "config_path": str(CONFIG),
        "config_sha256": sha256_file(CONFIG),
        "protocol_path": str(PROTOCOL),
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "s15_reused_runner_path": str(ROOT / "scripts/run_s15_motip.py"),
        "s15_reused_runner_sha256": sha256_file(ROOT / "scripts/run_s15_motip.py"),
        "data_root": str(VAL_ROOT),
        "sequences": val_sequences(),
    }


def cache_path(sequence: str) -> Path:
    return CACHE_ROOT / f"{sequence}.pt"


def command_cache(run_id: str) -> None:
    require_gpu1_uuid()
    stage = RUN_ROOT / "attempts" / run_id
    partial = stage.with_name(stage.name + ".partial")
    failed = stage.with_name(stage.name + ".failed")
    if stage.exists() or partial.exists() or failed.exists():
        raise FileExistsError(stage)
    partial.mkdir(parents=True)
    started_at = s15.now()
    started = time.monotonic()
    try:
        lock = source_lock()
        model, config = s15.build_model()
        torch.cuda.reset_peak_memory_stats()
        records = []
        with s15.GpuMonitor(PHYSICAL_GPU) as monitor:
            for sequence in val_sequences():
                info = s15.sequence_info(sequence)
                destination = cache_path(sequence)
                if destination.exists():
                    raise FileExistsError(destination)
                image_paths = sorted((VAL_ROOT / sequence / "img1").glob("*.jpg"))
                if len(image_paths) != info["length"]:
                    raise RuntimeError(f"{sequence} image count mismatch: {len(image_paths)} != {info['length']}")
                dataset = s15.SeqDataset(
                    seq_info=info,
                    image_paths=[str(path) for path in image_paths],
                    max_shorter=800,
                    max_longer=int(config["INFERENCE_MAX_LONGER"]),
                    size_divisibility=int(config.get("SIZE_DIVISIBILITY", 0)),
                    dtype=torch.float32,
                )
                loader = s15.DataLoader(
                    dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True,
                    collate_fn=lambda batch: batch[0],
                )
                frames = []
                for image, image_path in loader:
                    frame = s15.activated_frame(
                        model, image, info, float(config["DET_THRESH"]), int(config["AREA_THRESH"]),
                    )
                    frame["image_name"] = Path(image_path).name
                    frames.append(frame)
                payload = {
                    "sequence": sequence,
                    "sequence_info": info,
                    "detector": {
                        "motip_commit": EXPECTED_MOTIP_COMMIT,
                        "weight_sha256": EXPECTED_WEIGHT_SHA256,
                        "config_sha256": sha256_file(CONFIG),
                        "det_thresh": float(config["DET_THRESH"]),
                        "area_thresh": int(config["AREA_THRESH"]),
                        "dtype": "FP32",
                        "resize_shorter": 800,
                        "max_longer": int(config["INFERENCE_MAX_LONGER"]),
                    },
                    "frames": frames,
                }
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".pt.partial")
                torch.save(payload, temporary)
                temporary.replace(destination)
                records.append({
                    "sequence": sequence, "frames": len(frames), "path": str(destination),
                    "bytes": destination.stat().st_size, "sha256": sha256_file(destination),
                })
        summary = {
            "run_id": run_id, "status": "COMPLETED", "stage": "B1_val_detector_cache",
            "started_at": started_at, "ended_at": s15.now(), "wall_seconds": time.monotonic() - started,
            "optimizer_steps": 0, "expected_sequences": 25, "expected_frames": 25508,
            "cuda_visible_devices": GPU_UUID, "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_monitor": monitor.summary(), "source_lock": lock, "records": records,
        }
        json_dump(partial / "summary.json", summary)
        partial.replace(stage)
        print(json.dumps({"run_id": run_id, "sequences": len(records), "frames": sum(r["frames"] for r in records), "wall_seconds": summary["wall_seconds"]}))
    except Exception:
        json_dump(partial / "failure.json", {
            "run_id": run_id, "status": "FAILED", "started_at": started_at,
            "wall_seconds": time.monotonic() - started, "traceback": traceback.format_exc(),
        })
        partial.replace(failed)
        raise


def verify_cache() -> dict[str, Any]:
    manifest = RUN_ROOT / "attempts/s16_b1_val_cache_v1/summary.json"
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    value = json.loads(manifest.read_text())
    if value["status"] != "COMPLETED" or len(value["records"]) != 25:
        raise RuntimeError("B1 val cache is incomplete")
    for record in value["records"]:
        path = Path(record["path"])
        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"cache hash mismatch: {path}")
    return value


def command_track(run_id: str) -> None:
    require_gpu1_uuid()
    cache = verify_cache()
    stage = RUN_ROOT / "attempts" / run_id
    partial = stage.with_name(stage.name + ".partial")
    failed = stage.with_name(stage.name + ".failed")
    if stage.exists() or partial.exists() or failed.exists():
        raise FileExistsError(stage)
    partial.mkdir(parents=True)
    started_at = s15.now()
    started = time.monotonic()
    try:
        lock = source_lock()
        model, _ = s15.build_model()
        torch.cuda.reset_peak_memory_stats()
        condition_summaries = []
        with s15.GpuMonitor(PHYSICAL_GPU) as monitor:
            for condition, (assignment, threshold) in CONDITIONS.items():
                sequence_summaries = []
                for sequence in val_sequences():
                    sequence_summaries.append(s15.native_sequence(
                        model=model, scope="val", sequence=sequence, assignment=assignment,
                        id_thresh=threshold, tracker_file=partial / "trackers" / condition / f"{sequence}.txt",
                    ))
                condition_summaries.append({
                    "condition": condition, "assignment_protocol": assignment, "id_thresh": threshold,
                    "sequences": sequence_summaries,
                })
        summary = {
            "run_id": run_id, "status": "COMPLETED", "stage": "B1_val_tracking",
            "started_at": started_at, "ended_at": s15.now(), "wall_seconds": time.monotonic() - started,
            "optimizer_steps": 0, "scope": "official_dancetrack_val", "expected_sequences": 25,
            "expected_frames_per_condition": 25508, "conditions": condition_summaries,
            "cuda_visible_devices": GPU_UUID, "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_monitor": monitor.summary(), "source_lock": lock,
            "reused_cache_run_id": cache["run_id"],
        }
        json_dump(partial / "summary.json", summary)
        partial.replace(stage)
        print(json.dumps({"run_id": run_id, "conditions": len(CONDITIONS), "frames": 25508 * len(CONDITIONS), "wall_seconds": summary["wall_seconds"]}))
    except Exception:
        json_dump(partial / "failure.json", {
            "run_id": run_id, "status": "FAILED", "started_at": started_at,
            "wall_seconds": time.monotonic() - started, "traceback": traceback.format_exc(),
        })
        partial.replace(failed)
        raise


def command_evaluate(run_id: str) -> None:
    require_cpu()
    tracking = RUN_ROOT / "attempts/s16_b1_val_tracking_v1"
    if not (tracking / "summary.json").exists():
        raise FileNotFoundError(tracking / "summary.json")
    output = RUN_ROOT / "attempts" / run_id
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    results = s15.evaluate_trackers(
        tracker_root=tracking / "trackers", conditions=list(CONDITIONS), sequences=val_sequences(), output=output,
    )
    summary = {
        "run_id": run_id, "status": "COMPLETED", "stage": "B1_val_official_trackeval",
        "cuda_visible_devices": "", "wall_seconds": time.monotonic() - started,
        "trackeval_commit": subprocess.run(
            ["git", "-C", str(MOTIP_ROOT / "TrackEval"), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip(),
        "conditions": list(CONDITIONS), "sequences": val_sequences(), "results": results,
    }
    json_dump(output / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "combined": {name: value["COMBINED_SEQ"] for name, value in results.items()}}))


def bbox_iou_xywh(first: np.ndarray, second: np.ndarray) -> float:
    first_x2, first_y2 = first[0] + first[2], first[1] + first[3]
    second_x2, second_y2 = second[0] + second[2], second[1] + second[3]
    intersection = max(0.0, min(first_x2, second_x2) - max(first[0], second[0])) * max(
        0.0, min(first_y2, second_y2) - max(first[1], second[1]),
    )
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return float(intersection / union) if union > 0 else 0.0


def clear_event_trace(data: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    """Replay TrackEval CLEAR matching exactly while emitting switch/reacquisition events."""
    num_gt_ids = int(data["num_gt_ids"])
    prev_tracker_id = np.full(num_gt_ids, np.nan)
    prev_timestep_tracker_id = np.full(num_gt_ids, np.nan)
    last_matched_frame = np.full(num_gt_ids, -1, dtype=np.int64)
    first_tracker_frame: dict[int, int] = {}
    for frame_index, tracker_ids in enumerate(data["tracker_ids"]):
        for tracker_id in tracker_ids.tolist():
            first_tracker_frame.setdefault(int(tracker_id), frame_index)

    idsw_events = []
    reacquisition_events = []
    for frame_index, (gt_ids_t, tracker_ids_t) in enumerate(zip(data["gt_ids"], data["tracker_ids"])):
        if len(gt_ids_t) == 0 or len(tracker_ids_t) == 0:
            continue
        similarity = data["similarity_scores"][frame_index]
        score_matrix = 1000 * (tracker_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]]) + similarity
        score_matrix[similarity < threshold - np.finfo("float").eps] = 0
        rows, cols = linear_sum_assignment(-score_matrix)
        keep = score_matrix[rows, cols] > np.finfo("float").eps
        rows, cols = rows[keep], cols[keep]
        matched_gt_ids = gt_ids_t[rows]
        matched_tracker_ids = tracker_ids_t[cols]

        for row, col, gt_id_value, tracker_id_value in zip(rows, cols, matched_gt_ids, matched_tracker_ids):
            gt_id = int(gt_id_value)
            tracker_id = int(tracker_id_value)
            previous_tracker = prev_tracker_id[gt_id]
            prior_frame = int(last_matched_frame[gt_id])
            gap_frames = frame_index - prior_frame - 1 if prior_frame >= 0 else None
            max_neighbor_gt_iou = 0.0
            if "gt_dets" in data and len(data["gt_dets"][frame_index]) > 1:
                gt_box = data["gt_dets"][frame_index][row]
                max_neighbor_gt_iou = max(
                    bbox_iou_xywh(gt_box, other_box)
                    for other_row, other_box in enumerate(data["gt_dets"][frame_index]) if other_row != row
                )
            event = {
                "frame": frame_index + 1,
                "gt_internal_id": gt_id,
                "tracker_internal_id": tracker_id,
                "previous_tracker_internal_id": None if np.isnan(previous_tracker) else int(previous_tracker),
                "last_matched_frame": None if prior_frame < 0 else prior_frame + 1,
                "gap_unmatched_frames": gap_frames,
                "tracker_first_seen_this_frame": first_tracker_frame[tracker_id] == frame_index,
                "match_iou": float(similarity[row, col]),
                "max_neighbor_gt_iou": max_neighbor_gt_iou,
                "heavy_gt_overlap_iou030": max_neighbor_gt_iou >= 0.30,
            }
            if gap_frames is not None and gap_frames > 0:
                reacquisition_events.append(event.copy())
            if not np.isnan(previous_tracker) and tracker_id != int(previous_tracker):
                event["switch_type"] = "after_unmatched_gap" if gap_frames and gap_frames > 0 else "consecutive_visible_switch"
                event["new_tracker_type"] = "newborn_tracker_id" if first_tracker_frame[tracker_id] == frame_index else "existing_tracker_id"
                idsw_events.append(event)

        prev_tracker_id[matched_gt_ids] = matched_tracker_ids
        last_matched_frame[matched_gt_ids] = frame_index
        prev_timestep_tracker_id[:] = np.nan
        prev_timestep_tracker_id[matched_gt_ids] = matched_tracker_ids

    return {"idsw_events": idsw_events, "reacquisition_events": reacquisition_events}


def build_trackeval_dataset(tracker_root: Path):
    trackeval_root = MOTIP_ROOT / "TrackEval"
    sys.path.insert(0, str(trackeval_root))
    import trackeval

    config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    seqmap = RUN_ROOT / "attempts/s16_b1_val_eval_v1/seqmap.txt"
    config.update({
        "GT_FOLDER": str(VAL_ROOT), "TRACKERS_FOLDER": str(tracker_root),
        "OUTPUT_FOLDER": str(RUN_ROOT / "attempts/s16_b1_val_diagnostics_v1/official"),
        "TRACKERS_TO_EVAL": list(CONDITIONS), "TRACKER_DISPLAY_NAMES": list(CONDITIONS),
        "TRACKER_SUB_FOLDER": "", "OUTPUT_SUB_FOLDER": "", "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True,
        "SEQMAP_FILE": str(seqmap), "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    return trackeval.datasets.MotChallenge2DBox(config)


def command_diagnose(run_id: str) -> None:
    require_cpu()
    evaluation_path = RUN_ROOT / "attempts/s16_b1_val_eval_v1/summary.json"
    if not evaluation_path.exists():
        raise FileNotFoundError(evaluation_path)
    evaluation = json.loads(evaluation_path.read_text())
    output = RUN_ROOT / "attempts" / run_id
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    tracker_root = RUN_ROOT / "attempts/s16_b1_val_tracking_v1/trackers"
    dataset = build_trackeval_dataset(tracker_root)
    condition_results = {}
    all_event_lines = []
    for condition in CONDITIONS:
        per_sequence = {}
        total_idsw = 0
        total_reacquisitions = 0
        for sequence in val_sequences():
            raw = dataset.get_raw_seq_data(condition, sequence)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            trace = clear_event_trace(data)
            official_idsw = int(evaluation["results"][condition]["per_sequence"][sequence]["IDSW"])
            if len(trace["idsw_events"]) != official_idsw:
                raise RuntimeError(f"{condition}/{sequence} IDSW trace mismatch: {len(trace['idsw_events'])} != {official_idsw}")
            for kind, events in (("idsw", trace["idsw_events"]), ("reacquisition", trace["reacquisition_events"])):
                for event in events:
                    all_event_lines.append(json.dumps({"condition": condition, "sequence": sequence, "event_kind": kind, **event}, ensure_ascii=False, allow_nan=False))
            idsw = trace["idsw_events"]
            reacq = trace["reacquisition_events"]
            summary = {
                "official_idsw": official_idsw,
                "idsw_after_unmatched_gap": sum(event["switch_type"] == "after_unmatched_gap" for event in idsw),
                "idsw_consecutive_visible": sum(event["switch_type"] == "consecutive_visible_switch" for event in idsw),
                "idsw_to_newborn_tracker_id": sum(event["new_tracker_type"] == "newborn_tracker_id" for event in idsw),
                "idsw_heavy_gt_overlap_iou030": sum(event["heavy_gt_overlap_iou030"] for event in idsw),
                "reacquisitions_after_unmatched_gap": len(reacq),
                "reacquisitions_to_newborn_tracker_id": sum(event["tracker_first_seen_this_frame"] for event in reacq),
                "reacquisitions_changing_tracker_id": sum(event["previous_tracker_internal_id"] != event["tracker_internal_id"] for event in reacq),
            }
            per_sequence[sequence] = summary
            total_idsw += official_idsw
            total_reacquisitions += len(reacq)
        combined_official = int(evaluation["results"][condition]["COMBINED_SEQ"]["IDSW"])
        if total_idsw != combined_official:
            raise RuntimeError(f"{condition} combined IDSW mismatch: {total_idsw} != {combined_official}")
        aggregate = {
            key: sum(sequence_summary[key] for sequence_summary in per_sequence.values())
            for key in next(iter(per_sequence.values()))
        }
        aggregate["reacquisition_count_crosscheck"] = total_reacquisitions
        condition_results[condition] = {"aggregate": aggregate, "per_sequence": per_sequence}
    (output / "events.jsonl").write_text("\n".join(all_event_lines) + "\n")
    summary = {
        "run_id": run_id, "status": "COMPLETED", "stage": "B1_val_clear_event_taxonomy",
        "cuda_visible_devices": "", "conditions": condition_results,
        "definitions": {
            "idsw": "Exact TrackEval CLEAR@IoU0.5 matching replay; event count is required to equal official per-sequence and COMBINED_SEQ IDSW.",
            "after_unmatched_gap": "The GT had one or more intervening frames without a CLEAR match before returning with a different tracker ID.",
            "consecutive_visible_switch": "The GT was CLEAR-matched in the immediately preceding frame and changes tracker ID now.",
            "newborn_tracker_id": "The newly assigned tracker ID is first observed anywhere in this sequence on the switch/reacquisition frame.",
            "heavy_gt_overlap_iou030": "The current GT box overlaps another current GT box at IoU >= 0.30; offline diagnostic only.",
            "reacquisition": "Any GT that regains a CLEAR match after >=1 unmatched frame, regardless of whether its tracker ID changes.",
        },
        "gt_role": "offline TrackEval matching and descriptive taxonomy only; GT never enters MOTIP inference or tracker decisions",
        "events_path": str(output / "events.jsonl"),
        "events_sha256": sha256_file(output / "events.jsonl"),
    }
    json_dump(output / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "aggregate": {name: value["aggregate"] for name, value in condition_results.items()}}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache")
    cache.add_argument("--run-id", default="s16_b1_val_cache_v1")
    track = sub.add_parser("track")
    track.add_argument("--run-id", default="s16_b1_val_tracking_v1")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--run-id", default="s16_b1_val_eval_v1")
    diagnose = sub.add_parser("diagnose")
    diagnose.add_argument("--run-id", default="s16_b1_val_diagnostics_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "cache":
        command_cache(args.run_id)
    elif args.command == "track":
        command_track(args.run_id)
    elif args.command == "evaluate":
        command_evaluate(args.run_id)
    elif args.command == "diagnose":
        command_diagnose(args.run_id)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
