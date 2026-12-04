#!/usr/bin/env python3
"""Evaluate the two frozen S17 detectors on the same images, without loading GT."""

import argparse
import os
import time
from pathlib import Path

import torch

from run_s16_stage_a import COCO_WEIGHT, DATA_ROOT, GPU_UUIDS, ROOT, json_dump, now, sha256_file
from run_s17 import RUN_ROOT, SPEC, check_storage, read
from s17_pipeline import CONDITIONS, EVAL


@torch.inference_mode()
def evaluate(run_id, condition):
    from data.dancetrack import DanceTrack
    from data.seq_dataset import SeqDataset
    from models.misc import load_detr_pretrain
    from models.motip import build
    from torch.utils.data import DataLoader
    from utils.box_ops import box_cxcywh_to_xywh
    from utils.misc import set_seed

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUIDS[1] or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("S17 evaluation is restricted to the physical GPU1 UUID")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one logical CUDA device")
    if (run_id, condition) not in list(zip(EVAL, CONDITIONS)):
        raise RuntimeError("evaluation ID or condition differs from the frozen matrix")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    check_storage()
    lock = read(RUN_ROOT / "runtime_lock.json")
    eval_lock = read(RUN_ROOT / "evaluation_lock.json")
    if sha256_file(RUN_ROOT / "runtime_lock.json") != eval_lock["runtime_lock_sha256"]:
        raise RuntimeError("runtime lock changed after evaluation preflight")
    for name, expected in eval_lock["source_sha256"].items():
        if sha256_file(ROOT / name) != expected:
            raise RuntimeError(f"evaluation source differs from the lock: {name}")
    cfg = lock["resolved_training_config"]
    policy = eval_lock["metric_policy"]
    set_seed(cfg["SEED"])
    model, _ = build(config=cfg)
    checkpoint = COCO_WEIGHT if condition == CONDITIONS[0] else Path(eval_lock["training_checkpoint"])
    expected = SPEC["upstream"]["init_ckpt_sha256"] if condition == CONDITIONS[0] else eval_lock["training_checkpoint_sha256"]
    if sha256_file(checkpoint) != expected:
        raise RuntimeError("checkpoint SHA-256 mismatch")
    # Both formats store plain DETR parameter keys in the model entry. The native
    # loader selects COCO's person class, while the trained head already has one class.
    load_detr_pretrain(model, str(checkpoint), cfg["NUM_CLASSES"])
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    model.to("cuda").eval()
    dataset = DanceTrack(data_root=str(DATA_ROOT), split="dev8", load_annotation=False)
    expected_sequences = read(RUN_ROOT / "source_audit.json")["inventories"]["motion_dev"]["sequences"]
    if sorted(dataset.sequence_infos) != expected_sequences:
        raise RuntimeError("evaluation dataset changed")

    output = RUN_ROOT / "attempts" / run_id
    detections = output / "detections"
    detections.mkdir(parents=True)
    per_sequence = {}
    torch.cuda.reset_peak_memory_stats()
    for seq in expected_sequences:
        info = dataset.sequence_infos[seq]
        images = SeqDataset(info, dataset.image_paths[seq], max_shorter=policy["max_image_short_side"],
                            max_longer=policy["max_image_long_side"], size_divisibility=cfg.get("SIZE_DIVISIBILITY", 0))
        scale = torch.tensor([info["width"], info["height"], info["width"], info["height"]], device="cuda")
        loader = DataLoader(images, batch_size=None, num_workers=2, pin_memory=True)
        path = detections / f"{seq}.txt"
        frame_count = 0
        detection_count = 0
        forward_seconds = 0.0
        sequence_started = time.monotonic()
        with path.open("x") as out:
            for frame_count, (image, image_path) in enumerate(loader, start=1):
                if image_path != dataset.image_paths[seq][frame_count - 1]:
                    raise RuntimeError("noncanonical inference frame order")
                image = image.to("cuda")
                torch.cuda.synchronize()
                started_at = time.monotonic()
                result = model(frames=image, part="detr")
                torch.cuda.synchronize()
                forward_seconds += time.monotonic() - started_at
                scores = result["pred_logits"][0].sigmoid().amax(-1)
                boxes = box_cxcywh_to_xywh(result["pred_boxes"][0]) * scale
                if not bool(torch.isfinite(scores).all() & torch.isfinite(boxes).all()):
                    raise RuntimeError(f"nonfinite detector output for {seq} frame {frame_count}")
                keep = (scores > policy["score_threshold"]) & (boxes[:, 2] * boxes[:, 3] > cfg["AREA_THRESH"])
                rows = torch.cat((boxes[keep], scores[keep, None]), dim=1).cpu().tolist()
                for index, (x, y, w, h, score) in enumerate(rows, start=1):
                    # The second column exists only for the TrackEval reader and is reset each frame.
                    out.write(f"{frame_count},{index},{x!r},{y!r},{w!r},{h!r},{score!r},-1,-1,-1\n")
                detection_count += len(rows)
        if frame_count != info["length"]:
            raise RuntimeError(f"incomplete sequence: {seq}")
        per_sequence[seq] = {
            "frames": frame_count, "detections_before_trackeval_preprocess": detection_count,
            "synchronized_detector_forward_seconds": forward_seconds,
            "sequence_elapsed_seconds": time.monotonic() - sequence_started,
            "artifact_path": str(path), "sha256": sha256_file(path),
        }
        print(seq, per_sequence[seq]["frames"], per_sequence[seq]["detections_before_trackeval_preprocess"], flush=True)
    frames = sum(row["frames"] for row in per_sequence.values())
    if frames != SPEC["data"]["eval_frames"]:
        raise RuntimeError("dev8 frame count mismatch")
    json_dump(output / "summary.json", {
        "status": "COMPLETED", "condition": condition, "run_id": run_id, "frames": frames,
        "gt_read_by_inference": False, "checkpoint_sha256": expected, "trainable_params": trainable,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "finished_at": now(),
        "sequences": per_sequence,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", choices=EVAL)
    parser.add_argument("condition", choices=CONDITIONS)
    args = parser.parse_args()
    evaluate(args.run_id, args.condition)
