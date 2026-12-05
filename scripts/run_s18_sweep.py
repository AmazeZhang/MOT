#!/usr/bin/env python3
"""Single GPU1 detector pass. Retain one set of predictions for all five cutoffs."""

import os
import time

import torch
import yaml

from s18_protocol import (
    CHECKPOINT, CONFIG_PATH, DATA_ROOT, GPU_UUIDS, RUN_ROOT, SPEC, SWEEP_ID, check_storage,
    json_dump, now, sha256_file, validate_assets,
)


@torch.inference_mode()
def infer():
    from data.dancetrack import DanceTrack
    from data.seq_dataset import SeqDataset
    from models.misc import load_detr_pretrain
    from models.motip import build
    from torch.utils.data import DataLoader
    from utils.box_ops import box_cxcywh_to_xywh
    from utils.misc import set_seed

    if (os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUIDS[1]
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or torch.cuda.device_count() != 1):
        raise RuntimeError("S18 A1 requires physical GPU1 only")
    assets = validate_assets()
    check_storage()
    output = RUN_ROOT / "attempts" / SWEEP_ID
    output.mkdir(parents=True, exist_ok=False)
    json_dump(output/"inputs.json", assets)
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    set_seed(SPEC["stage_b_training_recipe"]["seed"])
    cfg["ONLY_DETR"] = True
    torch.set_num_threads(2)
    model, _ = build(cfg)
    load_detr_pretrain(model, str(CHECKPOINT), cfg["NUM_CLASSES"])
    model.to("cuda").eval()
    data = DanceTrack(data_root=str(DATA_ROOT), split="dev8", load_annotation=False)
    if sorted(data.sequence_infos) != assets["dev8"]["sequences"]:
        raise RuntimeError("unexpected dev8 image inventory")
    threshold = min(SPEC["stage_a1_quick_detector_sweep"]["thresholds"])
    sequences = {}
    for seq in sorted(data.sequence_infos):
        info = data.sequence_infos[seq]
        videos = SeqDataset(info, data.image_paths[seq], max_shorter=800, max_longer=cfg["INFERENCE_MAX_LONGER"],
                            size_divisibility=cfg.get("SIZE_DIVISIBILITY", 0))
        scale = torch.tensor([info["width"], info["height"], info["width"], info["height"]], device="cuda")
        path = output/f"{seq}.txt"
        total = 0
        started = time.monotonic()
        with path.open("x") as target:
            for frame, (image, image_path) in enumerate(DataLoader(videos, batch_size=None, num_workers=2), start=1):
                if image_path != data.image_paths[seq][frame-1]:
                    raise RuntimeError("dev8 frame order drift")
                out = model(frames=image.to("cuda"), part="detr")
                scores = out["pred_logits"][0].sigmoid().amax(-1)
                boxes = box_cxcywh_to_xywh(out["pred_boxes"][0]) * scale
                if not bool(torch.isfinite(scores).all() & torch.isfinite(boxes).all()):
                    raise RuntimeError(f"nonfinite predictions in {seq}:{frame}")
                keep = (scores > threshold) & (boxes[:, 2] * boxes[:, 3] > cfg["AREA_THRESH"])
                rows = torch.cat((boxes[keep], scores[keep, None]), dim=1).cpu().tolist()
                for index, (x, y, w, h, score) in enumerate(rows, 1):
                    target.write(f"{frame},{index},{x!r},{y!r},{w!r},{h!r},{score!r},-1,-1,-1\n")
                total += len(rows)
        if frame != info["length"]:
            raise RuntimeError(f"partial sequence {seq}")
        sequences[seq] = {"frames": frame, "detections": total, "path": str(path), "sha256": sha256_file(path),
                          "elapsed_seconds": time.monotonic()-started}
        print(f"{seq}: {frame} frames, {total} detections", flush=True)
    if sum(v["frames"] for v in sequences.values()) != SPEC["data"]["eval_frames"]:
        raise RuntimeError("offline sweep coverage differs from frozen dev8")
    json_dump(output/"summary.json", {"status": "COMPLETED", "gt_in_forward": False, "sequences": sequences, "ended_at": now()})


if __name__ == "__main__":
    infer()
