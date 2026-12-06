#!/usr/bin/env python3
"""Single closed-loop dev8 inference on a final S16 C checkpoint."""

import argparse
from collections import deque
import json
import os
import time

import torch
from torch.utils.data import DataLoader
import yaml

from run_s16_c import CONDITIONS, PROTOCOL, common_config
from run_s16_stage_a import DATA_ROOT, GPU_UUIDS, RUN_ROOT, SPLIT_PATH, json_dump, now, sha256_file
from s15_motip_core import advance_with_predictions, decode_scores, native_pred_labels
from s16_c_core import DualScaleContext, detector_attributes
from data.seq_dataset import SeqDataset
from models.motip import build
from models.runtime_tracker import RuntimeTracker


def tracker_for(model, info, config):
    return RuntimeTracker(
        model=model, sequence_hw=(info["height"], info["width"]), use_sigmoid=config["USE_FOCAL_LOSS"],
        assignment_protocol="object-max", miss_tolerance=config["MISS_TOLERANCE"],
        det_thresh=config["DET_THRESH"], newborn_thresh=config["NEWBORN_THRESH"], id_thresh=0.20,
        area_thresh=config["AREA_THRESH"], only_detr=False, dtype=torch.float32,
    )


def history_attributes(tracker, retained, device):
    length, tracks, _ = tracker.trajectory_features.shape
    if not length or not tracks:
        return torch.zeros((1, 1, length, tracks, 2), device=device)
    permanent_ids = [tracker.id_label_to_id[label] for label in tracker.trajectory_id_labels[0].tolist()]
    tail = list(retained)[-length:]
    if len(tail) != length:
        raise RuntimeError("detector metadata not aligned with native tracker history")
    return torch.tensor(
        [[row.get(identity, (0.0, 0.0)) for identity in permanent_ids] for row in tail],
        device=device,
    )[None, None]


def load_final_checkpoint(condition, train_id, config):
    from s16_c_pipeline import TRAIN_IDS, successful_guard
    from run_s16_stage_a import PHYSICAL_GPUS

    if train_id != TRAIN_IDS[CONDITIONS.index(condition)]:
        raise RuntimeError("expected this condition's own completed Stage C checkpoint")
    successful_guard(train_id, PHYSICAL_GPUS)
    train_stage = RUN_ROOT / "attempts" / train_id
    checkpoint = train_stage / "epoch3.pth"
    import json
    expected_hash = json.loads((train_stage / "epoch3.json").read_text())["checkpoint_sha256"]
    if sha256_file(checkpoint) != expected_hash:
        raise RuntimeError("final checkpoint hash mismatch")
    # The pinned Torch cannot load the native scheduler's Counter in weights-only mode.
    # This is our own guarded output; its recorded hash was checked immediately above.
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    if (ckpt["condition"], ckpt["epoch"], ckpt["global_step"], ckpt["protocol"]) != (
        condition, 3, 16653, sha256_file(PROTOCOL),
    ):
        raise RuntimeError("checkpoint does not match frozen dev8 policy")
    model, _ = build(config)
    use_memory = condition == CONDITIONS[1]
    if use_memory:
        model.trajectory_modeling = DualScaleContext(model.trajectory_modeling)
    model.load_state_dict(ckpt["model"], strict=True)
    if not all(torch.equal(tensor, ckpt["model"][name]) for name, tensor in model.state_dict().items()):
        raise RuntimeError("checkpoint reload mismatch")
    return model.eval(), expected_hash


@torch.no_grad()
def evaluate(
    condition, train_id, run_id, *, run_root=RUN_ROOT, conditions=CONDITIONS,
    config_for=common_config, checkpoint_loader=load_final_checkpoint, export_conflicts=False, score_capture=None,
):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUIDS[1] or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("dev8 inference requires guarded physical GPU1 selection")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("unexpected visible CUDA device count")
    device = torch.device("cuda:0")
    torch.manual_seed(13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stage = run_root / "attempts" / run_id
    config = config_for(stage)
    model, expected_hash = checkpoint_loader(condition, train_id, config)
    stage.mkdir(parents=True, exist_ok=False)
    model.to(device)
    use_memory = condition == conditions[1]
    sequences = yaml.safe_load(SPLIT_PATH.read_text())["motion_dev"]["sequences"]
    tracks = stage / "trackers" / condition
    tracks.mkdir(parents=True)
    began = now()
    rows = []
    for sequence in sequences:
        import configparser
        directory = DATA_ROOT / "DanceTrack" / "dev8" / sequence
        reader = configparser.ConfigParser()
        if not reader.read(directory / "seqinfo.ini"):
            raise FileNotFoundError(sequence)
        metadata = reader["Sequence"]
        info = {
            "name": sequence, "height": metadata.getint("imHeight"), "width": metadata.getint("imWidth"),
            "length": metadata.getint("seqLength"), "frame_rate": metadata.getfloat("frameRate"),
        }
        images = sorted((directory / "img1").glob("*.jpg"))
        if len(images) != info["length"]:
            raise RuntimeError("dev8 image coverage mismatch")
        dataset = SeqDataset(info, list(map(str, images)), 800, config["INFERENCE_MAX_LONGER"],
                             size_divisibility=int(config.get("SIZE_DIVISIBILITY", 0)), dtype=torch.float32)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True,
                            collate_fn=lambda items: items[0])
        tracker = tracker_for(model, info, config)
        retained_attrs = deque(maxlen=config["MISS_TOLERANCE"])
        torch.cuda.synchronize()
        started = time.monotonic()
        path = tracks / f"{sequence}.txt"
        conflict_rows = []
        telemetry = score_capture() if score_capture is not None else None
        with path.open("x") as output:
            for frame, (image, _) in enumerate(loader, 1):
                detections = model(frames=image.to(device), part="detr")
                scores, categories, boxes, features = tracker._get_activate_detections(detections)
                past_attrs = history_attributes(tracker, retained_attrs, device) if use_memory else None
                id_scores = decode_scores(tracker, boxes, features, trajectory_detector_attrs=past_attrs)
                if telemetry is not None:
                    telemetry.observe(detections, scores, id_scores)
                labels = native_pred_labels(tracker, id_scores, len(boxes))
                applied = advance_with_predictions(tracker, scores, categories, boxes, features, labels)
                result = tracker.current_track_results
                ids = result["id"].tolist()
                if use_memory or export_conflicts:
                    attrs = detector_attributes(boxes, scores, torch.ones_like(scores, dtype=torch.bool))
                    kept_attrs = attrs[applied.kept_detection_indices].cpu().tolist()
                    if use_memory:
                        retained_attrs.append(dict(zip(ids, kept_attrs)))
                    if export_conflicts:
                        conflict_rows.append({"frame": frame, "reference": attrs[:, 0].cpu().tolist(),
                                              "observations": [pair[0] for pair in kept_attrs]})
                for object_id, bbox in zip(ids, result["bbox"].tolist()):
                    output.write(f'{frame},{object_id},{",".join(map(str, bbox))},1,-1,-1,-1\n')
        torch.cuda.synchronize()
        row = {"sequence": sequence, "frames": len(images), "wall_seconds": time.monotonic() - started,
               "mot_sha256": sha256_file(path)}
        if export_conflicts:
            conflicts = stage / "conflicts" / f"{sequence}.jsonl"
            conflicts.parent.mkdir(exist_ok=True)
            with conflicts.open("x") as out:
                out.writelines(json.dumps(item, allow_nan=False) + "\n" for item in conflict_rows)
            row["conflicts_sha256"] = sha256_file(conflicts)
        if telemetry is not None:
            row["score_trace"] = telemetry.save(stage / "scores" / f"{sequence}.npz")
        print(row, flush=True)
        rows.append(row)
    if sum(row["frames"] for row in rows) != 7565:
        raise RuntimeError("invalid total frame coverage")
    json_dump(stage / "summary.json", {
        "status": "COMPLETED", "run_id": run_id, "condition": condition, "checkpoint_sha256": expected_hash,
        "checkpoint_reload_max_abs_difference": 0, "gt_role": "none during inference", "started_at": began, "ended_at": now(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "sequence_rows": rows,
        **({"policy": {key: config[key] for key in ("ASSIGNMENT_PROTOCOL", "ID_THRESH", "DET_THRESH", "NEWBORN_THRESH")}}
           if export_conflicts else {}),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--condition", choices=CONDITIONS, required=True)
    cli.add_argument("--train-id", required=True)
    cli.add_argument("--run-id", required=True)
    args = cli.parse_args()
    evaluate(args.condition, args.train_id, args.run_id)
