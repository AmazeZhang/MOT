#!/usr/bin/env python3
"""S16 B2 causal interaction-gap probe: constant velocity vs DET vs flow matching."""

from __future__ import annotations

import argparse
import configparser
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/media/imc/data/mot-data/datasets/dancetrack/train")
RUN_ROOT = Path("/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201")
CACHE_ROOT = RUN_ROOT / "cache/b2_interaction_gap_v1"
CACHE_PATH = CACHE_ROOT / "dataset.pt"
CACHE_MANIFEST = CACHE_ROOT / "manifest.json"
SPLIT = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
PROTOCOL = ROOT / "manifests/protocols/s16_b2_interaction_dit_fm_runtime_20261202.yaml"
PHYSICAL_GPU = 1
GPU_UUID = "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e"
SEED = 13
HISTORY = 10
MAX_GAP = 15
MAX_NEIGHBORS = 8
MAX_AGENTS = 1 + MAX_NEIGHBORS
TIME_TOKENS = HISTORY + MAX_GAP
FEATURE_DIM = 11
BUCKETS = {"short_2_4": (2, 4), "medium_5_8": (5, 8), "long_9_15": (9, 15)}
CAPS = {"train32": 256, "dev8": 384}
MINIMUMS = {"train32": 1000, "dev8": 200}
SCORE_SIGMA = torch.tensor([0.25, 0.25, 0.15, 0.15], dtype=torch.float32)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_gpu1_uuid() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise RuntimeError(f"B2 GPU stages require CUDA_VISIBLE_DEVICES={GPU_UUID}")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("B2 GPU stages require CUDA_DEVICE_ORDER=PCI_BUS_ID")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one allowlisted CUDA device")
    if "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"unexpected CUDA device: {torch.cuda.get_device_name(0)}")


def require_cpu() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("dataset build requires CUDA_VISIBLE_DEVICES='' ")


class GpuMonitor:
    def __init__(self) -> None:
        self.samples: list[dict[str, Any]] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.is_set():
            result = subprocess.run(
                ["nvidia-smi", "-i", GPU_UUID,
                 "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                values = [value.strip() for value in result.stdout.strip().split(",")]
                if len(values) == 4:
                    self.samples.append({
                        "observed_at": now(), "memory_used_mib": int(values[0]), "utilization_percent": int(values[1]),
                        "temperature_c": int(values[2]), "power_w": float(values[3]),
                    })
            self.stop.wait(1.0)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=5)

    def summary(self) -> dict[str, Any]:
        return {
            "sample_count": len(self.samples),
            "peak_memory_used_mib": max((row["memory_used_mib"] for row in self.samples), default=None),
            "max_utilization_percent": max((row["utilization_percent"] for row in self.samples), default=None),
            "max_temperature_c": max((row["temperature_c"] for row in self.samples), default=None),
            "max_power_w": max((row["power_w"] for row in self.samples), default=None),
            "measurement": "targeted nvidia-smi UUID poll at 1 second",
        }


def sequence_info(sequence: str) -> dict[str, int]:
    parser = configparser.ConfigParser()
    parser.read(DATA_ROOT / sequence / "seqinfo.ini")
    section = parser["Sequence"]
    return {"width": section.getint("imWidth"), "height": section.getint("imHeight"), "length": section.getint("seqLength")}


def split_sequences(scope: str) -> list[str]:
    split = yaml.safe_load(SPLIT.read_text())
    key = "motion_train" if scope == "train32" else "motion_dev"
    return list(split[key]["sequences"])


def load_sequence_gt(sequence: str) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]], dict[str, int]]:
    info = sequence_info(sequence)
    frames: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    tracks: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    with (DATA_ROOT / sequence / "gt/gt.txt").open() as handle:
        for row in csv.reader(handle):
            if len(row) < 6:
                continue
            frame, track_id = int(float(row[0])), int(float(row[1]))
            x, y, width, height = map(float, row[2:6])
            if width <= 0 or height <= 0:
                continue
            if len(row) >= 7 and float(row[6]) <= 0:
                continue
            box = np.asarray([
                (x + 0.5 * width) / info["width"], (y + 0.5 * height) / info["height"],
                width / info["width"], height / info["height"],
            ], dtype=np.float32)
            frames[frame][track_id] = box
            tracks[track_id][frame] = box
    return dict(frames), dict(tracks), info


def box_iou_cxcywh(first: np.ndarray, second: np.ndarray) -> float:
    first_xyxy = np.asarray([first[0] - first[2] / 2, first[1] - first[3] / 2, first[0] + first[2] / 2, first[1] + first[3] / 2])
    second_xyxy = np.asarray([second[0] - second[2] / 2, second[1] - second[3] / 2, second[0] + second[2] / 2, second[1] + second[3] / 2])
    intersection = max(0.0, min(first_xyxy[2], second_xyxy[2]) - max(first_xyxy[0], second_xyxy[0])) * max(
        0.0, min(first_xyxy[3], second_xyxy[3]) - max(first_xyxy[1], second_xyxy[1]),
    )
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return float(intersection / union) if union > 0 else 0.0


def stable_hash(*parts: Any) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def bucket_for_gap(gap: int) -> str:
    for name, (low, high) in BUCKETS.items():
        if low <= gap <= high:
            return name
    raise ValueError(gap)


def candidate_metadata(sequence: str, scope: str) -> tuple[list[dict[str, Any]], dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]]]:
    frames, tracks, _ = load_sequence_gt(sequence)
    candidates: dict[str, list[tuple[str, int, int, int, list[int]]]] = defaultdict(list)
    frame_neighbors = {}
    for frame, boxes_by_id in frames.items():
        if len(boxes_by_id) < 2:
            continue
        ids = list(boxes_by_id)
        boxes = np.stack(list(boxes_by_id.values()))
        corners_min, corners_max = boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2
        extent = np.maximum(0, np.minimum(corners_max[:, None], corners_max) - np.maximum(corners_min[:, None], corners_min))
        intersection = extent.prod(axis=-1)
        areas = boxes[:, 2:].prod(axis=-1)
        ious = intersection / (areas[:, None] + areas - intersection)
        distances = np.linalg.norm(boxes[:, None, :2] - boxes[:, :2], axis=-1) / boxes[:, 2:].sum(axis=-1)[:, None].clip(1e-4)
        frame_neighbors[frame] = {
            target_id: [(other_id, float(distances[i, j]), float(ious[i, j])) for j, other_id in enumerate(ids) if i != j]
            for i, target_id in enumerate(ids)
        }
    for target_id, target_track in tracks.items():
        target_frames = sorted(target_track)
        target_frame_set = set(target_frames)
        for last_frame in target_frames:
            history_frames = list(range(last_frame - HISTORY + 1, last_frame + 1))
            if history_frames[0] < 1 or not all(frame in target_frame_set for frame in history_frames):
                continue
            interacting = False
            distance_by_id: dict[int, float] = {}
            for frame in history_frames:
                for other_id, distance, iou in frame_neighbors.get(frame, {}).get(target_id, ()):
                    distance_by_id[other_id] = min(distance_by_id.get(other_id, math.inf), distance)
                    interacting |= iou >= 0.15
            if not interacting:
                continue
            neighbor_ids = sorted(distance_by_id, key=lambda value: (distance_by_id[value], value))[:MAX_NEIGHBORS]
            for gap in range(2, MAX_GAP + 1):
                endpoint = last_frame + gap
                if endpoint not in target_frame_set or endpoint not in frame_neighbors:
                    continue
                bucket = bucket_for_gap(gap)
                candidates[bucket].append((stable_hash(SEED, sequence, target_id, last_frame, gap), target_id, last_frame, gap, neighbor_ids))
    selected = []
    for bucket in BUCKETS:
        for key, target_id, last_frame, gap, neighbor_ids in sorted(candidates[bucket])[:CAPS[scope]]:
            neighbors = frame_neighbors[last_frame + gap][target_id]
            distractor_id, *_ = min(neighbors, key=lambda row: (-row[2], row[1], row[0]))
            selected.append({
                "scope": scope, "sequence": sequence, "target_id": target_id, "last_frame": last_frame,
                "gap": gap, "bucket": bucket, "neighbor_ids": neighbor_ids, "distractor_id": distractor_id,
                "selection_hash": key,
                "natural_gap": all(frame not in tracks[target_id] for frame in range(last_frame + 1, last_frame + gap)),
            })
    return selected, frames, tracks


def relative_target(box: np.ndarray, last_box: np.ndarray) -> np.ndarray:
    return np.asarray([
        (box[0] - last_box[0]) / max(last_box[2], 1e-6),
        (box[1] - last_box[1]) / max(last_box[3], 1e-6),
        math.log(max(box[2], 1e-6) / max(last_box[2], 1e-6)),
        math.log(max(box[3], 1e-6) / max(last_box[3], 1e-6)),
    ], dtype=np.float32)


def constant_velocity_prediction(target_track: dict[int, np.ndarray], last_frame: int, gap: int) -> np.ndarray:
    history_frames = list(range(last_frame - 3, last_frame + 1))
    boxes = np.stack([target_track[frame] for frame in history_frames])
    times = np.arange(-3, 1, dtype=np.float32)
    weights = np.exp(-0.25 * np.arange(3, -1, -1, dtype=np.float32))
    time_mean = float(np.sum(weights * times) / np.sum(weights))
    centered = times - time_mean
    denominator = float(np.sum(weights * centered**2))
    velocities = np.asarray([
        np.sum(weights * centered * (boxes[:, axis] - np.sum(weights * boxes[:, axis]) / np.sum(weights))) / max(denominator, 1e-6)
        for axis in (0, 1)
    ])
    last_box = boxes[-1]
    velocities = np.clip(velocities, [-2 * last_box[2], -2 * last_box[3]], [2 * last_box[2], 2 * last_box[3]])
    damped_steps = (1.0 - 0.9**gap) / 0.1
    predicted = last_box.copy()
    predicted[:2] += velocities * damped_steps
    return relative_target(predicted, last_box)


def materialize_sample(meta: dict[str, Any], frames: dict[int, dict[int, np.ndarray]], tracks: dict[int, dict[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    context = np.zeros((MAX_AGENTS, TIME_TOKENS, FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((MAX_AGENTS, TIME_TOKENS), dtype=bool)
    target_id = int(meta["target_id"])
    last_frame = int(meta["last_frame"])
    gap = int(meta["gap"])
    target_track = tracks[target_id]
    last_box = target_track[last_frame]
    agent_ids = [target_id] + list(meta["neighbor_ids"])
    for agent_index, agent_id in enumerate(agent_ids):
        agent_track = tracks.get(agent_id, {})
        previous_frame = None
        previous_box = None
        for offset in range(-HISTORY + 1, gap):
            token_index = offset + HISTORY - 1
            if agent_index == 0 and offset > 0:
                continue
            frame = last_frame + offset
            box = agent_track.get(frame)
            if box is None:
                continue
            velocity = np.zeros(2, dtype=np.float32)
            if previous_frame is not None and previous_box is not None:
                velocity = (box[:2] - previous_box[:2]) / max(frame - previous_frame, 1)
            relative_center = np.asarray([
                (box[0] - last_box[0]) / max(last_box[2], 1e-6),
                (box[1] - last_box[1]) / max(last_box[3], 1e-6),
            ], dtype=np.float32)
            context[agent_index, token_index] = np.concatenate([
                box, velocity, np.ones(1, dtype=np.float32), relative_center,
                np.asarray([1.0 if agent_index == 0 else 0.0, offset / MAX_GAP], dtype=np.float32),
            ])
            mask[agent_index, token_index] = True
            previous_frame, previous_box = frame, box
    endpoint = last_frame + gap
    target = relative_target(target_track[endpoint], last_box)
    distractor = relative_target(frames[endpoint][int(meta["distractor_id"])], last_box)
    const_prediction = constant_velocity_prediction(target_track, last_frame, gap)
    if mask[0, HISTORY:].any():
        raise RuntimeError("causal violation: target future token is visible")
    if mask[:, HISTORY - 1 + gap:].any():
        raise RuntimeError("causal violation: endpoint or later token is visible")
    return context, mask, target, np.stack([distractor, const_prediction])


def command_build(run_id: str) -> None:
    require_cpu()
    stage = RUN_ROOT / "attempts" / run_id
    if stage.exists() or CACHE_PATH.exists():
        raise FileExistsError(stage if stage.exists() else CACHE_PATH)
    started = time.monotonic()
    all_payload = {}
    manifest_scopes = {}
    for scope in ("train32", "dev8"):
        contexts, masks, gaps, targets, distractors, constants, metadata = [], [], [], [], [], [], []
        per_sequence_counts = {}
        for sequence in split_sequences(scope):
            selected, frames, tracks = candidate_metadata(sequence, scope)
            counts = defaultdict(int)
            for meta in selected:
                context, mask, target, other = materialize_sample(meta, frames, tracks)
                contexts.append(context.astype(np.float16))
                masks.append(mask)
                gaps.append(meta["gap"])
                targets.append(target)
                distractors.append(other[0])
                constants.append(other[1])
                metadata.append({key: value for key, value in meta.items() if key not in {"neighbor_ids"}})
                counts[meta["bucket"]] += 1
            per_sequence_counts[sequence] = dict(counts)
            print(json.dumps({"scope": scope, "sequence": sequence, "counts": counts}), flush=True)
        bucket_counts = {bucket: sum(row.get(bucket, 0) for row in per_sequence_counts.values()) for bucket in BUCKETS}
        if any(count < MINIMUMS[scope] for count in bucket_counts.values()):
            raise RuntimeError(f"{scope} B2 sample gate failed: {bucket_counts}")
        all_payload[scope] = {
            "context": torch.from_numpy(np.stack(contexts)), "mask": torch.from_numpy(np.stack(masks)),
            "gap": torch.tensor(gaps, dtype=torch.int64), "target": torch.from_numpy(np.stack(targets)),
            "distractor": torch.from_numpy(np.stack(distractors)), "const_prediction": torch.from_numpy(np.stack(constants)),
            "metadata": metadata,
        }
        manifest_scopes[scope] = {
            "samples": len(metadata), "bucket_counts": bucket_counts, "per_sequence_counts": per_sequence_counts,
            "natural_gaps_per_bucket": {
                bucket: sum(meta["natural_gap"] for meta in metadata if meta["bucket"] == bucket) for bucket in BUCKETS
            },
        }
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_PATH.with_suffix(".pt.partial")
    torch.save(all_payload, temporary)
    temporary.replace(CACHE_PATH)
    summary = {
        "run_id": run_id, "status": "COMPLETED", "stage": "B2_dataset_build", "created_at": now(),
        "wall_seconds": time.monotonic() - started, "cuda_visible_devices": "", "scopes": manifest_scopes,
        "cache_path": str(CACHE_PATH), "cache_bytes": CACHE_PATH.stat().st_size, "cache_sha256": sha256_file(CACHE_PATH),
        "split_sha256": sha256_file(SPLIT), "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "gt_sha256": {
            sequence: sha256_file(DATA_ROOT / sequence / "gt/gt.txt")
            for scope in ("train32", "dev8") for sequence in split_sequences(scope)
        },
        "causal_checks": {"target_future_masked": True, "no_endpoint_or_later_tokens": True, "neighbor_selection_history_only": True},
    }
    json_dump(CACHE_MANIFEST, summary)
    json_dump(stage / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "wall_seconds": summary["wall_seconds"], "scopes": manifest_scopes, "cache_bytes": summary["cache_bytes"]}))


class GapDataset(Dataset):
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload

    def __len__(self) -> int:
        return len(self.payload["gap"])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {key: self.payload[key][index] for key in ("context", "mask", "gap", "target", "distractor", "const_prediction")}


class InteractionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dimension = 192
        self.input_projection = nn.Linear(FEATURE_DIM, dimension)
        self.time_embedding = nn.Embedding(TIME_TOKENS, dimension)
        self.agent_embedding = nn.Embedding(MAX_AGENTS, dimension)
        temporal_layer = nn.TransformerEncoderLayer(dimension, 4, 384, dropout=0.0, batch_first=True, norm_first=True)
        interaction_layer = nn.TransformerEncoderLayer(dimension, 4, 384, dropout=0.0, batch_first=True, norm_first=True)
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, 2, norm=nn.LayerNorm(dimension))
        self.interaction_encoder = nn.TransformerEncoder(interaction_layer, 2, norm=nn.LayerNorm(dimension))
        self.state_projection = nn.Sequential(nn.Linear(5, dimension), nn.SiLU(), nn.Linear(dimension, dimension))
        self.gap_embedding = nn.Embedding(MAX_GAP + 1, dimension)
        self.output = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 256), nn.SiLU(), nn.Linear(256, 4))

    def forward(self, context: torch.Tensor, mask: torch.Tensor, gap: torch.Tensor, state: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        context = context.float()
        batch, agents, times, _ = context.shape
        token = self.input_projection(context)
        token = token + self.time_embedding(torch.arange(times, device=context.device))[None, None, :, :]
        token = token + self.agent_embedding(torch.arange(agents, device=context.device))[None, :, None, :]
        flat = token.reshape(batch * agents, times, -1)
        flat_mask = mask.reshape(batch * agents, times)
        agent_present = flat_mask.any(dim=1)
        safe_mask = flat_mask.clone()
        safe_mask[~agent_present, 0] = True
        encoded = self.temporal_encoder(flat, src_key_padding_mask=~safe_mask)
        weights = flat_mask.to(encoded.dtype).unsqueeze(-1)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        pooled = pooled.reshape(batch, agents, -1)
        present = mask.any(dim=2)
        interacting = self.interaction_encoder(pooled, src_key_padding_mask=~present)
        conditioned = interacting[:, 0] + self.state_projection(torch.cat([state, flow_time[:, None]], dim=1)) + self.gap_embedding(gap)
        return self.output(conditioned)


def relative_to_box(relative: torch.Tensor, last_box: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        last_box[:, 0] + relative[:, 0] * last_box[:, 2],
        last_box[:, 1] + relative[:, 1] * last_box[:, 3],
        last_box[:, 2] * torch.exp(relative[:, 2].clamp(-5, 5)),
        last_box[:, 3] * torch.exp(relative[:, 3].clamp(-5, 5)),
    ], dim=1)


def generalized_iou_cxcywh(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first_xyxy = torch.stack([first[:, 0] - first[:, 2] / 2, first[:, 1] - first[:, 3] / 2, first[:, 0] + first[:, 2] / 2, first[:, 1] + first[:, 3] / 2], dim=1)
    second_xyxy = torch.stack([second[:, 0] - second[:, 2] / 2, second[:, 1] - second[:, 3] / 2, second[:, 0] + second[:, 2] / 2, second[:, 1] + second[:, 3] / 2], dim=1)
    intersection_wh = (torch.minimum(first_xyxy[:, 2:], second_xyxy[:, 2:]) - torch.maximum(first_xyxy[:, :2], second_xyxy[:, :2])).clamp(min=0)
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
    first_area = first[:, 2].clamp(min=0) * first[:, 3].clamp(min=0)
    second_area = second[:, 2].clamp(min=0) * second[:, 3].clamp(min=0)
    union = first_area + second_area - intersection
    iou = intersection / union.clamp(min=1e-8)
    enclosing_wh = (torch.maximum(first_xyxy[:, 2:], second_xyxy[:, 2:]) - torch.minimum(first_xyxy[:, :2], second_xyxy[:, :2])).clamp(min=0)
    enclosing_area = enclosing_wh[:, 0] * enclosing_wh[:, 1]
    return iou - (enclosing_area - union) / enclosing_area.clamp(min=1e-8)


def load_cache() -> dict[str, Any]:
    manifest = json.loads(CACHE_MANIFEST.read_text())
    if manifest["cache_sha256"] != sha256_file(CACHE_PATH):
        raise RuntimeError("B2 cache hash mismatch")
    return torch.load(CACHE_PATH, map_location="cpu", weights_only=False)


def command_train(condition: str, run_id: str) -> None:
    require_gpu1_uuid()
    if condition not in {"det", "fm"}:
        raise ValueError(condition)
    stage = RUN_ROOT / "attempts" / run_id
    failed = stage.with_name(stage.name + ".failed")
    if stage.exists() or failed.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    started_at = now()
    started = time.monotonic()
    try:
        seed_everything()
        payload = load_cache()["train32"]
        dataset = GapDataset(payload)
        generator = torch.Generator().manual_seed(SEED)
        loader = DataLoader(dataset, batch_size=128, shuffle=True, generator=generator, num_workers=4, pin_memory=True)
        device = torch.device("cuda:0")
        model = InteractionModel().to(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        curves = []
        nonfinite_steps = 0
        global_step = 0
        torch.cuda.reset_peak_memory_stats()
        with GpuMonitor() as monitor:
            for epoch in range(40):
                model.train()
                epoch_losses = []
                for batch in loader:
                    context = batch["context"].to(device, non_blocking=True)
                    mask = batch["mask"].to(device, non_blocking=True)
                    gap = batch["gap"].to(device, non_blocking=True)
                    target = batch["target"].to(device, non_blocking=True)
                    if condition == "det":
                        prediction = model(context, mask, gap, torch.zeros_like(target), torch.zeros(len(target), device=device))
                        last_box = context[:, 0, HISTORY - 1, :4].float()
                        giou = generalized_iou_cxcywh(relative_to_box(prediction, last_box), relative_to_box(target, last_box))
                        loss = F.smooth_l1_loss(prediction, target) + 0.5 * (1.0 - giou).mean()
                    else:
                        noise = torch.randn_like(target)
                        flow_time = torch.rand(len(target), device=device)
                        state = (1.0 - flow_time[:, None]) * noise + flow_time[:, None] * target
                        velocity = model(context, mask, gap, state, flow_time)
                        loss = F.mse_loss(velocity, target - noise)
                    if not torch.isfinite(loss):
                        nonfinite_steps += 1
                        raise RuntimeError(f"nonfinite {condition} loss at step {global_step}: {loss}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(gradient_norm):
                        nonfinite_steps += 1
                        raise RuntimeError(f"nonfinite {condition} gradient at step {global_step}")
                    optimizer.step()
                    epoch_losses.append(float(loss.detach().cpu()))
                    global_step += 1
                curves.append({
                    "epoch": epoch + 1, "global_step": global_step, "train_loss": float(np.mean(epoch_losses)),
                    "elapsed_seconds": time.monotonic() - started,
                })
                if (epoch + 1) % 5 == 0:
                    print(json.dumps({"run_id": run_id, **curves[-1]}), flush=True)
        checkpoint = stage / "last.pt"
        torch.save({
            "model": model.state_dict(), "condition": condition, "epoch": 40, "global_step": global_step,
            "parameter_count": parameter_count, "protocol_sha256": sha256_file(PROTOCOL), "cache_sha256": sha256_file(CACHE_PATH),
        }, checkpoint)
        summary = {
            "run_id": run_id, "status": "COMPLETED", "stage": f"B2_train_{condition}", "condition": condition,
            "started_at": started_at, "ended_at": now(), "wall_seconds": time.monotonic() - started,
            "seed": SEED, "epochs": 40, "optimizer_steps": global_step, "samples": len(dataset), "batch_size": 128,
            "parameter_count": parameter_count, "trainable_parameter_count": parameter_count,
            "nonfinite_steps": nonfinite_steps, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_rule": "final_epoch_only_no_dev_selection", "curves": curves,
            "cuda_visible_devices": GPU_UUID, "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "gpu_monitor": monitor.summary(),
        }
        json_dump(stage / "summary.json", summary)
        print(json.dumps({"run_id": run_id, "wall_seconds": summary["wall_seconds"], "steps": global_step, "last_loss": curves[-1]["train_loss"], "parameters": parameter_count}))
    except Exception:
        json_dump(stage / "failure.json", {
            "run_id": run_id, "status": "FAILED", "condition": condition, "started_at": started_at,
            "wall_seconds": time.monotonic() - started, "traceback": traceback.format_exc(),
        })
        stage.replace(failed)
        raise


@torch.no_grad()
def integrate_flow(model: InteractionModel, context: torch.Tensor, mask: torch.Tensor, gap: torch.Tensor, noise: torch.Tensor, steps: int) -> torch.Tensor:
    batch, samples, _ = noise.shape
    state = noise.reshape(batch * samples, 4)
    repeated_context = context.repeat_interleave(samples, dim=0)
    repeated_mask = mask.repeat_interleave(samples, dim=0)
    repeated_gap = gap.repeat_interleave(samples, dim=0)
    step_size = 1.0 / steps
    for step in range(steps):
        flow_time = torch.full((batch * samples,), step / steps, device=context.device)
        state = state + step_size * model(repeated_context, repeated_mask, repeated_gap, state, flow_time)
    return state.reshape(batch, samples, 4)


def candidate_scores(samples: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
    sigma = SCORE_SIGMA.to(samples.device)
    squared = (((samples - candidate[:, None, :]) / sigma) ** 2).sum(dim=2)
    return torch.logsumexp(-0.5 * squared, dim=1) - math.log(samples.shape[1])


def boxes_from_relative(relative: np.ndarray, last_box: np.ndarray) -> np.ndarray:
    return np.asarray([
        last_box[0] + relative[0] * last_box[2], last_box[1] + relative[1] * last_box[3],
        last_box[2] * math.exp(float(np.clip(relative[2], -5, 5))),
        last_box[3] * math.exp(float(np.clip(relative[3], -5, 5))),
    ])


def binary_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    values = np.concatenate([positive, negative])
    ranks = rankdata(values, method="average")
    n_positive, n_negative = len(positive), len(negative)
    return float((ranks[:n_positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def summarize_events(rows: list[dict[str, Any]]) -> dict[str, Any]:
    true_scores = np.asarray([row["true_score"] for row in rows])
    distractor_scores = np.asarray([row["distractor_score"] for row in rows])
    return {
        "samples": len(rows),
        "top1_true_candidate_accuracy_pct": float(np.mean(true_scores > distractor_scores) * 100.0),
        "score_ties": int(np.sum(true_scores == distractor_scores)),
        "mean_true_minus_distractor_margin": float(np.mean(true_scores - distractor_scores)),
        "candidate_score_auroc_pct": binary_auc(true_scores, distractor_scores) * 100.0,
        "normalized_center_ade": float(np.mean([row["center_ade"] for row in rows])),
        "endpoint_box_iou": float(np.mean([row["box_iou"] for row in rows])),
    }


@torch.inference_mode()
def command_evaluate(run_id: str) -> None:
    require_gpu1_uuid()
    stage = RUN_ROOT / "attempts" / run_id
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    started = time.monotonic()
    seed_everything()
    cache = load_cache()["dev8"]
    dataset = GapDataset(cache)
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    device = torch.device("cuda:0")
    models = {}
    for condition, path in {
        "B2_DET_INTERACT": RUN_ROOT / "attempts/s16_b2_det_seed13_v1/last.pt",
        "B2_FM_INTERACT": RUN_ROOT / "attempts/s16_b2_fm_seed13_v1/last.pt",
    }.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = InteractionModel().to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        models[condition] = model
    generator = torch.Generator(device=device).manual_seed(130073)
    event_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    inference_timings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    offset = 0
    torch.cuda.reset_peak_memory_stats()
    with GpuMonitor() as monitor:
        for batch in loader:
            context = batch["context"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            gap = batch["gap"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            distractor = batch["distractor"].to(device, non_blocking=True)
            constant = batch["const_prediction"].to(device, non_blocking=True)
            batch_size = len(target)
            noise = torch.randn((batch_size, 8, 4), generator=generator, device=device)
            predictors = {
                "B2_DET_INTERACT": lambda: models["B2_DET_INTERACT"](
                    context, mask, gap, torch.zeros_like(target), torch.zeros(batch_size, device=device),
                )[:, None, :],
                "B2_FM_INTERACT_STEP2_K8": lambda: integrate_flow(models["B2_FM_INTERACT"], context, mask, gap, noise.clone(), 2),
                "B2_FM_INTERACT_STEP4_K8": lambda: integrate_flow(models["B2_FM_INTERACT"], context, mask, gap, noise.clone(), 4),
            }
            samples_by_condition = {"B2_CONST_VEL": constant[:, None, :]}
            for condition, predict in predictors.items():
                torch.cuda.synchronize()
                prediction_started = time.monotonic()
                samples_by_condition[condition] = predict()
                torch.cuda.synchronize()
                if offset:
                    inference_timings[condition].append((batch_size, time.monotonic() - prediction_started))
            last_box = context[:, 0, HISTORY - 1, :4].float().cpu().numpy()
            target_np = target.cpu().numpy()
            for condition, samples in samples_by_condition.items():
                true_score = candidate_scores(samples, target).cpu().numpy()
                distractor_score = candidate_scores(samples, distractor).cpu().numpy()
                point = samples.mean(dim=1).cpu().numpy()
                for local_index in range(batch_size):
                    meta = cache["metadata"][offset + local_index]
                    predicted_box = boxes_from_relative(point[local_index], last_box[local_index])
                    target_box = boxes_from_relative(target_np[local_index], last_box[local_index])
                    event_rows[condition].append({
                        "sample_index": offset + local_index, "sequence": meta["sequence"], "target_id": meta["target_id"],
                        "last_frame": meta["last_frame"], "gap": meta["gap"], "bucket": meta["bucket"],
                        "true_score": float(true_score[local_index]), "distractor_score": float(distractor_score[local_index]),
                        "center_ade": float(np.linalg.norm(predicted_box[:2] - target_box[:2])),
                        "box_iou": box_iou_cxcywh(predicted_box, target_box),
                    })
            offset += batch_size
    results = {}
    for condition, rows in event_rows.items():
        results[condition] = {"all": summarize_events(rows)}
        for bucket in BUCKETS:
            results[condition][bucket] = summarize_events([row for row in rows if row["bucket"] == bucket])
    det = results["B2_DET_INTERACT"]["all"]
    fm_conditions = ["B2_FM_INTERACT_STEP2_K8", "B2_FM_INTERACT_STEP4_K8"]
    gains = {
        condition: {
            "top1_gain_points": results[condition]["all"]["top1_true_candidate_accuracy_pct"] - det["top1_true_candidate_accuracy_pct"],
            "auroc_gain_points": results[condition]["all"]["candidate_score_auroc_pct"] - det["candidate_score_auroc_pct"],
            "endpoint_box_iou_gain": results[condition]["all"]["endpoint_box_iou"] - det["endpoint_box_iou"],
        } for condition in fm_conditions
    }
    best_fm = max(fm_conditions, key=lambda name: max(gains[name]["top1_gain_points"], gains[name]["auroc_gain_points"]))
    passing = [
        name for name, gain in gains.items()
        if max(gain["top1_gain_points"], gain["auroc_gain_points"]) >= 3.0 and gain["endpoint_box_iou_gain"] > 0
    ]
    retain_fm = bool(passing)
    if passing:
        best_fm = max(passing, key=lambda name: max(gains[name]["top1_gain_points"], gains[name]["auroc_gain_points"]))
    events_path = stage / "per_event.jsonl"
    with events_path.open("w") as handle:
        for condition in sorted(event_rows):
            for row in event_rows[condition]:
                handle.write(json.dumps({"condition": condition, **row}, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {
        "run_id": run_id, "status": "COMPLETED", "stage": "B2_dev8_evaluation", "created_at": now(),
        "wall_seconds": time.monotonic() - started, "samples": len(dataset), "results": results,
        "fm_gains_over_deterministic": gains, "best_fm_condition": best_fm,
        "decision": "RETAIN_FM_FOR_S17" if retain_fm else "DROP_FM_RETAIN_DETERMINISTIC",
        "gate_pass": retain_fm, "no_gt_sample_selection": True, "sample_count_per_fm_event": 8,
        "score_sigma": SCORE_SIGMA.tolist(), "inference_noise_seed": 130073,
        "inference_ms_per_event": {
            condition: 1000 * sum(elapsed for _, elapsed in rows) / sum(count for count, _ in rows)
            for condition, rows in inference_timings.items()
        },
        "inference_timing_note": "Synchronized prediction only, with first batch excluded. Analytic control was precomputed during dataset build.",
        "per_event_path": str(events_path), "per_event_sha256": sha256_file(events_path),
        "cuda_visible_devices": GPU_UUID, "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "gpu_monitor": monitor.summary(),
    }
    json_dump(stage / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "decision": summary["decision"], "results": {name: value["all"] for name, value in results.items()}, "gains": gains}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--run-id", default="s16_b2_dataset_v1")
    train = sub.add_parser("train")
    train.add_argument("--condition", choices=("det", "fm"), required=True)
    train.add_argument("--run-id", required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--run-id", default="s16_b2_eval_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build":
        command_build(args.run_id)
    elif args.command == "train":
        command_train(args.condition, args.run_id)
    elif args.command == "evaluate":
        command_evaluate(args.run_id)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
