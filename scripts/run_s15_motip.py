#!/usr/bin/env python3
"""Execute the frozen S15 MOTIP branch-evidence protocol.

Large caches and run outputs are written below /media/imc/data/mot-data.  The
repository receives only source, small report exports, and safe evidence.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
MOTIP_ROOT = Path("/media/imc/data/mot-data/third_party/MOTIP")
DATA_ROOT = Path("/media/imc/data/mot-data/datasets/dancetrack/train")
WEIGHT = Path("/media/imc/data/mot-data/weights/motip/r50_deformable_detr_motip_dancetrack.pth")
RUN_ROOT = Path("/media/imc/data/mot-data/runs/s15_motip_branch_evidence_v1")
CACHE_ROOT = RUN_ROOT / "cache" / "detr_fp32_v1"
PROTOCOL = ROOT / "manifests/protocols/s15_motip_branch_evidence_v1.yaml"
SPLIT = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
CONFIG = MOTIP_ROOT / "configs/r50_deformable_detr_motip_dancetrack.yaml"
EXPECTED_MOTIP_COMMIT = "ffc0e905ac196a603027eca8d18fb0dff48c8bcc"
EXPECTED_WEIGHT_SHA256 = "c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800"
PHYSICAL_GPU = 1
GPU_UUID = "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e"

sys.path.insert(0, str(MOTIP_ROOT))
sys.path.insert(0, str(MOTIP_ROOT / "models" / "ops"))
sys.path.insert(0, str(ROOT / "scripts"))

from configs.util import load_super_config  # noqa: E402
from data.seq_dataset import SeqDataset  # noqa: E402
from models.misc import load_checkpoint  # noqa: E402
from models.motip import build as build_motip  # noqa: E402
from models.runtime_tracker import RuntimeTracker  # noqa: E402
from utils.misc import yaml_to_dict  # noqa: E402

from s15_motip_core import (  # noqa: E402
    S15BranchTracker,
    advance_with_predictions,
    clone_tracker,
    decode_scores,
    mask_disputed_suffix,
    native_pred_labels,
    tensors_to_device,
    tracker_word_column,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def git_output(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def source_lock() -> dict[str, Any]:
    actual_commit = subprocess.run(
        ["git", "-C", str(MOTIP_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if actual_commit != EXPECTED_MOTIP_COMMIT:
        raise RuntimeError(f"MOTIP commit changed: {actual_commit}")
    weight_sha = sha256_file(WEIGHT)
    if weight_sha != EXPECTED_WEIGHT_SHA256:
        raise RuntimeError(f"weight hash changed: {weight_sha}")
    split = yaml.safe_load(SPLIT.read_text())
    inventory = set(path.name for path in DATA_ROOT.iterdir() if path.is_dir())
    expected = set(split["motion_train"]["sequences"]) | set(split["motion_dev"]["sequences"])
    if inventory != expected:
        raise RuntimeError(f"dataset inventory differs: missing={sorted(expected-inventory)}, extra={sorted(inventory-expected)}")
    return {
        "project_commit": git_output("rev-parse", "HEAD"),
        "project_status": git_output("status", "--short"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "split_sha256": sha256_file(SPLIT),
        "motip_commit": actual_commit,
        "motip_status": subprocess.run(
            ["git", "-C", str(MOTIP_ROOT), "status", "--short"], check=True, capture_output=True, text=True
        ).stdout.splitlines(),
        "motip_config_sha256": sha256_file(CONFIG),
        "weight_sha256": weight_sha,
        "weight_path": str(WEIGHT),
        "dataset_root": str(DATA_ROOT),
    }


def require_gpu1() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != str(PHYSICAL_GPU):
        raise RuntimeError(f"GPU stage requires CUDA_VISIBLE_DEVICES={PHYSICAL_GPU}, got {visible!r}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device")
    name = torch.cuda.get_device_name(0)
    if "4090" not in name:
        raise RuntimeError(f"unexpected logical cuda:0 device: {name}")


def require_cpu() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("evaluation stage requires CUDA_VISIBLE_DEVICES='' ")


class GpuMonitor:
    def __init__(self, physical_gpu: int):
        self.physical_gpu = physical_gpu
        self.stop_event = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            result = subprocess.run(
                ["nvidia-smi", f"--id={self.physical_gpu}", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                values = result.stdout.strip().split(",")
                if len(values) == 2:
                    self.samples.append({"time": now(), "memory_used_mib": int(values[0]), "utilization_percent": int(values[1])})
            self.stop_event.wait(0.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def summary(self) -> dict[str, Any]:
        return {
            "sample_count": len(self.samples),
            "peak_memory_used_mib": max((x["memory_used_mib"] for x in self.samples), default=None),
            "max_utilization_percent": max((x["utilization_percent"] for x in self.samples), default=None),
            "measurement": "nvidia-smi physical GPU poll at 0.25 seconds",
        }


def split_sequences(scope: str) -> list[str]:
    split = yaml.safe_load(SPLIT.read_text())
    if scope == "smoke":
        return ["dancetrack0027"]
    if scope == "train32":
        return list(split["motion_train"]["sequences"])
    if scope == "dev8":
        return list(split["motion_dev"]["sequences"])
    raise ValueError(scope)


def sequence_info(sequence: str) -> dict[str, Any]:
    parser = configparser.ConfigParser()
    path = DATA_ROOT / sequence / "seqinfo.ini"
    if not parser.read(path):
        raise FileNotFoundError(path)
    section = parser["Sequence"]
    return {
        "name": sequence,
        "height": section.getint("imHeight"),
        "width": section.getint("imWidth"),
        "length": section.getint("seqLength"),
        "frame_rate": section.getfloat("frameRate"),
    }


def load_config() -> dict[str, Any]:
    config = yaml_to_dict(str(CONFIG))
    config = load_super_config(config, config["SUPER_CONFIG_PATH"])
    return config


def build_model() -> tuple[Any, dict[str, Any]]:
    require_gpu1()
    config = load_config()
    torch.manual_seed(13)
    np.random.seed(13)
    torch.cuda.manual_seed_all(13)
    model, _ = build_motip(config=config)
    load_checkpoint(model, path=str(WEIGHT))
    model.to(torch.device("cuda:0"))
    model.eval()
    if any(parameter.requires_grad for parameter in model.parameters()):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return model, config


def make_tracker(model: Any, info: dict[str, Any], assignment: str, id_thresh: float) -> RuntimeTracker:
    config = load_config()
    tracker = RuntimeTracker(
        model=model,
        sequence_hw=(info["height"], info["width"]),
        use_sigmoid=bool(config.get("USE_SIGMOID", False)),
        assignment_protocol=assignment,
        miss_tolerance=int(config["MISS_TOLERANCE"]),
        det_thresh=float(config["DET_THRESH"]),
        newborn_thresh=float(config["NEWBORN_THRESH"]),
        id_thresh=float(id_thresh),
        area_thresh=int(config["AREA_THRESH"]),
        only_detr=False,
        dtype=torch.float32,
    )
    tracker.s15_global_frame = 0
    return tracker


@torch.no_grad()
def activated_frame(model: Any, image: Any, info: dict[str, Any], det_thresh: float, area_thresh: int) -> dict[str, torch.Tensor]:
    image = image.to(torch.device("cuda:0"))
    out = model(frames=image, part="detr")
    logits = out["pred_logits"][0]
    boxes = out["pred_boxes"][0]
    embeds = out["outputs"][0]
    scores = logits.sigmoid()
    scores, categories = torch.max(scores, dim=-1)
    area = boxes[:, 2] * info["width"] * boxes[:, 3] * info["height"]
    active = (scores > det_thresh) & (area > area_thresh)
    return {
        "scores": scores[active].detach().cpu(),
        "categories": categories[active].detach().cpu(),
        "boxes": boxes[active].detach().cpu(),
        "output_embeds": embeds[active].detach().cpu(),
    }


def cache_path(scope: str, sequence: str) -> Path:
    return CACHE_ROOT / scope / f"{sequence}.pt"


def command_cache(scope: str) -> None:
    require_gpu1()
    source = source_lock()
    sequences = split_sequences(scope)
    model, config = build_model()
    started = time.monotonic()
    records = []
    torch.cuda.reset_peak_memory_stats()
    with GpuMonitor(PHYSICAL_GPU) as monitor:
        for sequence in sequences:
            info = sequence_info(sequence)
            expected_frames = 200 if scope == "smoke" else info["length"]
            destination = cache_path(scope, sequence)
            if destination.exists():
                existing = torch.load(destination, map_location="cpu", weights_only=True)
                if len(existing["frames"]) != expected_frames:
                    raise RuntimeError(f"refusing incompatible cache {destination}")
                records.append({"sequence": sequence, "frames": expected_frames, "path": str(destination), "sha256": sha256_file(destination), "reused": True})
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            image_paths = sorted((DATA_ROOT / sequence / "img1").glob("*.jpg"))[:expected_frames]
            dataset = SeqDataset(
                seq_info=info,
                image_paths=[str(x) for x in image_paths],
                max_shorter=800,
                max_longer=int(config["INFERENCE_MAX_LONGER"]),
                size_divisibility=int(config.get("SIZE_DIVISIBILITY", 0)),
                dtype=torch.float32,
            )
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=lambda x: x[0])
            frames = []
            for image, image_path in loader:
                frame = activated_frame(model, image, info, float(config["DET_THRESH"]), int(config["AREA_THRESH"]))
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
            partial = destination.with_suffix(".pt.partial")
            torch.save(payload, partial)
            partial.replace(destination)
            records.append({"sequence": sequence, "frames": len(frames), "path": str(destination), "sha256": sha256_file(destination), "reused": False})
    summary = {
        "run_id": f"s15_cache_{scope}_v1",
        "status": "COMPLETED",
        "scope": scope,
        "started_at": now(),
        "wall_seconds": time.monotonic() - started,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "physical_gpu": PHYSICAL_GPU,
        "logical_mapping": "cuda:0 -> physical GPU 1",
        "gpu_uuid": GPU_UUID,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "gpu_monitor": monitor.summary(),
        "source_lock": source,
        "records": records,
    }
    json_dump(CACHE_ROOT / scope / "manifest.json", summary)
    print(json.dumps({"scope": scope, "sequences": len(records), "frames": sum(x["frames"] for x in records), "wall_seconds": summary["wall_seconds"], "peak_mib": summary["gpu_monitor"]["peak_memory_used_mib"]}))


def load_cache(scope: str, sequence: str, device: torch.device) -> list[dict[str, torch.Tensor]]:
    path = cache_path(scope, sequence)
    if not path.exists():
        raise FileNotFoundError(path)
    value = torch.load(path, map_location="cpu", weights_only=True)
    return [tensors_to_device({k: v for k, v in frame.items() if torch.is_tensor(v)}, device) for frame in value["frames"]]


def result_lines(frame_index: int, result: dict[str, torch.Tensor]) -> list[str]:
    rows = []
    for obj_id, bbox in zip(result["id"], result["bbox"]):
        rows.append(
            f"{frame_index},{obj_id.item()},{bbox[0].item()},{bbox[1].item()},{bbox[2].item()},{bbox[3].item()},1,-1,-1,-1\n"
        )
    return rows


def quantiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values), "min": float(arr.min()), "p25": float(np.quantile(arr, 0.25)),
        "median": float(np.quantile(arr, 0.5)), "p75": float(np.quantile(arr, 0.75)), "max": float(arr.max()),
    }


def native_sequence(
    model: Any,
    scope: str,
    sequence: str,
    assignment: str,
    id_thresh: float,
    tracker_file: Path,
    limit: int | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    info = sequence_info(sequence)
    tracker = make_tracker(model, info, assignment, id_thresh)
    frames = load_cache(scope, sequence, device)
    if limit is not None:
        frames = frames[:limit]
    rows: list[str] = []
    best_active: list[float] = []
    second_active: list[float] = []
    chosen_active: list[float] = []
    newborn_assignments = 0
    total_assignments = 0
    for frame_idx, frame in enumerate(frames, 1):
        scores = decode_scores(tracker, frame["boxes"], frame["output_embeds"])
        pred = native_pred_labels(tracker, scores, len(frame["boxes"]))
        total_assignments += len(pred)
        newborn_assignments += int((pred == tracker.num_id_vocabulary).sum().item())
        if scores is not None and len(scores):
            active_words = sorted(set(tracker.trajectory_id_labels[0].tolist()))
            for det, label in enumerate(pred.tolist()):
                vals = sorted((float(scores[det, word]) for word in active_words), reverse=True)
                if vals:
                    best_active.append(vals[0])
                    second_active.append(vals[1] if len(vals) > 1 else vals[0])
                if label != tracker.num_id_vocabulary:
                    chosen_active.append(float(scores[det, label]))
        advance_with_predictions(tracker, frame["scores"], frame["categories"], frame["boxes"], frame["output_embeds"], pred)
        rows.extend(result_lines(frame_idx, tracker.current_track_results))
    tracker_file.parent.mkdir(parents=True, exist_ok=True)
    tracker_file.write_text("".join(rows))
    return {
        "sequence": sequence,
        "frames": len(frames),
        "output_rows": len(rows),
        "tracker_sha256": sha256_file(tracker_file),
        "score_diagnostics": {
            "best_active_id_score": quantiles(best_active),
            "second_active_id_score": quantiles(second_active),
            "chosen_active_id_score": quantiles(chosen_active),
            "newborn_assignment_count": newborn_assignments,
            "total_pre_filter_assignments": total_assignments,
            "newborn_fraction": newborn_assignments / total_assignments if total_assignments else None,
            "activation": "softmax",
        },
    }


def command_engineering(run_id: str) -> None:
    require_gpu1()
    stage = RUN_ROOT / "attempts" / run_id
    if stage.exists():
        raise FileExistsError(stage)
    partial = stage.with_name(stage.name + ".partial")
    failed = stage.with_name(stage.name + ".failed")
    if partial.exists() or failed.exists():
        raise FileExistsError(partial)
    partial.mkdir(parents=True)
    started = time.monotonic()
    try:
        source = source_lock()
        model, config = build_model()
        info = sequence_info("dancetrack0027")
        cached_frames = load_cache("smoke", "dancetrack0027", torch.device("cuda:0"))
        direct = make_tracker(model, info, "object-max", 0.2)
        wrapped = make_tracker(model, info, "object-max", 0.2)
        branch = S15BranchTracker(wrapped, "dancetrack0027", "NATIVE")
        image_paths = sorted((DATA_ROOT / "dancetrack0027" / "img1").glob("*.jpg"))[:200]
        dataset = SeqDataset(info, [str(x) for x in image_paths], 800, int(config["INFERENCE_MAX_LONGER"]), 0, torch.float32)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=lambda x: x[0])
        direct_rows: list[str] = []
        wrapped_rows: list[str] = []
        torch.cuda.reset_peak_memory_stats()
        with GpuMonitor(PHYSICAL_GPU) as monitor:
            for frame_idx, ((image, _), cached) in enumerate(zip(loader, cached_frames), 1):
                direct.update(image.to(torch.device("cuda:0")))
                direct_rows.extend(result_lines(frame_idx, direct.current_track_results))
                result = branch.step(cached)
                wrapped_rows.extend(result_lines(frame_idx, result))
        (partial / "native_live.txt").write_text("".join(direct_rows))
        (partial / "wrapper_disabled.txt").write_text("".join(wrapped_rows))
        exact = direct_rows == wrapped_rows
        checks = {
            "native_wrapper_exact_rows": exact,
            "native_rows": len(direct_rows),
            "wrapper_rows": len(wrapped_rows),
            "native_sha256": sha256_file(partial / "native_live.txt"),
            "wrapper_sha256": sha256_file(partial / "wrapper_disabled.txt"),
            "pure_logic_tests": "run separately; see repository test command",
        }
        if not exact:
            first = next(i for i, pair in enumerate(zip(direct_rows, wrapped_rows)) if pair[0] != pair[1])
            checks["first_mismatch"] = {"row": first, "native": direct_rows[first], "wrapper": wrapped_rows[first]}
            raise RuntimeError(f"native/wrapper mismatch at row {first}")
        summary = {
            "run_id": run_id, "status": "COMPLETED", "gate": "A", "gate_pass": True,
            "started_at": now(), "wall_seconds": time.monotonic() - started,
            "cuda_visible_devices": "1", "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_monitor": monitor.summary(), "source_lock": source, "checks": checks,
        }
        json_dump(partial / "summary.json", summary)
        partial.replace(stage)
        print(json.dumps({"run_id": run_id, "gate_pass": True, "rows": len(direct_rows), "wall_seconds": summary["wall_seconds"]}))
    except Exception:
        json_dump(partial / "failure.json", {"run_id": run_id, "status": "FAILED", "traceback": traceback.format_exc(), "wall_seconds": time.monotonic() - started})
        partial.replace(failed)
        raise


class SyntheticMOTIP(torch.nn.Module):
    """Small deterministic decoder used only for causal state-machine checks."""

    def __init__(self, num_id_vocabulary: int = 4):
        super().__init__()
        self.num_id_vocabulary = num_id_vocabulary
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, **kwargs):
        part = kwargs["part"]
        if part == "trajectory_modeling":
            return kwargs["seq_info"]
        if part != "id_decoder":
            raise NotImplementedError(part)
        seq = kwargs["seq_info"]
        features = seq["trajectory_features"][0, 0]
        labels = seq["trajectory_id_labels"][0, 0]
        masks = seq["trajectory_masks"][0, 0]
        unknown = seq["unknown_features"][0, 0, 0]
        logits = torch.full(
            (1, 1, 1, len(unknown), self.num_id_vocabulary + 1),
            -3.0, dtype=unknown.dtype, device=unknown.device,
        )
        if labels.numel():
            for column, word in enumerate(labels[0].tolist()):
                valid = ~masks[:, column]
                if valid.any():
                    history = features[valid, column].mean(dim=0)
                    logits[0, 0, 0, :, word] = unknown @ history
        logits[..., self.num_id_vocabulary] = -2.0
        return logits, None, None


def synthetic_frame(vectors: list[tuple[float, float]]) -> dict[str, torch.Tensor]:
    device = torch.device("cuda:0")
    n = len(vectors)
    embeds = torch.zeros((n, 256), dtype=torch.float32, device=device)
    boxes = torch.zeros((n, 4), dtype=torch.float32, device=device)
    for idx, (x, y) in enumerate(vectors):
        embeds[idx, 0] = x
        embeds[idx, 1] = y
        boxes[idx] = torch.tensor([0.25 + idx * 0.5, 0.5, 0.1, 0.2], device=device)
    return {
        "scores": torch.full((n,), 0.95, dtype=torch.float32, device=device),
        "categories": torch.zeros((n,), dtype=torch.int64, device=device),
        "boxes": boxes,
        "output_embeds": embeds,
    }


def seed_synthetic_tracker(miss_tolerance: int = 30, vocabulary: int = 4) -> RuntimeTracker:
    model = SyntheticMOTIP(vocabulary).to(torch.device("cuda:0")).eval()
    tracker = RuntimeTracker(
        model=model, sequence_hw=(100, 100), use_sigmoid=False, assignment_protocol="object-max",
        miss_tolerance=miss_tolerance, det_thresh=0.3, newborn_thresh=0.6,
        id_thresh=0.05, area_thresh=0, only_detr=False, dtype=torch.float32,
    )
    tracker.s15_global_frame = 0
    newborn = torch.full((2,), vocabulary, dtype=torch.int64, device=torch.device("cuda:0"))
    frame = synthetic_frame([(1.0, 0.0), (0.0, 1.0)])
    advance_with_predictions(tracker, frame["scores"], frame["categories"], frame["boxes"], frame["output_embeds"], newborn)
    active = torch.tensor([0, 1], dtype=torch.int64, device=torch.device("cuda:0"))
    advance_with_predictions(tracker, frame["scores"], frame["categories"], frame["boxes"], frame["output_embeds"], active)
    return tracker


def command_synthetic(run_id: str) -> None:
    require_gpu1()
    stage = RUN_ROOT / "attempts" / run_id
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    checks: dict[str, Any] = {}
    started = time.monotonic()
    try:
        tracker = seed_synthetic_tracker()
        runner = S15BranchTracker(tracker, "synthetic_two_person", "SELF", seed=13, horizon=6)
        trigger_frame = synthetic_frame([(0.7, 0.3), (0.3, 0.7)])
        first = runner.step(trigger_frame)
        checks["triggered"] = runner.event is not None
        if runner.event is None:
            raise RuntimeError("synthetic ambiguity did not trigger")
        a_last = runner.event.a_tracker.trajectory_features[-1, :, :2].detach().cpu()
        b_last = runner.event.b_tracker.trajectory_features[-1, :, :2].detach().cpu()
        checks["b_writes_separate_history"] = not torch.equal(a_last, b_last)
        checks["trigger_output_is_a"] = len(set(first["id"].tolist())) == len(first["id"])

        masked, has_anchor = mask_disputed_suffix(runner.event.a_tracker, (0, 1), suffix_rows=1)
        probe = synthetic_frame([(0.6, 0.4), (0.4, 0.6)])
        before = decode_scores(masked, probe["boxes"], probe["output_embeds"])
        for word in (0, 1):
            column = tracker_word_column(masked, word)
            masked.trajectory_features[-1, column] += 1000.0
        after = decode_scores(masked, probe["boxes"], probe["output_embeds"])
        checks["prefix_has_pretrigger_anchor"] = has_anchor
        checks["prefix_invariant_to_masked_feature_perturbation"] = torch.equal(before, after)

        missing = synthetic_frame([(0.8, 0.2)])
        runner.step(missing)
        checks["single_missing_frame_keeps_event"] = runner.event is not None and runner.event.age == 1
        if runner.event is None:
            raise RuntimeError("event ended on one missing frame")
        runner.event.self_delta = 100.0
        for _ in range(4):
            result = runner.step(probe)
            if len(result["id"]) != len(set(result["id"].tolist())):
                raise RuntimeError("one-to-one output violated")
        loser = runner.event.a_tracker
        winner = runner.event.b_tracker
        final_result = runner.step(probe)
        checks["horizon_counts_real_frames_including_missing"] = runner.event is None and runner.events[-1]["decision_frame"] == 7
        checks["forced_positive_self_commits_b"] = runner.events[-1]["committed"] == "B"
        checks["unselected_state_does_not_become_main"] = runner.main is winner and runner.main is not loser
        checks["one_to_one_after_commit"] = len(final_result["id"]) == len(set(final_result["id"].tolist()))
        main_scores = decode_scores(runner.main, probe["boxes"], probe["output_embeds"])
        loser_scores = decode_scores(loser, probe["boxes"], probe["output_embeds"])
        checks["selected_b_changes_next_decoder_input"] = not torch.equal(main_scores, loser_scores)

        empty_runner = S15BranchTracker(seed_synthetic_tracker(), "synthetic_empty", "SELF", seed=13, horizon=6)
        empty_runner.step(trigger_frame)
        empty_runner.step(synthetic_frame([]))
        checks["empty_frame_advances_event_clock"] = empty_runner.event is not None and empty_runner.event.age == 1

        terminating = S15BranchTracker(seed_synthetic_tracker(miss_tolerance=3, vocabulary=2), "synthetic_recycle", "SELF", seed=13, horizon=6)
        terminating.step(trigger_frame)
        terminating.step(synthetic_frame([]))
        checks["one_empty_frame_does_not_fake_termination"] = terminating.event is not None
        terminating.step(synthetic_frame([]))
        checks["true_inactive_track_ends_event"] = terminating.event is None and terminating.events[-1]["reason"] == "participant_inactive_or_word_recycled"
        old_mapping = dict(terminating.main.id_label_to_id)
        one = synthetic_frame([(1.0, 0.0)])
        newborn = torch.tensor([2], dtype=torch.int64, device=torch.device("cuda:0"))
        advance_with_predictions(terminating.main, one["scores"], one["categories"], one["boxes"], one["output_embeds"], newborn)
        new_external = int(terminating.main.current_track_results["id"][0])
        checks["word_reuse_gets_new_permanent_id"] = new_external not in old_mapping.values()

        if not all(checks.values()):
            raise RuntimeError(f"synthetic checks failed: {[k for k, v in checks.items() if not v]}")
        summary = {
            "run_id": run_id, "status": "COMPLETED", "gate": "A_synthetic", "gate_pass": True,
            "checks": checks, "wall_seconds": time.monotonic() - started,
            "cuda_visible_devices": "1", "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "note": "Synthetic engineering evidence only; no GT or research metric.",
        }
        json_dump(stage / "summary.json", summary)
        print(json.dumps({"run_id": run_id, "gate_pass": True, "checks": len(checks)}))
    except Exception:
        json_dump(stage / "failure.json", {"run_id": run_id, "status": "FAILED", "checks": checks, "traceback": traceback.format_exc()})
        raise


def command_calibrate(run_id: str) -> None:
    require_gpu1()
    engineering = RUN_ROOT / "attempts" / "s15_a_engineering_v1" / "summary.json"
    if not engineering.exists() or not json.loads(engineering.read_text())["gate_pass"]:
        raise RuntimeError("Stage A has not passed")
    synthetic = RUN_ROOT / "attempts" / "s15_a_synthetic_v1" / "summary.json"
    if not synthetic.exists() or not json.loads(synthetic.read_text())["gate_pass"]:
        raise RuntimeError("Stage A synthetic state-machine checks have not passed")
    stage = RUN_ROOT / "attempts" / run_id
    partial = stage.with_name(stage.name + ".partial")
    if stage.exists() or partial.exists() or stage.with_name(stage.name + ".failed").exists():
        raise FileExistsError(stage)
    partial.mkdir(parents=True)
    started = time.monotonic()
    configs = [("object-max", 0.1), ("object-max", 0.2), ("object-max", 0.3), ("hungarian", 0.1), ("hungarian", 0.2), ("hungarian", 0.3)]
    try:
        source = source_lock()
        model, _ = build_model()
        torch.cuda.reset_peak_memory_stats()
        summaries = []
        with GpuMonitor(PHYSICAL_GPU) as monitor:
            for assignment, threshold in configs:
                condition = f"{assignment}_id{threshold:.1f}"
                seq_summaries = []
                for sequence in split_sequences("train32"):
                    seq_summaries.append(native_sequence(
                        model, "train32", sequence, assignment, threshold,
                        partial / "trackers" / condition / f"{sequence}.txt",
                    ))
                summaries.append({"condition": condition, "assignment": assignment, "id_thresh": threshold, "sequences": seq_summaries})
        summary = {
            "run_id": run_id, "status": "COMPLETED", "stage": "B_calibration_tracking", "optimizer_steps": 0,
            "scope": "motion_train32", "expected_sequences": 32, "expected_frames": 34231,
            "started_at": now(), "wall_seconds": time.monotonic() - started,
            "cuda_visible_devices": "1", "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_monitor": monitor.summary(), "source_lock": source, "conditions": summaries,
        }
        json_dump(partial / "tracking_summary.json", summary)
        partial.replace(stage)
        print(json.dumps({"run_id": run_id, "conditions": len(configs), "frames": 34231 * 6, "wall_seconds": summary["wall_seconds"]}))
    except Exception:
        json_dump(partial / "failure.json", {"run_id": run_id, "status": "FAILED", "traceback": traceback.format_exc(), "wall_seconds": time.monotonic() - started})
        partial.replace(stage.with_name(stage.name + ".failed"))
        raise


def project_metrics(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "HOTA": float(np.mean(value["HOTA"]["HOTA"])) * 100.0,
        "DetA": float(np.mean(value["HOTA"]["DetA"])) * 100.0,
        "AssA": float(np.mean(value["HOTA"]["AssA"])) * 100.0,
        "IDF1": float(value["Identity"]["IDF1"]) * 100.0,
        "MOTA": float(value["CLEAR"]["MOTA"]) * 100.0,
        "IDSW": int(value["CLEAR"]["IDSW"]),
        "FP": int(value["CLEAR"]["CLR_FP"]),
        "FN": int(value["CLEAR"]["CLR_FN"]),
        "Frag": int(value["CLEAR"]["Frag"]),
    }


def evaluate_trackers(
    tracker_root: Path, conditions: list[str], sequences: list[str], output: Path, *,
    data_root=None, strata=None,
) -> dict[str, Any]:
    require_cpu()
    trackeval_root = MOTIP_ROOT / "TrackEval"
    sys.path.insert(0, str(trackeval_root))
    import trackeval
    output.mkdir(parents=True, exist_ok=False)
    seqmap = output / "seqmap.txt"
    seqmap.write_text("name\n" + "".join(f"{seq}\n" for seq in sequences))
    evaluator_config = trackeval.Evaluator.get_default_eval_config()
    evaluator_config.update({
        "USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_ONLY_COMBINED": False,
        "PRINT_CONFIG": False, "TIME_PROGRESS": False, "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True, "PLOT_CURVES": False, "DISPLAY_LESS_PROGRESS": True,
        "OUTPUT_FOLDER": str(output / "official"),
    })
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(DATA_ROOT if data_root is None else data_root), "TRACKERS_FOLDER": str(tracker_root),
        "OUTPUT_FOLDER": str(output / "official"), "TRACKERS_TO_EVAL": conditions,
        "TRACKER_DISPLAY_NAMES": conditions, "TRACKER_SUB_FOLDER": "", "OUTPUT_SUB_FOLDER": "",
        "CLASSES_TO_EVAL": ["pedestrian"], "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True, "SEQMAP_FILE": str(seqmap),
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt", "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    metrics = [trackeval.metrics.HOTA({"PRINT_CONFIG": False}), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}), trackeval.metrics.Identity({"PRINT_CONFIG": False})]
    raw, messages = trackeval.Evaluator(evaluator_config).evaluate([trackeval.datasets.MotChallenge2DBox(dataset_config)], metrics)
    results = {}
    for condition in conditions:
        if messages["MotChallenge2DBox"][condition] != "Success":
            raise RuntimeError(f"TrackEval failed for {condition}: {messages}")
        value = raw["MotChallenge2DBox"][condition]
        results[condition] = {
            "COMBINED_SEQ": project_metrics(value["COMBINED_SEQ"]["pedestrian"]),
            "per_sequence": {seq: project_metrics(value[seq]["pedestrian"]) for seq in sequences},
        }
        if strata:
            results[condition]["strata"] = {
                name: project_metrics({
                    metric.get_name(): metric.combine_sequences({
                        seq: value[seq]["pedestrian"][metric.get_name()] for seq in group
                    }) for metric in metrics
                }) for name,group in strata.items()
            }
    return results


def command_evaluate(stage_name: str, run_id: str) -> None:
    require_cpu()
    if stage_name == "calibration":
        tracking = RUN_ROOT / "attempts" / "s15_b_calibration_v1"
        tracker_root = tracking / "trackers"
        conditions = ["object-max_id0.1", "object-max_id0.2", "object-max_id0.3", "hungarian_id0.1", "hungarian_id0.2", "hungarian_id0.3"]
        sequences = split_sequences("train32")
    elif stage_name == "dev":
        tracking = RUN_ROOT / "attempts" / "s15_c_dev_v1"
        tracker_root = tracking / "trackers"
        conditions = ["NATIVE", "SELF", "PREFIX", "MIX"]
        sequences = split_sequences("dev8")
    else:
        raise ValueError(stage_name)
    output = RUN_ROOT / "attempts" / run_id
    started = time.monotonic()
    results = evaluate_trackers(tracker_root, conditions, sequences, output)
    selected = None
    if stage_name == "calibration":
        grid_order = {name: idx for idx, name in enumerate(conditions)}
        preferred = "object-max_id0.2"
        selected = sorted(
            conditions,
            key=lambda name: (
                -results[name]["COMBINED_SEQ"]["AssA"],
                -results[name]["COMBINED_SEQ"]["HOTA"],
                0 if name == preferred else 1,
                grid_order[name],
            ),
        )[0]
    summary = {
        "run_id": run_id, "status": "COMPLETED", "stage": stage_name, "cuda_visible_devices": "",
        "wall_seconds": time.monotonic() - started, "trackeval_commit": subprocess.run(
            ["git", "-C", str(MOTIP_ROOT / "TrackEval"), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip(),
        "conditions": conditions, "sequences": sequences, "results": results, "selected_parent": selected,
    }
    json_dump(output / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "selected_parent": selected, "combined": {k: v["COMBINED_SEQ"] for k, v in results.items()}}))


def parent_config() -> tuple[str, float]:
    path = RUN_ROOT / "attempts" / "s15_b_calibration_eval_v1" / "summary.json"
    if not path.exists():
        raise RuntimeError("calibration evaluation is missing")
    selected = json.loads(path.read_text())["selected_parent"]
    assignment, suffix = selected.rsplit("_id", 1)
    return assignment, float(suffix)


def branch_sequence(
    model: Any,
    scope: str,
    sequence: str,
    condition: str,
    assignment: str,
    id_thresh: float,
    tracker_file: Path,
    events_file: Path,
) -> dict[str, Any]:
    tracker = make_tracker(model, sequence_info(sequence), assignment, id_thresh)
    runner = S15BranchTracker(tracker, sequence, condition, seed=13, horizon=6)
    rows: list[str] = []
    for frame_idx, frame in enumerate(load_cache(scope, sequence, torch.device("cuda:0")), 1):
        rows.extend(result_lines(frame_idx, runner.step(frame)))
    runner.finish_sequence()
    tracker_file.parent.mkdir(parents=True, exist_ok=True)
    tracker_file.write_text("".join(rows))
    events_file.parent.mkdir(parents=True, exist_ok=True)
    events_file.write_text("".join(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n" for event in runner.events))
    return {
        "sequence": sequence, "condition": condition, "frames": runner.counters["frames"], "output_rows": len(rows),
        "tracker_sha256": sha256_file(tracker_file), "events_sha256": sha256_file(events_file),
        "counters": runner.counters, "trigger_rejections": runner.trigger_rejections,
    }


def command_enumerate(run_id: str) -> None:
    require_gpu1()
    assignment, threshold = parent_config()
    stage = RUN_ROOT / "attempts" / run_id
    partial = stage.with_name(stage.name + ".partial")
    if stage.exists() or partial.exists() or stage.with_name(stage.name + ".failed").exists():
        raise FileExistsError(stage)
    partial.mkdir(parents=True)
    started = time.monotonic()
    try:
        source = source_lock()
        model, _ = build_model()
        torch.cuda.reset_peak_memory_stats()
        summaries = []
        with GpuMonitor(PHYSICAL_GPU) as monitor:
            for sequence in split_sequences("train32"):
                summaries.append(branch_sequence(
                    model, "train32", sequence, "ENUMERATE", assignment, threshold,
                    partial / "trackers" / "ENUMERATE" / f"{sequence}.txt",
                    partial / "events" / f"{sequence}.jsonl",
                ))
        total_events = sum(x["counters"]["decisions"] for x in summaries)
        scored_events = 0
        disagreements = 0
        cross = Counter()
        for sequence in split_sequences("train32"):
            for line in (partial / "events" / f"{sequence}.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event["valid_followup_frames"] > 0:
                    scored_events += 1
                    choices = event["choices"]
                    key = f"{choices['SELF']}/{choices['PREFIX']}/{choices['MIX']}"
                    cross[key] += 1
                    if len(set(choices.values())) > 1:
                        disagreements += 1
        gate_pass = scored_events > 0 and disagreements > 0
        summary = {
            "run_id": run_id, "status": "COMPLETED", "stage": "B_causal_enumeration",
            "parent": {"assignment": assignment, "id_thresh": threshold}, "optimizer_steps": 0,
            "total_events": total_events, "scored_events": scored_events, "rule_disagreement_events": disagreements,
            "choice_cross_table": dict(cross), "resource_gate_pass": gate_pass,
            "stop_reason": None if gate_pass else "zero scored events or all scored events have identical SELF/PREFIX/MIX choices",
            "sequence_summaries": summaries, "wall_seconds": time.monotonic() - started,
            "cuda_visible_devices": "1", "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_monitor": monitor.summary(), "source_lock": source,
        }
        json_dump(partial / "summary.json", summary)
        partial.replace(stage)
        print(json.dumps({"run_id": run_id, "events": total_events, "scored": scored_events, "disagreements": disagreements, "gate_pass": gate_pass, "wall_seconds": summary["wall_seconds"]}))
    except Exception:
        json_dump(partial / "failure.json", {"run_id": run_id, "status": "FAILED", "traceback": traceback.format_exc(), "wall_seconds": time.monotonic() - started})
        partial.replace(stage.with_name(stage.name + ".failed"))
        raise


def command_dev(run_id: str) -> None:
    require_gpu1()
    enum_path = RUN_ROOT / "attempts" / "s15_b_enumeration_v1" / "summary.json"
    if not enum_path.exists() or not json.loads(enum_path.read_text())["resource_gate_pass"]:
        raise RuntimeError("Stage B resource gate did not authorize dev8")
    assignment, threshold = parent_config()
    stage = RUN_ROOT / "attempts" / run_id
    partial = stage.with_name(stage.name + ".partial")
    if stage.exists() or partial.exists() or stage.with_name(stage.name + ".failed").exists():
        raise FileExistsError(stage)
    partial.mkdir(parents=True)
    started = time.monotonic()
    try:
        source = source_lock()
        model, _ = build_model()
        torch.cuda.reset_peak_memory_stats()
        summaries = []
        with GpuMonitor(PHYSICAL_GPU) as monitor:
            for condition in ("NATIVE", "SELF", "PREFIX", "MIX"):
                for sequence in split_sequences("dev8"):
                    if condition == "NATIVE":
                        value = native_sequence(model, "dev8", sequence, assignment, threshold, partial / "trackers" / condition / f"{sequence}.txt")
                        value.update({"condition": condition, "counters": None, "trigger_rejections": None})
                    else:
                        value = branch_sequence(
                            model, "dev8", sequence, condition, assignment, threshold,
                            partial / "trackers" / condition / f"{sequence}.txt",
                            partial / "events" / condition / f"{sequence}.jsonl",
                        )
                    summaries.append(value)
        summary = {
            "run_id": run_id, "status": "COMPLETED", "stage": "C_dev8_tracking", "optimizer_steps": 0,
            "parent": {"assignment": assignment, "id_thresh": threshold}, "conditions": ["NATIVE", "SELF", "PREFIX", "MIX"],
            "expected_sequences_per_condition": 8, "expected_frames_per_condition": 7565,
            "sequence_summaries": summaries, "wall_seconds": time.monotonic() - started,
            "cuda_visible_devices": "1", "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
            "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_monitor": monitor.summary(), "source_lock": source,
        }
        json_dump(partial / "tracking_summary.json", summary)
        partial.replace(stage)
        print(json.dumps({"run_id": run_id, "runs": len(summaries), "wall_seconds": summary["wall_seconds"]}))
    except Exception:
        json_dump(partial / "failure.json", {"run_id": run_id, "status": "FAILED", "traceback": traceback.format_exc(), "wall_seconds": time.monotonic() - started})
        partial.replace(stage.with_name(stage.name + ".failed"))
        raise


def command_timing(run_id: str) -> None:
    require_gpu1()
    stage = RUN_ROOT / "attempts" / run_id
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    assignment, threshold = parent_config()
    model, config = build_model()
    info = sequence_info("dancetrack0027")
    image_paths = sorted((DATA_ROOT / "dancetrack0027" / "img1").glob("*.jpg"))[:200]
    records = []
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with GpuMonitor(PHYSICAL_GPU) as monitor:
        for condition in ("NATIVE", "SELF", "PREFIX", "MIX"):
            for repetition in range(4):
                tracker = make_tracker(model, info, assignment, threshold)
                runner = S15BranchTracker(tracker, "dancetrack0027", condition, seed=13, horizon=6)
                dataset = SeqDataset(info, [str(x) for x in image_paths], 800, int(config["INFERENCE_MAX_LONGER"]), 0, torch.float32)
                loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=lambda x: x[0])
                detector_seconds = 0.0
                tracker_seconds = 0.0
                torch.cuda.synchronize()
                wall_start = time.perf_counter()
                for image, _ in loader:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    frame = activated_frame(model, image, info, float(config["DET_THRESH"]), int(config["AREA_THRESH"]))
                    torch.cuda.synchronize()
                    detector_seconds += time.perf_counter() - t0
                    frame = tensors_to_device({k: v for k, v in frame.items() if torch.is_tensor(v)}, torch.device("cuda:0"))
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    runner.step(frame)
                    torch.cuda.synchronize()
                    tracker_seconds += time.perf_counter() - t1
                runner.finish_sequence()
                torch.cuda.synchronize()
                wall_seconds = time.perf_counter() - wall_start
                records.append({
                    "condition": condition, "repetition": repetition,
                    "role": "warmup" if repetition == 0 else "measured",
                    "frames": 200, "wall_seconds": wall_seconds,
                    "detector_seconds": detector_seconds, "association_seconds": tracker_seconds,
                    "events": len(runner.events), "b_commits": runner.counters["b_commits"],
                })
    medians = {}
    for condition in ("NATIVE", "SELF", "PREFIX", "MIX"):
        values = [row for row in records if row["condition"] == condition and row["role"] == "measured"]
        medians[condition] = {
            key: float(np.median([row[key] for row in values]))
            for key in ("wall_seconds", "detector_seconds", "association_seconds")
        }
    ratio = medians["MIX"]["wall_seconds"] / medians["NATIVE"]["wall_seconds"]
    summary = {
        "run_id": run_id, "status": "COMPLETED", "scope": "dancetrack0027_frames_1_200",
        "warmup_repetitions": 1, "measured_repetitions": 3, "synchronization": "torch.cuda.synchronize around each measured component",
        "records": records, "medians": medians, "mix_to_native_end_to_end_ratio": ratio,
        "timing_gate_pass": ratio <= 1.5, "wall_seconds_total": time.monotonic() - started,
        "cuda_visible_devices": "1", "physical_gpu": 1, "logical_mapping": "cuda:0 -> physical GPU 1",
        "gpu_uuid": GPU_UUID, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "gpu_monitor": monitor.summary(),
    }
    json_dump(stage / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "medians": medians, "mix_to_native_ratio": ratio, "gate_pass": ratio <= 1.5}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache")
    cache.add_argument("--scope", choices=("smoke", "train32", "dev8"), required=True)
    engineering = sub.add_parser("engineering")
    engineering.add_argument("--run-id", default="s15_a_engineering_v1")
    synthetic = sub.add_parser("synthetic")
    synthetic.add_argument("--run-id", default="s15_a_synthetic_v1")
    calibration = sub.add_parser("calibrate")
    calibration.add_argument("--run-id", default="s15_b_calibration_v1")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--stage", choices=("calibration", "dev"), required=True)
    evaluate.add_argument("--run-id", required=True)
    enumeration = sub.add_parser("enumerate")
    enumeration.add_argument("--run-id", default="s15_b_enumeration_v1")
    dev = sub.add_parser("dev")
    dev.add_argument("--run-id", default="s15_c_dev_v1")
    timing = sub.add_parser("timing")
    timing.add_argument("--run-id", default="s15_c_timing_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "cache":
        command_cache(args.scope)
    elif args.command == "engineering":
        command_engineering(args.run_id)
    elif args.command == "synthetic":
        command_synthetic(args.run_id)
    elif args.command == "calibrate":
        command_calibrate(args.run_id)
    elif args.command == "evaluate":
        command_evaluate(args.stage, args.run_id)
    elif args.command == "enumerate":
        command_enumerate(args.run_id)
    elif args.command == "dev":
        command_dev(args.run_id)
    elif args.command == "timing":
        command_timing(args.run_id)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()

