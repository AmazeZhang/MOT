#!/usr/bin/env python3
"""S16 Stage A source/data audit and quarantined six-GPU probes."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
MOTIP_ROOT = Path("/media/imc/data/mot-data/third_party/MOTIP")
DATA_ROOT = Path("/media/imc/data/mot-data/datasets/s16_motip_clean")
RAW_DANCE_ROOT = Path("/media/imc/data/mot-data/datasets/dancetrack")
RUN_ROOT = Path("/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201")
CONFIG_PATH = MOTIP_ROOT / "configs/r50_deformable_detr_motip_dancetrack.yaml"
COCO_WEIGHT = Path("/media/imc/data/mot-data/weights/motip/r50_deformable_detr_coco.pth")
OFFICIAL_WEIGHT = Path("/media/imc/data/mot-data/weights/motip/r50_deformable_detr_motip_dancetrack.pth")
SPLIT_PATH = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
PROTOCOL_PATH = ROOT / "manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261202_v2.yaml"
EXPECTED_MOTIP_COMMIT = "ffc0e905ac196a603027eca8d18fb0dff48c8bcc"
EXPECTED_OFFICIAL_SHA = "c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800"
EXPECTED_COCO_SHA = "64865b1d03d5f421eb12d243917e72c003467b630434c0ae79d256309f2dba98"
PHYSICAL_GPUS = [1, 2, 3, 4, 6, 7]
FORBIDDEN_PHYSICAL_GPUS = [0, 5]
GPU_EXECUTION_PAUSED = False
GPU_APPROVAL_AT = "2026-12-02T17:40:47+08:00"
GPU_UUIDS = {
    1: "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e",
    2: "GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d",
    3: "GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b",
    4: "GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05",
    6: "GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d",
    7: "GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c",
}
GPU_PCI_BUS_IDS = {
    1: "0000:35:00.0",
    2: "0000:36:00.0",
    3: "0000:37:00.0",
    4: "0000:9b:00.0",
    6: "0000:9d:00.0",
    7: "0000:9e:00.0",
}
GPU_UUID_VISIBILITY = ",".join(GPU_UUIDS[index] for index in PHYSICAL_GPUS)
QUARANTINED_GPU5 = {
    "physical_index": 5,
    "uuid": "GPU-b3f1c540-db26-201e-9276-d21c2f84301c",
    "pci_bus_id": "0000:9c:00.0",
}
KERNEL_GPU_ERROR_RE = re.compile(
    r"NVRM: Xid|GPU has fallen off the bus|pciehp:.*(?:Link Down|Card not present)|"
    r"nvidia-modeset:.*ERROR|Node Reboot Required",
    re.IGNORECASE,
)

sys.path.insert(0, str(MOTIP_ROOT))
sys.path.insert(0, str(MOTIP_ROOT / "models" / "ops"))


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


def sequence_inventory(split: str) -> dict[str, Any]:
    directory = DATA_ROOT / "DanceTrack" / split
    names = sorted(path.name for path in directory.iterdir() if path.is_dir())
    frames = 0
    resolved = {}
    for name in names:
        parser = configparser.ConfigParser()
        parser.read(directory / name / "seqinfo.ini")
        frames += parser["Sequence"].getint("seqLength")
        resolved[name] = str((directory / name).resolve())
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    return {"sequences": names, "sequence_count": len(names), "frame_count": frames, "name_list_sha256": digest, "resolved_paths": resolved}


def git_output(directory: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(directory), *args], check=True, capture_output=True, text=True).stdout.strip()


def proc_gpu_inventory() -> list[dict[str, Any]]:
    """Read the driver's static PCI/minor/UUID map without opening CUDA devices."""
    rows = []
    for info_path in sorted(Path("/proc/driver/nvidia/gpus").glob("*/information")):
        values = {}
        for line in info_path.read_text().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                values[key.strip()] = value.strip()
        rows.append({
            "index": int(values["Device Minor"]),
            "uuid": values["GPU UUID"],
            "name": values["Model"],
            "pci_bus_id": values["Bus Location"].lower(),
        })
    return sorted(rows, key=lambda row: row["index"])


def nvidia_inventory_allowed_only() -> list[dict[str, Any]]:
    """Query only allowlisted UUIDs; never enumerate or select physical GPU 5."""
    rows = []
    for physical_index in PHYSICAL_GPUS:
        uuid = GPU_UUIDS[physical_index]
        output = subprocess.run(
            [
                "nvidia-smi", "-i", uuid,
                "--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        idx, actual_uuid, pci, name, total, used, util, temperature, power = [item.strip() for item in output.split(",")]
        rows.append({
            "index": int(idx), "uuid": actual_uuid, "pci_bus_id": pci.lower().replace("00000000:", "0000:"), "name": name,
            "memory_total_mib": int(total), "memory_used_mib": int(used), "utilization_percent": int(util),
            "temperature_c": int(temperature), "power_w": float(power),
        })
    return rows


def allowed_compute_apps() -> list[dict[str, Any]]:
    rows = []
    for physical_index in PHYSICAL_GPUS:
        uuid = GPU_UUIDS[physical_index]
        output = subprocess.run(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        for line in output.splitlines():
            gpu_uuid, pid, process_name, used_memory = [item.strip() for item in line.split(",", 3)]
            rows.append({"gpu_uuid": gpu_uuid, "pid": int(pid), "process_name": process_name, "used_memory_mib": used_memory})
    return rows


def kernel_gpu_errors(since_epoch: float | None = None) -> list[str]:
    command = ["journalctl", "-k", "-b", "--no-pager"]
    if since_epoch is not None:
        command.extend(["--since", f"@{since_epoch:.3f}"])
    output = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout
    return [line for line in output.splitlines() if KERNEL_GPU_ERROR_RE.search(line)]


def validate_gpu_mapping_and_idle() -> dict[str, Any]:
    proc_rows = proc_gpu_inventory()
    by_index = {row["index"]: row for row in proc_rows}
    expected_indexes = set(PHYSICAL_GPUS + FORBIDDEN_PHYSICAL_GPUS)
    if not expected_indexes.issubset(by_index):
        raise RuntimeError(f"GPU minors missing from /proc inventory: have={sorted(by_index)}")
    for physical_index in PHYSICAL_GPUS:
        row = by_index[physical_index]
        if row["uuid"] != GPU_UUIDS[physical_index] or row["pci_bus_id"] != GPU_PCI_BUS_IDS[physical_index]:
            raise RuntimeError(f"physical GPU {physical_index} mapping changed: {row}")
    gpu5 = by_index[5]
    if gpu5["uuid"] != QUARANTINED_GPU5["uuid"] or gpu5["pci_bus_id"] != QUARANTINED_GPU5["pci_bus_id"]:
        raise RuntimeError(f"quarantined physical GPU5 mapping changed: {gpu5}")

    allowed = nvidia_inventory_allowed_only()
    if [row["index"] for row in allowed] != PHYSICAL_GPUS:
        raise RuntimeError(f"nvidia-smi physical index mapping changed: {allowed}")
    for row in allowed:
        physical_index = row["index"]
        if row["uuid"] != GPU_UUIDS[physical_index] or row["pci_bus_id"] != GPU_PCI_BUS_IDS[physical_index]:
            raise RuntimeError(f"targeted nvidia-smi mapping changed: {row}")
    apps = allowed_compute_apps()
    if apps:
        raise RuntimeError(f"an allowlisted GPU has compute processes: {apps}")
    if any(row["memory_used_mib"] > 256 or row["utilization_percent"] != 0 for row in allowed):
        raise RuntimeError(f"an allowlisted GPU is occupied: {allowed}")
    return {"proc_inventory": proc_rows, "allowed_gpu_status": allowed, "compute_apps": apps}


def command_preflight(run_id: str, selected_physical_gpus: list[int], run_root: Path = RUN_ROOT) -> None:
    preflight_path = run_root / "preflights" / f"{run_id}.before.json"
    if preflight_path.exists():
        raise FileExistsError(preflight_path)
    if not selected_physical_gpus or any(index not in PHYSICAL_GPUS for index in selected_physical_gpus):
        raise RuntimeError(f"GPU selection must be a non-empty ordered subset of {PHYSICAL_GPUS}: {selected_physical_gpus}")
    if len(set(selected_physical_gpus)) != len(selected_physical_gpus):
        raise RuntimeError(f"GPU selection contains duplicates: {selected_physical_gpus}")
    prior_errors = kernel_gpu_errors()
    if prior_errors:
        raise RuntimeError(f"current boot already contains GPU hardware errors: {prior_errors[-20:]}")
    mapping = validate_gpu_mapping_and_idle()
    baseline_epoch = time.time()
    payload = {
        "run_id": run_id,
        "phase": "before",
        "status": "PASS",
        "checked_at": now(),
        "kernel_baseline_epoch": baseline_epoch,
        "cuda_visible_devices_planned": ",".join(GPU_UUIDS[index] for index in selected_physical_gpus),
        "physical_gpus": selected_physical_gpus,
        "logical_to_physical": {str(i): physical for i, physical in enumerate(selected_physical_gpus)},
        "uuid_mapping": GPU_UUIDS,
        "pci_mapping": GPU_PCI_BUS_IDS,
        "forbidden_physical_gpus": FORBIDDEN_PHYSICAL_GPUS,
        "quarantined_gpu5": QUARANTINED_GPU5,
        "mapping_and_idle_evidence": mapping,
        "kernel_gpu_errors_before": prior_errors,
    }
    json_dump(preflight_path, payload)
    print(json.dumps({"run_id": run_id, "status": "PASS", "preflight": str(preflight_path), "physical_gpus": selected_physical_gpus}))


def command_postflight(run_id: str, run_root: Path = RUN_ROOT) -> None:
    preflight_path = run_root / "preflights" / f"{run_id}.before.json"
    postflight_path = run_root / "preflights" / f"{run_id}.after.json"
    if not preflight_path.exists():
        raise FileNotFoundError(preflight_path)
    if postflight_path.exists():
        raise FileExistsError(postflight_path)
    before = json.loads(preflight_path.read_text())
    errors = kernel_gpu_errors(float(before["kernel_baseline_epoch"]))
    mapping = None if errors else validate_gpu_mapping_and_idle()
    status = "PASS" if not errors else "FAIL_NEW_KERNEL_GPU_ERRORS"
    payload = {
        "run_id": run_id,
        "phase": "after",
        "status": status,
        "checked_at": now(),
        "kernel_since_epoch": before["kernel_baseline_epoch"],
        "new_kernel_gpu_errors": errors,
        "mapping_and_idle_evidence": mapping,
    }
    json_dump(postflight_path, payload)
    print(json.dumps({"run_id": run_id, "status": status, "postflight": str(postflight_path), "new_kernel_gpu_errors": len(errors)}))
    if errors:
        raise RuntimeError(f"new GPU hardware errors after {run_id}: {errors[-20:]}")


def command_audit() -> None:
    attempt = RUN_ROOT / "attempts/s16_a_source_audit_v1"
    if attempt.exists():
        raise FileExistsError(attempt)
    motip_commit = git_output(MOTIP_ROOT, "rev-parse", "HEAD")
    if motip_commit != EXPECTED_MOTIP_COMMIT:
        raise RuntimeError(f"MOTIP commit mismatch: {motip_commit}")
    official_sha = sha256_file(OFFICIAL_WEIGHT)
    coco_sha = sha256_file(COCO_WEIGHT)
    if official_sha != EXPECTED_OFFICIAL_SHA or coco_sha != EXPECTED_COCO_SHA:
        raise RuntimeError(f"weight mismatch official={official_sha} coco={coco_sha}")

    coco = torch.load(COCO_WEIGHT, map_location="cpu", weights_only=False)
    coco_args = coco.get("args")
    class_shape = list(coco["model"]["class_embed.0.weight"].shape)
    inventories = {name: sequence_inventory(name) for name in ("train", "dev8", "val")}
    expected = {"train": (32, 34231), "dev8": (8, 7565), "val": (25, 25508)}
    for name, (sequences, frames) in expected.items():
        actual = inventories[name]
        if (actual["sequence_count"], actual["frame_count"]) != (sequences, frames):
            raise RuntimeError(f"{name} inventory mismatch: {actual}")

    gpu_preflight = validate_gpu_mapping_and_idle()

    source_audit = {
        "run_id": "s16_a_source_audit_v1",
        "status": "COMPLETED",
        "created_at": now(),
        "motip": {
            "commit": motip_commit,
            "config": str(CONFIG_PATH),
            "config_sha256": sha256_file(CONFIG_PATH),
            "working_tree_note": "Only generated caches and the locally compiled CUDA extension are untracked; upstream tracked source is clean.",
            "official_training_boundary": {
                "config_datasets": ["DanceTrack"],
                "config_splits": ["train"],
                "inference_split": "val",
                "assessment": "Upstream frozen recipe trains target DETR and MOTIP on DanceTrack train and evaluates val; no val exposure is declared.",
                "cryptographic_checkpoint_dataset_attestation": False,
            },
        },
        "weights": {
            "official_dancetrack_motip": {"path": str(OFFICIAL_WEIGHT), "sha256": official_sha, "allowed_scope": "B1 val inference only"},
            "clean_coco_deformable_detr": {
                "path": str(COCO_WEIGHT), "sha256": coco_sha,
                "source": "https://github.com/MCG-NJU/MOTIP/releases/download/v0.1/r50_deformable_detr_coco.pth",
                "checkpoint_dataset_file": getattr(coco_args, "dataset_file", None),
                "checkpoint_coco_path": getattr(coco_args, "coco_path", None),
                "class_embed_shape": class_shape,
                "compatibility": "MOTIP load_detr_pretrain maps COCO person class index 1 into the one-class head.",
                "allowed_scope": "Stage A benchmark and both symmetric Stage C arms",
            },
            "rejected_target_pretrain": {
                "name": "r50_deformable_detr_coco_dancetrack.pth",
                "reason": "Upstream GET_STARTED states this DETR is further pre-trained on the target DanceTrack dataset, so it would expose dev8 and violate Stage C.",
            },
        },
        "data": inventories,
        "data_root": str(DATA_ROOT),
        "raw_data_root": str(RAW_DANCE_ROOT),
        "split_manifest": str(SPLIT_PATH),
        "split_manifest_sha256": sha256_file(SPLIT_PATH),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "gpu_preflight": {
            "inventory": gpu_preflight["proc_inventory"],
            "allowed_gpu_status": gpu_preflight["allowed_gpu_status"],
            "allowed_physical": PHYSICAL_GPUS,
            "forbidden_physical": FORBIDDEN_PHYSICAL_GPUS,
            "uuid_mapping": GPU_UUIDS,
            "pci_mapping": GPU_PCI_BUS_IDS,
            "gpu0_observation": "reserved desktop GPU; never selected by S16 commands",
            "gpu5_observation": "quarantined; never selected or queried through nvidia-smi by S16 commands",
        },
        "trackeval": {"path": str(MOTIP_ROOT / "TrackEval"), "commit": motip_commit, "val_sequence_count": 25, "val_frame_count": 25508},
    }
    json_dump(attempt / "source_audit.json", source_audit)
    print(json.dumps({"run_id": source_audit["run_id"], "data": {k: [v["sequence_count"], v["frame_count"]] for k, v in inventories.items()}, "coco_sha256": coco_sha}))


class NullLogger:
    def metrics(self, **_: Any) -> None:
        return


def command_benchmark(steps: int, run_id: str, freeze_detr: bool) -> None:
    if GPU_EXECUTION_PAUSED:
        raise RuntimeError(
            "S16 GPU execution is paused after the physical GPU5 PCIe/Xid79 incident. "
            "Do not run a CUDA probe until the user explicitly approves the v2 six-GPU protocol "
            "and the bounded smoke implementation is reviewed."
        )
    from accelerate import Accelerator
    from data import build_dataset
    from data.naive_sampler import NaiveSampler
    from data.util import collate_fn
    from models.misc import load_detr_pretrain
    from models.motip import build as build_motip
    from models.motip.id_criterion import build as build_id_criterion
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from train import get_param_groups, train_one_epoch
    from utils.misc import set_seed

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != GPU_UUID_VISIBILITY:
        raise RuntimeError(f"benchmark requires the six allowlisted UUIDs in fixed order, got CUDA_VISIBLE_DEVICES={visible!r}")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("benchmark requires CUDA_DEVICE_ORDER=PCI_BUS_ID")
    accelerator = Accelerator()
    if accelerator.num_processes != 6:
        raise RuntimeError(f"expected 6 processes, got {accelerator.num_processes}")
    set_seed(13)
    stage = RUN_ROOT / "attempts" / run_id
    if accelerator.is_main_process:
        if stage.exists():
            raise FileExistsError(stage)
        stage.mkdir(parents=True)
    accelerator.wait_for_everyone()

    config = yaml.safe_load(CONFIG_PATH.read_text())
    config.update({
        "SEED": 13,
        "DATA_ROOT": str(DATA_ROOT),
        "DATASETS": ["DanceTrack"],
        "DATASET_SPLITS": ["train"],
        "DETR_PRETRAIN": str(COCO_WEIGHT),
        "INFERENCE_DATASET": None,
        "NUM_WORKERS": 2,
        "PREFETCH_FACTOR": 2,
        "USE_WANDB": False,
        "OUTPUTS_DIR": str(stage),
        "EXP_NAME": run_id,
    })
    if freeze_detr:
        config["DETR_NUM_TRAIN_FRAMES"] = 0
    dataset = build_dataset(config=config)
    sampler = NaiveSampler(
        data_source=dataset,
        sample_steps=config["SAMPLE_STEPS"], sample_lengths=config["SAMPLE_LENGTHS"],
        sample_intervals=config["SAMPLE_INTERVALS"], length_per_iteration=config["LENGTH_PER_ITERATION"],
    )
    sampler.prepare_for_epoch(0)
    full_epoch_global_samples = len(sampler.sample_infos)
    needed = steps * accelerator.num_processes
    if full_epoch_global_samples < needed:
        raise RuntimeError(f"not enough samples for {steps} steps/rank: {full_epoch_global_samples}")
    sampler.sample_infos = sampler.sample_infos[:needed]
    dataloader = DataLoader(
        dataset=dataset, sampler=sampler, batch_size=config["BATCH_SIZE"], num_workers=config["NUM_WORKERS"],
        prefetch_factor=config["PREFETCH_FACTOR"], collate_fn=collate_fn, pin_memory=True,
    )
    model, detr_criterion = build_motip(config=config)
    load_detr_pretrain(model=model, pretrain_path=str(COCO_WEIGHT), num_classes=config["NUM_CLASSES"])
    id_criterion = build_id_criterion(config=config)
    if config["DETR_NUM_TRAIN_FRAMES"] == 0:
        for name, parameter in model.named_parameters():
            if "detr" in name:
                parameter.requires_grad = False
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    optimizer = AdamW(get_param_groups(model, config), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    dataloader, model, optimizer = accelerator.prepare(dataloader, model, optimizer)
    if len(dataloader) != steps:
        raise RuntimeError(f"sharded dataloader length {len(dataloader)} != {steps}")

    states = {"start_epoch": 0, "global_step": 0}
    torch.cuda.reset_peak_memory_stats()
    accelerator.wait_for_everyone()
    telemetry: list[dict[str, Any]] = []
    telemetry_stop = threading.Event()

    def collect_telemetry() -> None:
        while not telemetry_stop.is_set():
            try:
                telemetry.append({"observed_at": now(), "gpus": nvidia_inventory_allowed_only()})
            except Exception as exc:  # preserve a telemetry failure without hiding the training outcome
                telemetry.append({"observed_at": now(), "error": repr(exc)})
            telemetry_stop.wait(2.0)

    telemetry_thread = None
    if accelerator.is_main_process:
        telemetry_thread = threading.Thread(target=collect_telemetry, name="s16-allowed-gpu-telemetry", daemon=True)
        telemetry_thread.start()
    started = time.monotonic()
    try:
        train_one_epoch(
            accelerator=accelerator, logger=NullLogger(), states=states, epoch=0, dataloader=dataloader,
            model=model, detr_criterion=detr_criterion, id_criterion=id_criterion, optimizer=optimizer,
            only_detr=config["ONLY_DETR"], lr_warmup_epochs=config["LR_WARMUP_EPOCHS"],
            lr_warmup_tgt_lr=config["LR"], detr_num_train_frames=config["DETR_NUM_TRAIN_FRAMES"],
            detr_num_checkpoint_frames=config["DETR_NUM_CHECKPOINT_FRAMES"],
            detr_criterion_batch_len=config["DETR_CRITERION_BATCH_LEN"],
            use_decoder_checkpoint=config["USE_DECODER_CHECKPOINT"], accumulate_steps=config["ACCUMULATE_STEPS"],
            separate_clip_norm=config["SEPARATE_CLIP_NORM"], max_clip_norm=config["MAX_CLIP_NORM"],
            use_accelerate_clip_norm=config["USE_ACCELERATE_CLIP_NORM"], logging_interval=20,
        )
        torch.cuda.synchronize()
    finally:
        if accelerator.is_main_process:
            telemetry_stop.set()
            assert telemetry_thread is not None
            telemetry_thread.join(timeout=10)
    elapsed = time.monotonic() - started
    local = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 2**20, float(states["global_step"])], device=accelerator.device)
    gathered = accelerator.gather(local[None, :]).detach().cpu().tolist()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        wall = max(row[0] for row in gathered)
        epoch_wall = wall * full_epoch_global_samples / (steps * accelerator.num_processes)
        official_two_arm_wall = epoch_wall * int(config["EPOCHS"]) * 2
        official_two_arm_gpu_hours = official_two_arm_wall * len(PHYSICAL_GPUS) / 3600.0
        if steps < 100:
            locked = {
                "mode": "safety_smoke_only",
                "reason": "A 10-step smoke includes startup and warmup overhead; do not use its linear projection to lock the Stage C recipe.",
                "next_action": "run a fresh 100-step full-finetune probe after a new preflight",
            }
        elif official_two_arm_wall <= 8 * 3600 and official_two_arm_gpu_hours <= 55:
            locked = {
                "mode": "freeze_detr_symmetric" if freeze_detr else "full_finetune",
                "epochs": int(config["EPOCHS"]),
                "detr_num_train_frames": int(config["DETR_NUM_TRAIN_FRAMES"]),
            }
        elif freeze_detr:
            epochs_by_wall = int((8 * 3600) // (2 * epoch_wall))
            epochs_by_gpu_hours = int((55 * 3600) // (2 * epoch_wall * len(PHYSICAL_GPUS)))
            locked_epochs = min(int(config["EPOCHS"]), epochs_by_wall, epochs_by_gpu_hours)
            locked = {
                "mode": "freeze_detr_shorten_epochs_symmetric" if locked_epochs >= 1 else "blocked_budget_even_one_epoch",
                "epochs": locked_epochs,
                "detr_num_train_frames": 0,
                "reason": "Frozen-DETR 10-epoch two-arm projection exceeds 8 wall hours or 55 GPUh; shorten both arms symmetrically.",
            }
        else:
            locked = {"mode": "freeze_detr_symmetric", "epochs": int(config["EPOCHS"]), "detr_num_train_frames": 0, "reason": "official full-finetune projection exceeds 8 wall hours or 55 GPUh; a second frozen-DETR 100-step probe is required before final wall-time lock"}
        summary = {
            "run_id": run_id, "status": "COMPLETED", "created_at": now(),
            "user_gpu_approval_at": GPU_APPROVAL_AT,
            "cuda_visible_devices": visible, "physical_gpus": PHYSICAL_GPUS,
            "logical_mapping": {str(i): PHYSICAL_GPUS[i] for i in range(6)},
            "uuid_mapping": {str(index): GPU_UUIDS[index] for index in PHYSICAL_GPUS},
            "pci_mapping": {str(index): GPU_PCI_BUS_IDS[index] for index in PHYSICAL_GPUS},
            "forbidden_physical_gpus": FORBIDDEN_PHYSICAL_GPUS,
            "gpu0_and_gpu5_excluded": True,
            "world_size": accelerator.num_processes, "steps_per_rank": steps, "global_samples": needed,
            "freeze_detr": freeze_detr,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "sample_length_frames": config["SAMPLE_LENGTHS"][0], "detr_train_frames": config["DETR_NUM_TRAIN_FRAMES"],
            "full_epoch_global_samples": full_epoch_global_samples,
            "rank_measurements": [{"logical_rank": i, "wall_seconds": row[0], "peak_allocated_mib": row[1], "optimizer_steps": int(row[2])} for i, row in enumerate(gathered)],
            "max_wall_seconds": wall, "seconds_per_rank_step": wall / steps,
            "projected_epoch_wall_seconds": epoch_wall,
            "projected_two_arm_official_wall_hours": official_two_arm_wall / 3600.0,
            "projected_two_arm_official_gpu_hours": official_two_arm_gpu_hours,
            "adaptive_decision": locked,
            "projection_note": (
                "Safety-smoke timing only; projection is non-authoritative because fewer than 100 steps were run."
                if steps < 100 else
                "Linear projection from a deterministic 100-step/rank full-finetune probe; excludes setup, checkpoint I/O and evaluation."
            ),
            "clean_coco_weight_sha256": EXPECTED_COCO_SHA,
            "telemetry_samples": telemetry,
        }
        json_dump(stage / "summary.json", summary)
        print(json.dumps({"run_id": summary["run_id"], "wall_seconds": wall, "seconds_per_step": wall / steps, "projected_two_arm_wall_hours": summary["projected_two_arm_official_wall_hours"], "adaptive_decision": locked}))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit")
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--run-id", required=True)
    preflight.add_argument("--physical-gpus", default="1,2,3,4,6,7")
    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument("--steps", type=int, default=100)
    benchmark.add_argument("--run-id", required=True)
    benchmark.add_argument("--freeze-detr", action="store_true")
    postflight = sub.add_parser("postflight")
    postflight.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.command == "audit":
        command_audit()
    elif args.command == "preflight":
        command_preflight(args.run_id, [int(value) for value in args.physical_gpus.split(",")])
    elif args.command == "benchmark":
        command_benchmark(args.steps, args.run_id, args.freeze_detr)
    elif args.command == "postflight":
        command_postflight(args.run_id)


if __name__ == "__main__":
    main()
