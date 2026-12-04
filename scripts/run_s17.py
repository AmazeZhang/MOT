#!/usr/bin/env python3
"""Execute the frozen S17 detector-only recipe and record its training evidence."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import yaml

from run_s16_stage_a import (
    COCO_WEIGHT, DATA_ROOT, GPU_UUID_VISIBILITY, MOTIP_ROOT, PHYSICAL_GPUS, ROOT,
    SPLIT_PATH, git_output, json_dump, now, sequence_inventory, sha256_file,
)


PROTOCOL = ROOT / "manifests/protocols/s17_clean_detr_foundation_20261203.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN_ROOT = DATA_ROOT.parents[1] / "runs" / SPEC["protocol_id"]
ENV = Path(SPEC["upstream"]["env_expected"])
SOURCE_CONFIG = MOTIP_ROOT / SPEC["upstream"]["upstream_pretrain_config"]
WORLD = SPEC["gpu_safety"]["world_size"]
GIB = 2**30
SMOKE, PROBE, TRAIN = "s17_a_smoke10_v2", "s17_a_probe100_v1", "s17_b_train32_v1"


def read(path):
    return json.loads(path.read_text())


def check_storage():
    disk = shutil.disk_usage(RUN_ROOT.parent)
    quota = SPEC["budgets"]["extra_storage_gib_max"] * GIB
    reserve = SPEC["budgets"]["minimum_remaining_free_gib"] * GIB
    size = sum(p.stat().st_size for p in RUN_ROOT.rglob("*") if p.is_file())
    if disk.free < reserve or size > quota:
        raise RuntimeError(f"storage gate failed: bytes used={size}, free={disk.free}")
    return {"used_bytes": size, "free_bytes": disk.free}


def upstream_config():
    config = yaml.safe_load(SOURCE_CONFIG.read_text())
    parent_path = MOTIP_ROOT / config["SUPER_CONFIG_PATH"]
    base = yaml.safe_load(parent_path.read_text())
    if base["SUPER_CONFIG_PATH"] is not None:
        raise RuntimeError("unexpected MOTIP configuration inheritance")
    return (base | config), parent_path


def audit():
    upstream = SPEC["upstream"]
    if git_output(MOTIP_ROOT, "rev-parse", "HEAD") != upstream["motip_commit"]:
        raise RuntimeError("MOTIP revision mismatch")
    if git_output(MOTIP_ROOT, "status", "--porcelain", "-uno"):
        raise RuntimeError("tracked MOTIP sources changed")
    if COCO_WEIGHT != Path(upstream["init_ckpt_expected"]) or sha256_file(COCO_WEIGHT) != upstream["init_ckpt_sha256"]:
        raise RuntimeError("COCO initialization SHA-256 mismatch")
    if sha256_file(SPLIT_PATH) != SPEC["data"]["split_sha256"]:
        raise RuntimeError("split SHA-256 mismatch")
    config, parent = upstream_config()
    fields = {
        "ONLY_DETR": True, "SAMPLE_LENGTHS": [1], "BATCH_SIZE": 2,
        "ACCUMULATE_STEPS": 1, "LR_WARMUP_EPOCHS": 0, "DETR_NUM_TRAIN_FRAMES": 100,
        "DETR_PRETRAIN": "./pretrains/r50_deformable_detr_coco.pth",
    }
    if any(config[key] != expected for key, expected in fields.items()):
        raise RuntimeError("unexpected upstream DETR pretraining recipe")
    if SPEC["gpu_safety"]["six_gpu_visibility"] != GPU_UUID_VISIBILITY or SPEC["gpu_safety"]["physical_gpu_allowed"] != PHYSICAL_GPUS:
        raise RuntimeError("frozen GPU allowlist differs from the local guard")
    split_manifest = yaml.safe_load(SPLIT_PATH.read_text())
    inventories = {}
    for local_name, split, prefix in (("train", "motion_train", "train"), ("dev8", "motion_dev", "eval")):
        item = sequence_inventory(local_name)
        if (item["sequences"] != sorted(split_manifest[split]["sequences"])
                or item["sequence_count"] != SPEC["data"][prefix + "_sequences"]
                or item["frame_count"] != SPEC["data"][prefix + "_frames"]):
            raise RuntimeError(f"{split} differs from the frozen inventory")
        inventories[split] = item
    base_paths = set(inventories["motion_train"]["resolved_paths"].values())
    dev_paths = set(inventories["motion_dev"]["resolved_paths"].values())
    if base_paths & dev_paths or set(inventories["motion_train"]["sequences"]) & set(inventories["motion_dev"]["sequences"]):
        raise RuntimeError("train32 and dev8 overlap")
    files = (SOURCE_CONFIG, parent, MOTIP_ROOT / "train.py", MOTIP_ROOT / "data/naive_sampler.py",
             MOTIP_ROOT / "models/motip/__init__.py", MOTIP_ROOT / "data/seq_dataset.py", MOTIP_ROOT / "models/misc.py")
    evidence = {
        "status": "PASS", "checked_at": now(), "project_commit": git_output(ROOT, "rev-parse", "HEAD"),
        "protocol_sha256": sha256_file(PROTOCOL), "upstream_commit": upstream["motip_commit"],
        "upstream_source_hashes": {str(path.relative_to(MOTIP_ROOT)): sha256_file(path) for path in files},
        "training_entry": "train.train_one_epoch(..., only_detr=True); no train_engine validation",
        "coco": {"path": str(COCO_WEIGHT), "sha256": upstream["init_ckpt_sha256"], "classifier_index": 1},
        "split": str(SPLIT_PATH.relative_to(ROOT)), "split_sha256": SPEC["data"]["split_sha256"],
        "inventories": inventories, "train_dev_sequence_name_overlap": [], "train_dev_resolved_path_overlap": [],
        "upstream_config": config, "storage": check_storage(),
    }
    json_dump(RUN_ROOT / "source_audit.json", evidence)
    return evidence


def resolved_config(stage, epochs, source=None):
    upstream, _ = upstream_config()
    config = dict(upstream)
    native_epochs = upstream["EPOCHS"]
    config.update(
        SUPER_CONFIG_PATH=None, DATA_ROOT=str(DATA_ROOT), DATASETS=["DanceTrack"], DATASET_SPLITS=["train"],
        SEED=SPEC["training_and_schedule_policy"]["seed"], DETR_PRETRAIN=str(COCO_WEIGHT),
        EPOCHS=epochs, SCHEDULER_MILESTONES=[round(n * epochs / native_epochs) for n in upstream["SCHEDULER_MILESTONES"]],
        INFERENCE_DATASET=None, INFERENCE_SPLIT=None, RESUME_MODEL=None,
        USE_WANDB=False, EXP_NAME=stage.name, OUTPUTS_DIR=str(stage),
    )
    if source is not None and upstream != source["upstream_config"]:
        raise RuntimeError("upstream config changed after source audit")
    return config


def train_command(run_id, epochs, steps=0):
    return [str(ENV / "bin/accelerate"), "launch", "--multi_gpu", "--num_processes", str(WORLD),
            "--num_machines", "1", "--main_process_port", "29617", "--mixed_precision", "no",
            "--num_cpu_threads_per_process", "2", str(ROOT / "scripts/run_s17.py"), "train", run_id,
            "--epochs", str(epochs), "--steps", str(steps)]


class RankRecorder:
    def __init__(self, accelerator, handle):
        self.accelerator = accelerator
        self.handle = handle
        self.backward = accelerator.backward
        self.clip = accelerator.clip_grad_norm_
        accelerator.backward = self.check_loss
        accelerator.clip_grad_norm_ = self.check_grad
        self.step = 0
        self.epoch = 0
        self.started = time.monotonic()
        self.loss = None
        self.norm = None

    def check_finite(self, value, label):
        finite = torch.isfinite(value.detach()).all().to(self.accelerator.device, dtype=torch.int32)
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not finite.item():
            raise RuntimeError(f"nonfinite {label} at epoch {self.epoch}, step {self.step + 1}")

    def check_loss(self, loss, **kwargs):
        self.check_finite(loss, "loss")
        self.loss = loss.detach()
        return self.backward(loss, **kwargs)

    def check_grad(self, params, *args, **kwargs):
        norm = self.clip(params, *args, **kwargs)
        self.check_finite(norm, "gradient norm")
        if self.norm is None:
            self.norm = norm.detach()
        return norm

    def before_step(self, optimizer, *_):
        if self.loss is None or self.norm is None:
            raise RuntimeError("optimizer update without validated loss and gradient")
        self.step += 1
        self.handle.write(json.dumps({
            "rank": self.accelerator.process_index, "epoch": self.epoch, "step": self.step,
            "loss": float(self.loss), "detr_grad_norm": float(self.norm),
            "lr": optimizer.param_groups[0]["lr"], "seconds": time.monotonic() - self.started,
        }, allow_nan=False) + "\n")
        self.loss = self.norm = None


class QuietLogger:
    def metrics(self, **_):
        pass


def sample_identity(infos, allowed):
    seen = set()
    digest = hashlib.sha256()
    for row in infos:
        if (row["dataset"] != "DanceTrack" or row["split"] != "train"
                or row["sequence"] not in allowed or len(row["frame_idxs"]) != 1):
            raise RuntimeError("unexpected training sample scope")
        frame = row["frame_idxs"][0]
        key = row["sequence"], frame
        if key in seen:
            raise RuntimeError("upstream sampler repeated a frame before DDP padding")
        seen.add(key)
        digest.update(f"{key[0]}:{key[1]}\n".encode())
    return digest.hexdigest()


def train(args):
    from accelerate import Accelerator
    from data import build_dataset
    from data.naive_sampler import NaiveSampler
    from data.util import collate_fn
    from models.misc import load_detr_pretrain
    from models.motip import build
    from models.motip.id_criterion import build as build_id_criterion
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import MultiStepLR
    from torch.utils.data import DataLoader
    from utils.misc import set_seed
    import train as upstream

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID_VISIBILITY or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("use the guarded fixed UUID launcher")
    attempt = RUN_ROOT / "attempts" / args.run_id
    expected_steps = {SMOKE: 10, PROBE: 100, TRAIN: 0}
    if args.run_id not in expected_steps or args.steps != expected_steps[args.run_id]:
        raise RuntimeError("run ID and step limit do not match S17 schedule")
    accelerator = Accelerator(mixed_precision="no")
    if accelerator.num_processes != WORLD or torch.cuda.device_count() != WORLD:
        raise RuntimeError("expected six visible CUDA devices and six ranks")
    source = read(RUN_ROOT / "source_audit.json")
    config = resolved_config(attempt, args.epochs, source)
    if args.steps == 0:
        lock = read(RUN_ROOT / "runtime_lock.json")
        if lock["status"] != "PASS" or config != lock["resolved_training_config"]:
            raise RuntimeError("Stage B configuration differs from runtime lock")
    if accelerator.is_main_process:
        check_storage()
        attempt.mkdir(parents=True)
        json_dump(attempt / "config.json", config)
    accelerator.wait_for_everyone()
    torch.multiprocessing.set_sharing_strategy("file_system")
    set_seed(config["SEED"])
    dataset = build_dataset(config)
    sampler = NaiveSampler(dataset, config["SAMPLE_STEPS"], config["SAMPLE_LENGTHS"],
                           config["SAMPLE_INTERVALS"], config["LENGTH_PER_ITERATION"])
    sampler.prepare_for_epoch(0)
    loader = DataLoader(
        dataset, sampler=sampler, batch_size=config["BATCH_SIZE"], collate_fn=collate_fn,
        pin_memory=True, num_workers=config["NUM_WORKERS"], prefetch_factor=config["PREFETCH_FACTOR"],
    )
    model, criterion = build(config=config)
    load_detr_pretrain(model, str(COCO_WEIGHT), config["NUM_CLASSES"])
    if model.trajectory_modeling is not None or model.id_decoder is not None:
        raise RuntimeError("association heads present in detector-only training")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    id_criterion = build_id_criterion(config)
    optimizer = AdamW(upstream.get_param_groups(model, config), config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = MultiStepLR(optimizer, config["SCHEDULER_MILESTONES"], config["SCHEDULER_GAMMA"])
    allowed = set(source["inventories"]["motion_train"]["sequences"])
    loader, model, optimizer_wrapped = accelerator.prepare(loader, model, optimizer)
    states = {"start_epoch": 0, "global_step": 0}
    rows = []
    with (attempt / f"rank{accelerator.process_index}.jsonl").open("x", buffering=1) as out:
        recorder = RankRecorder(accelerator, out)
        optimizer.register_step_pre_hook(recorder.before_step)
        for epoch in range(1 if args.steps else args.epochs):
            recorder.epoch = epoch + 1
            sampler.prepare_for_epoch(epoch)
            full_steps = len(loader)
            legal_frames = len(sampler)
            if not args.steps and (full_steps != lock["steps_per_epoch"] or legal_frames != lock["legal_frames_per_epoch"]):
                raise RuntimeError("actual training exposure differs from runtime lock")
            if args.steps:
                sampler.sample_infos = sampler.sample_infos[:args.steps * WORLD * config["BATCH_SIZE"]]
            sample_sha = sample_identity(sampler.sample_infos, allowed)
            torch.cuda.reset_peak_memory_stats()
            accelerator.wait_for_everyone()
            started = time.monotonic()
            upstream.train_one_epoch(
                accelerator=accelerator, logger=QuietLogger(), states=states, epoch=epoch, dataloader=loader,
                model=model, detr_criterion=criterion, id_criterion=id_criterion, optimizer=optimizer_wrapped,
                only_detr=True, lr_warmup_epochs=config["LR_WARMUP_EPOCHS"], lr_warmup_tgt_lr=config["LR"],
                detr_num_train_frames=config["DETR_NUM_TRAIN_FRAMES"],
                detr_num_checkpoint_frames=config["DETR_NUM_CHECKPOINT_FRAMES"],
                detr_criterion_batch_len=config["DETR_CRITERION_BATCH_LEN"],
                use_decoder_checkpoint=config["USE_DECODER_CHECKPOINT"], accumulate_steps=config["ACCUMULATE_STEPS"],
                separate_clip_norm=config["SEPARATE_CLIP_NORM"], max_clip_norm=config["MAX_CLIP_NORM"],
                use_accelerate_clip_norm=config["USE_ACCELERATE_CLIP_NORM"],
            )
            torch.cuda.synchronize()
            resource = torch.tensor([[time.monotonic() - started, torch.cuda.max_memory_allocated()/2**20]],
                                    device=accelerator.device, dtype=torch.float64)
            gathered = accelerator.gather(resource).cpu().tolist()
            row = {
                "epoch": epoch + 1, "steps": recorder.step, "full_steps_per_epoch": full_steps,
                "legal_frames_per_epoch": legal_frames, "sample_sha256": sample_sha,
                "lr_groups": [group["lr"] for group in optimizer.param_groups],
                "seconds_by_rank": [item[0] for item in gathered],
                "peak_allocated_mib_by_rank": [item[1] for item in gathered],
            }
            if recorder.step != (args.steps or (epoch + 1) * full_steps):
                raise RuntimeError("optimizer step count mismatch")
            scheduler.step()
            if accelerator.is_main_process:
                if not args.steps and ((epoch + 1) % config["SAVE_CHECKPOINT_PER_EPOCH"] == 0 or epoch + 1 == args.epochs):
                    path = attempt / f"epoch{epoch+1}.pth"
                    temp = path.with_suffix(".partial")
                    state = {key: value.detach().cpu() for key, value in accelerator.unwrap_model(model).detr.state_dict().items()}
                    torch.save({"model": state, "states": states, "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict()}, temp)
                    temp.rename(path)
                    row["checkpoint"] = str(path)
                    row["checkpoint_sha256"] = sha256_file(path)
                    if epoch + 1 == args.epochs:
                        saved = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)["model"]
                        equal = all(torch.equal(tensor, saved[key]) for key, tensor in state.items())
                        if not equal or state.keys() != saved.keys():
                            raise RuntimeError("final detector checkpoint differs from its in-memory CPU copy")
                        row["reload_max_abs_diff"] = 0
                check_storage()
                json_dump(attempt / f"epoch{epoch+1}.json", row)
                print(json.dumps(row), flush=True)
            rows.append(row)
            accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        json_dump(attempt / "summary.json", {
            "status": "COMPLETED", "rank_steps": recorder.step, "trainable_params": trainable,
            "epochs": rows, "probe_steps": args.steps, "finished_at": now(),
        })


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("audit")
    worker = modes.add_parser("train")
    worker.add_argument("run_id")
    worker.add_argument("--epochs", type=int, required=True)
    worker.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "audit":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Stage A audit must run with CUDA hidden")
        audit()
    else:
        train(args)


if __name__ == "__main__":
    main()
