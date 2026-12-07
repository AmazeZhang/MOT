#!/usr/bin/env python3
"""Prepare and train the frozen S20 single-class YOLOX-X detector."""

import argparse
import configparser
import csv
import importlib.metadata
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from run_s16_stage_a import (
    GPU_UUIDS, GPU_UUID_VISIBILITY, PHYSICAL_GPUS, RAW_DANCE_ROOT, ROOT,
    SPLIT_PATH, git_output, json_dump, now, sha256_file,
)

PROTOCOL = ROOT / "manifests/protocols/s20_clean_yolox_foundation_20261207.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
UPSTREAM = Path(SPEC["upstream"]["local_checkout_expected_or_verify"])
EXP = UPSTREAM / "exps/example/mot/yolox_dancetrack_val.py"
ENV = Path("/home/imc/anaconda3/envs/mot-det")
RUN = RAW_DANCE_ROOT.parents[1] / "runs" / SPEC["protocol_id"]
WEIGHTS = Path(SPEC["upstream"]["coco_init_expected_storage"])
DATA = RUN / "data" / "dancetrack"
ANNOTATIONS = DATA / "annotations" / "motion_train32.json"
BATCH = 12
SEED = SPEC["training_and_schedule_policy"]["seed"]
INPUT_SIZE = tuple(SPEC["training_and_schedule_policy"]["input_size"])
GIB = 1024**3
CONDITIONS = ("YOLOX_COCO_INIT", "YOLOX_TRAIN32_CLEAN")
EVAL_IDS = ("s20_c_coco_dev8_v1", "s20_c_clean_dev8_v1")


def read(path):
    return json.loads(path.read_text())


def check_storage():
    budget = SPEC["budgets"]
    free = shutil.disk_usage(RUN.parent).free
    used = WEIGHTS.stat().st_size + sum(p.stat().st_size for p in RUN.rglob("*") if p.is_file())
    if free < budget["minimum_remaining_free_gib"] * GIB or used > budget["extra_storage_gib_max"] * GIB:
        raise RuntimeError(f"S20 storage budget exceeded: used={used} free={free}")
    return {"used_bytes": used, "free_bytes": free}


def sequence_inventory(sequences):
    inventory = {}
    for seq in sorted(sequences):
        directory = RAW_DANCE_ROOT / "train" / seq
        parser = configparser.ConfigParser()
        if not parser.read(directory / "seqinfo.ini"):
            raise FileNotFoundError(directory)
        metadata = parser["Sequence"]
        names = sorted((directory / "img1").glob("*.jpg"))
        frames = metadata.getint("seqLength")
        if [int(item.stem) for item in names] != list(range(1, frames + 1)):
            raise RuntimeError(f"non-contiguous image inventory for {seq}")
        inventory[seq] = {
            "path": str(directory.resolve()), "frames": frames,
            "height": metadata.getint("imHeight"), "width": metadata.getint("imWidth"),
            "gt_sha256": sha256_file(directory / "gt/gt.txt"),
            "seqinfo_sha256": sha256_file(directory / "seqinfo.ini"),
        }
    return inventory


def prepare_data(train, dev):
    if train.keys() & dev.keys() or {x["path"] for x in train.values()} & {x["path"] for x in dev.values()}:
        raise RuntimeError("train32/dev8 overlap")
    data = {"images": [], "annotations": [], "videos": [], "categories": [{"id": 1, "name": "person"}]}
    ANNOTATIONS.parent.mkdir(parents=True, exist_ok=True)
    (DATA / "train").mkdir(exist_ok=True)
    for video, (seq, info) in enumerate(train.items(), 1):
        source = Path(info["path"])
        link = DATA / "train" / seq
        if not link.is_symlink():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source:
            raise RuntimeError(f"unexpected train symlink {link}")
        data["videos"].append({"id": video, "file_name": seq})
        offset = len(data["images"])
        n = info["frames"]
        for path in sorted((source / "img1").glob("*.jpg")):
            frame = int(path.stem)
            image_id = offset + frame
            data["images"].append(dict(
                id=image_id, video_id=video, frame_id=frame, file_name=f"{seq}/img1/{path.name}",
                prev_image_id=image_id - 1 if frame > 1 else -1,
                next_image_id=image_id + 1 if frame < n else -1,
                height=info["height"], width=info["width"],
            ))
        with (source / "gt/gt.txt").open() as handle:
            for row in csv.reader(handle):
                frame, track = int(row[0]), int(row[1])
                bbox = [float(v) for v in row[2:6]]
                if not 1 <= frame <= n or int(row[7]) != 1 or min(bbox[2:]) <= 0:
                    raise RuntimeError(f"unexpected DanceTrack annotation in {seq}: {row}")
                data["annotations"].append(dict(
                    id=len(data["annotations"]) + 1, category_id=1, image_id=offset+frame,
                    track_id=track, bbox=bbox, conf=float(row[6]), iscrowd=0, area=bbox[2]*bbox[3],
                ))
    images = data["images"]
    used = {row["file_name"].split("/")[0] for row in images}
    if used != set(train) or used & set(dev) or len(images) != 34231 or len({x["file_name"] for x in images}) != len(images):
        raise RuntimeError("invalid train32 COCO inventory")
    with ANNOTATIONS.open("x") as handle:
        json.dump(data, handle, separators=(",", ":"), allow_nan=False)
    return {"path": str(ANNOTATIONS), "sha256": sha256_file(ANNOTATIONS), "images": len(images),
            "annotations": len(data["annotations"]), "dev8_images": 0}


def experiment():
    sys.path.insert(0, str(UPSTREAM))
    from yolox.exp import get_exp

    return get_exp(str(EXP), None)


def environment():
    packages = {entry.metadata["Name"]: entry.version for entry in importlib.metadata.distributions() if entry.metadata["Name"]}
    return {"python": sys.version, "executable": sys.executable, "torch_cuda": torch.version.cuda,
            "packages": dict(sorted(packages.items()))}


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("run CPU audit with CUDA disabled")
    if git_output(UPSTREAM, "rev-parse", "HEAD") != SPEC["upstream"]["detector_code_commit"] or git_output(UPSTREAM, "status", "--porcelain", "-uno"):
        raise RuntimeError("OC-SORT checkout is not clean and pinned")
    if sha256_file(SPLIT_PATH) != SPEC["data"]["split_sha256"]:
        raise RuntimeError("split manifest changed")
    gpu = SPEC["gpu_safety"]
    if gpu["six_gpu_visibility"] != GPU_UUID_VISIBILITY or gpu["physical_gpu_allowed"] != PHYSICAL_GPUS or gpu["physical_gpu_forbidden"] != [0, 5]:
        raise RuntimeError("GPU guard and protocol differ")
    exp = experiment()
    if (exp.depth, exp.width, exp.num_classes, exp.input_size, exp.test_size, exp.test_conf, exp.nmsthre) != (1.33, 1.25, 1, INPUT_SIZE, INPUT_SIZE, 0.10, 0.70):
        raise RuntimeError("unexpected upstream YOLOX-X recipe")
    split = yaml.safe_load(SPLIT_PATH.read_text())
    train = sequence_inventory(split["motion_train"]["sequences"])
    dev = sequence_inventory(split["motion_dev"]["sequences"])
    if (len(train), sum(x["frames"] for x in train.values()), len(dev), sum(x["frames"] for x in dev.values())) != (32, 34231, 8, 7565):
        raise RuntimeError("frozen data counts differ")
    checksum = sha256_file(WEIGHTS)
    if WEIGHTS.stat().st_size != 793388371 or f"sha256:{checksum}" in SPEC["upstream"]["forbidden_init_ckpts"]:
        raise RuntimeError("incorrect official release asset")
    weights = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["model"]
    model = exp.get_model()
    incompatible = sorted(k for k, v in model.state_dict().items() if k not in weights or weights[k].shape != v.shape)
    expected = sorted(f"head.cls_preds.{i}.{suffix}" for i in range(3) for suffix in ("weight", "bias"))
    if incompatible != expected or any(weights[k].shape[0] != 80 for k in expected):
        raise RuntimeError(f"COCO 80-class shape check failed: {incompatible}")
    files = ("tools/train.py", "tools/convert_dance_to_coco.py", "yolox/core/trainer.py",
             str(EXP.relative_to(UPSTREAM)), "trackers/ocsort_tracker/ocsort.py")
    record = {"status": "PASS", "checked_at": now(), "project_commit": git_output(ROOT, "rev-parse", "HEAD"),
              "protocol_sha256": sha256_file(PROTOCOL), "upstream_commit": SPEC["upstream"]["detector_code_commit"],
              "upstream_files_sha256": {name: sha256_file(UPSTREAM / name) for name in files},
              "environment": environment(), "coco": {"asset_id": 40804888, "asset_bytes": WEIGHTS.stat().st_size,
              "url": SPEC["upstream"]["coco_init_url"], "path": str(WEIGHTS), "sha256": checksum,
              "COCO_classifier_shape": 80, "native_single_class_init_skips": incompatible},
              "train": train, "dev": dev, "train_coco": prepare_data(train, dev),
              "native_schedule": {"epochs": exp.max_epoch, "no_aug_epochs": exp.no_aug_epochs,
                                  "warmup_epochs": exp.warmup_epochs, "basic_lr_per_img": exp.basic_lr_per_img},
              "storage": check_storage()}
    json_dump(RUN / "source_audit.json", record)
    print("S20 source, COCO weights and disjoint train32 manifest verified.", flush=True)


def config(epochs, source):
    native = source["native_schedule"]
    scale = epochs / native["epochs"]
    return {"epochs": epochs, "no_aug_epochs": max(1, round(native["no_aug_epochs"] * scale)),
            "warmup_epochs": max(1, round(native["warmup_epochs"] * scale)),
            "batch": BATCH, "lr": BATCH * native["basic_lr_per_img"], "workers_per_rank": 4,
            "seed": SEED, "precision": "fp32_tf32_matmul_and_cudnn", "input_size": list(INPUT_SIZE),
            "steps_per_epoch": math.ceil((34231 // 6) / (BATCH // 6)), "ema": True}


def require_visibility(indices):
    expected = ",".join(GPU_UUIDS[i] for i in indices)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("incorrect CUDA visibility")
    if torch.cuda.device_count() != len(indices):
        raise RuntimeError("incorrect CUDA device count")


def train(run_id, epochs, short_steps):
    require_visibility(PHYSICAL_GPUS)
    import torch.distributed as dist

    source = read(RUN / "source_audit.json")
    cfg = config(epochs, source)
    if sha256_file(ANNOTATIONS) != source["train_coco"]["sha256"] or sha256_file(WEIGHTS) != source["coco"]["sha256"]:
        raise RuntimeError("training inputs changed")
    if short_steps == 0 and cfg != read(RUN / "runtime_lock.json")["training_config"]:
        raise RuntimeError("training config differs from the runtime lock")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED)
    os.environ["YOLOX_DATADIR"] = str(DATA.parent)
    exp = experiment()
    from yolox.core import Trainer
    from yolox.utils import load_ckpt

    dist.init_process_group("nccl")
    if dist.get_world_size() != 6:
        raise RuntimeError("six ranks are required")
    attempt = RUN / "attempts" / run_id
    if rank == 0:
        attempt.mkdir(parents=True)
    dist.barrier()
    exp.output_dir = str(attempt.parent)
    exp.seed = SEED
    exp.train_ann = ANNOTATIONS.name
    exp.max_epoch = epochs
    exp.no_aug_epochs = cfg["no_aug_epochs"]
    exp.warmup_epochs = cfg["warmup_epochs"]
    exp.data_num_workers = cfg["workers_per_rank"]
    exp.get_evaluator = lambda **kwargs: None
    args = SimpleNamespace(local_rank=rank, experiment_name=run_id, fp16=False, batch_size=BATCH,
                           resume=False, ckpt=str(WEIGHTS), occupy=False, start_epoch=None)

    class Train32Trainer(Trainer):
        def resume_train(self, model):
            state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"]
            self.start_epoch = 0
            return load_ckpt(model, state)

        def before_train(self):
            super().before_train()
            if self.max_iter != cfg["steps_per_epoch"] or not self.use_model_ema:
                raise RuntimeError("unexpected sampler length or EMA setting")

        def before_epoch(self):
            # Preserve the pinned trainer's mosaic/L1 transition without its extra checkpoint or eval.
            if self.epoch + 1 == self.max_epoch - self.exp.no_aug_epochs:
                self.train_loader.close_mosaic()
                self.model.module.head.use_l1 = True

        def after_epoch(self):
            self.ema_model.update_attr(self.model)

        def train_one_iter(self):
            started = time.monotonic()
            inputs, targets = self.prefetcher.next()
            outputs = self.model(inputs.float(), targets.float())
            loss = outputs["total_loss"]
            finite = torch.isfinite(loss.detach()).int()
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise RuntimeError("nonfinite loss on at least one rank")
            self.optimizer.zero_grad()
            loss.backward()
            grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
            norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2)))
            finite = torch.isfinite(norm).int()
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise RuntimeError("nonfinite gradient norm on at least one rank")
            lr = self.optimizer.param_groups[0]["lr"]
            self.optimizer.step()
            self.ema_model.update(self.model)
            new_lr = self.lr_scheduler.update_lr(self.progress_in_iter + 1)
            for group in self.optimizer.param_groups:
                group["lr"] = new_lr
            torch.cuda.synchronize()
            record = dict(rank=rank, epoch=self.epoch+1, step=self.progress_in_iter+1,
                          loss=float(loss.detach()), grad_norm=float(norm), lr=lr,
                          seconds=time.monotonic()-started, elapsed_seconds=time.monotonic()-start,
                          input_size=list(inputs.shape[-2:]))
            history.write(json.dumps(record, allow_nan=False) + "\n")
            self.meter.update(iter_time=record["seconds"], data_time=0.0, lr=new_lr,
                              **{k: v.detach() if torch.is_tensor(v) else v for k, v in outputs.items()})

    trainer = Train32Trainer(exp, args)
    trainer.before_train()
    start = time.monotonic()
    with (attempt / f"rank{rank}.jsonl").open("x", buffering=1) as history:
        for epoch in range(1 if short_steps else epochs):
            trainer.epoch = epoch
            trainer.before_epoch()
            for iteration in range(short_steps or trainer.max_iter):
                trainer.iter = iteration
                trainer.train_one_iter()
                trainer.after_iter()
            trainer.after_epoch()
    elapsed = time.monotonic() - start
    json_dump(attempt / f"rank{rank}_summary.json", dict(
        status="COMPLETED", rank=rank, train_seconds=elapsed,
        steps=short_steps or epochs*trainer.max_iter, peak_mib=torch.cuda.max_memory_allocated() / 1024**2,
    ))
    dist.barrier()
    if rank == 0 and not short_steps:
        path = attempt / "final.pth"
        torch.save(dict(model=trainer.ema_model.ema.cpu().state_dict(), epoch=epochs,
                        step=epochs*trainer.max_iter), path)
    dist.destroy_process_group()


def train_command(run_id, epochs, steps):
    return [str(ENV/"bin/python"), "-m", "torch.distributed.run", "--standalone",
            "--nproc-per-node=6", str(ROOT/"scripts/run_s20.py"), "train", run_id, str(epochs), str(steps)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("audit")
    command = sub.add_parser("train")
    command.add_argument("run_id")
    command.add_argument("epochs", type=int)
    command.add_argument("steps", type=int, choices=(0, 10, 100))
    args = parser.parse_args()
    if args.action == "audit":
        audit()
    else:
        train(args.run_id, args.epochs, args.steps)
