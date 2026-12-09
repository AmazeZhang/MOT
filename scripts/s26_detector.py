#!/usr/bin/env python3
"""Stage B train40 YOLOX-X 6-GPU DDP trainer, single-pass PAFPN RoIAlign extractor, and GPU1 profiler."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

sys.modules["av"] = None

import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import MultiScaleRoIAlign

from s26_assets import (
    ANNOTATIONS, COCO_DIR, FEATURE_DIM, GRID, MOT17_CKPT, PAFPN_PROJ, ROOT, RUN, SPEC,
    experiment, read, sha, write,
)
from s26_guard import GPU, UUID


POLICY = SPEC["model_and_training_policy"]["stage_b_detector_finetune"]
BATCH_GLOBAL = int(POLICY["total_batch_size"])
EPOCHS = int(POLICY["epochs"])
NO_AUG_EPOCHS = int(POLICY["no_aug_epochs"])
WARMUP_EPOCHS = 1
MIN_LR_RATIO = float(POLICY["min_lr_ratio"])
SEED = int(SPEC["model_and_training_policy"]["seed"])
INPUT_SIZE = tuple(POLICY["input_size"])
CACHE_CONF = float(POLICY["cache_conf_min"])
CACHE_NMS = float(POLICY["cache_nms_iou"])


def detector_config(epochs=EPOCHS):
    exp = experiment()
    world = len(GPU)
    steps_per_epoch = math.ceil((SPEC["data"]["train_frames"] // world) / (BATCH_GLOBAL // world))
    return dict(
        architecture=POLICY["architecture"],
        epochs=epochs,
        no_aug_epochs=NO_AUG_EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        native_mosaic_close_epoch=epochs - NO_AUG_EPOCHS,
        min_lr_ratio=MIN_LR_RATIO,
        batch_global=BATCH_GLOBAL,
        batch_per_rank=BATCH_GLOBAL // world,
        precision="bf16_autocast",
        seed=SEED,
        input_size=list(INPUT_SIZE),
        steps_per_epoch=steps_per_epoch,
        basic_lr_per_img=float(exp.basic_lr_per_img),
        base_lr=float(exp.basic_lr_per_img * BATCH_GLOBAL),
        min_lr=float(exp.basic_lr_per_img * BATCH_GLOBAL * MIN_LR_RATIO),
        ema=True,
    )


def device_for(cards):
    expected = ",".join(UUID[i] for i in cards)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError(f"CUDA visibility mismatch: {os.environ.get('CUDA_VISIBLE_DEVICES')} vs {expected}")
    if torch.cuda.device_count() != len(cards):
        raise RuntimeError("CUDA device count mismatch")
    return torch.device("cuda:0")


def finite_all(tensor, dev):
    ok = torch.isfinite(tensor.detach()).all().int()
    torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
    if not ok.item():
        raise RuntimeError(f"nonfinite value detected on {dev}")


def seeds(offset=0):
    s = SEED + offset
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def train(run_id, smoke=0):
    expected = ",".join(UUID[i] for i in GPU)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("S26 YOLOX DDP requires exact 6-GPU UUID visibility")
    import torch.distributed as dist

    inv = read(RUN / "input_inventory.json")
    init_path = Path(inv["mot17_ckpt"]["path"])
    if sha(init_path) != inv["mot17_ckpt"]["sha256"] or sha(ANNOTATIONS) != inv["train40_coco"]["sha256"]:
        raise RuntimeError("S26 train40 detector inputs differ from Stage A audit")
    cfg = detector_config()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    seeds(rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported on rank")

    os.environ["YOLOX_DATADIR"] = str(COCO_DIR.parent)
    exp = experiment()
    from yolox.core import Trainer

    dist.init_process_group("nccl")
    if dist.get_world_size() != len(GPU):
        raise RuntimeError("incorrect DDP world size")
    attempt = RUN / ("detector_smoke" if smoke else "detector_training") / run_id
    if rank == 0:
        attempt.mkdir(parents=True, exist_ok=True)
        write(attempt / "training_config.json", cfg)
    dist.barrier()

    exp.output_dir = str(attempt.parent)
    exp.train_ann = ANNOTATIONS.name
    exp.seed = SEED
    exp.max_epoch = cfg["epochs"]
    exp.warmup_epochs = cfg["warmup_epochs"]
    exp.no_aug_epochs = cfg["no_aug_epochs"]
    exp.min_lr_ratio = cfg["min_lr_ratio"]
    exp.get_evaluator = lambda **kwargs: None
    args = SimpleNamespace(
        local_rank=rank,
        experiment_name=run_id,
        fp16=False,
        batch_size=BATCH_GLOBAL,
        resume=False,
        ckpt=str(init_path),
        occupy=False,
        start_epoch=None,
    )

    class S26Trainer(Trainer):
        def resume_train(self, model):
            state = torch.load(init_path, map_location="cpu", weights_only=True)["model"]
            model.load_state_dict(state, strict=True)
            self.start_epoch = 0
            return model

        def before_epoch(self):
            if self.epoch + 1 == cfg["native_mosaic_close_epoch"]:
                self.train_loader.close_mosaic()
                self.model.module.head.use_l1 = True

        def after_epoch(self):
            self.ema_model.update_attr(self.model)

        def train_one_iter(self):
            t0 = time.monotonic()
            inputs, targets = self.prefetcher.next()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                outputs = self.model(inputs.float(), targets.float())
            loss = outputs["total_loss"]
            finite_all(loss, dev)
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
            norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2)))
            finite_all(norm, dev)
            lr = self.optimizer.param_groups[0]["lr"]
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.ema_model.update(self.model)
            new_lr = self.lr_scheduler.update_lr(self.progress_in_iter + 1)
            for group in self.optimizer.param_groups:
                group["lr"] = new_lr
            torch.cuda.synchronize()
            losses = {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in outputs.items()}
            rec = dict(
                rank=rank,
                epoch=self.epoch + 1,
                step=self.progress_in_iter + 1,
                loss=losses["total_loss"],
                grad_norm=float(norm),
                lr=lr,
                seconds=time.monotonic() - t0,
                elapsed_seconds=time.monotonic() - start,
                mosaic_closed=self.epoch + 1 >= cfg["native_mosaic_close_epoch"],
                **losses,
            )
            history.write(json.dumps(rec, allow_nan=False) + "\n")
            self.meter.update(iter_time=rec["seconds"], data_time=0.0, lr=new_lr, **losses)
            if rank == 0 and (self.progress_in_iter + 1) % 200 == 0:
                print(run_id, "epoch", self.epoch + 1, "step", self.progress_in_iter + 1, "loss", round(rec["loss"], 4), flush=True)

    trainer = S26Trainer(exp, args)
    trainer.before_train()
    if trainer.max_iter != cfg["steps_per_epoch"] or not trainer.use_model_ema:
        raise RuntimeError(f"unexpected sampler length {trainer.max_iter} vs {cfg['steps_per_epoch']}")

    start = time.monotonic()
    step_count = 0
    with (attempt / f"rank{rank}.jsonl").open("w", buffering=1) as history:
        for epoch in range(1 if smoke else cfg["epochs"]):
            trainer.epoch = epoch
            trainer.before_epoch()
            iters = smoke or trainer.max_iter
            for it in range(iters):
                trainer.iter = it
                trainer.train_one_iter()
                trainer.after_iter()
                step_count += 1
            trainer.after_epoch()

    expected_steps = smoke or (cfg["epochs"] * trainer.max_iter)
    if step_count != expected_steps:
        raise RuntimeError(f"step count mismatch {step_count} != {expected_steps}")

    write(
        attempt / f"rank{rank}_summary.json",
        dict(
            status="COMPLETED",
            rank=rank,
            physical=GPU[rank],
            steps=step_count,
            examples=step_count * cfg["batch_per_rank"],
            epochs=None if smoke else cfg["epochs"],
            elapsed_seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(dev),
        ),
    )
    dist.barrier()
    if rank == 0 and not smoke:
        cp = attempt / "final.pth"
        ema_state = {k: v.cpu() for k, v in trainer.ema_model.ema.state_dict().items()}
        torch.save(dict(model=ema_state, epoch=cfg["epochs"], step=step_count), cp)
        reloaded = torch.load(cp, map_location="cpu", weights_only=True)["model"]
        if any(not torch.equal(ema_state[k], reloaded[k]) for k in ema_state):
            raise RuntimeError("Stage B YOLOX-X EMA checkpoint changed on CPU reload")
        write(
            attempt / "final.json",
            dict(
                checkpoint=str(cp),
                sha256=sha(cp),
                epochs=cfg["epochs"],
                steps=step_count,
                parameters=sum(p.numel() for p in trainer.ema_model.ema.parameters()),
                ema=True,
                reload="EXACT",
            ),
        )
    dist.destroy_process_group()


def final_checkpoint():
    meta = read(RUN / "detector_training/s26_stage_b_v1/final.json")
    path = Path(meta["checkpoint"])
    if sha(path) != meta["sha256"]:
        raise RuntimeError("Stage B final YOLOX-X checkpoint checksum changed")
    return path


class StageBDetector:
    """Single-pass YOLOX-X detector with optional multi-scale PAFPN 7x7x256 RoIAlign readout."""

    def __init__(self, dev, checkpoint=None, extract_roi=True):
        sys.modules["av"] = None
        self.exp = experiment()
        from yolox.data import ValTransform
        from yolox.utils import postprocess

        self.device = dev
        self.extract_roi = extract_roi
        self.postprocess = postprocess
        self.transform = ValTransform(rgb_means=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        self._mean64 = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float64).view(1, 3, 1, 1)
        self._std64 = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float64).view(1, 3, 1, 1)
        self._pad64 = torch.full((1, *self.exp.test_size, 3), 114.0, device=dev, dtype=torch.float64)
        self.model = self.exp.get_model()
        ckpt = checkpoint or MOT17_CKPT
        state = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        self.model.load_state_dict(state, strict=True)
        self.model.to(dev).eval()
        self._stems = {}
        if extract_roi:
            for idx in range(3):
                self.model.head.stems[idx].register_forward_hook(self._make_hook(str(idx)))
            self.pooler = MultiScaleRoIAlign(["0", "1", "2"], output_size=(GRID, GRID), sampling_ratio=2)
            proj = torch.load(PAFPN_PROJ, map_location="cpu", weights_only=True)
            self.proj = proj.to(dev)  # (320, 256)

    def _make_hook(self, key):
        def _hook(_mod, _inp, out):
            self._stems[key] = out
        return _hook

    @torch.inference_mode()
    def __call__(self, image, conf_min=CACHE_CONF, profile=False):
        import cv2
        h, w = image.shape[:2]
        scale = min(self.exp.test_size[0] / h, self.exp.test_size[1] / w)
        nh, nw = int(h * scale), int(w * scale)
        if profile:
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        self._pad64.fill_(114.0)
        self._pad64[0, :nh, :nw] = torch.from_numpy(resized).to(self.device, non_blocking=True)
        tensor = ((self._pad64[..., [2, 1, 0]].permute(0, 3, 1, 2) / 255.0 - self._mean64) / self._std64).float()
        outputs = self.model(tensor)
        res = self.postprocess(outputs, 1, conf_min, CACHE_NMS)[0]
        if profile:
            torch.cuda.synchronize(self.device)
            t_det = time.perf_counter() - t0
        if res is None or not len(res):
            empty_b = np.empty((0, 5), dtype=np.float32)
            empty_r = np.empty((0, FEATURE_DIM, GRID, GRID), dtype=np.float16) if self.extract_roi else None
            if profile:
                return empty_b, (torch.empty((0, FEATURE_DIM, GRID, GRID), device=self.device) if self.extract_roi else None), (t_det, 0.0)
            return (empty_b, empty_r) if self.extract_roi else empty_b

        if not torch.isfinite(res).all().item():
            raise RuntimeError("nonfinite YOLOX inference output")
        boxes_net = res[:, :4].clone()
        boxes_net[:, 0::2] = boxes_net[:, 0::2].clamp(0.0, float(self.exp.test_size[1]))
        boxes_net[:, 1::2] = boxes_net[:, 1::2].clamp(0.0, float(self.exp.test_size[0]))
        boxes_img = boxes_net / scale
        scores = res[:, 4] * res[:, 5]
        valid = (boxes_img[:, 2] > boxes_img[:, 0]) & (boxes_img[:, 3] > boxes_img[:, 1]) & (scores >= conf_min)
        boxes_net = boxes_net[valid]
        boxes_img = boxes_img[valid]
        scores = scores[valid]
        records = torch.cat((boxes_img, scores[:, None]), dim=1).cpu().numpy().astype(np.float32)

        if not self.extract_roi:
            if profile:
                return records, None, (t_det, 0.0)
            return records

        if profile:
            torch.cuda.synchronize(self.device)
            t1 = time.perf_counter()
        if len(boxes_net):
            pooled_320 = self.pooler(self._stems, [boxes_net], [tuple(self.exp.test_size)])  # (N, 320, 7, 7)
            roi_256 = torch.einsum("nchw,cd->ndhw", pooled_320, self.proj).contiguous()
        else:
            roi_256 = torch.empty((0, FEATURE_DIM, GRID, GRID), device=self.device, dtype=torch.float32)
        if not torch.isfinite(roi_256).all().item():
            raise RuntimeError("nonfinite PAFPN RoIAlign feature")
        if profile:
            torch.cuda.synchronize(self.device)
            t_roi = time.perf_counter() - t1
            return records, roi_256, (t_det, t_roi)
        return records, roi_256.cpu().numpy().astype(np.float16)


def feature_folder(split, seq):
    return RUN / "detector_features" / split / seq


def extract(split, physical, names):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seeds()
    dev = device_for((physical,))
    detector = StageBDetector(dev, final_checkpoint(), extract_roi=True)
    meta_map = read(RUN / "input_inventory.json")["sequences"][split]
    for seq in names:
        t0 = time.monotonic()
        info = meta_map[seq]
        folder = feature_folder(split, seq)
        folder.mkdir(parents=True, exist_ok=True)
        boxes_path = folder / "boxes.bin"
        roi_path = folder / "roi.bin"
        idx_path = folder / "index.npz"
        if (folder / "summary.json").is_file():
            continue
        counts = []
        empty = 0
        image_root = Path(info["image_dir"])
        with boxes_path.open("wb") as fb, roi_path.open("wb") as fr:
            for frame in range(1, info["frames"] + 1):
                img = cv2.imread(str(image_root / f"{frame:08d}.jpg"))
                if img is None or img.shape[:2] != (info["height"], info["width"]):
                    raise RuntimeError(f"invalid image {split}/{seq}/{frame}")
                boxes, roi = detector(img, conf_min=CACHE_CONF, profile=False)
                if not len(boxes):
                    empty += 1
                boxes.tofile(fb)
                roi.tofile(fr)
                counts.append(len(boxes))
        offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
        np.savez(idx_path, offsets=offsets)
        total_boxes = int(offsets[-1])
        write(
            folder / "summary.json",
            dict(
                split=split,
                sequence=seq,
                frames=info["frames"],
                boxes=total_boxes,
                empty_frames=empty,
                conf_min=CACHE_CONF,
                nms_iou=CACHE_NMS,
                roi_shape=[FEATURE_DIM, GRID, GRID],
                roi_dtype="float16",
                gt_read=False,
                physical_gpu=physical,
                elapsed_seconds=time.monotonic() - t0,
                sha256={
                    "boxes.bin": sha(boxes_path),
                    "roi.bin": sha(roi_path),
                    "index.npz": sha(idx_path),
                },
            ),
        )
        print(f"extract {split}/{seq}: frames={info['frames']} boxes={total_boxes} empty={empty}", flush=True)


def profile_detector(physical, seq="dancetrack0004"):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seeds()
    dev = device_for((physical,))
    detector = StageBDetector(dev, final_checkpoint(), extract_roi=True)
    info = read(RUN / "input_inventory.json")["sequences"]["val"][seq]
    image_root = Path(info["image_dir"])
    torch.cuda.reset_peak_memory_stats(dev)
    det_times, roi_times = [], []
    hashes = []
    for frame in range(1, info["frames"] + 1):
        img = cv2.imread(str(image_root / f"{frame:08d}.jpg"))
        boxes, _, (td, tr) = detector(img, conf_min=CACHE_CONF, profile=True)
        hashes.append(hashlib.sha256(boxes.tobytes()).hexdigest())
        if frame > 20:
            det_times.append(td)
            roi_times.append(tr)
    det_only_s = sum(det_times)
    total_s = det_only_s + sum(roi_times)
    n = len(det_times)
    write(
        RUN / "stage_b_detector_fps_gpu1.json",
        dict(
            sequence=seq,
            physical_gpu=physical,
            total_frames=info["frames"],
            measured_frames=n,
            warmup_frames=20,
            detector_ms=1000.0 * det_only_s / n,
            detector_fps=n / det_only_s,
            roi_ms=1000.0 * sum(roi_times) / n,
            detector_plus_roi_ms=1000.0 * total_s / n,
            detector_plus_roi_fps=n / total_s,
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / (1024 ** 3),
            peak_bytes=torch.cuda.max_memory_allocated(dev),
            gt_read=False,
            last_frame_hash=hashes[-1],
        ),
    )
    print(
        f"Stage B GPU1 detector profile: det={1000*det_only_s/n:.2f}ms ({n/det_only_s:.2f} FPS), "
        f"det+roi={1000*total_s/n:.2f}ms ({n/total_s:.2f} FPS)",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("run_id")
    tr.add_argument("--smoke", type=int, default=0)
    ex = sub.add_parser("extract")
    ex.add_argument("split", choices=("train", "val"))
    ex.add_argument("physical", type=int)
    ex.add_argument("names", nargs="+")
    pr = sub.add_parser("profile")
    pr.add_argument("physical", type=int)
    pr.add_argument("--seq", default="dancetrack0004")
    args = p.parse_args()
    if args.action == "train":
        train(args.run_id, args.smoke)
    elif args.action == "extract":
        extract(args.split, args.physical, args.names)
    else:
        profile_detector(args.physical, args.seq)
