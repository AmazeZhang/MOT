#!/usr/bin/env python3
"""S37 D-FINE-X training (smoke test on GPU 1 + 6-GPU DDP fine-tuning preserving full 80-class person head)."""

import argparse
import csv
import datetime as dt
import json
import math
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pathlib import Path
import random
import socket

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoImageProcessor, DFineForObjectDetection

from s37_common import DFINE_WEIGHTS, GPU, GPU_FORBIDDEN, UUID, now, worker_device, write


class MotFrameDetDataset(Dataset):
    """Detection dataset over selected MOT sequences (strictly zero val/test leakage)."""

    def __init__(self, img_root: Path, gt_root: Path, seqs: list[str], stride: int = 2, resolution: int = 640):
        self.resolution = int(resolution)
        self.samples: list[tuple[Path, int, int, np.ndarray]] = []
        for seq in sorted(seqs):
            img_files = sorted(
                p for p in (img_root / seq / "img1").glob("*.jpg") if not p.name.startswith("._")
            )
            if not img_files:
                raise RuntimeError(f"Zero jpg frames in {img_root / seq / 'img1'}")
            with Image.open(img_files[0]) as im0:
                W, H = im0.size

            gt_by_fr: dict[int, list[list[float]]] = {}
            with (gt_root / seq / "gt/gt.txt").open("r") as f:
                for line in f:
                    parts = [p.strip() for p in line.strip().split(",")]
                    if len(parts) < 6:
                        continue
                    fr = int(parts[0])
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    x1 = max(0.0, x)
                    y1 = max(0.0, y)
                    x2 = min(float(W), x + w)
                    y2 = min(float(H), y + h)
                    cw, ch = x2 - x1, y2 - y1
                    if cw <= 2.0 or ch <= 2.0:
                        continue
                    cx = (x1 + 0.5 * cw) / float(W)
                    cy = (y1 + 0.5 * ch) / float(H)
                    wn = cw / float(W)
                    hn = ch / float(H)
                    gt_by_fr.setdefault(fr, []).append([cx, cy, wn, hn])

            for idx in range(0, len(img_files), stride):
                fr_num = idx + 1
                boxes = gt_by_fr.get(fr_num)
                if not boxes:
                    continue
                self.samples.append((img_files[idx], W, H, np.asarray(boxes, dtype=np.float32)))

        if not self.samples:
            raise RuntimeError("Empty MotFrameDetDataset!")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, _W, _H, boxes = self.samples[idx]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        target = {
            "class_labels": torch.zeros((len(boxes),), dtype=torch.long),
            "boxes": torch.from_numpy(boxes.copy()),
        }
        return rgb, target


class DfineCollator:
    def __init__(self, processor, resolution: int):
        self.processor = processor
        self.size_arg = {"height": int(resolution), "width": int(resolution)}

    def __call__(self, batch):
        imgs = [b[0] for b in batch]
        labels = [b[1] for b in batch]
        enc = self.processor(images=imgs, size=self.size_arg, return_tensors="pt")
        return enc["pixel_values"], labels


def run_smoke_test(physical_gpu: int, out_json: Path, dfine_dir: Path) -> None:
    dev = worker_device(physical_gpu)
    proc = AutoImageProcessor.from_pretrained(str(dfine_dir), local_files_only=True)
    model = DFineForObjectDetection.from_pretrained(str(dfine_dir), use_kernels=False, local_files_only=True).to(dev)
    model.train()

    img = Image.new("RGB", (1280, 720), color=(110, 120, 130))
    enc = proc(images=[img], size={"height": 640, "width": 640}, return_tensors="pt")
    labels = [{"class_labels": torch.tensor([0, 0], dtype=torch.long, device=dev), "boxes": torch.tensor([[0.3, 0.5, 0.1, 0.25], [0.7, 0.5, 0.12, 0.3]], dtype=torch.float32, device=dev)}]

    torch.cuda.reset_peak_memory_stats(dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(pixel_values=enc["pixel_values"].to(dev), labels=labels)
        loss = out.loss
    assert torch.isfinite(loss).item(), f"Non-finite smoke loss: {loss}"
    loss.backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))

    payload = {
        "at": now(),
        "physical_gpu": physical_gpu,
        "dfine_dir": str(dfine_dir),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "num_labels": int(model.config.num_labels),
        "person_label_0": model.config.id2label[0],
        "smoke_loss": float(loss.item()),
        "unused_grad_params": len(unused),
        "peak_vram_gib": peak_vram,
        "passed": True,
    }
    write(out_json, payload)
    print("S37 A0 DFINE SMOKE PASS:", json.dumps(payload, indent=2))


def _ddp_worker(rank: int, world_size: int, master_port: int, args_dict: dict):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, timeout=dt.timedelta(minutes=30))

    seed = int(args_dict["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)

    device = torch.device(f"cuda:{rank}")
    res = int(args_dict["resolution"])
    epochs = int(args_dict["epochs"])
    grad_accum = int(args_dict["grad_accum"])
    per_gpu_bs = int(args_dict["batch_size"])

    proc = AutoImageProcessor.from_pretrained(args_dict["init_dir"], local_files_only=True)
    model = DFineForObjectDetection.from_pretrained(args_dict["init_dir"], use_kernels=False, local_files_only=True).to(device)
    assert int(model.config.num_labels) == 80, "Must preserve full 80-class pretrained head!"

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("model.backbone")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("model.backbone")]
    assert backbone_params and other_params

    ddp_model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)

    ds = MotFrameDetDataset(
        img_root=Path(args_dict["img_root"]),
        gt_root=Path(args_dict["gt_root"]),
        seqs=args_dict["seqs"],
        stride=int(args_dict["stride"]),
        resolution=res,
    )
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=False)
    loader = DataLoader(
        ds,
        batch_size=per_gpu_bs,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=DfineCollator(proc, res),
    )

    steps_per_epoch = max(1, (len(loader) + grad_accum - 1) // grad_accum)
    total_opt_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-5},
            {"params": other_params, "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    curve_rows = []
    global_step = 0
    for ep in range(1, epochs + 1):
        sampler.set_epoch(ep)
        ddp_model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_count = 0
        for step_i, (pixel_values, labels) in enumerate(loader):
            px = pixel_values.to(device, non_blocking=True)
            lbl_dev = [{"class_labels": l["class_labels"].to(device), "boxes": l["boxes"].to(device)} for l in labels]
            do_sync = ((step_i + 1) % grad_accum == 0) or ((step_i + 1) == len(loader))
            ctx = ddp_model.no_sync() if not do_sync else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_model(pixel_values=px, labels=lbl_dev)
                    loss = out.loss
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite D-FINE loss on rank {rank} ep {ep} step {step_i}: {loss}")
                (loss / float(grad_accum)).backward()

            bs = len(labels)
            ep_loss_sum += float(loss.item()) * bs
            ep_count += bs

            if do_sync:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

        # All-reduce epoch loss
        t_stat = torch.tensor([ep_loss_sum, float(ep_count)], device=device, dtype=torch.float64)
        dist.all_reduce(t_stat, op=dist.ReduceOp.SUM)
        mean_loss = float(t_stat[0].item() / max(t_stat[1].item(), 1.0))
        if rank == 0:
            row = {
                "epoch": ep,
                "step": global_step,
                "samples_seen": int(t_stat[1].item()) * ep,
                "lr_head": float(opt.param_groups[1]["lr"]),
                "lr_backbone": float(opt.param_groups[0]["lr"]),
                "loss": mean_loss,
            }
            curve_rows.append(row)
            print(f"[D-FINE DDP ep {ep}/{epochs}] loss={mean_loss:.4f} step={global_step}", flush=True)

    if rank == 0:
        out_dir = Path(args_dict["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ddp_model.module.save_pretrained(str(out_dir))
        proc.save_pretrained(str(out_dir))
        curve_csv = Path(args_dict["curve_csv"])
        curve_csv.parent.mkdir(parents=True, exist_ok=True)
        with curve_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "step", "samples_seen", "lr_head", "lr_backbone", "loss"])
            w.writeheader()
            w.writerows(curve_rows)
        summary = {
            "at": now(),
            "init_dir": args_dict["init_dir"],
            "out_dir": str(out_dir),
            "resolution": res,
            "epochs": epochs,
            "stride": int(args_dict["stride"]),
            "world_size": world_size,
            "per_gpu_batch_size": per_gpu_bs,
            "grad_accum": grad_accum,
            "effective_batch_size": per_gpu_bs * grad_accum * world_size,
            "seed": seed,
            "dataset_frames_per_epoch": len(ds),
            "total_opt_steps": global_step,
            "ep1_loss": curve_rows[0]["loss"],
            "final_loss": curve_rows[-1]["loss"],
            "peak_vram_gib": float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)),
            "curve_csv": str(curve_csv),
        }
        write(Path(args_dict["summary_json"]), summary)

    dist.barrier()
    dist.destroy_process_group()


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--physical-gpu", type=int, default=1)
    p.add_argument("--init-dir", default=str(DFINE_WEIGHTS))
    p.add_argument("--img-root", default="")
    p.add_argument("--gt-root", default="")
    p.add_argument("--seqs", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--curve-csv", default="")
    p.add_argument("--summary-json", default="")
    p.add_argument("--out-json", default="")
    p.add_argument("--resolution", type=int, default=640)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()

    if args.smoke_test:
        run_smoke_test(args.physical_gpu, Path(args.out_json), Path(args.init_dir))
        return

    # 6-GPU DDP mode: verify allowed UUID visibility matching GPU=(1,2,3,4,6,7)
    expected_vis = ",".join(UUID[c] for c in GPU)
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != expected_vis:
        raise RuntimeError(f"6-GPU DDP UUID mismatch! Got {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    for bad in GPU_FORBIDDEN:
        if UUID.get(bad, "__none__") in os.environ.get("CUDA_VISIBLE_DEVICES", ""):
            raise RuntimeError(f"Forbidden GPU {bad} visible!")
    world_size = torch.cuda.device_count()
    assert world_size == len(GPU), f"Expected {len(GPU)} GPUs, got {world_size}"

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    args_dict = {
        "init_dir": args.init_dir,
        "img_root": args.img_root,
        "gt_root": args.gt_root,
        "seqs": seqs,
        "out_dir": args.out_dir,
        "curve_csv": args.curve_csv,
        "summary_json": args.summary_json,
        "resolution": args.resolution,
        "epochs": args.epochs,
        "stride": args.stride,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
    }
    mp.spawn(_ddp_worker, args=(world_size, port, args_dict), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
