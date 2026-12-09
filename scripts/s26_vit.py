#!/usr/bin/env python3
"""Transient volatile-memory (memfd) ViT-B/16 7x7x768 token extractor for Track 3."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

sys.modules["av"] = None

import numpy as np
import torch
import torch.nn.functional as F

from s26_assets import GRID, RUN, read, sha, visual_model, write
from s26_detector import device_for, feature_folder, seeds
from s26_guard import available_ram_bytes

RAM_RESERVE = 64 * (1024 ** 3)


VIT_DIM = 768
CROP = 224
CROP_BATCH = 64
VIT_LOCKS = RUN / "vit_memfd_bindings.json"


def vit_folder(split, seq):
    return RUN / "vit_tokens" / split / seq


def allocate_memfd(stack, splits=("train", "val")):
    """Create anonymous memfd buffers inside the live pipeline process for ViT float16 tokens."""
    import os

    inv = read(RUN / "input_inventory.json")["sequences"]
    bindings = {}
    projected_bytes = 0
    for split in splits:
        bindings[split] = {}
        for seq in sorted(inv[split]):
            rec = read(feature_folder(split, seq) / "summary.json")
            n = int(rec["boxes"])
            projected_bytes += n * GRID * GRID * VIT_DIM * 2
            fd = os.memfd_create(f"s26-vit-{split}-{seq}", os.MFD_CLOEXEC)
            stack.callback(os.close, fd)
            bindings[split][seq] = dict(fd_path=f"/proc/{os.getpid()}/fd/{fd}", boxes=n, frames=int(rec["frames"]))
    avail = available_ram_bytes()
    if projected_bytes + (64 * (1024 ** 3)) >= avail:
        raise RuntimeError(f"Transient ViT buffers ({projected_bytes/1e9:.1f} GB) violate 64 GiB RAM reserve ({avail/1e9:.1f} GB)")
    write(VIT_LOCKS, dict(pid=os.getpid(), projected_bytes=projected_bytes, available_ram_bytes=avail, bindings=bindings))
    return bindings


def extract(split, physical, names):
    import cv2

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    seeds()
    dev = device_for((physical,))
    locked = read(VIT_LOCKS)["bindings"][split]
    inv = read(RUN / "input_inventory.json")["sequences"][split]
    model, _ = visual_model()
    model.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    batch = np.empty((CROP_BATCH, CROP, CROP, 3), dtype=np.uint8)

    @torch.inference_mode()
    def encode(count):
        rgb = torch.from_numpy(batch[:count]).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
        rgb = (rgb - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            patches = model.conv_proj(rgb).flatten(2).transpose(1, 2)
            cls = model.class_token.expand(count, -1, -1)
            encoded = model.encoder(torch.cat((cls, patches), dim=1))[:, 1:]
        spatial = encoded.transpose(1, 2).reshape(count, VIT_DIM, 14, 14).float()
        pooled = F.avg_pool2d(spatial, 2).flatten(2).transpose(1, 2).to(torch.float16)
        if not torch.isfinite(pooled).all().item():
            raise RuntimeError("nonfinite ViT crop token")
        return pooled.cpu().numpy()

    for seq in names:
        t0 = time.monotonic()
        meta = inv[seq]
        feat_dir = feature_folder(split, seq)
        det_rec = read(feat_dir / "summary.json")
        n = int(det_rec["boxes"])
        with np.load(feat_dir / "index.npz", allow_pickle=False) as idx:
            offsets = idx["offsets"]
        boxes = np.memmap(feat_dir / "boxes.bin", np.float32, mode="r", shape=(n, 5)) if n else np.empty((0, 5), np.float32)

        vdir = vit_folder(split, seq)
        vdir.mkdir(parents=True, exist_ok=True)
        target = vdir / "tokens.npy"
        if target.is_symlink() or target.exists():
            target.unlink()
        target.symlink_to(locked[seq]["fd_path"])
        arr = np.lib.format.open_memmap(target, mode="w+", dtype=np.float16, shape=(n, GRID * GRID, VIT_DIM))

        w, h = int(meta["width"]), int(meta["height"])
        image_root = Path(meta["image_dir"])
        cursor = count = 0
        for frame, (a, b) in enumerate(zip(offsets, offsets[1:]), 1):
            if a == b:
                continue
            img = cv2.imread(str(image_root / f"{frame:08d}.jpg"))
            if img is None or img.shape[:2] != (h, w):
                raise RuntimeError(f"invalid image {split}/{seq}/{frame}")
            low = np.floor(boxes[a:b, :2]).astype(int).clip([0, 0], [w - 1, h - 1])
            high = np.ceil(boxes[a:b, 2:4]).astype(int).clip(low + 1, [w, h])
            for (x1, y1), (x2, y2) in zip(low, high):
                crop = cv2.resize(img[y1:y2, x1:x2], (CROP, CROP), interpolation=cv2.INTER_LINEAR)
                batch[count] = crop[:, :, ::-1]
                count += 1
                if count == CROP_BATCH:
                    arr[cursor:cursor + count] = encode(count)
                    cursor += count
                    count = 0
        if count:
            arr[cursor:cursor + count] = encode(count)
            cursor += count
        if cursor != n:
            raise RuntimeError(f"ViT crop cursor mismatch {split}/{seq}: {cursor} != {n}")
        arr.flush()
        del arr
        write(
            vdir / "summary.json",
            dict(
                split=split,
                sequence=seq,
                frames=int(det_rec["frames"]),
                boxes=n,
                tokens_shape=[n, GRID * GRID, VIT_DIM],
                memfd=True,
                gt_read=False,
                physical_gpu=physical,
                elapsed_seconds=time.monotonic() - t0,
            ),
        )
        print(f"vit {split}/{seq}: boxes={n} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("split", choices=("train", "val"))
    ex.add_argument("physical", type=int)
    ex.add_argument("names", nargs="+")
    args = p.parse_args()
    extract(args.split, args.physical, args.names)
