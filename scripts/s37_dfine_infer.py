#!/usr/bin/env python3
"""S37 D-FINE-X batched inference worker writing exact S36 SeqDetections binary schema (gt_read=false)."""

import argparse
import hashlib
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, DFineForObjectDetection

from s37_common import now, worker_device, write


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--img-root", required=True)
    p.add_argument("--seqs", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resolution", type=int, default=640)
    p.add_argument("--conf-min", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    device = worker_device(args.physical_gpu)
    proc = AutoImageProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = DFineForObjectDetection.from_pretrained(args.model_dir, use_kernels=False, local_files_only=True).to(device)
    model.eval()

    img_root = Path(args.img_root)
    out_dir = Path(args.out_dir)
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    size_arg = {"height": int(args.resolution), "width": int(args.resolution)}
    conf_min = float(args.conf_min)
    bs = int(args.batch_size)

    for seq in seqs:
        seq_out = out_dir / seq
        summ_path = seq_out / "summary.json"
        if args.skip_existing and summ_path.exists() and (seq_out / "index.npz").exists() and (seq_out / "boxes.bin").exists():
            continue

        img_files = sorted(
            p for p in (img_root / seq / "img1").glob("*.jpg") if not p.name.startswith("._")
        )
        n_frames = len(img_files)
        if n_frames == 0:
            raise RuntimeError(f"Zero frames in {img_root / seq / 'img1'}")

        seq_out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)

        offsets = [0]
        all_chunks = []
        empty_frames = 0

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s0 in range(0, n_frames, bs):
                batch_paths = img_files[s0 : s0 + bs]
                imgs = []
                target_sizes = []
                for bp in batch_paths:
                    with Image.open(bp) as im:
                        rgb = im.convert("RGB")
                        W, H = rgb.size
                        imgs.append(rgb)
                        target_sizes.append((H, W))

                enc = proc(images=imgs, size=size_arg, return_tensors="pt")
                out = model(pixel_values=enc["pixel_values"].to(device, non_blocking=True))
                results = proc.post_process_object_detection(out, threshold=conf_min, target_sizes=target_sizes)

                for (H, W), res in zip(target_sizes, results):
                    labels = res["labels"].detach().cpu().numpy()
                    scores = res["scores"].detach().float().cpu().numpy()
                    boxes = res["boxes"].detach().float().cpu().numpy()

                    keep = (labels == 0) & (scores >= conf_min)
                    if keep.any():
                        b = boxes[keep].astype(np.float32)
                        sc = scores[keep].astype(np.float32)
                        b[:, 0] = np.clip(b[:, 0], 0.0, float(W))
                        b[:, 1] = np.clip(b[:, 1], 0.0, float(H))
                        b[:, 2] = np.clip(b[:, 2], 0.0, float(W))
                        b[:, 3] = np.clip(b[:, 3], 0.0, float(H))
                        valid = (b[:, 2] - b[:, 0] > 2.0) & (b[:, 3] - b[:, 1] > 2.0)
                        b = b[valid]
                        sc = sc[valid]
                        if len(b) > 0:
                            arr = np.concatenate([b, sc[:, None]], axis=-1).astype(np.float32)
                            order = np.argsort(-arr[:, 4], kind="mergesort")
                            arr = arr[order]
                            all_chunks.append(arr)
                            offsets.append(offsets[-1] + len(arr))
                        else:
                            empty_frames += 1
                            offsets.append(offsets[-1])
                    else:
                        empty_frames += 1
                        offsets.append(offsets[-1])

        elapsed = time.perf_counter() - t0
        cat = np.concatenate(all_chunks, axis=0).astype(np.float32) if all_chunks else np.zeros((0, 5), dtype=np.float32)
        idx_path = seq_out / "index.npz"
        box_path = seq_out / "boxes.bin"
        np.savez(idx_path, offsets=np.asarray(offsets, dtype=np.int64))
        cat.tofile(box_path)

        write(
            summ_path,
            {
                "at": now(),
                "sequence": seq,
                "model_dir": args.model_dir,
                "resolution": int(args.resolution),
                "conf_min": conf_min,
                "frames": n_frames,
                "boxes": int(len(cat)),
                "empty_frames": empty_frames,
                "gt_read": False,
                "physical_gpu": args.physical_gpu,
                "elapsed_seconds": elapsed,
                "fps": float(n_frames / max(elapsed, 1e-6)),
                "peak_vram_gib": float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)),
                "sha256": {
                    "boxes.bin": sha256_file(box_path),
                    "index.npz": sha256_file(idx_path),
                },
            },
        )


if __name__ == "__main__":
    main()
