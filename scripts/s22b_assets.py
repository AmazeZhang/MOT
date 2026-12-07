#!/usr/bin/env python3
"""Verify the frozen inputs and extract the S22b ImageNet-1K crop tokens."""

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from export_s20 import cache_arrays
import run_s20 as upstream
from run_s16_stage_a import (
    GPU_UUIDS, PHYSICAL_GPUS, ROOT, SPLIT_PATH, git_output, json_dump, now, sha256_file,
)
from s22_assets import CONDITIONS, ENV, GRID, S21, SCORER, read, require_gpu

PROTOCOL = ROOT / "manifests/protocols/s22b_scheme_x_vit_vda_v2_20261207.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN = S21.parent / SPEC["protocol_id"]
WEIGHTS = RUN.parents[1] / "weights/s22b/vit_b_16-c867db91.pth"
VI_SHA256 = "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9"
VI_URL = "https://download.pytorch.org/models/vit_b_16-c867db91.pth"
DIM = 768
CROP = 224
CROP_BATCH = 64


def visual_model():
    # This JPEG-only worker does not use torchvision's optional PyAV video backend.
    # The mot-det environment has an av package without av.logging.
    sys.modules["av"] = None
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    weights = ViT_B_16_Weights.IMAGENET1K_V1
    if weights.url != VI_URL or sha256_file(WEIGHTS) != VI_SHA256:
        raise RuntimeError("official ImageNet-1K ViT weights differ from their source lock")
    return vit_b_16(weights=None), weights


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source audit requires CUDA disabled")
    import torch

    frozen = SPEC["data"]
    safety = SPEC["gpu_safety"]
    if (sha256_file(SPLIT_PATH) != frozen["split_sha256"]
            or safety["physical_gpu_allowed"] != PHYSICAL_GPUS
            or safety["six_gpu_uuids"] != GPU_UUIDS or safety["physical_gpu_forbidden"] != [0, 5]):
        raise RuntimeError("frozen split or GPU allowlist differs")
    report = (ROOT / SPEC["predecessors"]["s21_report"]).parent
    index = report / "artifacts.json"
    recorded = {item["path"]: item["sha256"] for item in read(index)["files"] if item["location"] == "server"}

    def verify(path):
        if sha256_file(path) != recorded[str(path)]:
            raise RuntimeError(f"S21 artifact differs from archive: {path}")
        return read(path)

    manifest = read(report / "run_manifest.json")
    terminal = verify(S21 / "pipeline_result.json")
    source = verify(S21 / "source_audit.json")
    if (terminal["status"] != "COMPLETED" or terminal != manifest["terminal"]
            or manifest["gate"]["decision"] != "FOUNDATION_GATE_MET"):
        raise RuntimeError("S21 detector foundation is not the frozen completed selection")
    cache_rule = frozen["frozen_detection_source"]
    condition = cache_rule["detector_condition"]
    checkpoint = manifest["training"][condition]["checkpoint_sha256"]
    split = yaml.safe_load(SPLIT_PATH.read_text())
    audited, counts = {}, {}
    for scope, runkey, splitkey in (("train", "run_id_train32", "motion_train"),
                                     ("dev", "run_id_dev8", "motion_dev")):
        path = S21 / "attempts" / cache_rule[runkey] / "summary.json"
        summary = verify(path)
        expected = set(split[splitkey]["sequences"])
        if (summary["status"] != "COMPLETED" or summary["run_id"] != cache_rule[runkey]
                or summary["checkpoint_sha256"] != checkpoint or summary["condition"] != condition
                or summary["gt_read_by_inference"] or summary["cache_conf"] != cache_rule["cache_conf_min"]
                or summary["nms_iou"] != cache_rule["cache_nms_iou"] or set(summary["sequences"]) != expected):
            raise RuntimeError(f"S21 detector cache does not match frozen recipe: {scope}")
        audited[scope] = {}
        for seq, det in summary["sequences"].items():
            path = Path(det["path"])
            meta = source[scope][seq]
            sequence = Path(meta["path"])
            images = sorted((sequence / "img1").glob("*.jpg"))
            if (sha256_file(path) != recorded[str(path)] or det["sha256"] != recorded[str(path)]
                    or sha256_file(sequence / "seqinfo.ini") != meta["seqinfo_sha256"]
                    or len(images) != meta["frames"] or meta["frames"] != det["frames"]
                    or any(image.stem != f"{i:08d}" for i, image in enumerate(images, 1))):
                raise RuntimeError(f"cache, image inventory, or sequence metadata differs: {seq}")
            cache_arrays(path, det)
            audited[scope][seq] = dict(image=meta, detection=det)
        counts[scope] = {key: sum(det[key] for det in summary["sequences"].values()) for key in ("frames", "boxes")}
        counts[scope]["sequences"] = len(expected)
    overlap = set(audited["train"]) & set(audited["dev"])
    if overlap or (counts["train"]["sequences"], counts["train"]["frames"], counts["train"]["boxes"],
                   counts["dev"]["sequences"], counts["dev"]["frames"], counts["dev"]["boxes"]) != (
                       32, 34231, 269354, 8, 7565, 82239):
        raise RuntimeError("frozen train32/dev8 coverage differs")
    model, weight = visual_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    if model.image_size != CROP or model.hidden_dim != DIM or model.patch_size != 16:
        raise RuntimeError("unexpected ViT architecture")
    basename = "vit_b_16-c867db91.pth"
    headers = (WEIGHTS.parent / "vit_b_16.headers").read_text()
    timestamp = next(line.split(":", 1)[1].strip() for line in headers.splitlines()
                     if line.lower().startswith("last-modified:"))
    backbone = dict(name="torchvision_vit_b_16_imagenet1k_v1", path=str(WEIGHTS), sha256=VI_SHA256,
                    weight_enum=str(weight), url=weight.url, weight_http_last_modified=timestamp,
                    dataset="ILSVRC 2012 ImageNet-1K", dataset_release_year=2012, crop_size=[CROP, CROP],
                    provenance_detail="Official from-scratch ImageNet-1K recipe and 2012 training corpus; no "
                    "DanceTrack fine-tuning or external pretrain. Image-level duplicate inventory was unavailable.",
                    provenance_sources=["https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/vision_transformer.py",
                                        "https://github.com/pytorch/vision/tree/v0.21.0/references/classification#vit_b_16",
                                        "https://www.image-net.org/challenges/LSVRC/2012/",
                                        "https://arxiv.org/abs/2111.14690"],
                    download_basename=basename, grid=[GRID, GRID], native_patch_grid=[14, 14],
                    token_dim=DIM, projection="none", pooling="2x2 mean of final patch tokens, CLS discarded",
                    crop="clipped floor/ceil xyxy; direct bilinear square resize; ImageNet mean/std",
                    storage_dtype="float16", autocast="bfloat16", crop_batch=CROP_BATCH,
                    torchvision_optional_pyav_disabled=True, gt_read_during_extraction=False)
    json_dump(RUN / "source_audit.json", dict(
        status="PASS", checked_at=now(), project_commit=git_output(ROOT, "rev-parse", "HEAD"),
        protocol_sha256=sha256_file(PROTOCOL), s21_index_sha256=sha256_file(index),
        s21_source_sha256=recorded[str(S21 / "source_audit.json")], detector_checkpoint_sha256=checkpoint,
        counts=counts, sequences=audited, overlap=len(overlap), environment=upstream.environment(), backbone=backbone))
    print("S22b frozen data verified", counts, VI_SHA256, flush=True)


def sequence_data(sequence):
    folder = RUN / "tokens" / sequence
    with np.load(folder / "index.npz", allow_pickle=False) as index:
        return index["boxes"], index["offsets"], np.load(folder / "tokens.npy", mmap_mode="r", allow_pickle=False)


def extract(shard, physical, sequences):
    import cv2
    import torch
    from torch.nn import functional as F

    require_gpu(physical)
    cv2.setNumThreads(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("frozen extraction requests bf16")
    source = read(RUN / "source_audit.json")
    inputs = source["sequences"]["train"] | source["sequences"]["dev"]
    model, _ = visual_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    model.eval().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    batch = np.empty((CROP_BATCH, CROP, CROP, 3), dtype=np.uint8)

    @torch.inference_mode()
    def encode(count):
        rgb = torch.from_numpy(batch[:count]).cuda().permute(0, 3, 1, 2).float().div_(255)
        rgb = (rgb - mean) / std
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            patches = model.conv_proj(rgb).flatten(2).transpose(1, 2)
            cls = model.class_token.expand(count, -1, -1)
            encoded = model.encoder(torch.cat((cls, patches), dim=1))[:, 1:]
        spatial = encoded.transpose(1, 2).reshape(count, DIM, 14, 14).float()
        pooled = F.avg_pool2d(spatial, 2).flatten(2).transpose(1, 2).to(torch.float16)
        if not torch.isfinite(pooled).all().item():
            raise RuntimeError("nonfinite ViT crop feature")
        return pooled.cpu().numpy()

    for seq in sequences:
        start = time.monotonic()
        meta = inputs[seq]
        info, det = meta["image"], meta["detection"]
        cache = Path(det["path"])
        if sha256_file(cache) != det["sha256"]:
            raise RuntimeError(f"detector cache changed: {seq}")
        rows = cache_arrays(cache, det)
        lengths = [len(rows.get(frame, ())) for frame in range(1, det["frames"] + 1)]
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        boxes = np.concatenate([rows[i] for i in range(1, det["frames"] + 1) if i in rows])
        folder = RUN / "tokens" / seq
        folder.mkdir(parents=True)
        np.savez(folder / "index.npz", boxes=boxes, offsets=offsets)
        temp = folder / "tokens.partial.npy"
        features = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16,
                                            shape=(len(boxes), GRID * GRID, DIM))
        width, height = info["width"], info["height"]
        cursor = count = 0
        for index, (first, last) in enumerate(zip(offsets, offsets[1:]), 1):
            if first == last:
                continue
            path = Path(info["path"]) / "img1" / f"{index:08d}.jpg"
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (height, width):
                raise RuntimeError(f"invalid source image {path}")
            low = np.floor(boxes[first:last, :2]).astype(int).clip([0, 0], [width - 1, height - 1])
            high = np.ceil(boxes[first:last, 2:4]).astype(int).clip(low + 1, [width, height])
            for (x1, y1), (x2, y2) in zip(low, high):
                crop = cv2.resize(image[y1:y2, x1:x2], (CROP, CROP), interpolation=cv2.INTER_LINEAR)
                batch[count] = crop[:, :, ::-1]
                count += 1
                if count == CROP_BATCH:
                    features[cursor:cursor + count] = encode(count)
                    cursor += count
                    count = 0
        if count:
            features[cursor:cursor + count] = encode(count)
            cursor += count
        if cursor != len(boxes) or cursor != det["boxes"]:
            raise RuntimeError(f"crop count mismatch: {seq}")
        features.flush()
        del features
        temp.rename(folder / "tokens.npy")
        record = dict(sequence=seq, worker_id=shard, physical_gpu=physical, frames=det["frames"],
                      boxes=cursor, cache_sha256=det["sha256"], extractor_sha256=VI_SHA256,
                      gt_read=False, index_sha256=sha256_file(folder / "index.npz"),
                      tokens_sha256=sha256_file(folder / "tokens.npy"), elapsed_seconds=time.monotonic() - start)
        json_dump(folder / "summary.json", record)
        print(seq, record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "extract"))
    parser.add_argument("arguments", nargs="*")
    arguments = parser.parse_args()
    if arguments.action == "audit":
        audit()
    else:
        shard, index, *sequences = arguments.arguments
        extract(shard, int(index), sequences)
