#!/usr/bin/env python3
"""Verify immutable S24 input lineage and extract the authorized external features."""

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from export_s20 import cache_arrays
from run_s16_stage_a import GPU_UUIDS, PHYSICAL_GPUS, ROOT, SPLIT_PATH, git_output, json_dump, now, sha256_file
import run_s20
from s22b_assets import CROP, CROP_BATCH, DIM, ENV, GRID, S21, SCORER, VI_SHA256, WEIGHTS, read, require_gpu, visual_model
from s23_assets import B0, B1, B2, STATIC, S22B
from s23_assets import RUN as S23

PROTOCOL = ROOT / "manifests/protocols/s24_recal_test35_and_sportsmot_20261208.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN = S23.parent / SPEC["protocol_id"]
B0M = "B0_KALMAN_MATCHED"
SEEDS = (13, 37, 73)
B_ARMS = ((B0M, 0), (STATIC, 0), *((arm, seed) for seed in SEEDS for arm in (B1, B2)))
EXT_ARMS = ((B0, 0), *B_ARMS)
BASE, RECAL, STRICT = "S23_BASE", "RECAL_PENALIZED", "STRICT_HIGH_EMIT"


def key(condition, seed):
    return f"{condition}_s{seed}"


def report_index(path):
    content = read(path / "artifacts.json")
    return {item["path"]:item["sha256"] for item in content["files"] if item["location"]=="server"}


def checked(path, index):
    if sha256_file(path) != index[str(path)]:
        raise RuntimeError(f"archive SHA mismatch: {path}")
    return read(path)


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source audit requires CUDA disabled")
    prev_dir = (ROOT / SPEC["predecessors"]["s23_report"]).parent
    prev_index = report_index(prev_dir)
    s22_report = ROOT/"reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207"
    s22_index = report_index(s22_report)
    s21_report = (ROOT / SPEC["predecessors"]["s21_report"]).parent
    s21_index = report_index(s21_report)
    source = checked(S23/"source_audit.json", prev_index)
    prior = checked(S23/"runtime_lock.json", prev_index)
    previous = checked(S23/"pipeline_result.json", prev_index)
    if previous["status"] != "COMPLETED" or previous["stop_stage"] != "E":
        raise RuntimeError("S23 predecessor has no completed Stage E")
    if set(SPEC["gpu_safety"]["six_gpu_uuids"].items()) != set(GPU_UUIDS.items()) or SPEC["gpu_safety"]["physical_gpu_forbidden"] != [0,5]:
        raise RuntimeError("GPU UUID policy differs")
    old_source = checked(S22B/"source_audit.json", s22_index)
    s21 = read(s21_report/"run_manifest.json")["training"][SPEC["data_and_reuse"]["reused_immutable_assets"]["detector_condition"]]
    s21_path = Path(s21["checkpoint"])
    if not sha256_file(s21_path) == s21["checkpoint_sha256"] == s21_index[str(s21_path)] == source["s21_detector"]["sha256"]:
        raise RuntimeError("S21 detector digest differs")
    frozen = SPEC["data_and_reuse"]["reused_immutable_assets"]
    coco = Path(frozen["coco_only_detector_ckpt"])
    if sha256_file(coco) != frozen["coco_only_detector_sha256"] or sha256_file(WEIGHTS) != frozen["vit_weights_sha256"]:
        raise RuntimeError("COCO-only detector or ViT digest differs")
    if git_output(run_s20.UPSTREAM,"rev-parse","HEAD") != source["sources"]["ocsort_commit"] or git_output(run_s20.UPSTREAM,"status","--porcelain","-uno"):
        raise RuntimeError("s21 detector/OC-SORT source checkout differs")
    trackeval = RUN.parents[1]/"third_party/MOTIP"
    if (git_output(trackeval,"rev-parse","HEAD:TrackEval") != source["sources"]["trackeval_tree"]
            or git_output(trackeval,"status","--porcelain","-uno","--","TrackEval")):
        raise RuntimeError("scoring source differs")
    verified = {}
    for scope, entries in source["sequences"].items():
        archived = S23 if scope=="val" else S22B
        index = prev_index if scope=="val" else s22_index
        verified[scope] = {}
        for seq, item in entries.items():
            folder = archived/"tokens"/seq
            receipt = checked(folder/"summary.json", index)
            for name, field in (("index.npz","index_sha256"),("tokens.npy","tokens_sha256")):
                p = folder/name
                if not sha256_file(p) == index[str(p)] == receipt[field]:
                    raise RuntimeError(f"frozen cached token data changed: {seq}")
            meta = item if scope=="val" else item["image"]
            if receipt["frames"]!=meta["frames"] or receipt["gt_read"] or receipt["extractor_sha256"]!=VI_SHA256:
                raise RuntimeError(f"frozen token coverage or lineage differs: {seq}")
            verified[scope][seq] = dict(meta, token_folder=str(folder), token_sha256=receipt["tokens_sha256"])
    checkpoints = {}
    for condition, seed in B_ARMS:
        if condition in (B0M,STATIC):
            continue
        arm = key(condition,seed)
        if seed==13:
            info=source["seed13"][condition]
            checkpoint = Path(info["checkpoint"])
            digest = info["sha256"]
            wanted = s22_index[str(checkpoint)]
            calibration = info["calibration"]
        else:
            train = prior["training"][arm]["run_id"]
            row=checked(S23/"train"/train/"summary.json", prev_index)
            checkpoint, digest=Path(row["checkpoint"]),row["checkpoint_sha256"]
            wanted = prev_index[str(checkpoint)]
            cal=checked(S23/"calibration"/prior["calibration"][arm]["run_id"]/"summary.json",prev_index)
            calibration=cal["selected"]
        if not sha256_file(checkpoint)==digest==wanted:
            raise RuntimeError(f"S24 seed weight changed: {arm}")
        checkpoints[arm]=dict(path=str(checkpoint),sha256=digest,calibration=calibration)
    if len(checkpoints)!=6 or [len(verified[s]) for s in ("train","dev","val")] != [32,8,25]:
        raise RuntimeError("input coverage differs")
    base_refs={}
    for scope in ("dev","val"):
        path=S23/f"official_{scope}"/"score_bundle.json"
        previous=checked(path,prev_index)
        arms={key(B0,0),key(STATIC,0),*checkpoints}
        if not arms <= previous["scores"].keys():
            raise RuntimeError("S23 authoritative baseline scope differs")
        base_refs[scope]=dict(path=str(path),sha256=prev_index[str(path)],arms=sorted(arms))
    write=dict(status="PASS", checked_at=now(), project_commit=git_output(ROOT,"rev-parse","HEAD"),
               protocol_sha256=sha256_file(PROTOCOL), split_sha256=sha256_file(SPLIT_PATH), sequences=verified,
               checkpoints=checkpoints, base_refs=base_refs, source_software=source["sources"],
               detector={"s21":dict(path=str(s21_path),sha256=s21["checkpoint_sha256"]),
                         "coco":dict(path=str(coco),sha256=frozen["coco_only_detector_sha256"])},
               vit=old_source["backbone"], test35_roster=list(SPEC["phase2_stage_c_test35_policy"]["arms_to_package"]),
               historical_data_reuse="S23 val25 reused for prescribed policy choice; score cutoffs fit only train32.")
    json_dump(RUN/"source_audit.json",write)
    print("Frozen S21/S22b/S23 six weights and 65 sequence caches verified",flush=True)


def external_metadata(scope):
    package = "dancetrack" if scope == "test" else "sportsmot"
    rec=read(RUN/"acquisition"/package/"result.json")
    if rec["status"]!="AVAILABLE":
        raise RuntimeError(f"{scope} unavailable")
    return rec["sequences"][scope]


def external_root(scope, detector):
    if scope not in ("test","sports_train","sports_val") or detector not in ("s21","coco"):
        raise ValueError("unapproved external split or detector")
    return RUN/"external"/scope/detector


def sequence_data(scope, name, detector="s21"):
    if scope in ("train","dev","val"):
        folder=Path(read(RUN/"source_audit.json")["sequences"][scope][name]["token_folder"])
    else:
        folder=external_root(scope,detector)/"tokens"/name
    with np.load(folder/"index.npz",allow_pickle=False) as arrays:
        return arrays["boxes"],arrays["offsets"],np.load(folder/"tokens.npy",mmap_mode="r",allow_pickle=False)


def metadata(scope):
    if scope in ("train","dev","val"):
        return read(RUN/"source_audit.json")["sequences"][scope]
    return external_metadata(scope)

def detect(scope, detector, physical, sequences):
    import torch
    import cv2

    require_gpu(physical)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Both val workers read JPEGs with OpenCV. Disable the broken optional video backend.
    sys.modules["av"] = None
    exp = run_s20.experiment()
    from yolox.data import ValTransform
    from yolox.utils import postprocess

    source = read(RUN / "source_audit.json")
    lock = source["detector"][detector]
    dataset = external_metadata(scope)
    path = Path(lock["path"])
    if sha256_file(path) != lock["sha256"] or tuple(exp.test_size) != (800, 1440):
        raise RuntimeError("S21 detector asset or image size differs")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if detector == "coco":
        exp.num_classes = 80
    model = exp.get_model()
    model.load_state_dict(state["model"], strict=True)
    del state
    model.cuda().eval()
    transform = ValTransform(rgb_means=(.485, .456, .406), std=(.229, .224, .225))
    for seq in sequences:
        meta = dataset[seq]
        root = Path(meta["path"]) / "img1"
        folder = external_root(scope, detector) / "detections" / seq
        folder.mkdir(parents=True)
        destination = folder / "detections.csv"
        height, width = meta["height"], meta["width"]
        scale = min(exp.test_size[0] / height, exp.test_size[1] / width)
        count = empty = 0
        began = time.monotonic()
        with destination.open("x", newline="") as stream, torch.inference_mode():
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("frame", "det_id", "x1", "y1", "x2", "y2", "score", "class_id"))
            for frame in range(1, meta["frames"] + 1):
                image = cv2.imread(str(root / f"{frame:0{meta['digits']}d}.jpg"))
                if image is None or image.shape[:2] != (height, width):
                    raise RuntimeError(f"invalid val image {seq}/{frame}")
                prepared, _ = transform(image, None, exp.test_size)
                tensor = torch.from_numpy(prepared)[None].cuda()
                raw = model(tensor)
                if detector == "coco":
                    # Project the official COCO head to class 0 (person) before shared NMS.
                    raw = raw[..., :6]
                results = postprocess(raw, 1, .10, .70)[0]
                if results is None:
                    empty += 1
                    continue
                boxes = results[:, :4].cpu().numpy() / scale
                scores = (results[:, 4] * results[:, 5]).cpu().numpy()
                for i, (box, score) in enumerate(zip(boxes, scores)):
                    writer.writerow((frame, i, *(float(x) for x in box), float(score), 0))
                count += len(boxes)
        result = dict(path=str(destination), sha256=sha256_file(destination), frames=meta["frames"],
                      boxes=count, empty_frames=empty, gt_read=False, physical_gpu=physical,
                      checkpoint_sha256=lock["sha256"], detector=detector, precision="fp32", elapsed_seconds=time.monotonic() - began)
        cache_arrays(destination, result)
        json_dump(folder / "summary.json", result)
        print(seq, meta["frames"], count, round(result["elapsed_seconds"], 3), flush=True)


def extract(scope, detector, physical, sequences):
    import cv2
    import torch
    from torch.nn import functional as F

    require_gpu(physical)
    cv2.setNumThreads(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("frozen ViT extraction requests bf16")
    dataset = external_metadata(scope)
    model, _ = visual_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    model.eval().cuda()
    mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
    batch = np.empty((CROP_BATCH, CROP, CROP, 3), dtype=np.uint8)

    @torch.inference_mode()
    def encode(count):
        rgb = torch.from_numpy(batch[:count]).cuda().permute(0, 3, 1, 2).float().div_(255)
        rgb = (rgb - mean) / std
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            patches = model.conv_proj(rgb).flatten(2).transpose(1, 2)
            cls = model.class_token.expand(count, -1, -1)
            output = model.encoder(torch.cat((cls, patches), dim=1))[:, 1:]
        spatial = output.transpose(1, 2).reshape(count, DIM, 14, 14).float()
        pooled = F.avg_pool2d(spatial, 2).flatten(2).transpose(1, 2).to(torch.float16)
        if not torch.isfinite(pooled).all().item():
            raise RuntimeError("nonfinite val ViT crop token")
        return pooled.cpu().numpy()

    for seq in sequences:
        began = time.monotonic()
        info = dataset[seq]
        det = read(external_root(scope, detector) / "detections" / seq / "summary.json")
        cache = Path(det["path"])
        if sha256_file(cache) != det["sha256"] or det["gt_read"] or info["frames"] != det["frames"]:
            raise RuntimeError(f"invalid val detection input: {seq}")
        rows = cache_arrays(cache, det)
        offsets = np.r_[0, np.cumsum([len(rows.get(i, ())) for i in range(1, det["frames"] + 1)], dtype=np.int64)]
        boxes = np.concatenate([rows[i] for i in range(1, det["frames"] + 1) if i in rows])
        folder = external_root(scope, detector) / "tokens" / seq
        folder.mkdir(parents=True)
        np.savez(folder / "index.npz", boxes=boxes, offsets=offsets)
        partial = folder / "tokens.partial.npy"
        tokens = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(len(boxes), GRID * GRID, DIM))
        width, height = info["width"], info["height"]
        cursor = count = 0
        for frame, (first, last) in enumerate(zip(offsets, offsets[1:]), 1):
            if first == last:
                continue
            path = Path(info["path"]) / "img1" / f"{frame:0{info['digits']}d}.jpg"
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (height, width):
                raise RuntimeError(f"invalid val image {path}")
            low = np.floor(boxes[first:last, :2]).astype(int).clip([0, 0], [width-1, height-1])
            high = np.ceil(boxes[first:last, 2:4]).astype(int).clip(low + 1, [width, height])
            for (x1, y1), (x2, y2) in zip(low, high):
                batch[count] = cv2.resize(image[y1:y2, x1:x2], (CROP, CROP), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                count += 1
                if count == CROP_BATCH:
                    tokens[cursor:cursor + count] = encode(count)
                    cursor += count
                    count = 0
        if count:
            tokens[cursor:cursor + count] = encode(count)
            cursor += count
        if cursor != det["boxes"]:
            raise RuntimeError(f"external crop row count mismatch: {seq}")
        tokens.flush()
        del tokens
        partial.rename(folder / "tokens.npy")
        row = dict(sequence=seq, frames=info["frames"], boxes=cursor, gt_read=False,
                   physical_gpu=physical, cache_sha256=det["sha256"], extractor_sha256=VI_SHA256,
                   index_sha256=sha256_file(folder / "index.npz"), tokens_sha256=sha256_file(folder / "tokens.npy"),
                   elapsed_seconds=time.monotonic() - began)
        json_dump(folder / "summary.json", row)
        print(seq, row["frames"], cursor, round(row["elapsed_seconds"], 3), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("audit","detect","extract"))
    parser.add_argument("args",nargs="*")
    args=parser.parse_args()
    if args.action=="audit":
        audit()
    else:
        scope, detector, physical, *seqs=args.args
        (detect if args.action=="detect" else extract)(scope,detector,int(physical),seqs)
