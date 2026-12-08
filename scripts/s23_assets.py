#!/usr/bin/env python3
"""Lock S23 inputs and prepare annotation-free val25 detector/crop caches."""

import argparse
import configparser
import csv
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import yaml

from export_s20 import cache_arrays
from run_s16_stage_a import (
    GPU_UUIDS, PHYSICAL_GPUS, RAW_DANCE_ROOT, ROOT, SPLIT_PATH, git_output, json_dump, now, sha256_file,
)
import run_s20
from s22b_assets import (
    CROP, CROP_BATCH, DIM, ENV, GRID, S21, SCORER, VI_SHA256, WEIGHTS, read, require_gpu, visual_model,
)
from s22b_assets import RUN as S22B

PROTOCOL = ROOT / "manifests/protocols/s23_b2_confirm_and_scale_20261208.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN = S22B.parent / SPEC["protocol_id"]
B0 = "B0_OCSORT_USEBYTE"
STATIC = "B1a_VIT_STATIC_BYTE"
B1 = "B1_WHOLEBOX_VIT"
B2 = "B2_VDA_MASK_ONLY"
MASK = "B2_MASK_POOL_UNIFORM_MEM"
QMEM = "B2_QMEM_ONLY_WHOLEBOX"
LONG = ("B1_LONG", "B2_LONG")
REFERENCE = "YOLOX_MOT17CH_TRAIN32_CLEAN__OCSORT_060_USEBYTE"
POLICY = SPEC["model_and_training_policy"]["conditions"]
HISTORICAL_VAL = (
    "reports/baselines/g1_ocsort_val_20261111/README.md",
    "docs/s16_research_review_20261201.md",
    "docs/progress_log.md",
)


def indexed_paths(report):
    return {item["path"]: item["sha256"] for item in read(report / "artifacts.json")["files"]
            if item["location"] == "server"}


def checked(path, index):
    if sha256_file(path) != index[str(path)]:
        raise RuntimeError(f"archived SHA-256 changed: {path}")
    return read(path)


def inventory_val():
    rows = {}
    root = RAW_DANCE_ROOT / SPEC["data"]["holdout_val_split"]
    if root.name != "val":
        raise RuntimeError("only official val inventory is authorized")
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not directory.name.startswith("dancetrack"):
            continue
        config = configparser.ConfigParser()
        info = directory / "seqinfo.ini"
        if not config.read(info):
            raise RuntimeError(f"missing sequence metadata: {directory.name}")
        fields = config["Sequence"]
        frames = fields.getint("seqLength")
        images = sorted((directory / "img1").glob("*.jpg"))
        if (fields["name"] != directory.name or len(images) != frames
                or any(path.stem != f"{i:08d}" for i, path in enumerate(images, 1))):
            raise RuntimeError(f"invalid val25 image inventory: {directory.name}")
        rows[directory.name] = dict(path=str(directory.resolve()), frames=frames,
                                    width=fields.getint("imWidth"), height=fields.getint("imHeight"),
                                    seqinfo_sha256=sha256_file(info))
    return rows


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("S23 audit starts with CUDA disabled")
    safety, spec = SPEC["gpu_safety"], SPEC["data"]
    if (sha256_file(SPLIT_PATH) != spec["train_dev_split_sha256"]
            or safety["physical_gpu_allowed"] != PHYSICAL_GPUS
            or safety["physical_gpu_forbidden"] != [0, 5] or safety["six_gpu_uuids"] != GPU_UUIDS):
        raise RuntimeError("split or UUID lock differs")
    free = shutil.disk_usage(RUN.parent).free
    if free < SPEC["budgets"]["minimum_remaining_free_gib"] * 2**30:
        raise RuntimeError("insufficient free data disk capacity")
    prev_report = (ROOT / SPEC["predecessors"]["s22b_report"]).parent
    detector_report = (ROOT / SPEC["predecessors"]["s21_report"]).parent
    prev_index, detector_index = indexed_paths(prev_report), indexed_paths(detector_report)
    previous = read(prev_report / "run_manifest.json")
    seed13 = {}
    terminal = checked(S22B / "pipeline_result.json", prev_index)
    previous_lock = checked(S22B / "runtime_lock.json", prev_index)
    previous_source = checked(S22B / "source_audit.json", prev_index)
    if (terminal != previous["terminal"] or terminal["status"] != "COMPLETED" or terminal["stop_stage"] != "E"
            or previous["gate"]["qualifying_conditions"] != [B2] or previous.get("lock") != previous_lock):
        raise RuntimeError("S22b authority differs from the verified Stage E record")
    native = read(detector_report / "run_manifest.json")
    native_terminal = checked(S21 / "pipeline_result.json", detector_index)
    if native_terminal != native["terminal"] or native["gate"]["decision"] != "FOUNDATION_GATE_MET":
        raise RuntimeError("S21 foundation does not match archived selection")
    checkpoint_info = native["training"][SPEC["predecessors"]["s21_selected_detector"]]
    detector = Path(checkpoint_info["checkpoint"])
    detector_sha = sha256_file(detector)
    if detector_sha != detector_index[str(detector)] or detector_sha != checkpoint_info["checkpoint_sha256"]:
        raise RuntimeError("S21 clean detector cannot be verified")
    if (sha256_file(WEIGHTS) != SPEC["visual_token_extractor"]["primary_backbone"]["weights_sha256_expected"]
            or previous_source["backbone"]["sha256"] != VI_SHA256):
        raise RuntimeError("ImageNet-1K ViT weight hash mismatch")
    source_code = {
        "ocsort_commit": git_output(run_s20.UPSTREAM, "rev-parse", "HEAD"),
        "ocsort_status": git_output(run_s20.UPSTREAM, "status", "--porcelain", "-uno"),
        "trackeval_commit": git_output(RUN.parents[1] / "third_party/MOTIP", "rev-parse", "HEAD"),
        "trackeval_tree": git_output(RUN.parents[1] / "third_party/MOTIP", "rev-parse", "HEAD:TrackEval"),
    }
    if source_code["ocsort_status"] or any(source_code[key] != previous_lock["software"][key]
                                           for key in ("ocsort_commit", "trackeval_commit", "trackeval_tree")):
        raise RuntimeError("frozen detector/tracker/evaluator checkout differs from S22b")
    all_data = previous_source["sequences"]
    split = yaml.safe_load(SPLIT_PATH.read_text())
    val = inventory_val()
    data = {"train": all_data["train"], "dev": all_data["dev"], "val": val}
    if any(set(data[a]) & set(data[b]) for a, b in (("train", "dev"), ("train", "val"), ("dev", "val"))):
        raise RuntimeError("split sequence-membership overlap")
    counts = {}
    for scope in ("train", "dev"):
        group = data[scope]
        raw_scope = split[f"motion_{scope}"]["sequences"]
        if set(group) != set(raw_scope):
            raise RuntimeError("frozen training or development membership mismatch")
        counts[scope] = dict(sequences=len(group), frames=sum(x["image"]["frames"] for x in group.values()),
                             boxes=sum(x["detection"]["boxes"] for x in group.values()))
        for seq, entry in group.items():
            cached = entry["detection"]
            dd = Path(cached["path"])
            if sha256_file(dd) != cached["sha256"] or cached["sha256"] != detector_index[str(dd)]:
                raise RuntimeError(f"S21 detection cache changed: {seq}")
            folder = S22B / "tokens" / seq
            summary = checked(folder / "summary.json", prev_index)
            for name, field in (("tokens.npy", "tokens_sha256"), ("index.npz", "index_sha256")):
                asset = folder / name
                if sha256_file(asset) != summary[field] or summary[field] != prev_index[str(asset)]:
                    raise RuntimeError(f"S22b feature changed: {asset}")
            boxes, offsets, tokens = sequence_data(scope, seq)
            if (summary["gt_read"] or summary["cache_sha256"] != cached["sha256"]
                    or summary["extractor_sha256"] != VI_SHA256 or len(offsets) != cached["frames"] + 1
                    or offsets[-1] != len(boxes) or len(boxes) != cached["boxes"]
                    or tokens.shape != (len(boxes), 49, 768) or tokens.dtype != np.float16):
                raise RuntimeError(f"invalid S22b token geometry or provenance: {seq}")
    counts["val"] = dict(sequences=len(val), frames=sum(x["frames"] for x in val.values()))
    if [(counts[k]["sequences"], counts[k]["frames"]) for k in data] != [(32, 34231), (8, 7565), (25, 25508)]:
        raise RuntimeError("S23 split size differs from frozen specification")
    official = checked(S22B / "official_dev8" / "summary.json", prev_index)
    b0 = checked(S21 / "official_dev8" / "summary.json", detector_index)[REFERENCE]
    frozen_tuple = spec["reused_assets_must_verify_sha256_and_never_mutate"]["s22b_seed13_calibrated_tuple"]
    for arm in (B1, B2):
        name = previous_lock["training"][arm]["run_id"]
        proof = checked(S22B / "train" / name / "summary.json", prev_index)
        checkpoint = Path(proof["checkpoint"])
        cfg = previous_lock["calibration"][arm]["run_id"]
        cal = checked(S22B / "calibration" / cfg / "summary.json", prev_index)
        if (sha256_file(checkpoint) != prev_index[str(checkpoint)] or proof["checkpoint_sha256"] != prev_index[str(checkpoint)]
                or cal["selected"] != frozen_tuple or proof["seed"] != 13 or proof["cpu_reload_difference"] != 0):
            raise RuntimeError(f"S22b seed 13 checkpoint or calibration mismatch: {arm}")
        seed13[arm] = dict(checkpoint=str(checkpoint), sha256=proof["checkpoint_sha256"], train_run_id=name,
                           calibration=frozen_tuple, inherited_eval=previous_lock["evaluation"][arm]["run_id"])
    static = checked(S22B / "calibration" / previous_lock["calibration"][STATIC]["run_id"] / "summary.json", prev_index)
    if static["selected"] != frozen_tuple:
        raise RuntimeError("S22b static calibration differs from frozen tuple")
    note = dict(
        val_project_previously_evaluated=True,
        val_prior_uses=["G1 full val25 OC-SORT", "S16 Stage B1 full val25 MOTIP"],
        evidence_paths=list(HISTORICAL_VAL),
        allowed_scope="one-shot S23 fixed-policy held-out evaluation; no S23 fitting, tuning, or selection on val25",
        train_stage_a_prefix="dancetrack0001 is motion_train32; also verify first actual motion_dev8 sequence",
        official_seed13_hota={arm: official[arm]["COMBINED_SEQ"]["HOTA"] for arm in (STATIC, B1, B2)},
        frozen_reference_metadata_note="Use exact archived metrics where narrative predecessor floats differ; retain 48.741 LONG cutoff.",
        results_inspected=False,
    )
    payload = dict(status="PASS", checked_at=now(), project_commit=git_output(ROOT, "rev-parse", "HEAD"),
                   protocol_sha256=sha256_file(PROTOCOL), counts=counts, sequences=data, seed13=seed13,
                   s21_detector=dict(path=str(detector), sha256=detector_sha, condition=checkpoint_info.get("condition", SPEC["predecessors"]["s21_selected_detector"])),
                   s22b_vit=dict(previous_source["backbone"], weight_path=str(WEIGHTS)),
                   gpu_policy=safety, sources=source_code, free_bytes=free, disclosure=note,
                   inherited_source_paths=dict(dev8=str(S22B / "official_dev8" / "summary.json"),
                                               b0=str(S21 / "official_dev8" / "summary.json")),
                   inherited_hota_b0=b0["COMBINED_SEQ"]["HOTA"])
    json_dump(RUN / "source_audit.json", payload)
    print("S23 archived inputs verified", counts, flush=True)


def sequence_data(scope, name):
    folder = (RUN if scope == "val" else S22B) / "tokens" / name
    with np.load(folder / "index.npz", allow_pickle=False) as f:
        return f["boxes"], f["offsets"], np.load(folder / "tokens.npy", mmap_mode="r", allow_pickle=False)


def detect(physical, sequences):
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
    lock = source["s21_detector"]
    path = Path(lock["path"])
    if sha256_file(path) != lock["sha256"] or tuple(exp.test_size) != (800, 1440):
        raise RuntimeError("S21 detector asset or image size differs")
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = exp.get_model()
    model.load_state_dict(state["model"], strict=True)
    del state
    model.cuda().eval()
    transform = ValTransform(rgb_means=(.485, .456, .406), std=(.229, .224, .225))
    for seq in sequences:
        meta = source["sequences"]["val"][seq]
        root = Path(meta["path"]) / "img1"
        folder = RUN / "detections" / seq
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
                image = cv2.imread(str(root / f"{frame:08d}.jpg"))
                if image is None or image.shape[:2] != (height, width):
                    raise RuntimeError(f"invalid val image {seq}/{frame}")
                prepared, _ = transform(image, None, exp.test_size)
                tensor = torch.from_numpy(prepared)[None].cuda()
                results = postprocess(model(tensor), 1, .10, .70)[0]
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
                      checkpoint_sha256=lock["sha256"], precision="fp32", elapsed_seconds=time.monotonic() - began)
        cache_arrays(destination, result)
        json_dump(folder / "summary.json", result)
        print(seq, meta["frames"], count, round(result["elapsed_seconds"], 3), flush=True)


def extract(physical, sequences):
    import cv2
    import torch
    from torch.nn import functional as F

    require_gpu(physical)
    cv2.setNumThreads(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("frozen ViT extraction requests bf16")
    scope = read(RUN / "source_audit.json")["sequences"]["val"]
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
        info = scope[seq]
        det = read(RUN / "detections" / seq / "summary.json")
        cache = Path(det["path"])
        if sha256_file(cache) != det["sha256"] or det["gt_read"] or info["frames"] != det["frames"]:
            raise RuntimeError(f"invalid val detection input: {seq}")
        rows = cache_arrays(cache, det)
        offsets = np.r_[0, np.cumsum([len(rows.get(i, ())) for i in range(1, det["frames"] + 1)], dtype=np.int64)]
        boxes = np.concatenate([rows[i] for i in range(1, det["frames"] + 1) if i in rows])
        folder = RUN / "tokens" / seq
        folder.mkdir(parents=True)
        np.savez(folder / "index.npz", boxes=boxes, offsets=offsets)
        partial = folder / "tokens.partial.npy"
        tokens = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(len(boxes), GRID * GRID, DIM))
        width, height = info["width"], info["height"]
        cursor = count = 0
        for frame, (first, last) in enumerate(zip(offsets, offsets[1:]), 1):
            if first == last:
                continue
            path = Path(info["path"]) / "img1" / f"{frame:08d}.jpg"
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
            raise RuntimeError(f"val crop row count mismatch: {seq}")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "detect", "extract"))
    parser.add_argument("arguments", nargs="*")
    args = parser.parse_args()
    if args.action == "audit":
        audit()
    else:
        physical, *sequences = args.arguments
        (detect if args.action == "detect" else extract)(int(physical), sequences)
