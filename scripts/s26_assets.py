#!/usr/bin/env python3
"""Verify S26 inputs, prepare train40 COCO annotations, and lock PAFPN projection."""

import argparse
import configparser
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

sys.modules["av"] = None

import torch
import yaml

from run_s16_stage_a import GPU_UUIDS, PHYSICAL_GPUS, ROOT, git_output, sha256_file


PROTOCOL = ROOT / "manifests/protocols/s26_yolox_train40_realtime_and_motip_20261209.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / SPEC["protocol_id"]
REPORT = ROOT / SPEC["report_directory"]
DATASET = DATA / "datasets/dancetrack"
DOWNLOADS = DATA / "downloads/dancetrack"
UPSTREAM = Path(SPEC["upstream"]["detector_local_checkout"])
MOTIP_ROOT = Path(SPEC["upstream"]["motip_local_checkout"])
EXP = UPSTREAM / "exps/example/mot/yolox_dancetrack_val.py"
MOT17_CKPT = Path(SPEC["upstream"]["mot17_crowd_init_ckpt"])
VIT_WEIGHTS = DATA / "weights/s22b/vit_b_16-c867db91.pth"
VIT_SHA256 = SPEC["upstream"]["vit_weights_sha256"]
TEST_SEQMAP = DATA / "runs/s24_recal_test35_and_sportsmot_20261208/acquisition/dancetrack/official_test_seqmap.txt"

COCO_DIR = RUN / "data/dancetrack"
ANNOTATIONS = COCO_DIR / "annotations/train40_coco.json"
PAFPN_PROJ = RUN / "pafpn_proj.pt"
STEM_DIM = 320
FEATURE_DIM = 256
GRID = 7


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    tmp.replace(path)


def sha(path):
    return sha256_file(Path(path))


def visual_model():
    sys.modules["av"] = None
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    weights = ViT_B_16_Weights.IMAGENET1K_V1
    if sha(VIT_WEIGHTS) != VIT_SHA256:
        raise RuntimeError("official ImageNet-1K ViT weights differ from S26 lock")
    model = vit_b_16(weights=None)
    model.load_state_dict(torch.load(VIT_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    return model, weights


def experiment():
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from yolox.exp import get_exp

    return get_exp(str(EXP), None)


def sequence_meta(directory):
    conf = configparser.ConfigParser()
    with (directory / "seqinfo.ini").open() as handle:
        conf.read_file(handle)
    info = conf["Sequence"]
    frames = info.getint("seqLength")
    images = directory / info["imDir"]
    names = sorted(p.name for p in images.glob("*.jpg"))
    if info["name"] != directory.name or names != [f"{i:08d}.jpg" for i in range(1, frames + 1)]:
        raise RuntimeError(f"contiguous JPEG inventory mismatch in {directory}")
    return dict(
        path=str(directory.resolve()),
        image_dir=str(images.resolve()),
        frames=frames,
        width=info.getint("imWidth"),
        height=info.getint("imHeight"),
        gt_sha256=sha(directory / "gt/gt.txt"),
        seqinfo_sha256=sha(directory / "seqinfo.ini"),
    )


def verify_inventory():
    manifest = yaml.safe_load((ROOT / SPEC["data"]["manifest"]).read_text())
    source = {
        scope: {p.name: sequence_meta(p) for p in sorted((DATASET / scope).glob("dancetrack*"))}
        for scope in ("train", "val")
    }
    if [(len(rows), sum(x["frames"] for x in rows.values())) for rows in source.values()] != [(40, 41796), (25, 25508)]:
        raise RuntimeError("official train40/val25 counts differ from S26 protocol")
    forbidden = TEST_SEQMAP.read_text().split()[1:]
    train_names, val_names = set(source["train"]), set(source["val"])
    if train_names & val_names or (train_names | val_names) & set(forbidden) or len(forbidden) != 35:
        raise RuntimeError("DanceTrack split overlap or test35 roster mismatch")

    known = {key: {} for key in source}
    for name, spec in manifest["archives"].items():
        archive_path = DOWNLOADS / name
        if sha(archive_path) != spec["sha256"]:
            raise RuntimeError(f"DanceTrack archive checksum changed: {name}")
        scope = "val" if name.startswith("val") else "train"
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.namelist():
                p = Path(member)
                if p.name != "gt.txt" or p.parent.name != "gt" or p.parent.parent.name not in source[scope]:
                    continue
                seq = p.parent.parent.name
                if seq in known[scope]:
                    raise RuntimeError(f"duplicate GT member in {archive_path}: {seq}")
                with archive.open(member) as stream:
                    known[scope][seq] = hashlib.sha256(stream.read()).hexdigest()
    for scope in source:
        if known[scope] != {name: row["gt_sha256"] for name, row in source[scope].items()}:
            raise RuntimeError(f"extracted GT mismatch for {scope}")

    fit = sorted(train_names)[::8]
    suffixes = {name: [source["train"][name]["frames"] - 127, source["train"][name]["frames"]] for name in fit}
    if len(suffixes) != 5 or sum(b - a + 1 for a, b in suffixes.values()) != 640:
        raise RuntimeError("train40 calibration holdout does not match 5x128=640 frames")
    return source, suffixes, manifest


def build_train40_coco(train_meta):
    data = {"images": [], "annotations": [], "videos": [], "categories": [{"id": 1, "name": "person"}]}
    ANNOTATIONS.parent.mkdir(parents=True, exist_ok=True)
    (COCO_DIR / "train").mkdir(parents=True, exist_ok=True)
    for video_id, (seq, info) in enumerate(sorted(train_meta.items()), 1):
        src = Path(info["path"])
        link = COCO_DIR / "train" / seq
        if not link.is_symlink():
            link.symlink_to(src, target_is_directory=True)
        if link.resolve() != src:
            raise RuntimeError(f"unexpected train symlink: {link}")
        data["videos"].append({"id": video_id, "file_name": seq})
        offset = len(data["images"])
        frames = info["frames"]
        for frame in range(1, frames + 1):
            image_id = offset + frame
            data["images"].append(
                dict(
                    id=image_id,
                    video_id=video_id,
                    frame_id=frame,
                    file_name=f"{seq}/img1/{frame:08d}.jpg",
                    prev_image_id=image_id - 1 if frame > 1 else -1,
                    next_image_id=image_id + 1 if frame < frames else -1,
                    height=info["height"],
                    width=info["width"],
                )
            )
        with (src / "gt/gt.txt").open() as handle:
            for row in csv.reader(handle):
                frame, track = int(row[0]), int(row[1])
                bbox = [float(v) for v in row[2:6]]
                if not 1 <= frame <= frames or int(row[7]) != 1 or min(bbox[2:]) <= 0:
                    raise RuntimeError(f"unexpected train40 GT row in {seq}: {row}")
                data["annotations"].append(
                    dict(
                        id=len(data["annotations"]) + 1,
                        category_id=1,
                        image_id=offset + frame,
                        track_id=track,
                        bbox=bbox,
                        conf=float(row[6]),
                        iscrowd=0,
                        area=bbox[2] * bbox[3],
                    )
                )
    if len(data["images"]) != 41796:
        raise RuntimeError("unexpected train40 COCO image count")
    if not ANNOTATIONS.exists():
        tmp = ANNOTATIONS.with_suffix(".tmp")
        with tmp.open("w") as handle:
            json.dump(data, handle, separators=(",", ":"), allow_nan=False)
        tmp.replace(ANNOTATIONS)
    return dict(path=str(ANNOTATIONS), sha256=sha(ANNOTATIONS), images=len(data["images"]), annotations=len(data["annotations"]))


def build_pafpn_projection():
    if not PAFPN_PROJ.exists():
        gen = torch.Generator().manual_seed(SPEC["model_and_training_policy"]["seed"])
        mat = torch.randn(STEM_DIM, STEM_DIM, generator=gen, dtype=torch.float32)
        q, r = torch.linalg.qr(mat)
        signs = torch.sign(torch.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs
        proj = q[:, :FEATURE_DIM].contiguous()
        torch.save(proj, PAFPN_PROJ)
    proj = torch.load(PAFPN_PROJ, map_location="cpu", weights_only=True)
    err = float((proj.T @ proj - torch.eye(FEATURE_DIM)).abs().max())
    if proj.shape != (STEM_DIM, FEATURE_DIM) or err > 1e-5:
        raise RuntimeError("PAFPN orthonormal projection failed check")
    return dict(path=str(PAFPN_PROJ), sha256=sha(PAFPN_PROJ), shape=[STEM_DIM, FEATURE_DIM], max_ortho_err=err)


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError("Stage A source audit requires CUDA disabled")
    gpu_spec = SPEC["gpu_safety"]
    if (
        gpu_spec["physical_gpu_allowed"] != list(PHYSICAL_GPUS)
        or gpu_spec["physical_gpu_forbidden"] != [0, 5]
        or dict(gpu_spec["six_gpu_uuids"]) != GPU_UUIDS
    ):
        raise RuntimeError("S26 GPU whitelist differs from runtime hardware allowlist")
    RUN.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(RUN.parent).free
    if free_bytes < SPEC["budgets"]["minimum_remaining_free_gib"] * (1024 ** 3):
        raise RuntimeError(f"Insufficient free disk on {RUN.parent}: {free_bytes}")
    if git_output(UPSTREAM, "status", "--porcelain", "-uno"):
        raise RuntimeError("OC_SORT checkout contains uncommitted tracked edits")
    if git_output(MOTIP_ROOT, "status", "--porcelain", "-uno", "--", "TrackEval"):
        raise RuntimeError("TrackEval contains uncommitted tracked edits")

    mot17_sha = sha(MOT17_CKPT)
    if (
        not mot17_sha.startswith(SPEC["upstream"]["mot17_crowd_init_sha256"])
        or MOT17_CKPT.name in SPEC["upstream"]["forbidden_inputs"]
        or f"sha256:{mot17_sha}" in SPEC["upstream"]["forbidden_inputs"]
    ):
        raise RuntimeError("MOT17 init checkpoint mismatch or forbidden asset")

    exp = experiment()
    if (exp.depth, exp.width, exp.num_classes, tuple(exp.input_size), tuple(exp.test_size)) != (1.33, 1.25, 1, (800, 1440), (800, 1440)):
        raise RuntimeError("unexpected YOLOX-X config")
    model = exp.get_model()
    state = torch.load(MOT17_CKPT, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state, strict=True)
    del model, state

    vit_model, _ = visual_model()
    if (vit_model.image_size, vit_model.hidden_dim, vit_model.patch_size) != (224, 768, 16):
        raise RuntimeError("unexpected ViT-B/16 architecture")
    del vit_model

    source, suffixes, manifest = verify_inventory()
    coco = build_train40_coco(source["train"])
    proj = build_pafpn_projection()

    write(
        RUN / "input_inventory.json",
        dict(
            status="PASS",
            protocol_id=SPEC["protocol_id"],
            protocol_sha256=sha(PROTOCOL),
            project_commit=git_output(ROOT, "rev-parse", "HEAD"),
            ocsort_commit=git_output(UPSTREAM, "rev-parse", "HEAD"),
            trackeval_tree=git_output(MOTIP_ROOT, "rev-parse", "HEAD:TrackEval"),
            mot17_ckpt=dict(path=str(MOT17_CKPT), sha256=mot17_sha, bytes=MOT17_CKPT.stat().st_size, dancetrack_frames=0),
            vit_ckpt=dict(path=str(VIT_WEIGHTS), sha256=VIT_SHA256, bytes=VIT_WEIGHTS.stat().st_size),
            pafpn_proj=proj,
            train40_coco=coco,
            sequences=source,
            train40_calibration_suffixes=suffixes,
            official_source=manifest["source"],
            train_val_test_disjoint=True,
            test_inputs_read=False,
            sportsmot_read=False,
            free_disk_bytes=free_bytes,
        ),
    )
    print("S26 Stage A source/weight/split audit PASSED.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("audit",))
    if p.parse_args().action == "audit":
        audit()
