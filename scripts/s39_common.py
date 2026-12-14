#!/usr/bin/env python3
"""Frozen S39 paths, DanceTrack splits, UUID-only GPU safety wrappers, and helpers."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml


ID = "s39_sam31_multiplex_amodal_m3_dancetrack_20261214"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_ROOT = DATA / "datasets/dancetrack"
SUB_DIR = DATA / "submissions/s39"

MOT = Path("/home/imc/anaconda3/envs/mot-det/bin/python")
SAM = DATA / "envs/sam2/bin/python"
DFINE = Path("/media/imc/data/mot-data/envs/dfine/bin/python")
SCORER = DATA / "envs/s01-motip/bin/python"
SAM31 = DATA / "envs/sam31/bin/python"

S26 = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209"
S27 = DATA / "runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209"
S34 = DATA / "runs/s34_thesis_paper_supplement_and_backup_20261212"
S36_V1 = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213"
S36_REV2 = DATA / "runs/s36_rev2_st_idc_unlock_and_test35_20261213"
S37 = DATA / "runs/s37_dfine_universal_amodal_sam_and_sportsmot_20261213"
S38 = DATA / "runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214"

S36_M3_TRAIN40_S73_CKPT = S36_V1 / "models/m3/m3_train40.pt"
SAM3_REPO = DATA / "third_party/sam3"
SAM31_WEIGHTS_DIR = DATA / "weights/sam31"
SAM31_CKPT = SAM31_WEIGHTS_DIR / "sam3.1_multiplex.pt"

ARMS = (
    "M31_A0_NATIVE_SAM31",
    "M31_A1_RULE_CTRL",
    "M31_A2_M3_ZERO_SHOT_SAM2",
    "M31_A2_M3_INDOMAIN",
    "M31_A3_KIN_LINK_CTRL",
    "M31_A4_ST_IDC_LINK",
    "M31_A5_ST_IDC_SPLIT_LINK",
)

SEEDS = (13, 37, 73)
TEST35_SEED = 73

GPU = (1, 2, 3, 4, 6, 7)
GPU_FORBIDDEN = (0, 5)
UUID = {
    1: "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e",
    2: "GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d",
    3: "GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b",
    4: "GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05",
    6: "GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d",
    7: "GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c",
}


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def spec():
    return yaml.safe_load(PROTOCOL.read_text())


def split_sequences():
    split_cfg = yaml.safe_load(SPLIT_MANIFEST.read_text())
    train40 = sorted(p.name for p in (S26 / "detector_features/train").iterdir() if p.is_dir())
    motion_train32 = list(split_cfg["motion_train"]["sequences"])
    motion_dev8 = list(split_cfg["motion_dev"]["sequences"])
    assert len(train40) == 40
    assert set(motion_train32).isdisjoint(set(motion_dev8))
    assert set(motion_train32) | set(motion_dev8) == set(train40)
    val25 = sorted(p.name for p in (S26 / "detector_features/val").iterdir() if p.is_dir())
    test35 = sorted(p.name for p in (S27 / "test_features").iterdir() if p.is_dir())
    assert len(val25) == 25 and len(test35) == 35
    return {
        "train40": train40,
        "motion_train32": motion_train32,
        "motion_dev8": motion_dev8,
        "val25": val25,
        "test35": test35,
    }


def command(module, *args, mode="sam31"):
    exe = {"mot": MOT, "sam": SAM, "dfine": DFINE, "scorer": SCORER, "sam31": SAM31}[mode]
    return [str(exe), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def tracked_script_paths():
    return sorted((ROOT / "scripts").glob("s39_*.py"))


def freeze(label, choices=None):
    dest = RUN / "sources" / label
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for path in tracked_script_paths():
        shutil.copyfile(path, dest / path.name)
        sources[str(path.relative_to(ROOT))] = sha(path)
    lock = dict(
        at=now(),
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        protocol_sha256=sha(PROTOCOL),
        sources=sources,
        choices=choices or {},
    )
    write(RUN / f"{label}_lock.json", lock)
    return lock


def next_guard_id(prefix: str) -> str:
    guards_dir = RUN / "guards"
    guards_dir.mkdir(parents=True, exist_ok=True)
    idx = 1
    while (guards_dir / f"{prefix}_r{idx}").exists():
        idx += 1
    return f"{prefix}_r{idx}"


def guard():
    import s26_guard as g

    s = spec()
    limits = s["resource_limits"]
    s["budgets"] = dict(
        hard_stop_wall_hours=limits["max_wall_clock_hours"],
        hard_stop_gpu_hours=limits["max_gpu_hours"],
        extra_storage_gib_max=limits["max_new_disk_gib"],
        minimum_remaining_free_gib=50.0,
    )
    g.RUN = RUN
    g.SPEC = s
    g.GPU = GPU
    g.UUID = dict(UUID)
    old_env = g.env_for
    old_disk = g.disk_usage

    def s39_env(cards=(), extra=None):
        env = old_env(cards, extra)
        if not cards:
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            for c in cards:
                if int(c) in GPU_FORBIDDEN or int(c) not in UUID:
                    raise RuntimeError(f"Forbidden physical GPU requested: {c}")
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(UUID[int(c)] for c in cards)
        env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{SAM3_REPO}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["TORCH_HOME"] = str(DATA / "cache/torch")
        env["HF_HOME"] = str(DATA / "cache/huggingface")
        env["UV_CACHE_DIR"] = str(DATA / "cache/uv")
        env["HF_HUB_OFFLINE"] = "1"
        return env

    def s39_disk(fresh=False):
        res = dict(old_disk(fresh=fresh))
        extra_bytes = 0
        for d in (SUB_DIR, DATA / "envs/sam31", SAM3_REPO):
            if d.exists():
                extra_bytes += sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and not p.is_symlink())
        res["used_bytes"] += extra_bytes
        return res

    g.env_for = s39_env
    g.disk_usage = s39_disk
    return g


def worker_device(physical):
    import torch

    p = int(physical)
    if p in GPU_FORBIDDEN or p not in UUID:
        raise RuntimeError(f"Forbidden physical GPU: {physical}")
    expected = UUID[p]
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError(f"CUDA visibility mismatch: got {os.environ.get('CUDA_VISIBLE_DEVICES')}, expected {expected}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 logical GPU, saw {torch.cuda.device_count()}")
    return torch.device("cuda:0")
