#!/usr/bin/env python3
"""Frozen S35-rev2b paths, 6-arm list, UUID-only GPU safety wrappers, and shared helpers."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml


ID = "s35_rev2b_ca_bisam_full_overnight_20261212"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_ROOT = DATA / "datasets/dancetrack"
SUB_DIR = DATA / "submissions/s35_rev2b"

MOT = Path("/home/imc/anaconda3/envs/mot-det/bin/python")
SAM = DATA / "envs/sam2/bin/python"
SCORER = DATA / "envs/s01-motip/bin/python"

S26 = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209"
S27 = DATA / "runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209"
S34 = DATA / "runs/s34_thesis_paper_supplement_and_backup_20261212"
S35_V1 = DATA / "runs/s35_ca_bisam_native_sam21_mot_20261212"
S35_REV2 = DATA / "runs/s35_rev2_ca_bisam_persistent_sam21_20261212"
S35_V1_M3_TRAIN32_CKPT = S35_V1 / "stage_b/m3_train32.pt"

SAM2_REPO = DATA / "third_party/sam2"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_LARGE_CKPT = DATA / "weights/sam2/sam2.1_hiera_large.pt"
DINO_DIR = DATA / "weights/dinov2"
DINO_REPO = DINO_DIR / "dinov2_repo"
DINO_CKPT = DINO_DIR / "dinov2_vitb14_reg4_pretrain.pth"
EXPECTED_S26_DETECTOR_SHA256 = "72e3803d345f4b5ecb192cbc1b7bdee41c58bdd7ae63bfaa9b3f24a0a99693b2"

ARMS = (
    "S0_SAM2_NATIVE_BASE",
    "S1_CA_MEM_ONLINE",
    "S1_M3_ONLINE",
    "S2_CA_BI_ISLAND",
    "S3_RULE_CTRL",
    "S3_CA_BI_AMODAL",
)

CAL6_SEQS = [
    "dancetrack0001",
    "dancetrack0023",
    "dancetrack0049",
    "dancetrack0066",
    "dancetrack0080",
    "dancetrack0098",
]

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
    assert set(CAL6_SEQS).issubset(set(motion_train32))
    assert not (set(CAL6_SEQS) & set(motion_dev8))
    val25 = sorted(p.name for p in (S26 / "detector_features/val").iterdir() if p.is_dir())
    test35 = sorted(p.name for p in (S27 / "test_features").iterdir() if p.is_dir())
    return {
        "train40": train40,
        "motion_train32": motion_train32,
        "motion_dev8": motion_dev8,
        "cal6": list(CAL6_SEQS),
        "val25": val25,
        "test35": test35,
    }


def command(module, *args, mode="sam"):
    exe = {"mot": MOT, "sam": SAM, "scorer": SCORER}[mode]
    return [str(exe), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def freeze(label, choices=None):
    dest = RUN / "sources" / label
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for path in sorted((ROOT / "scripts").glob("s35r2b_*.py")):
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
        hard_stop_gpu_hours=limits["max_total_gpu_hours"],
        extra_storage_gib_max=limits["max_extra_data_disk_gib"],
        minimum_remaining_free_gib=50.0,
    )
    g.RUN = RUN
    g.SPEC = s
    g.GPU = GPU
    g.UUID = dict(UUID)
    old_env = g.env_for
    old_disk = g.disk_usage

    def s35r2b_env(cards=(), extra=None):
        env = old_env(cards, extra)
        if not cards:
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            for c in cards:
                if int(c) in GPU_FORBIDDEN or int(c) not in UUID:
                    raise RuntimeError(f"Forbidden physical GPU requested: {c}")
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(UUID[int(c)] for c in cards)
        env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{SAM2_REPO}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["TORCH_HOME"] = str(DATA / "cache/torch")
        return env

    def s35r2b_disk(fresh=False):
        res = dict(old_disk(fresh=fresh))
        extra_bytes = 0
        for d in (SUB_DIR,):
            if d.exists():
                extra_bytes += sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
        res["used_bytes"] += extra_bytes
        return res

    g.env_for = s35r2b_env
    g.disk_usage = s35r2b_disk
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
