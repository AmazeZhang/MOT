#!/usr/bin/env python3
"""Frozen S34 paths, UUID-only GPU safety wrappers, and shared helpers."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml


ID = "s34_thesis_paper_supplement_and_backup_20261212"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
FIGURES = ROOT / "docs/thesis_paper_pack/figures"
BACKUP_DIR = DATA / "backups/thesis_convergence_20261212"

MOT = Path("/home/imc/anaconda3/envs/mot-det/bin/python")
SAM = DATA / "envs/sam2/bin/python"
FDTA_PY = DATA / "envs/fdta/bin/python"
SCORER = DATA / "envs/s01-motip/bin/python"

S21 = DATA / "runs/s21_clean_yolox_foundation_v2_20261207"
S26 = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209"
S27 = DATA / "runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209"
S28 = DATA / "runs/s28_yolox_vda_motip_v2_aligned_20261209"
S30 = DATA / "runs/s30_sam2_pixel_visibility_distillation_v2_20261210"
S31 = DATA / "runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210"
S32 = DATA / "runs/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211"
S33 = DATA / "runs/s33_vg_fsca_fast_slow_and_fdta_sota_20261211"
S27_SUB = DATA / "submissions/s27"

FDTA_REPO = DATA / "third_party/FDTA"
FDTA_DANCE_CKPT = DATA / "weights/fdta/DanceTrack.pth"
FDTA_SPORTS_CKPT = DATA / "weights/fdta/SportsMOT.pth"
SAM2_LARGE_CKPT = DATA / "weights/sam2/sam2.1_hiera_large.pt"
SAM2_SMALL_CKPT = DATA / "weights/sam2/sam2.1_hiera_small.pt"
BYTETRACK_ABLATION = S31 / "acquisition/ablation_candidate/bytetrack_ablation.pth.tar"

GPU = (1, 2, 3, 4, 6, 7)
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


def command(module, *args, mode="mot"):
    exe = {"mot": MOT, "sam": SAM, "fdta": FDTA_PY, "scorer": SCORER}[mode]
    return [str(exe), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def freeze(label, choices=None):
    dest = RUN / "sources" / label
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for path in sorted((ROOT / "scripts").glob("s34_*.py")):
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

    def s34_env(cards=(), extra=None):
        env = old_env(cards, extra)
        if not cards:
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            for c in cards:
                if c in (0, 5) or c not in UUID:
                    raise RuntimeError(f"Forbidden physical GPU requested: {c}")
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(UUID[int(c)] for c in cards)
        env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{FDTA_REPO}:{S26 / 'python_deps'}:{env.get('PYTHONPATH', '')}".rstrip(":")
        return env

    def s34_disk(fresh=False):
        res = dict(old_disk(fresh=fresh))
        extra_bytes = 0
        for d in (BACKUP_DIR, FIGURES):
            if d.exists():
                extra_bytes += sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
        res["used_bytes"] += extra_bytes
        return res

    g.env_for = s34_env
    g.disk_usage = s34_disk
    return g


def worker_device(physical):
    import torch

    if int(physical) in (0, 5) or int(physical) not in UUID:
        raise RuntimeError(f"Forbidden physical GPU: {physical}")
    expected = UUID[int(physical)]
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError(f"CUDA visibility mismatch: got {os.environ.get('CUDA_VISIBLE_DEVICES')}, expected {expected}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 logical GPU, saw {torch.cuda.device_count()}")
    return torch.device("cuda:0")
