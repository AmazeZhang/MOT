#!/usr/bin/env python3
"""Frozen S38 paths, DanceTrack & SportsMOT splits, UUID-only GPU safety wrappers, and helpers."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml


ID = "s38_sam2_tms_coi_sota_and_phase2_closure_20261214"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_ROOT = DATA / "datasets/dancetrack"
SPORTS_ROOT = DATA / "datasets/sportsmot"
SPORTS_ACQ = DATA / "runs/s24_recal_test35_and_sportsmot_20261208/acquisition/sportsmot/result.json"
SUB_DIR = DATA / "submissions/s38"
SUB_SPORTS_DIR = DATA / "submissions/s38_sportsmot"
BACKUP_DIR = DATA / "backups/phase2_closure_20261214"
FIGURES_DIR = ROOT / "docs/thesis_paper_pack/figures"

MOT = Path("/home/imc/anaconda3/envs/mot-det/bin/python")
SAM = DATA / "envs/sam2/bin/python"
SCORER = DATA / "envs/s01-motip/bin/python"
DFINE = DATA / "envs/dfine/bin/python"

S26 = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209"
S27 = DATA / "runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209"
S30 = DATA / "runs/s30_sam2_pixel_visibility_distillation_v2_20261210"
S32 = DATA / "runs/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211"
S33 = DATA / "runs/s33_vg_fsca_fast_slow_and_fdta_sota_20261211"
S34 = DATA / "runs/s34_thesis_paper_supplement_and_backup_20261212"
S35_V1 = DATA / "runs/s35_ca_bisam_native_sam21_mot_20261212"
S35_REV2 = DATA / "runs/s35_rev2_ca_bisam_persistent_sam21_20261212"
S35_REV2B = DATA / "runs/s35_rev2b_ca_bisam_full_overnight_20261212"
S36_V1 = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213"
S36_REV2 = DATA / "runs/s36_rev2_st_idc_unlock_and_test35_20261213"
S37 = DATA / "runs/s37_dfine_universal_amodal_sam_and_sportsmot_20261213"

SAM2_REPO = DATA / "third_party/sam2"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_LARGE_CKPT = DATA / "weights/sam2/sam2.1_hiera_large.pt"
S36_M3_TRAIN32_CKPT = S36_V1 / "models/m3/m3_train32.pt"

SPORTS_DET_T45 = S37 / "dfine_det/sports_train45"
SPORTS_DET_V45 = S37 / "dfine_det/sports_val45"
SPORTS_DET_H5 = S37 / "dfine_det/sports_holdout5_cal"

DANCE_ARMS = (
    "V2_A0_TMS_COI_SAM2",
    "V2_A1_RULE_CTRL",
    "V2_A2_TMS_COI_M3_ONLINE",
    "V2_A3_TMS_COI_KIN_LINK",
    "V2_A4_TMS_COI_ST_IDC",
    "V2_A5_TMS_COI_SPLIT_LINK",
)

SPORTS_ARMS = (
    "SP_V2_A0_PERSISTENT_SAM2",
    "SP_V2_A1_RULE_CTRL",
    "SP_V2_A2_M3_ZERO_SHOT_DANCE",
    "SP_V2_A2_M3_INDOMAIN",
    "SP_V2_A3_KIN_LINK_CTRL",
    "SP_V2_A4_ST_IDC_LINK",
    "SP_V2_A5_ST_IDC_SPLIT_LINK",
)

SEEDS = (13, 37, 73)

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
    assert set(motion_train32).isdisjoint(set(motion_dev8))
    assert set(motion_train32) | set(motion_dev8) == set(train40)
    val25 = sorted(p.name for p in (S26 / "detector_features/val").iterdir() if p.is_dir())
    test35 = sorted(p.name for p in (S27 / "test_features").iterdir() if p.is_dir())

    sports_acq = read(SPORTS_ACQ)
    sp_train = sorted(sports_acq["sequences"]["sports_train"].keys())
    sp_val = sorted(sports_acq["sequences"]["sports_val"].keys())
    assert len(sp_train) == 45 and len(sp_val) == 45 and set(sp_train).isdisjoint(set(sp_val))
    sp_holdout5 = [s for i, s in enumerate(sp_train) if i % 9 == 0]
    sp_cal_train40 = [s for i, s in enumerate(sp_train) if i % 9 != 0]
    assert len(sp_holdout5) == 5 and len(sp_cal_train40) == 40
    sp_val_strata = {}
    for sport in ("basketball", "football", "volleyball"):
        sp_val_strata[sport] = [s for s in sp_val if sports_acq["sequences"]["sports_val"][s]["sport"] == sport]
        assert len(sp_val_strata[sport]) == 15

    return {
        "train40": train40,
        "motion_train32": motion_train32,
        "motion_dev8": motion_dev8,
        "val25": val25,
        "test35": test35,
        "sports_train45": sp_train,
        "sports_cal_train40": sp_cal_train40,
        "sports_cal_holdout5": sp_holdout5,
        "sports_val45": sp_val,
        "sports_val_strata": sp_val_strata,
        "sports_meta": sports_acq["sequences"],
    }


def command(module, *args, mode="sam"):
    exe = {"mot": MOT, "sam": SAM, "scorer": SCORER, "dfine": DFINE}[mode]
    return [str(exe), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def tracked_script_paths():
    return sorted((ROOT / "scripts").glob("s38_*.py"))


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

    def s38_env(cards=(), extra=None):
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
        env["HF_HOME"] = str(DATA / "cache/huggingface")
        env["UV_CACHE_DIR"] = str(DATA / "cache/uv")
        return env

    def s38_disk(fresh=False):
        res = dict(old_disk(fresh=fresh))
        extra_bytes = 0
        for d in (SUB_DIR, SUB_SPORTS_DIR, BACKUP_DIR):
            if d.exists():
                extra_bytes += sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and not p.is_symlink())
        res["used_bytes"] += extra_bytes
        return res

    g.env_for = s38_env
    g.disk_usage = s38_disk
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
