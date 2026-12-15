#!/usr/bin/env python3
"""CPU-only paths, thread limits, and strict provenance helpers for S40 (M3 output controls)."""

import os

# Hard CPU-only policy before importing any ML library; never initialize CUDA or probe GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

import yaml


ID = "s40_m3_output_controls_v1_20261215"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/diagnostics" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DATASET_MANIFEST = ROOT / "manifests/datasets/dancetrack.yaml"
DANCE_ROOT = DATA / "datasets/dancetrack"

S36_RUN = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213"
S36_CACHE_DIR = S36_RUN / "cache/train40"
S36_M3_TRAIN32_CKPT = S36_RUN / "models/m3/m3_train32.pt"
S36_M3_TRAIN32_JSON = S36_RUN / "models/m3/m3_train32.json"
S36_M3_TRAIN32_CURVE = S36_RUN / "models/m3/m3_train32_curve.csv"
S36_REV2_ANCHOR_CSV = ROOT / "reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/dev8_internal_metrics.csv"

SAM_PY = DATA / "envs/sam2/bin/python"
SCORER_PY = DATA / "envs/s01-motip/bin/python"

ARMS = ("A0", "A1", "SCALE", "MIX", "LIN22", "NO_CONTEXT", "M3")
STRONGEST_POOL = ("A0", "A1", "SCALE", "MIX", "LIN22")
MAX_CPU_THREADS = 8

FEATURE_NAMES_22 = (
    "mcx_norm",
    "mcy_norm",
    "mw_norm",
    "mh_norm",
    "has_det",
    "det_dx_rw",
    "det_dy_rh",
    "det_log_dw_mw",
    "det_log_dh_mh",
    "det_conf",
    "nu",
    "sig_ell",
    "miou",
    "rw_norm",
    "rh_norm",
    "mw_over_rw",
    "mh_over_rh",
    "has_nbr",
    "nbr_dx_rw",
    "nbr_dy_rh",
    "nbr_w_rw",
    "nbr_h_rh",
)


def enforce_cpu_only(torch_mod=None) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError(f"S40 must run with CUDA_VISIBLE_DEVICES='', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if torch_mod is not None:
        torch_mod.set_num_threads(4)
        try:
            torch_mod.set_num_interop_threads(2)
        except RuntimeError:
            pass


def now() -> str:
    return datetime.now().astimezone().isoformat()


def read_json(path: Path | str):
    return json.loads(Path(path).read_text())


def write_json(path: Path | str, value) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def spec() -> dict:
    return yaml.safe_load(PROTOCOL.read_text())


def splits() -> dict:
    sp = yaml.safe_load(SPLIT_MANIFEST.read_text())
    return {
        "train32": list(sp["motion_train"]["sequences"]),
        "dev8": list(sp["motion_dev"]["sequences"]),
        "train32_frames": int(sp["motion_train"]["frame_count"]),
        "dev8_frames": int(sp["motion_dev"]["frame_count"]),
        "raw": sp,
    }


def seq_length_ini(seq: str, gt_split: str = "train") -> int:
    ini = DANCE_ROOT / gt_split / seq / "seqinfo.ini"
    for line in ini.read_text().splitlines():
        if line.strip().startswith("seqLength="):
            return int(line.split("=", 1)[1].strip())
    raise RuntimeError(f"Missing seqLength in {ini}")


def git_head_and_status() -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines()
    return {"head_commit": head, "dirty": len(porcelain) > 0, "status_lines": porcelain}


def tracked_s40_scripts() -> list[Path]:
    return sorted((ROOT / "scripts").glob("s40_*.py"))
