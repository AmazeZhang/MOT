#!/usr/bin/env python3
"""CPU-only paths, thread limits, immutable constants, and provenance helpers for S42 Round 1."""

import os

# Hard CPU-only policy before importing numpy/scipy/torch; never initialize CUDA or probe GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import subprocess
import sys
import yaml


ID = "s42_association_value_v1_20261215"
ROOT = Path("/home/imc/yzy/MOT")
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
TASK_DOC = ROOT / "docs/a2a/S42_ASSOCIATION_VALUE_TASK.md"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DATASET_MANIFEST = ROOT / "manifests/datasets/dancetrack.yaml"
DANCE_ROOT = DATA / "datasets/dancetrack"

S36_RUN = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213"
S36_CACHE_DIR = S36_RUN / "cache/train40"
S36_M3_CKPT = S36_RUN / "models/m3/m3_train32.pt"
S36R2_RUN = DATA / "runs/s36_rev2_st_idc_unlock_and_test35_20261213"
S36R2_STIDC_CKPT = S36R2_RUN / "models/st_idc/st_idc_train32.pt"
S36R2_ANCHOR_CSV = ROOT / "reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/dev8_internal_metrics.csv"

S40_RUN = DATA / "runs/s40_m3_output_controls_v1_20261215"
S40_ARTIFACTS_JSON = ROOT / "reports/diagnostics/s40_m3_output_controls_v1_20261215/artifacts.json"
S40_FIT_JSON = S40_RUN / "fit_summary.json"
S40_SCORE_JSON = S40_RUN / "score_summary.json"
S40_PRED_DIR = S40_RUN / "predictions"
S41A_EXISTING_JSON = ROOT / "reports/engineering/s41a_s40_existing_evidence_20261215/evidence/s40_existing.json"

SAM_PY = DATA / "envs/sam2/bin/python"
SCORER_PY = DATA / "envs/s01-motip/bin/python"
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"

BLOCK_SIZE = 15
LOOKBACK_LIMIT = 60
HIST_WINDOW = 8
CURR_WINDOW = 8
IOU_MATCH_THRESH = 0.50
NORM_EPS = 1e-8
STD_FLOOR = 1e-6
DUMMY_FORBID_COST = 1e12
TRAIN_SEED = 73
TRAIN_EPOCHS = 12
TRAIN_BATCH_SIZE = 512
TRAIN_LR = 1e-3
TRAIN_WD = 1e-2

ANCHOR_ARMS = ("M3", "MIX", "K3", "K4", "K5")
NEW_SYSTEM_ARMS = ("DET", "MK3", "MK4", "MK5")
BASELINE_POOL = ("M3", "MIX", "DET", "K3", "K4", "K5", "MK3", "MK4", "MK5")
CONTROL_POOL = ("NEW", "CONST", "KEEP", "EDGE", "LENGTH", "SIGN")
BLOCK_ARMS = ("NEW", "CONST", "KEEP", "EDGE", "LENGTH", "SIGN", "VALUE")
DEPLOYABLE_ARMS = BASELINE_POOL + BLOCK_ARMS

FEATURE_NAMES_24 = (
    "same_s0_tid_ind",
    "delta_t",
    "log_1_plus_a",
    "log_1_plus_b",
    "harmonic_h",
    "dx_norm",
    "dy_norm",
    "pred_dx_norm",
    "pred_dy_norm",
    "log_w_ratio",
    "log_h_ratio",
    "endpoint_iou",
    "endpoint_ptr_cos",
    "window_mean_ptr_cos",
    "mean_score_hist",
    "mean_score_curr",
    "mean_nu_hist",
    "mean_nu_curr",
    "mean_miou_hist",
    "mean_miou_curr",
    "hist_low_nu_frac",
    "hist_ptr_early_late_cos",
    "hist_ptr_dispersion",
    "hist_gap_ratio",
)


def enforce_cpu_only(torch_mod=None) -> None:
    """Assert CPU-only execution and bounded thread counts without touching any GPU API."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError(
            f"S42 must run with CUDA_VISIBLE_DEVICES='', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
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
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def spec() -> dict:
    return yaml.safe_load(PROTOCOL.read_text())


def splits() -> dict[str, list[str]]:
    sp = yaml.safe_load(SPLIT_MANIFEST.read_text())
    return {
        "train32": sorted(sp["motion_train"]["sequences"]),
        "dev8": sorted(sp["motion_dev"]["sequences"]),
    }


def seq_length_ini(seq: str) -> int:
    text = (DANCE_ROOT / "train" / seq / "seqinfo.ini").read_text()
    for line in text.splitlines():
        if line.startswith("seqLength="):
            return int(line.split("=", 1)[1].strip())
    raise ValueError(f"Missing seqLength in {seq}/seqinfo.ini")


def max_rss_mib() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)


def env_metadata() -> dict:
    dists = {
        d.metadata["Name"]: d.version
        for d in importlib.metadata.distributions()
        if d.metadata.get("Name")
    }
    keys = ("numpy", "scipy", "torch", "PyYAML", "lap", "Pillow")
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", ""),
        },
        "packages": {k: dists.get(k, dists.get(k.lower(), "")) for k in keys},
    }


def git_snapshot(out_dir: Path) -> dict:
    """Capture exact HEAD commit, dirty status, and safe dirty source patch/hashes."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    diff = subprocess.check_output(["git", "diff"], cwd=ROOT, text=True)
    patch_p = out_dir / "git_dirty.diff"
    patch_p.parent.mkdir(parents=True, exist_ok=True)
    patch_p.write_text(diff)
    return {
        "commit": head,
        "dirty": bool(status.strip()),
        "status_lines": [line for line in status.splitlines() if line.strip()],
        "dirty_diff_path": str(patch_p),
        "dirty_diff_sha256": sha256_file(patch_p),
    }


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
