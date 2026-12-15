#!/usr/bin/env python3
"""Shared CPU-only constants and helpers for S41-B."""

import csv
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import yaml

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "4"

ROOT = Path("/home/imc/yzy/MOT")
PROTOCOL = ROOT / "manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml"
SPLIT = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
S40_ID = "s40_m3_output_controls_v1_20261215"
S40_BUNDLE = ROOT / "reports/diagnostics" / S40_ID
S40_RUN = Path("/media/imc/data/mot-data/runs") / S40_ID
S41A_BUNDLE = ROOT / "reports/engineering/s41a_s40_existing_evidence_20261215"

ID = "s41_hota_prefix_audit_v1_20261215"
RUN = Path("/media/imc/data/mot-data/runs") / ID
REPORT = ROOT / "reports/diagnostics" / ID
DANCE_ROOT = Path("/media/imc/data/mot-data/datasets/dancetrack")
MOTIP_ROOT = Path("/media/imc/data/mot-data/third_party/MOTIP")
S40_TRACKEVAL = MOTIP_ROOT / "TrackEval"
REF_TRACKEVAL = ROOT / "third_party/TrackEval"
S01_PY = Path("/media/imc/data/mot-data/envs/s01-motip/bin/python")

CONDITIONS = ("R0", "X0", "R3", "X3")
COND_SPEC = {
    "R0": {"prefix": "A0", "suffix": "A0", "seed": "NA"},
    "X0": {"prefix": "A0", "suffix": "MIX", "seed": "NA"},
    "R3": {"prefix": "M3", "suffix": "M3", "seed": "73"},
    "X3": {"prefix": "M3", "suffix": "MIX", "seed": "73"},
}
PAIRS = (
    ("R0_vs_X0", "R0", "X0"),
    ("R3_vs_X3", "R3", "X3"),
)
SEQS = tuple(f"dancetrack{i:04d}" for i in (12, 20, 24, 33, 37, 44, 53, 86))
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")


def enforce_cpu_only() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be empty, got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")


def now() -> str:
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8))).isoformat()


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def spec() -> dict:
    return yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))


def splits() -> dict:
    return yaml.safe_load(SPLIT.read_text(encoding="utf-8"))


def git_info(repo: Path = ROOT) -> dict:
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    st = subprocess.check_output(["git", "-C", str(repo), "status", "--short"], text=True).splitlines()
    return {"head_commit": head, "dirty": len(st) > 0, "status_lines": st}
