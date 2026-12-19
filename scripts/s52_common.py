"""S52 immutable paths, protocol locks, GT boundary audit, and shared helpers."""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import yaml

PARENT_ID = "s52_neighbor_value_v1_20261218"
PARENT_PROTOCOL_SHA = "07443da8746a178d79999c9be9d2367132d2b378342b699176b2a4c587610fcd"
ID = "s52_neighbor_value_v1_1_20261219"
ROOT = Path(__file__).resolve().parents[1]
PARENT_PROTOCOL = ROOT / "manifests/protocols" / f"{PARENT_ID}.yaml"
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"


def load_spec() -> dict[str, Any]:
    parent_raw = PARENT_PROTOCOL.read_bytes()
    if hashlib.sha256(parent_raw).hexdigest() != PARENT_PROTOCOL_SHA:
        raise RuntimeError("Frozen S52 v1 parent protocol SHA-256 mismatch")
    spec = yaml.safe_load(parent_raw)
    if PROTOCOL.is_file():
        v11 = yaml.safe_load(PROTOCOL.read_bytes())
        if v11.get("parent_sha256") != PARENT_PROTOCOL_SHA or v11.get("parent_id") != PARENT_ID:
            raise RuntimeError("S52 v1.1 parent reference mismatch")
        for k in ("run", "report"):
            if k in v11.get("paths_override", {}):
                spec["paths"][k] = v11["paths_override"][k]
        spec["budget"] = v11["budget"]
        spec["protocol_id"] = v11["protocol_id"]
        spec["version"] = v11["version"]
        spec["task"] = v11["task"]
        spec["v11"] = v11
    return spec


SPEC = load_spec()
PROTOCOL_SHA = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() if PROTOCOL.is_file() else PARENT_PROTOCOL_SHA
DATA = Path(SPEC["paths"]["root"])
SOURCE = DATA / SPEC["paths"]["source"]
PARENT_RUN = DATA / "runs" / PARENT_ID
RUN = DATA / SPEC["paths"]["run"]
REPORT = ROOT / SPEC["paths"]["report"]
DET_PY = Path(SPEC["paths"]["python"])
SCORE_PY = Path(SPEC["paths"]["score_python"])
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"
OC_SORT_ROOT = DATA / "third_party/OC_SORT"
DANCE_ROOT = DATA / "datasets/dancetrack"

ALLOWED_GPUS = tuple(int(x) for x in SPEC["safety"]["allowed"])
FORBIDDEN_GPUS = tuple(int(x) for x in SPEC["safety"]["forbidden"])
METRICS_9 = ("HOTA", "AssA", "IDF1", "DetA", "IDSW", "MOTA", "FP", "FN", "Frag")
LEARNED_ARMS = ("BASE", "K_OUT", "V_OUT", "KV_OUT", "V_ROT", "V_HALF", "K0")

_GT_GUARD_INSTALLED = False
_GT_LOG: list[dict[str, Any]] = []
_GT_LOCAL = threading.local()
_GT_ALLOWED: set[Path] = set()
_GT_HISTORICAL_ALLOWED = False


def now() -> str:
    return datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raw_digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(str((arr.shape, arr.dtype)).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def bytes_in(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except FileNotFoundError:
                continue
    return total


def inventory(root: Path, paths: list[Path]) -> dict[str, dict[str, Any]]:
    return {
        str(p.relative_to(root)): {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
        for p in sorted(paths)
    }


def rehash(root: Path, records: dict[str, dict[str, Any]]) -> int:
    for rel, rec in records.items():
        p = root / rel
        if not p.is_file() or int(p.stat().st_size) != int(rec["bytes"]) or sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"Immutable artifact mismatch: {p}")
    return len(records)


def cpu_env(threads: int = 2, pythonpath: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENCV_FOR_THREADS_NUM="1",
    )
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = str(threads)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    return env


def worker_env(mapping: dict[str, Any], threads: int = 2, pythonpath: str | None = None) -> dict[str, str]:
    env = cpu_env(threads, pythonpath)
    env.update(CUDA_VISIBLE_DEVICES=mapping["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID")
    return env


def load_uuid_map() -> dict[int, str]:
    doc = yaml.safe_load((ROOT / SPEC["safety"]["uuid_source"]).read_text(encoding="utf-8"))
    raw = doc["gpu_safety"]["six_gpu_uuids"]
    return {int(k): str(v) for k, v in raw.items()}


def load_split_doc() -> dict[str, Any]:
    return yaml.safe_load((ROOT / SPEC["data"]["split"]).read_text(encoding="utf-8"))


def load_inventory_doc() -> dict[str, Any]:
    return read_json(ROOT / SPEC["data"]["inventory"])


def install_gt_guard(allowed_gt_paths: set[Path] | None = None, *, allow_historical: bool = False) -> None:
    """Enforce read-only source invariants and split-scoped GT access via sys.addaudithook."""
    global _GT_GUARD_INSTALLED, _GT_ALLOWED, _GT_HISTORICAL_ALLOWED
    _GT_ALLOWED = {Path(p).resolve() for p in (allowed_gt_paths or set())}
    _GT_HISTORICAL_ALLOWED = bool(allow_historical)
    if _GT_GUARD_INSTALLED:
        return

    forbidden_hist = (
        SOURCE / "pair_fit",
        SOURCE / "pair_smoke",
        SOURCE / "calibration",
        SOURCE / "val_trackers",
        SOURCE / "official",
        DATA / "runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209",
        DATA / "runs/s34_thesis_paper_supplement_and_backup_20261212",
        DATA / "runs/s50_source_v1_20261218",
        DATA / "runs/s51_b2_paper_ablation_v1_2_20261218/attempts",
    )

    def _audit(event: str, args: tuple[Any, ...]) -> None:
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        if getattr(_GT_LOCAL, "active", False):
            return
        _GT_LOCAL.active = True
        try:
            raw_path = os.fsdecode(args[0])
            p = Path(raw_path).resolve()
            if p.is_relative_to(DANCE_ROOT) and (p.name == "gt.txt" or "gt" in p.relative_to(DANCE_ROOT).parts):
                if p not in _GT_ALLOWED:
                    raise PermissionError(f"S52 GT boundary denied: {p}")
                _GT_LOG.append({"at": now(), "path": str(p)})
            if not _GT_HISTORICAL_ALLOWED and any(p.is_relative_to(h) for h in forbidden_hist):
                raise PermissionError(f"S52 historical tracker artifact denied: {p}")
            if p.is_relative_to(SOURCE) and len(args) >= 3 and isinstance(args[2], int):
                if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                    raise PermissionError(f"S52 frozen S26 source is read-only: {p}")
        finally:
            _GT_LOCAL.active = False

    sys.addaudithook(_audit)
    _GT_GUARD_INSTALLED = True


def gt_access_events() -> list[dict[str, Any]]:
    return list(_GT_LOG)


def reset_seeds(seed: int) -> None:
    import torch
    import s26_detector as detector
    import s26_trackers as native

    native.SEED = detector.SEED = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build_s52_model(arm: str):
    import s26_trackers as native
    from s34_ablation_model import AblationTemporalAssociation
    import s52_neighbor as neighbor

    if arm == "K0":
        return AblationTemporalAssociation(256, True, True, 0)
    return neighbor.build_model(native, arm)


class PartitionCounter:
    """Tracks directed valid neighbor pairs, bin fallbacks (0/16), and kept-cell histograms."""

    def __init__(self) -> None:
        self.mode = "real"
        self.buckets: dict[str, dict[str, Any]] = {
            "real": self._empty_bucket(),
            "synthetic": self._empty_bucket(),
        }

    @staticmethod
    def _empty_bucket() -> dict[str, Any]:
        return {
            "valid_directed_neighbors": 0,
            "total_valid_bins": 0,
            "zero_cell_fallbacks": 0,
            "sixteen_cell_fallbacks": 0,
            "partial_replaced_bins": 0,
            "kept_cell_histogram": [0] * 17,
        }

    def record(self, valid, n) -> None:
        import torch

        b = self.buckets[self.mode]
        if valid.numel() == 0:
            return
        sel = n[valid]  # (num_valid_pairs, 4)
        valid_pairs = int(valid.sum().item())
        b["valid_directed_neighbors"] += valid_pairs
        b["total_valid_bins"] += 4 * valid_pairs
        if sel.numel() == 0:
            return
        hist = torch.bincount(sel.reshape(-1), minlength=17)[:17].tolist()
        for i in range(17):
            b["kept_cell_histogram"][i] += int(hist[i])
        b["zero_cell_fallbacks"] += int(hist[0])
        b["sixteen_cell_fallbacks"] += int(hist[16])
        b["partial_replaced_bins"] += int(sum(hist[1:16]))

    def summary(self) -> dict[str, Any]:
        return {k: dict(v, kept_cell_histogram=list(v["kept_cell_histogram"])) for k, v in self.buckets.items()}


def attach_partition_audit(model, counter: PartitionCounter | None):
    """Attach audit hook for NeighborB2; return read-only helper for BASE."""
    if counter is None:
        if hasattr(model, "audit"):
            model.audit = None
        return None
    if hasattr(model, "audit"):
        model.audit = counter.record
        return None
    return counter


def readonly_base_partition_stats(boxes, counter: PartitionCounter) -> None:
    """Compute identical outside-cell counts read-only for BASE (single frame group=0)."""
    import torch
    import s26_trackers as native
    from s52_neighbor import outside_weights

    count = len(boxes)
    if count == 0:
        return
    scores = native.box_iou(boxes, boxes)
    scores.fill_diagonal_(-1)
    iou, index = scores.topk(min(count, 3), dim=1, sorted=True)
    valid = iou > 0
    grid = [[(x + 0.5) / 7, (y + 0.5) / 7] for y in range(7) for x in range(7)]
    bins = [[7 * (y + dy) + x + dx for dy in range(4) for dx in range(4)] for y in (0, 3) for x in (0, 3)]
    grid_xy = torch.tensor(grid, dtype=torch.float32, device=boxes.device)
    bin_ids = torch.tensor(bins, dtype=torch.long, device=boxes.device)
    _, n = outside_weights(boxes, index, valid, grid_xy, bin_ids, rotate=False)
    counter.record(valid.detach(), n.detach())


def key_label(scope: str, seed: int, arm: str, policy: str, cal_mode: str) -> str:
    return f"{scope}_{arm}_s{seed}_{policy}_{cal_mode}"


def engine_packages() -> dict[str, str]:
    return {name: version(name) for name in ("torch", "torchvision", "numpy", "scipy", "opencv-python", "PyYAML", "einops")}


def runtime_pythonpath() -> str:
    r4_env = DATA / "runs/s51_b2_paper_ablation_v1_2_20261218/environment/r4"
    s26_deps = SOURCE / "python_deps"
    fdta = DATA / "third_party/FDTA"
    return ":".join(str(p) for p in (ROOT / "scripts", fdta, s26_deps, r4_env))
