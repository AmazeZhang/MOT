#!/usr/bin/env python3
"""S46 common paths, frozen constants, targeted UUID GPU preflight, and shared geometry/hash helpers."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time
import numpy as np
import yaml


ID = "s46_memory_interaction_v1_20261216"
ROOT = Path("/home/imc/yzy/MOT")
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/diagnostics" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
TASK_DOC = ROOT / "docs/a2a/S46_MEMORY_INTERACTION_TASK.md"
RATIONALE_DOC = ROOT / "docs/research/phase4_icml_sota_reset_20261216.md"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_TRAIN_ROOT = DATA / "datasets/dancetrack/train"

SAM_PY = DATA / "envs/sam2/bin/python"
CPU_PY = DATA / "envs/s01-motip/bin/python"
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"

S26_DET_TRAIN = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209/detector_features/train"
S26_DET_CKPT = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209/detector_training/s26_stage_b_v1/final.pth"
S36_CACHE_TRAIN = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213/cache/train40"
S36_RUNTIME_LOCK = ROOT / "reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/runtime_lock.json"
S33_HW_PREFLIGHT = ROOT / "reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json"
S44_STAGE_A_LOCK = ROOT / "reports/feasibility/s44_exchange_credit_v1_20261215/evidence/stage_a_lock.json"
S43_TRAIN_GT_NPZ = DATA / "runs/s43_shared_view_cycles_v1_20261215/stage_a/train32_gt.npz"

SAM2_REPO = DATA / "third_party/sam2"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_WEIGHTS = DATA / "weights/sam2/sam2.1_hiera_large.pt"

ALLOWED_PHYSICAL_GPUS = (1, 2, 3, 4, 6, 7)
FORBIDDEN_PHYSICAL_GPUS = (0, 5)
EXPECTED_ALLOWED_UUIDS = {
    1: ("0000:35:00.0", "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e"),
    2: ("0000:36:00.0", "GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d"),
    3: ("0000:37:00.0", "GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b"),
    4: ("0000:9b:00.0", "GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05"),
    6: ("0000:9d:00.0", "GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d"),
    7: ("0000:9e:00.0", "GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c"),
}

SEED = 73
ARM_ORDER = ("PRIOR", "BASE", "DIRECT", "ADD", "PRODUCT", "SHAM", "FULL")
CHANNELS = ("ell", "mean", "siou")
BOX_ROLES = ("d", "a1", "a2", "b1", "b2")
EARLY_ROLES = ("a1", "a2", "b1", "b2")


def g_column_names() -> list[str]:
    """Return exact 57 column names of control block G."""
    cols: list[str] = []
    for r in BOX_ROLES:
        cols.extend([f"g_{r}_conf", f"g_{r}_w_norm", f"g_{r}_h_norm"])
    for i in range(len(BOX_ROLES)):
        for j in range(i + 1, len(BOX_ROLES)):
            ri, rj = BOX_ROLES[i], BOX_ROLES[j]
            cols.extend([f"g_pair_{ri}_{rj}_iou", f"g_pair_{ri}_{rj}_dx", f"g_pair_{ri}_{rj}_dy"])
    for r in EARLY_ROLES:
        cols.extend([f"g_s36_{r}_both_linked", f"g_s36_{r}_same_tid", f"g_s36_{r}_ptr_cos"])
    assert len(cols) == 57
    return cols


G_COLS = tuple(g_column_names())

READ_SLOTS = (
    "single_a1",
    "single_a2",
    "single_b1",
    "single_b2",
    "chain_a1",
    "chain_a2",
    "grid_a1_b1",
    "grid_a1_b2",
    "grid_a2_b1",
    "grid_a2_b2",
)


def read_column_names() -> list[str]:
    """Return exact 30 SAM raw readout column names across SINGLE(4), CHAIN(2), and GRID(4)."""
    cols: list[str] = []
    for slot in READ_SLOTS:
        for ch in CHANNELS:
            cols.append(f"z_{slot}_{ch}")
    assert len(cols) == 30
    return cols


Z_COLS = tuple(read_column_names())
DECOMP_COLS = tuple(f"g2x2_{ch}_{part}" for ch in CHANNELS for part in ("m", "R", "C", "I"))
PRODUCT_COLS = tuple(f"prod_{ch}_RC" for ch in CHANNELS)
SHAM_COLS = tuple(f"sham_{ch}_sI" for ch in CHANNELS)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def enforce_cpu_only() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["NUMEXPR_NUM_THREADS"] = "4"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
    os.environ.setdefault("PYTHONNOUSERSITE", "1")


def read_json(path: Path) -> dict | list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_protocol() -> dict:
    return yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))


def load_motion_train32() -> list[str]:
    sp = yaml.safe_load(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    t32 = list(sp["motion_train"]["sequences"])
    assert len(t32) == 32
    return t32


def seq_info(seq: str) -> tuple[int, int, int]:
    """Read imWidth, imHeight, seqLength from DanceTrack train seqinfo.ini."""
    ini = DANCE_TRAIN_ROOT / seq / "seqinfo.ini"
    vals = {}
    for ln in ini.read_text(encoding="utf-8").splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            vals[k.strip()] = v.strip()
    return int(vals["imWidth"]), int(vals["imHeight"]), int(vals["seqLength"])


def git_info(repo: Path, diff_out: Path | None = None) -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    diff_txt = subprocess.check_output(["git", "diff"], cwd=repo, text=True)
    if diff_out is not None:
        diff_out.parent.mkdir(parents=True, exist_ok=True)
        diff_out.write_text(diff_txt, encoding="utf-8")
    return {
        "repo": str(repo),
        "head": head,
        "dirty": bool(status.strip()),
        "dirty_files": [ln.strip() for ln in status.splitlines() if ln.strip()],
        "diff_sha256": sha256_text(diff_txt),
    }


def _norm_pci(pci: str) -> str:
    p = pci.strip().lower()
    if p.startswith("00000000:"):
        p = p[4:]
    return p


def targeted_gpu_preflight(out_path: Path | None = None, idle_mem_mib_max: int = 200) -> dict:
    """Query ONLY S33 allowed UUIDs (1,2,3,4,6,7) in physical order; NEVER probe GPU 0 or 5."""
    hw = read_json(S33_HW_PREFLIGHT)
    states = hw["states"]
    probed = {}
    selected = None
    for phys in ALLOWED_PHYSICAL_GPUS:
        exp_pci, exp_uuid = EXPECTED_ALLOWED_UUIDS[phys]
        st_rec = states[str(phys)]
        assert _norm_pci(st_rec["pci"]) == _norm_pci(exp_pci), f"Hardware manifest PCI mismatch for {phys}"
        assert st_rec["uuid"] == exp_uuid, f"Hardware manifest UUID mismatch for {phys}"

        q_gpu = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                exp_uuid,
                "--query-gpu=index,pci.bus_id,uuid,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if q_gpu.returncode != 0 or not q_gpu.stdout.strip():
            raise RuntimeError(f"Targeted preflight failed on physical {phys} ({exp_uuid}): {q_gpu.stderr}")
        line = [x.strip() for x in q_gpu.stdout.strip().splitlines()[0].split(",")]
        obs_idx, obs_pci, obs_uuid = int(line[0]), _norm_pci(line[1]), line[2]
        mem_tot, mem_used, util = int(line[3]), int(line[4]), int(line[5])
        if obs_idx in FORBIDDEN_PHYSICAL_GPUS:
            raise RuntimeError(f"Forbidden GPU index observed: {obs_idx}")
        if obs_idx != phys or obs_pci != _norm_pci(exp_pci) or obs_uuid != exp_uuid:
            raise RuntimeError(f"GPU mapping drift for physical {phys}: got idx={obs_idx} pci={obs_pci} uuid={obs_uuid}")

        q_apps = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                exp_uuid,
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if q_apps.returncode != 0:
            raise RuntimeError(f"Compute apps preflight failed on {exp_uuid}: {q_apps.stderr}")
        apps = [ln.strip() for ln in q_apps.stdout.splitlines() if ln.strip()]
        is_idle = (len(apps) == 0) and (mem_used <= idle_mem_mib_max) and (util == 0)
        rec = {
            "physical_index": phys,
            "pci_bus_id": obs_pci,
            "uuid": obs_uuid,
            "memory_total_mib": mem_tot,
            "memory_used_mib": mem_used,
            "utilization_gpu": util,
            "compute_apps": apps,
            "idle_eligible": is_idle,
        }
        probed[str(phys)] = rec
        if selected is None and is_idle:
            selected = rec

    if selected is None:
        raise RuntimeError(f"No idle GPU found among allowed GPUs {ALLOWED_PHYSICAL_GPUS}")

    out = {
        "at": now(),
        "allowed_order": list(ALLOWED_PHYSICAL_GPUS),
        "forbidden_never_probed": list(FORBIDDEN_PHYSICAL_GPUS),
        "probed_by_uuid": probed,
        "selected": selected,
    }
    if out_path is not None:
        write_json(out_path, out)
    return out


def box_iou_matrix_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Continuous xyxy float64 IoU matrix without +1 or epsilon smoothing."""
    a64 = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a64) == 0 or len(b64) == 0:
        return np.zeros((len(a64), len(b64)), dtype=np.float64)
    ix1 = np.maximum(a64[:, None, 0], b64[None, :, 0])
    iy1 = np.maximum(a64[:, None, 1], b64[None, :, 1])
    ix2 = np.minimum(a64[:, None, 2], b64[None, :, 2])
    iy2 = np.minimum(a64[:, None, 3], b64[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = (np.maximum(0.0, a64[:, 2] - a64[:, 0]) * np.maximum(0.0, a64[:, 3] - a64[:, 1]))[:, None]
    ab = (np.maximum(0.0, b64[:, 2] - b64[:, 0]) * np.maximum(0.0, b64[:, 3] - b64[:, 1]))[None, :]
    union = aa + ab - inter
    out = np.zeros_like(union)
    pos = union > 0.0
    out[pos] = inter[pos] / union[pos]
    return out


def box_iou_pair_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Continuous xyxy float64 IoU for a pair of boxes without +1 or epsilon."""
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + ab - inter
    return float(inter / union) if union > 0.0 else 0.0


def sham_sign(seq: str, t: int, d_index: int) -> int:
    """Deterministic +/-1 sign from first byte of SHA256(UTF8(seq|t|d_index|73))."""
    key = f"{seq}|{int(t)}|{int(d_index)}|{SEED}".encode("utf-8")
    first_byte = hashlib.sha256(key).digest()[0]
    return 1 if first_byte < 128 else -1


def max_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(int(p.stat().st_size) for p in path.rglob("*") if p.is_file())


def run_subproc(
    attempt_id: str,
    cmd: list[str],
    log_dir: Path,
    extra_env: dict[str, str] | None = None,
    cwd: Path = ROOT,
) -> dict:
    """Execute one subprocess attempt with isolated logging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{attempt_id}.log"
    env = os.environ.copy()
    env.setdefault("PYTHONNOUSERSITE", "1")
    if extra_env:
        env.update(extra_env)
    started_at = now()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    elapsed = time.perf_counter() - t0
    ended_at = now()
    log_path.write_text(proc.stdout, encoding="utf-8")
    return {
        "attempt_id": attempt_id,
        "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_seconds": round(elapsed, 4),
        "command": cmd,
        "cwd": str(cwd),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "exit_code": int(proc.returncode),
        "log_path": str(log_path),
        "log_sha256": sha256_file(log_path),
    }
