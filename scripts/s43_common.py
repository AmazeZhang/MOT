#!/usr/bin/env python3
"""CPU/GPU isolation, frozen paths, targeted UUID preflight, and shared provenance helpers for S43."""

import os

# Enforce deterministic thread caps and CPU default unless explicitly overridden for isolated Stage B/D GPU extract.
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
import time
import yaml


ID = "s43_shared_view_cycles_v1_20261215"
ROOT = Path("/home/imc/yzy/MOT")
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
TASK_DOC = ROOT / "docs/a2a/S43_SHARED_VIEW_CYCLES_TASK.md"
FIXTURE = ROOT / "manifests/fixtures/s43_cycle_contract_v1.json"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_ROOT = DATA / "datasets/dancetrack"

S36_CACHE_DIR = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213/cache/train40"
S40_FIT_JSON = DATA / "runs/s40_m3_output_controls_v1_20261215/fit_summary.json"
S42_LOCK_JSON = DATA / "runs/s42_association_value_v1_20261215/stage_a/provenance_lock.json"
S42_004_MK3_DIR = DATA / "runs/s42_stage_b_resume_004_v1_1_20261215/predictions/MK3"
S42_004_R2_LOCK = ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/evidence/stage_r2_prediction_lock.json"
S42_004_ARTIFACTS = ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/artifacts.json"
S35_REV2B_LOCK = ROOT / "reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/runtime_lock.json"
S33_HW_PREFLIGHT = ROOT / "reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json"

DINO_REPO = DATA / "weights/dinov2/dinov2_repo"
DINO_WEIGHT = DATA / "weights/dinov2/dinov2_vitb14_reg4_pretrain.pth"

SAM_PY = DATA / "envs/sam2/bin/python"
SCORER_PY = DATA / "envs/s01-motip/bin/python"
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"

ALLOWED_PHYSICAL_GPUS = (1, 2, 3, 4, 6, 7)
FORBIDDEN_PHYSICAL_GPUS = (0, 5)
BLOCK_SIZE = 15
MIN_NODE_ROWS = 3
EDGE_IOU_THRESH = 0.10
MAX_COMP_VERTICES = 8
CYCLE_LENGTHS = (2, 3, 4)
MK3_THRESH = 0.35
MK3_LOOKAHEAD = 60
SEED = 73

RULES_12 = (
    "MOTION",
    "PTR",
    "RGB",
    "CLS",
    "RAW",
    "BOX",
    "MASK",
    "MEAN",
    "SYNC",
    "SEP",
    "SHAM",
    "SHARED",
)
DEV_ARMS_14 = ("BASE",) + RULES_12 + ("COUNT",)
CAL_THRESH_NAMES = ("zero", "p50", "p90", "p97")


def enforce_cpu_only(torch_mod=None) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError(
            f"S43 CPU phase requires CUDA_VISIBLE_DEVICES='', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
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
    """Return split sequences preserving manifest order (never re-sorting)."""
    sp = yaml.safe_load(SPLIT_MANIFEST.read_text())
    return {
        "train32": list(sp["motion_train"]["sequences"]),
        "dev8": list(sp["motion_dev"]["sequences"]),
    }


def seq_length_ini(seq: str) -> int:
    text = (DANCE_ROOT / "train" / seq / "seqinfo.ini").read_text()
    for line in text.splitlines():
        if line.startswith("seqLength="):
            return int(line.split("=", 1)[1].strip())
    raise ValueError(f"Missing seqLength in {seq}/seqinfo.ini")


def max_rss_mib() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def env_metadata() -> dict:
    dists = {
        d.metadata["Name"]: d.version
        for d in importlib.metadata.distributions()
        if d.metadata.get("Name")
    }
    keys = ("numpy", "scipy", "torch", "torchvision", "opencv-python", "PyYAML", "Pillow", "timm")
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


def sorted_labels(scope: str, labels: list[str]) -> list[str]:
    """Sort labels by ascending SHA256(UTF8('S43|73|' + scope + '|' + label))."""
    return sorted(labels, key=lambda lbl: hashlib.sha256(f"S43|73|{scope}|{lbl}".encode("utf-8")).hexdigest())


def targeted_gpu_preflight() -> dict:
    """Safely inspect ONLY allowed physical GPUs [1,2,3,4,6,7] via targeted UUID queries (ZERO GPU 0/5 queries or broad scans)."""
    hw_ref = read_json(S33_HW_PREFLIGHT)
    ref_states = hw_ref["states"]
    inspected = {}
    selected = None

    for phys_idx in ALLOWED_PHYSICAL_GPUS:
        assert phys_idx not in FORBIDDEN_PHYSICAL_GPUS
        ref = ref_states[str(phys_idx)]
        uuid = ref["uuid"]
        ref_pci = ref["pci"].lower().replace("00000000:", "0000:")
        q1 = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=index,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        lines = [ln.strip() for ln in q1.stdout.splitlines() if ln.strip()]
        if len(lines) != 1:
            raise RuntimeError(f"Unexpected targeted nvidia-smi output for {uuid}: {lines}")
        idx_s, u_s, pci_s, tot_s, used_s, util_s = [x.strip() for x in lines[0].split(",")]
        pci_norm = pci_s.lower().replace("00000000:", "0000:")
        if int(idx_s) != phys_idx or u_s != uuid or pci_norm != ref_pci:
            raise RuntimeError(
                f"Hardware mapping mismatch for phys {phys_idx}: got ({idx_s},{u_s},{pci_norm}), expected ({phys_idx},{uuid},{ref_pci})"
            )
        q2 = subprocess.run(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        apps = [ln.strip() for ln in q2.stdout.splitlines() if ln.strip()]
        used_mib = int(used_s)
        util_pct = int(util_s)
        is_idle = (len(apps) == 0) and (used_mib <= 256) and (util_pct == 0)
        inspected[str(phys_idx)] = {
            "physical_index": phys_idx,
            "uuid": uuid,
            "pci_bus_id": pci_norm,
            "memory_total_mib": int(tot_s),
            "memory_used_mib": used_mib,
            "utilization_gpu": util_pct,
            "compute_apps": apps,
            "idle": is_idle,
        }
        if is_idle and selected is None:
            selected = inspected[str(phys_idx)]

    if selected is None:
        raise RuntimeError(f"No idle allowed GPU found in {ALLOWED_PHYSICAL_GPUS}: {inspected}")

    return {
        "at": now(),
        "allowed_checked": list(ALLOWED_PHYSICAL_GPUS),
        "forbidden_excluded": list(FORBIDDEN_PHYSICAL_GPUS),
        "inspected": inspected,
        "selected": selected,
    }


def run_subproc(attempt_id: str, cmd: list[str], log_dir: Path, gpu_uuid: str | None = None) -> dict:
    """Launch isolated CPU or single-UUID GPU subprocess cleanly and preserve exact log + wall time."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_p = log_dir / f"{attempt_id}.log"
    env = dict(os.environ)
    if gpu_uuid is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["NUMEXPR_NUM_THREADS"] = "4"
    env["VECLIB_MAXIMUM_THREADS"] = "4"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    t0_ts = now()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 4)
    log_p.write_text(proc.stdout)
    return {
        "attempt_id": attempt_id,
        "command": " ".join(cmd),
        "gpu_uuid": gpu_uuid or "CPU_ONLY",
        "started_at": t0_ts,
        "finished_at": now(),
        "elapsed_seconds": elapsed,
        "returncode": int(proc.returncode),
        "log_path": str(log_p),
    }
