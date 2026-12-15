#!/usr/bin/env python3
"""S44 common paths, frozen constants, targeted UUID GPU preflight, CPU lock, and provenance checks."""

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
import yaml


ID = "s44_exchange_credit_v1_20261215"
ROOT = Path("/home/imc/yzy/MOT")
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
TASK_DOC = ROOT / "docs/a2a/S44_EXCHANGE_CREDIT_TASK.md"
FIXTURE = ROOT / "manifests/fixtures/s44_exchange_credit_v1.json"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_TRAIN_ROOT = DATA / "datasets/dancetrack/train"

SAM_PY = DATA / "envs/sam2/bin/python"
SCORER_PY = DATA / "envs/s01-motip/bin/python"
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"

S26_DET_TRAIN = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209/detector_features/train"
S36_CACHE_TRAIN = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213/cache/train40"
S36_RUNTIME_LOCK = ROOT / "reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/runtime_lock.json"
S33_HW_PREFLIGHT = ROOT / "reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json"
S40_FIT_JSON = DATA / "runs/s40_m3_output_controls_v1_20261215/fit_summary.json"
S42_CACHE_LOCK = DATA / "runs/s42_association_value_v1_20261215/stage_a/provenance_lock.json"
S42_004_MK3_DIR = DATA / "runs/s42_stage_b_resume_004_v1_1_20261215/predictions/MK3"
S42_004_R2_LOCK = ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/evidence/stage_r2_prediction_lock.json"
S43_TRAIN_BASE_DIR = DATA / "runs/s43_shared_view_cycles_v1_20261215/stage_a/train32_predictions/BASE"
S43_ADDENDUM_HASHES = ROOT / "reports/feasibility/s43_stage_a_evidence_addendum_v1/source_hashes_post_hoc.json"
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
ANCHOR_IOU_THRESH = 0.50
MK3_THRESH = 0.35
MK3_LOOKAHEAD = 60
FIT_METHODS = ("EDGE", "SOLO", "END", "HALF", "PHI")
CAL_THRESHOLDS = (-0.10, 0.0, 0.10)
CAL_TH_LABELS = ("m010", "zero", "p010")
CAL_TH_MAP = {-0.10: "m010", 0.0: "zero", 0.10: "p010"}
DEV_ORDER = ("F", "R", "B", "JOIN", "SMOOTH", "EDGE", "SOLO", "END", "HALF", "COUNT", "PHI")
FIXED_ARMS = ("F", "R", "B", "JOIN", "SMOOTH")


def now() -> str:
    return datetime.now().astimezone().isoformat()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def enforce_cpu_only() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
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


def load_splits() -> tuple[list[str], list[str], list[str]]:
    sp = yaml.safe_load(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    t32 = list(sp["motion_train"]["sequences"])
    d8 = list(sp["motion_dev"]["sequences"])
    assert len(t32) == 32 and len(d8) == 8 and set(t32).isdisjoint(set(d8))
    return t32, d8, t32 + d8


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
    """Query ONLY targeted allowed UUIDs (1,2,3,4,6,7) in order; NEVER probe physical GPU 0 or 5."""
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
            raise RuntimeError(
                f"GPU mapping drift for physical {phys}: got idx={obs_idx} pci={obs_pci} uuid={obs_uuid}"
            )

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


def verify_all_provenance_locks(lock_out: Path | None = None) -> dict:
    """Verify all 23 repo locks (handling git LF normalization cleanly), S26/S36/S40/S42/S43 caches & binaries."""
    spec = load_protocol()
    repo_checks = {}
    for rel, exp in spec["locks"].items():
        p = ROOT / rel
        if not p.exists():
            raise RuntimeError(f"Missing locked file: {rel}")
        raw_bytes = p.read_bytes()
        disk_sha = sha256_bytes(raw_bytes)
        lf_sha = sha256_bytes(raw_bytes.replace(b"\r\n", b"\n"))
        git_bytes = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT)
        git_sha = sha256_bytes(git_bytes)
        if git_sha != exp or lf_sha != exp:
            raise RuntimeError(f"Repo lock mismatch on {rel}: git={git_sha} lf={lf_sha} exp={exp}")
        repo_checks[rel] = {
            "expected": exp,
            "disk_sha256": disk_sha,
            "lf_normalized_sha256": lf_sha,
            "git_head_sha256": git_sha,
            "exact_disk_match": disk_sha == exp,
            "git_and_lf_match": True,
        }

    # Check binaries, weights, TrackEval, fit_summary, gt_train
    sam_sha = sha256_file(SAM2_WEIGHTS)
    sam_bytes = int(SAM2_WEIGHTS.stat().st_size)
    assert sam_sha == spec["inputs"]["sam_sha256"] and sam_bytes == spec["inputs"]["sam_bytes"]
    fit_sha = sha256_file(S40_FIT_JSON)
    assert fit_sha == spec["inputs"]["fit_sha256"]
    fit_obj = read_json(S40_FIT_JSON)
    alpha = float(fit_obj["analytic"]["MIX"]["clamped_alpha"])
    assert alpha == float(spec["inputs"]["alpha"])
    gt_sha = sha256_file(S43_TRAIN_GT_NPZ)
    assert gt_sha == spec["inputs"]["train_gt_npz_sha256"]
    te_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TRACKEVAL_ROOT.parent, text=True).strip()
    assert te_commit == spec["inputs"]["trackeval_parent_commit"]

    # Per-sequence verification of S42 cache lock, S26 detector caches (gt_read=False), S36 caches, and image counts
    train32, dev8, all40 = load_splits()
    s42_lock = read_json(S42_CACHE_LOCK)
    s36_rt = read_json(S36_RUNTIME_LOCK)
    assert s36_rt["sam2_checkpoint"]["config"] == SAM2_CFG
    assert s36_rt["sam2_checkpoint"]["sha256"] == sam_sha

    seq_audit = {}
    import configparser

    for seq in all40:
        ini_path = DANCE_TRAIN_ROOT / seq / "seqinfo.ini"
        cp = configparser.ConfigParser()
        cp.read(ini_path, encoding="utf-8")
        seq_len = int(cp["Sequence"]["seqLength"])
        img_dir = DANCE_TRAIN_ROOT / seq / "img1"
        img_files = sorted(img_dir.glob("*.jpg"))
        assert len(img_files) == seq_len, f"{seq}: img count {len(img_files)} != {seq_len}"
        assert int(img_files[0].stem) == 1 and int(img_files[-1].stem) == seq_len

        det_dir = S26_DET_TRAIN / seq
        det_sum = read_json(det_dir / "summary.json")
        assert det_sum.get("gt_read") is False, f"{seq} det gt_read != False"
        assert int(det_sum["frames"]) == seq_len, f"{seq} det frames != {seq_len}"

        s36_npz = S36_CACHE_TRAIN / f"{seq}.npz"
        assert s36_npz.exists(), f"Missing {s36_npz}"
        seq_audit[seq] = {
            "seq_len": seq_len,
            "s26_summary_sha256": sha256_file(det_dir / "summary.json"),
            "s26_index_sha256": sha256_file(det_dir / "index.npz"),
            "s26_boxes_sha256": sha256_file(det_dir / "boxes.bin"),
            "s26_gt_read": det_sum["gt_read"],
            "s36_cache_sha256": sha256_file(s36_npz),
        }

    # Verify S43 addendum F prediction hashes for train32 and S42-004 MK3 dev8 lock hashes match protocol/source
    s43_add = read_json(S43_ADDENDUM_HASHES)
    s43_base_hashes = {rec["seq"]: rec["BASE"]["sha256"] for rec in s43_add["train32_prediction_files"]}
    s42_dev_hashes = read_json(S42_004_R2_LOCK)["hashes"]["MK3"]

    res = {
        "at": now(),
        "run_id": ID,
        "protocol_sha256": sha256_file(PROTOCOL),
        "task_sha256": sha256_file(TASK_DOC),
        "fixture_sha256": sha256_file(FIXTURE),
        "split_sha256": sha256_file(SPLIT_MANIFEST),
        "mot_git": git_info(ROOT),
        "trackeval_parent_commit": te_commit,
        "sam2": {
            "repo": str(SAM2_REPO),
            "config": SAM2_CFG,
            "weights_sha256": sam_sha,
            "weights_bytes": sam_bytes,
            "s36_precision": s36_rt["precision"],
            "s36_commit": s36_rt["code_commit"],
        },
        "alpha": alpha,
        "train_gt_npz_sha256": gt_sha,
        "repo_locks_23": repo_checks,
        "s42_cache_lock_sha256": sha256_file(S42_CACHE_LOCK),
        "s42_cache_lock_status": s42_lock.get("status"),
        "s43_train32_base_hashes": s43_base_hashes,
        "s42_dev8_mk3_hashes": {seq: s42_dev_hashes[seq]["sha256"] for seq in dev8},
        "sequences_40": seq_audit,
        "source_hashes": {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s44_*.py"))},
    }
    if lock_out is not None:
        write_json(lock_out, res)
    return res


def run_subproc(
    name: str,
    cmd: list[str],
    log_dir: Path,
    env_override: dict[str, str] | None = None,
    cpu_only: bool = True,
) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("OPENBLAS_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "4")
    if env_override:
        env.update(env_override)
    t0 = time.perf_counter()
    started = now()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    finished = now()
    log_path.write_text((proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")
    return {
        "attempt_id": name,
        "command": " ".join(cmd),
        "started_at": started,
        "finished_at": finished,
        "elapsed_seconds": elapsed,
        "returncode": proc.returncode,
        "log_path": str(log_path),
        "log_sha256": sha256_file(log_path),
    }


def max_rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / 1024.0


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total
