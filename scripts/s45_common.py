#!/usr/bin/env python3
"""S45 frozen paths, constants, lock verification (18 S45 + 23 S44 + 40 F + 32 R), CPU/GPU guards, and I/O helpers."""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import yaml


ID = "s45_native_path_cut_v1_20261216"
ROOT = Path("/home/imc/yzy/MOT")
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
S44_PROTOCOL = ROOT / "manifests/protocols/s44_exchange_credit_v1_20261215.yaml"
TASK_DOC = ROOT / "docs/a2a/S45_NATIVE_PATH_CUT_TASK.md"
FIXTURE = ROOT / "manifests/fixtures/s45_native_path_cut_v1.json"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"

SAM_PY = DATA / "envs/sam2/bin/python"
SCORER_PY = DATA / "envs/s01-motip/bin/python"
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"

S44_F_DIR = DATA / "runs/s44_exchange_credit_v1_20261215/predictions/F"
S44_R_DIR = DATA / "runs/s44_exchange_credit_v1_20261215/predictions/R"
S44_F_LOCK = ROOT / "reports/feasibility/s44_exchange_credit_v1_20261215/evidence/f_lock.json"
S44_GRAPH_CSV = ROOT / "reports/feasibility/s44_exchange_credit_v1_20261215/evidence/per_sequence_graph_summary.csv"
S44_STAGE_A_LOCK = ROOT / "reports/feasibility/s44_exchange_credit_v1_20261215/evidence/stage_a_lock.json"
S43_TRAIN_GT_NPZ = DATA / "runs/s43_shared_view_cycles_v1_20261215/stage_a/train32_gt.npz"
S33_HW_PREFLIGHT = ROOT / "reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json"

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
ALPHA = 0.9076528040395438
TICK_SCALE = 1_000_000

NATIVE_ARMS = ("F", "R", "VIDEO", "GROUP", "SPLIT", "FLAT", "CUT")
DIAG_ANCHOR_ARMS = ("ANCHOR_F", "ANCHOR_R", "ANCHOR_SPLIT", "ANCHOR_CUT")
TRAIN_ONLY_ARMS = ("GT_SPLIT", "GT_CUT")


def now() -> str:
    return datetime.now().astimezone().isoformat()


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


def _check_repo_lock_map(lock_map: dict[str, str], allow_crlf_csv: bool = False) -> dict:
    out = {}
    for rel, exp in lock_map.items():
        p = ROOT / rel
        if not p.exists():
            raise RuntimeError(f"Missing locked repo file: {rel}")
        raw_bytes = p.read_bytes()
        disk_sha = sha256_bytes(raw_bytes)
        lf_sha = sha256_bytes(raw_bytes.replace(b"\r\n", b"\n"))
        git_bytes = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT)
        git_sha = sha256_bytes(git_bytes)
        if disk_sha != exp:
            if not (allow_crlf_csv and rel.endswith(".csv") and git_sha == exp and lf_sha == exp):
                raise RuntimeError(f"Repo lock mismatch on {rel}: disk={disk_sha} lf={lf_sha} git={git_sha} exp={exp}")
        out[rel] = {
            "expected": exp,
            "disk_sha256": disk_sha,
            "lf_normalized_sha256": lf_sha,
            "git_head_sha256": git_sha,
            "exact_disk_match": (disk_sha == exp),
            "git_and_lf_match": (git_sha == exp and lf_sha == exp),
        }
    return out


def verify_all_s45_locks(lock_out: Path | None = None) -> dict:
    """Verify all 18 S45 locks, 23 S44 locks (CSV CRLF via git/LF), 40 F SHAs, 32 R SHAs, GT & TrackEval."""
    spec = load_protocol()
    s44_spec = yaml.safe_load(S44_PROTOCOL.read_text(encoding="utf-8"))

    s45_locks = _check_repo_lock_map(spec["locks"], allow_crlf_csv=False)
    s44_locks = _check_repo_lock_map(s44_spec["locks"], allow_crlf_csv=True)

    train32, dev8, all40 = load_splits()
    f_lock = read_json(S44_F_LOCK)["sequences"]
    with S44_GRAPH_CSV.open("r", encoding="utf-8", newline="") as f:
        s44_grows = {r["seq"]: r for r in csv.DictReader(f)}

    f_checks = {}
    r_checks = {}
    dev8_rows = 0
    for seq in all40:
        fp = S44_F_DIR / f"{seq}.txt"
        assert fp.exists(), f"Missing S44 F file {fp}"
        fsha = sha256_file(fp)
        assert fsha == f_lock[seq]["sha256"], f"F lock SHA mismatch on {seq}"
        f_checks[seq] = {"rows": f_lock[seq]["rows"], "sha256": fsha}
        if seq in dev8:
            dev8_rows += int(f_lock[seq]["rows"])
        else:
            rp = S44_R_DIR / f"{seq}.txt"
            assert rp.exists(), f"Missing S44 R file {rp}"
            rsha = sha256_file(rp)
            assert rsha == s44_grows[seq]["r_sha256"], f"R lock SHA mismatch on {seq}"
            r_checks[seq] = {"rows": int(s44_grows[seq]["r_rows"]), "sha256": rsha}
    assert dev8_rows == int(spec["provenance"]["dev"]["F_rows"])

    s44_a_lock = read_json(S44_STAGE_A_LOCK)
    gt_sha = sha256_file(S43_TRAIN_GT_NPZ)
    assert gt_sha == s44_spec["inputs"]["train_gt_npz_sha256"]
    te_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TRACKEVAL_ROOT.parent, text=True).strip()
    assert te_commit == "ffc0e905ac196a603027eca8d18fb0dff48c8bcc"
    assert float(s44_a_lock["alpha"]) == ALPHA

    seq_lens = {seq: int(v["seq_len"]) for seq, v in s44_a_lock["sequences_40"].items()}
    res = {
        "at": now(),
        "run_id": ID,
        "protocol_sha256": sha256_file(PROTOCOL),
        "task_sha256": sha256_file(TASK_DOC),
        "fixture_sha256": sha256_file(FIXTURE),
        "split_sha256": sha256_file(SPLIT_MANIFEST),
        "mot_git": git_info(ROOT),
        "trackeval_parent_commit": te_commit,
        "train_gt_npz_sha256": gt_sha,
        "alpha": ALPHA,
        "s45_repo_locks_18": s45_locks,
        "s44_repo_locks_23": s44_locks,
        "f_40": f_checks,
        "r_32": r_checks,
        "seq_lens": seq_lens,
        "source_hashes": {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s45_*.py"))},
    }
    if lock_out is not None:
        write_json(lock_out, res)
    return res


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
        assert _norm_pci(st_rec["pci"]) == _norm_pci(exp_pci)
        assert st_rec["uuid"] == exp_uuid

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
            raise RuntimeError(f"GPU mapping drift for {phys}: idx={obs_idx} pci={obs_pci} uuid={obs_uuid}")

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


def run_subproc(
    name: str,
    cmd: list[str],
    log_dir: Path,
    env_override: dict[str, str] | None = None,
    cpu_only: bool = True,
) -> dict:
    import time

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
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
