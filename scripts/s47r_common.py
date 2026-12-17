#!/usr/bin/env python3
"""S47 v1.1 isolated common paths, protocol constants, UUID-targeted GPU preflight, and selection/effect helpers."""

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
from typing import Any
import numpy as np
import yaml


ID = "s47_online_lifecycle_v1_1_20261216"
V1_ID = "s47_online_lifecycle_v1_20261216"

ROOT = Path("/home/imc/yzy/MOT")
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
V1_RUN = DATA / "runs" / V1_ID
V1_REPORT = ROOT / "reports/feasibility" / V1_ID

PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
PARENT_PROTOCOL = ROOT / "manifests/protocols" / f"{V1_ID}.yaml"
TASK_DOC = ROOT / "docs/a2a/S47_ONLINE_LIFECYCLE_RESUME_V1_1.md"
PARENT_TASK_DOC = ROOT / "docs/a2a/S47_ONLINE_LIFECYCLE_TASK.md"
FIXTURE_MAIN = ROOT / "manifests/fixtures/s47_lifecycle_v1.json"
FIXTURE_RESUME = ROOT / "manifests/fixtures/s47_resume_v1_1.json"
FIXTURE_RESIDUAL = ROOT / "manifests/fixtures/s47_residual_schema_v1.json"
SPLIT_MANIFEST = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
DANCE_TRAIN_ROOT = DATA / "datasets/dancetrack/train"

SAM_PY = DATA / "envs/sam2/bin/python"
SCORE_PY = DATA / "envs/s01-motip/bin/python"
TRACKEVAL_ROOT = DATA / "third_party/MOTIP/TrackEval"

S26_DET_TRAIN = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209/detector_features/train"
S26_DET_CKPT = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209/detector_training/s26_stage_b_v1/final.pth"
S36_CACHE_TRAIN = DATA / "runs/s36_amodal_sam2_st_idc_mot_20261213/cache/train40"
S40_MIX_FIT = DATA / "runs/s40_m3_output_controls_v1_20261215/fit_summary.json"
S42_004_PRED_ROOT = DATA / "runs/s42_stage_b_resume_004_v1_1_20261215/predictions"
S42_004_LOCK = ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/evidence/stage_r2_prediction_lock.json"
S44_STAGE_A_LOCK = ROOT / "reports/feasibility/s44_exchange_credit_v1_20261215/evidence/stage_a_lock.json"
S33_HW_PREFLIGHT = ROOT / "reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json"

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
ALPHA_MIX = 0.9076528040395438
VIEWS = ("RAW", "MIX", "DET")
EXECUTION_ORDER = (
    "S0",
    "S7",
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "CTI_RELAX_ONLY",
    "CTI_DYNAMIC_ONLY",
    "CTI_NO_NEGATIVE",
)
TIEBREAK_ORDER = (
    "S0",
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "S7",
    "CTI_RELAX_ONLY",
    "CTI_DYNAMIC_ONLY",
    "CTI_NO_NEGATIVE",
)
FACTORIAL_BITS = {
    "S0": (0, 0, 0),
    "S1": (1, 0, 0),
    "S2": (0, 1, 0),
    "S3": (0, 0, 1),
    "S4": (1, 1, 0),
    "S5": (1, 0, 1),
    "S6": (0, 1, 1),
    "S7": (1, 1, 1),
}
BIRTH_MODES = {
    "S0": "S0",
    "S2": "S0",
    "S3": "S0",
    "S6": "S0",
    "S1": "FULL",
    "S4": "FULL",
    "S5": "FULL",
    "S7": "FULL",
    "CTI_RELAX_ONLY": "RELAX",
    "CTI_DYNAMIC_ONLY": "DYNAMIC",
    "CTI_NO_NEGATIVE": "NO_NEGATIVE",
}
BIRTH_SPEC = {
    "S0": ("strict", False, False, False),
    "RELAX": ("relaxed", False, False, False),
    "DYNAMIC": ("strict", True, False, False),
    "NO_NEGATIVE": ("relaxed", True, False, True),
    "FULL": ("relaxed", True, True, True),
}
COMPARATORS = ("S0_MIX", "S0_DET", "REF_MK3")
METRICS_9 = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")
FLOAT_METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")
INT_METRICS = ("IDSW", "FP", "FN", "Frag")


def now() -> str:
    return datetime.now().astimezone().isoformat()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def enforce_cpu_only(threads: int = 8) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t = str(threads)
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["NUMEXPR_NUM_THREADS"] = t
    os.environ["VECLIB_MAXIMUM_THREADS"] = t
    os.environ.setdefault("PYTHONNOUSERSITE", "1")


def read_json(path: Path) -> Any:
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


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def load_protocol(path: Path = PROTOCOL) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_resolved_protocol() -> dict:
    parent = load_protocol(PARENT_PROTOCOL)
    delta = load_protocol(PROTOCOL)
    merged = {
        "protocol_id": delta["protocol_id"],
        "version": delta["version"],
        "design_frozen_at": delta["design_frozen_at"],
        "status": delta["status"],
        "base_commit": delta["base_commit"],
        "parent_protocol_id": parent["protocol_id"],
        "parent_design_frozen_at": parent["design_frozen_at"],
        "task": delta["task"],
        "parent_task": parent["task"],
        "fixture": delta["fixture"],
        "parent_fixtures": parent["fixtures"],
        "diagnostic_schema": parent["diagnostic_schema"],
        "paths_parent": parent["paths"],
        "paths_override": delta["paths_override"],
        "budget_v1_1": delta["budget"],
        "execution_addendum": delta["execution_addendum"],
    }
    for sec in delta["inherits"]["immutable_sections"]:
        merged[sec] = parent[sec]
    merged["resources"] = parent["resources"]
    merged["locks_parent"] = parent["locks"]
    merged["locks_v1_1"] = delta["locks_sha256"]
    return merged


def load_motion_dev8() -> list[str]:
    sp = yaml.safe_load(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    d8 = list(sp["motion_dev"]["sequences"])
    assert len(d8) == 8
    return d8


def seq_info(seq: str) -> tuple[int, int, int]:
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


def targeted_gpu_preflight(out_path: Path | None = None, attempt_id: str = "", idle_mem_mib_max: int = 200) -> dict:
    """Query ONLY S33 allowed UUIDs (1,2,3,4,6,7) in physical order; NEVER probe GPU 0 or 5."""
    hw = read_json(S33_HW_PREFLIGHT)
    states = hw["states"]
    probed = {}
    idle_list = []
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
        if is_idle:
            idle_list.append(rec)

    out = {
        "at": now(),
        "attempt_id": attempt_id,
        "allowed_order": list(ALLOWED_PHYSICAL_GPUS),
        "forbidden_never_probed": list(FORBIDDEN_PHYSICAL_GPUS),
        "probed_by_uuid": probed,
        "idle_eligible_gpus": [r["physical_index"] for r in idle_list],
        "selected_first_idle": idle_list[0] if idle_list else None,
    }
    if out_path is not None:
        write_json(out_path, out)
    return out


def box_iou_matrix_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Continuous xyxy float64 IoU without +1 or epsilon."""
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


def factorial_effects_from_s0_s7(vals: dict[str, float]) -> dict[str, float]:
    """Exact 2^3 C/A/M cube edges, main effects, pairwise interactions, triple interaction, and named contrasts."""
    y = {k: float(vals[k]) for k in ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")}
    edges_c = {
        "C_at_A0M0": y["S1"] - y["S0"],
        "C_at_A1M0": y["S4"] - y["S2"],
        "C_at_A0M1": y["S5"] - y["S3"],
        "C_at_A1M1": y["S7"] - y["S6"],
    }
    edges_a = {
        "A_at_C0M0": y["S2"] - y["S0"],
        "A_at_C1M0": y["S4"] - y["S1"],
        "A_at_C0M1": y["S6"] - y["S3"],
        "A_at_C1M1": y["S7"] - y["S5"],
    }
    edges_m = {
        "M_at_C0A0": y["S3"] - y["S0"],
        "M_at_C1A0": y["S5"] - y["S1"],
        "M_at_C0A1": y["S6"] - y["S2"],
        "M_at_C1A1": y["S7"] - y["S4"],
    }
    main_c = float(np.mean(list(edges_c.values())))
    main_a = float(np.mean(list(edges_a.values())))
    main_m = float(np.mean(list(edges_m.values())))

    ca_m0 = y["S4"] - y["S2"] - y["S1"] + y["S0"]
    ca_m1 = y["S7"] - y["S6"] - y["S5"] + y["S3"]
    int_ca = 0.5 * (ca_m0 + ca_m1)

    cm_a0 = y["S5"] - y["S3"] - y["S1"] + y["S0"]
    cm_a1 = y["S7"] - y["S6"] - y["S4"] + y["S2"]
    int_cm = 0.5 * (cm_a0 + cm_a1)

    am_c0 = y["S6"] - y["S3"] - y["S2"] + y["S0"]
    am_c1 = y["S7"] - y["S5"] - y["S4"] + y["S1"]
    int_am = 0.5 * (am_c0 + am_c1)

    int_cam = ca_m1 - ca_m0
    out = {
        **edges_c,
        **edges_a,
        **edges_m,
        "CTI_main": main_c,
        "ACM_main": main_a,
        "MGG_main": main_m,
        "CTI_ACM": float(int_ca),
        "CTI_MGG": float(int_cm),
        "ACM_MGG": float(int_am),
        "CTI_ACM_MGG": float(int_cam),
    }
    if all(k in vals for k in ("CTI_RELAX_ONLY", "CTI_DYNAMIC_ONLY", "CTI_NO_NEGATIVE")):
        out["CTI_RELAX_ONLY_minus_S0"] = float(vals["CTI_RELAX_ONLY"]) - y["S0"]
        out["CTI_DYNAMIC_ONLY_minus_S0"] = float(vals["CTI_DYNAMIC_ONLY"]) - y["S0"]
        out["S1_minus_CTI_NO_NEGATIVE"] = y["S1"] - float(vals["CTI_NO_NEGATIVE"])
        out["CTI_NO_NEGATIVE_minus_CTI_RELAX_ONLY"] = float(vals["CTI_NO_NEGATIVE"]) - float(vals["CTI_RELAX_ONLY"])
    return out


def select_winner_and_evaluate_gates(
    agg_by_cond: dict[str, dict[str, float | int]],
    seq_by_cond: dict[str, dict[str, dict[str, float | int]]],
    dev8: list[str],
) -> tuple[str, list[dict[str, Any]], bool]:
    """Select unique winner W on MIX ONLY and evaluate all 18 conjunctive gate checks against S0_MIX, S0_DET, REF_MK3."""
    def _rank_key(arm: str) -> tuple:
        c = agg_by_cond[f"{arm}_MIX"]
        return (
            -float(c["HOTA"]),
            -float(c["AssA"]),
            -float(c["IDF1"]),
            int(c["IDSW"]),
            TIEBREAK_ORDER.index(arm),
        )

    w_arm = min(EXECUTION_ORDER, key=_rank_key)
    w_cond = f"{w_arm}_MIX"
    w_comb = agg_by_cond[w_cond]

    gate_rows: list[dict[str, Any]] = []
    all_18_pass = True
    for comp in COMPARATORS:
        c_comb = agg_by_cond[comp]
        d_hota = float(w_comb["HOTA"]) - float(c_comb["HOTA"])
        d_assa = float(w_comb["AssA"]) - float(c_comb["AssA"])
        d_idf1 = float(w_comb["IDF1"]) - float(c_comb["IDF1"])
        d_deta = float(w_comb["DetA"]) - float(c_comb["DetA"])
        d_idsw = int(w_comb["IDSW"]) - int(c_comb["IDSW"])
        wins = sum(
            1
            for seq in dev8
            if float(seq_by_cond[w_cond][seq]["HOTA"]) > float(seq_by_cond[comp][seq]["HOTA"])
        )
        checks = [
            ("HOTA_ge_1_50", float(d_hota), ">= 1.50", d_hota >= 1.50),
            ("AssA_ge_2_50", float(d_assa), ">= 2.50", d_assa >= 2.50),
            ("IDF1_ge_1_00", float(d_idf1), ">= 1.00", d_idf1 >= 1.00),
            ("DetA_ge_m0_30", float(d_deta), ">= -0.30", d_deta >= -0.30),
            ("IDSW_le_0", int(d_idsw), "<= 0", d_idsw <= 0),
            ("strict_HOTA_wins_ge_5_of_8", int(wins), ">= 5", wins >= 5),
        ]
        for gname, val, thr, ok in checks:
            if not ok:
                all_18_pass = False
            gate_rows.append(
                {
                    "winner": w_arm,
                    "comparator": comp,
                    "gate": gname,
                    "value": val,
                    "threshold": thr,
                    "passed": bool(ok),
                }
            )
    return w_arm, gate_rows, all_18_pass


def rows_to_mot_text(rows: list[tuple]) -> str:
    return "".join(
        f"{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n"
        for (fr, tid, x, y, w, h, sc) in rows
    )


def render_three_views_from_cache(cache_npz_path: Path, alpha: float = ALPHA_MIX) -> dict[str, list[tuple]]:
    """Render RAW, MIX, DET identically to S36/S40/S42 from one S36-format emission NPZ cache."""
    from s36_engine import emit_arm_from_cache
    from s40_controls import apply_mix_np
    from s42_decoders import _rows_from_arrays

    npz = np.load(cache_npz_path)
    frames = npz["frames"].astype(np.int32)
    tids = npz["tids"].astype(np.int32)
    modals = npz["modal_boxes"].astype(np.float32)
    dets = npz["det_boxes"].astype(np.float32)
    has_det = npz["has_det"].astype(bool)
    scores = npz["scores"].astype(np.float32)
    img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

    raw_rows = emit_arm_from_cache(cache_npz_path, "A0_S0_PERSISTENT_SAM2")
    mix_boxes = apply_mix_np(modals, dets, has_det, float(alpha), img_wh)
    det_boxes = apply_mix_np(modals, dets, has_det, 1.0, img_wh)
    mix_rows = _rows_from_arrays(frames, tids, mix_boxes, scores)
    det_rows = _rows_from_arrays(frames, tids, det_boxes, scores)
    assert len(raw_rows) == len(mix_rows) == len(det_rows)
    return {"RAW": raw_rows, "MIX": mix_rows, "DET": det_rows}


def verify_view_row_parity(views: dict[str, list[tuple]]) -> dict[str, Any]:
    """Verify exact frame/tid/row-order/score identity across RAW, MIX, DET within one rollout."""
    r_rows, m_rows, d_rows = views["RAW"], views["MIX"], views["DET"]
    n = len(r_rows)
    assert len(m_rows) == n and len(d_rows) == n
    max_score_diff = 0.0
    keys_seen = set()
    for rr, mr, dr in zip(r_rows, m_rows, d_rows):
        assert int(rr[0]) == int(mr[0]) == int(dr[0])
        assert int(rr[1]) == int(mr[1]) == int(dr[1])
        key = (int(rr[0]), int(rr[1]))
        assert key not in keys_seen, f"Duplicate (frame, tid) key in emitted views: {key}"
        keys_seen.add(key)
        d1 = abs(float(rr[6]) - float(mr[6]))
        d2 = abs(float(rr[6]) - float(dr[6]))
        assert d1 == 0.0 and d2 == 0.0
        max_score_diff = max(max_score_diff, d1, d2)
    return {"rows": n, "unique_ft_keys": len(keys_seen), "max_score_diff": max_score_diff, "passed": True}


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
        "raw_wall_seconds": elapsed,
        "command": cmd,
        "cwd": str(cwd),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "exit_code": int(proc.returncode),
        "log_path": str(log_path),
        "log_sha256": sha256_file(log_path),
    }
