#!/usr/bin/env python3
"""Read-only backfill & byte-level audit of existing S47 v1 materials (CPU-only, never re-runs v1)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any
import numpy as np

from s47r_common import (
    ROOT,
    S36_CACHE_TRAIN,
    V1_REPORT,
    V1_RUN,
    read_json,
    sha256_file,
)


SHARED_NPZ_KEYS = (
    "frames",
    "tids",
    "modal_boxes",
    "det_boxes",
    "has_det",
    "det_conf",
    "scores",
    "nu",
    "ell",
    "miou",
    "roll_wh",
    "nbr_boxes",
    "has_nbr",
    "obj_ptrs",
    "img_wh",
)


def _byte_level_npz_slice_compare(npz_a: Any, mask_a: np.ndarray | None, npz_b: Any, mask_b: np.ndarray | None) -> dict[str, Any]:
    per_key = {}
    all_equal = True
    for k in SHARED_NPZ_KEYS:
        va = npz_a[k] if (mask_a is None or k == "img_wh") else npz_a[k][mask_a]
        vb = npz_b[k] if (mask_b is None or k == "img_wh") else npz_b[k][mask_b]
        same_shape = tuple(va.shape) == tuple(vb.shape)
        same_dtype = str(va.dtype) == str(vb.dtype)
        if same_shape and same_dtype:
            equal_exact = bool(np.array_equal(va, vb, equal_nan=True) if va.dtype.kind == "f" else np.array_equal(va, vb))
        else:
            equal_exact = False
        if not (same_shape and same_dtype and equal_exact):
            all_equal = False
        per_key[k] = {
            "shape_a": list(va.shape),
            "shape_b": list(vb.shape),
            "dtype_a": str(va.dtype),
            "dtype_b": str(vb.dtype),
            "exact_byte_equal": equal_exact,
        }
    return {"all_15_keys_exact_byte_equal": all_equal, "keys": per_key}


def _row_forensics(npz: Any, frame: int, tid: int) -> dict[str, Any]:
    m = (npz["frames"] == frame) & (npz["tids"] == tid)
    cnt = int(m.sum())
    if cnt != 1:
        return {"found_count": cnt}
    idx = int(np.where(m)[0][0])
    out = {
        "found_count": 1,
        "row_index": idx,
        "score": float(npz["scores"][idx]),
        "has_det": int(npz["has_det"][idx]),
        "det_conf": float(npz["det_conf"][idx]),
        "ell": float(npz["ell"][idx]),
        "nu": float(npz["nu"][idx]),
        "miou": float(npz["miou"][idx]),
        "modal_box": [float(x) for x in npz["modal_boxes"][idx]],
        "det_box": [float(x) for x in npz["det_boxes"][idx]],
        "roll_wh": [float(x) for x in npz["roll_wh"][idx]],
    }
    if "det_ids" in npz.files:
        out["det_id"] = int(npz["det_ids"][idx])
    return out


def audit_v1_backfill() -> dict[str, Any]:
    """Collect read-only audit of r0 preflight, A0->final tool diff, and byte-level 0020 smoke NPZ/ledger forensics."""
    r0_attempt_p = V1_RUN / "repairs/attempt_stage_a1_r0.json"
    hw_p = V1_RUN / "stage_a1/hardware_preflight.json"
    a0_lock_p = V1_RUN / "stage_a0/stage_a0_lock.json"
    final_src_p = V1_REPORT / "evidence/source_hashes.json"

    r0_attempt = read_json(r0_attempt_p)
    hw_preflight = read_json(hw_p)
    a0_lock = read_json(a0_lock_p)
    final_src = read_json(final_src_p)

    # 1. r0 preflight check
    r0_preflight_on_disk = hw_preflight["at"] <= r0_attempt["started_at"]
    preflight_audit = {
        "r0_window": [r0_attempt["started_at"], r0_attempt["ended_at"]],
        "r0_cuda_visible_devices": r0_attempt["cuda_visible_devices"],
        "r0_log_sha256": sha256_file(V1_RUN / "attempts/stage_a1_parity_smoke.log"),
        "existing_hardware_preflight_at": hw_preflight["at"],
        "existing_hardware_preflight_sha256": sha256_file(hw_p),
        "r0_separate_preflight_on_disk": r0_preflight_on_disk,
        "status": "PRESENT" if r0_preflight_on_disk else "MISSING_UNRECOVERABLE_ON_DISK_OVERWRITTEN_BY_R1",
    }

    # 2. A0 -> final script hash audit
    a0_src = a0_lock.get("source_hashes", {})
    repair_001 = read_json(V1_RUN / "repairs/repair_001.json")
    source_diff_summary = {}
    for k in sorted(set(a0_src) | set(final_src)):
        ha = a0_src.get(k)
        hf = final_src.get(k)
        if ha == hf:
            rel = "UNCHANGED_FROM_A0"
        elif k in repair_001.get("post_hashes", {}):
            rel = "COVERED_BY_REPAIR_001_PATCH"
        else:
            rel = "MODIFIED_OUTSIDE_REPAIR_001_PRE_FINAL_SOURCE_MISSING_UNRECOVERABLE"
        source_diff_summary[k] = {"a0_sha256": ha, "final_sha256": hf, "status": rel}

    # 3. 0020 Smoke NPZ & ledger byte-level forensics
    p_s0_full = V1_RUN / "stage_a1/smoke/S0_0020_full.npz"
    p_s0_pre200 = V1_RUN / "stage_a1/smoke/S0_0020_prefix200.npz"
    p_s0_ledger = V1_RUN / "stage_a1/smoke/S0_0020_full_ledger.json.gz"
    p_s36_0020 = S36_CACHE_TRAIN / "dancetrack0020.npz"

    s0_full = np.load(p_s0_full)
    s0_pre = np.load(p_s0_pre200)
    s36_0020 = np.load(p_s36_0020)

    m_f_95 = s0_full["frames"] <= 95
    m_s_95 = s36_0020["frames"] <= 95
    m_f_200 = s0_full["frames"] <= 200
    m_p_95 = s0_pre["frames"] <= 95

    cmp_full95_vs_s36 = _byte_level_npz_slice_compare(s0_full, m_f_95, s36_0020, m_s_95)
    cmp_pre200_vs_full200 = _byte_level_npz_slice_compare(s0_pre, None, s0_full, m_f_200)
    cmp_pre95_vs_s36 = _byte_level_npz_slice_compare(s0_pre, m_p_95, s36_0020, m_s_95)

    assert cmp_full95_vs_s36["all_15_keys_exact_byte_equal"], "Expected exact 1..95 parity in v1 S0_0020_full"
    assert cmp_pre200_vs_full200["all_15_keys_exact_byte_equal"], "Expected exact prefix200 parity in v1 S0_0020"
    assert cmp_pre95_vs_s36["all_15_keys_exact_byte_equal"], "Expected exact 1..95 parity in v1 S0_0020_prefix200"

    with gzip.open(p_s0_ledger, "rt", encoding="utf-8") as gf:
        led = json.load(gf)
    f96_led = [fr for fr in led["frames"] if int(fr["t"]) == 96]
    tid38_writes_upto_100 = [we for we in led["write_events"] if int(we[1]) == 38 and int(we[0]) <= 100]

    smoke_forensics = {
        "files": {
            "S0_0020_full.npz": {"bytes": int(p_s0_full.stat().st_size), "sha256": sha256_file(p_s0_full), "rows": int(len(s0_full["frames"]))},
            "S0_0020_prefix200.npz": {"bytes": int(p_s0_pre200.stat().st_size), "sha256": sha256_file(p_s0_pre200), "rows": int(len(s0_pre["frames"]))},
            "S0_0020_full_ledger.json.gz": {"bytes": int(p_s0_ledger.stat().st_size), "sha256": sha256_file(p_s0_ledger)},
            "s36_dancetrack0020.npz": {"bytes": int(p_s36_0020.stat().st_size), "sha256": sha256_file(p_s36_0020), "rows": int(len(s36_0020["frames"]))},
        },
        "cmp_full_1_95_vs_s36": cmp_full95_vs_s36,
        "cmp_prefix200_vs_full_1_200": cmp_pre200_vs_full200,
        "cmp_prefix200_1_95_vs_s36": cmp_pre95_vs_s36,
        "frame96_tid38_s47_full": _row_forensics(s0_full, 96, 38),
        "frame96_tid38_s47_prefix200": _row_forensics(s0_pre, 96, 38),
        "frame96_tid38_s36": _row_forensics(s36_0020, 96, 38),
        "frame96_ledger_emitted_tids": f96_led[0]["emitted_tids"] if f96_led else [],
        "tid38_write_events_upto_f100": tid38_writes_upto_100,
    }

    unpersisted_v1_items = [
        {"item": "parity_fp32_bf16.json", "status": "MISSING_UNRECOVERABLE_ON_DISK_EXITED_AT_LINE_348"},
        {"item": "smoke_and_projection.json", "status": "MISSING_UNRECOVERABLE_ON_DISK_EXITED_AT_LINE_348"},
        {"item": "stage_a1_summary.json", "status": "MISSING_UNRECOVERABLE_ON_DISK_EXITED_AT_LINE_348"},
        {"item": "S7_0020_full.npz / S7_0020_prefix200.npz", "status": "MISSING_NOT_EXECUTED_BEFORE_LINE_348_EXIT"},
    ]

    return {
        "r0_preflight_audit": preflight_audit,
        "a0_to_final_source_audit": source_diff_summary,
        "smoke_0020_forensics": smoke_forensics,
        "unpersisted_v1_items": unpersisted_v1_items,
    }
