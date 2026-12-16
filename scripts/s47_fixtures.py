#!/usr/bin/env python3
"""S47 Stage A0 & B offline contract tests matching manifests/fixtures/s47_lifecycle_v1.json and historical cache parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from s47_common import (
    ALPHA_MIX,
    BIRTH_SPEC,
    FIXTURE_MAIN,
    S36_CACHE_TRAIN,
    S42_004_LOCK,
    S42_004_PRED_ROOT,
    factorial_effects_from_s0_s7,
    load_motion_dev8,
    read_json,
    render_three_views_from_cache,
    seq_info,
    sha256_text,
)


def evaluate_birth_gate(
    mode_key: str,
    det_score: float,
    area: float,
    occ_fraction: float,
    max_box_iou: float,
    dup_fraction: float,
    nonempty_mask: bool = True,
) -> str:
    """Exact offline birth decision matching S47 birth_spec columns: R, P, N, D, or E."""
    cov_rule, _dyn, add_neg, postcheck = BIRTH_SPEC[mode_key]
    if det_score < 0.50 or area < 400.0 or max_box_iou >= 0.45:
        return "R"
    if cov_rule == "strict":
        if occ_fraction >= 0.30:
            return "R"
    else:
        if occ_fraction > 0.55:
            return "R"
    if postcheck:
        if not nonempty_mask:
            return "E"
        if dup_fraction > 0.03:
            return "D"
    if add_neg and occ_fraction > 0.35 and occ_fraction <= 0.55:
        return "N"
    return "P"


def select_acm_and_recent_views(
    t: int,
    birth_f: int,
    eligible_promotions: list[int],
    fifo_times: list[int],
    max_cond: int = 6,
    min_age: int = 16,
    num_maskmem: int = 7,
    max_obj_ptrs: int = 16,
) -> dict[str, Any]:
    """Select active cond frames and valid recent spatial/pointer FIFO frames at read time t."""
    mature = [int(f) for f in sorted(eligible_promotions) if int(f) <= int(t) - min_age and int(f) != int(birth_f)]
    kept_extra = mature[-(max_cond - 1) :] if max_cond > 1 else []
    read_cond = [int(birth_f)] + kept_extra

    # Omit any stale non-cond FIFO slots older than t - 15 (t_diff >= max_obj_ptrs)
    valid_fifo = {int(f) for f in fifo_times if 1 <= int(t) - int(f) <= max_obj_ptrs - 1}
    read_spatial = []
    for t_pos in range(1, num_maskmem):
        t_rel = num_maskmem - t_pos
        prev_f = int(t) - t_rel
        if prev_f in valid_fifo:
            read_spatial.append(prev_f)

    recent_ptrs = [int(t) - td for td in range(1, max_obj_ptrs) if (int(t) - td) in valid_fifo]
    return {
        "read_cond": read_cond,
        "read_spatial": read_spatial,
        "recent_ptr_count": len(recent_ptrs),
        "total_ptr_count_before_split": len(read_cond) + len(recent_ptrs),
    }


def arbitrate_motion_pair(
    i_tid: int,
    j_tid: int,
    i_birth: int,
    j_birth: int,
    i_score: float,
    j_score: float,
    i_prev_mean: float | None,
    j_prev_mean: float | None,
    distance_sq: float | None,
    n_shared_motion: int = 8,
) -> tuple[int, str]:
    """Exact arbitration rule for triggered edge (i_tid, j_tid); returns (loser_tid, reason)."""
    low_i = i_score < 2.0
    low_j = j_score < 2.0
    if low_i != low_j:
        return (i_tid, "single_low_logit") if low_i else (j_tid, "single_low_logit")

    def younger() -> tuple[int, str]:
        if i_birth != j_birth:
            return (j_tid, "younger_birth") if j_birth > i_birth else (i_tid, "younger_birth")
        return (j_tid, "tie_larger_tid") if j_tid > i_tid else (i_tid, "tie_larger_tid")

    if distance_sq is not None and n_shared_motion >= 2 and distance_sq <= 6.0:
        return younger()

    if i_prev_mean is not None and j_prev_mean is not None:
        drop_i = float(i_prev_mean) - float(i_score)
        drop_j = float(j_prev_mean) - float(j_score)
        if i_score <= j_score - 4.0 and drop_i >= 4.0:
            return i_tid, "decisive_score_drop"
        if j_score <= i_score - 4.0 and drop_j >= 4.0:
            return j_tid, "decisive_score_drop"
    return younger()


def run_all_lifecycle_fixtures() -> dict[str, Any]:
    """Execute all contract fixture checks from manifests/fixtures/s47_lifecycle_v1.json plus additional edge checks."""
    fx = read_json(FIXTURE_MAIN)

    # 1. Birth gate rows & same-frame dynamic ordering check
    b = fx["birth"]
    mode_map = {"S0": "S0", "CTI_RELAX_ONLY": "RELAX", "CTI_NO_NEGATIVE": "NO_NEGATIVE", "S1": "FULL"}
    for r_idx, row in enumerate(b["rows"]):
        det_sc, area, occ, box_iou, dup = map(float, row[:5])
        for ci, arm_col in enumerate(["S0", "CTI_RELAX_ONLY", "CTI_NO_NEGATIVE", "S1"]):
            exp = row[5 + ci]
            got = evaluate_birth_gate(mode_map[arm_col], det_sc, area, occ, box_iou, dup)
            assert got == exp, f"Birth fixture row {r_idx} col {arm_col}: got {got} != exp {exp}"

    # Same-frame test: two identical boxes [50,50,100,100], initially 0 tracks
    sf = b["same_frame"]
    boxes = [np.array(bx, dtype=np.float32) for bx in sf["boxes_xyxy"]]
    for arm_name, exp_acc in sf["expected_accepted"].items():
        mkey = {"S0": "S0", "CTI_RELAX_ONLY": "RELAX", "CTI_DYNAMIC_ONLY": "DYNAMIC", "CTI_NO_NEGATIVE": "NO_NEGATIVE", "S1": "FULL"}[arm_name]
        cov_rule, dyn, _neg, postcheck = BIRTH_SPEC[mkey]
        active_boxes: list[np.ndarray] = []
        union_area = 0.0
        acc = 0
        for bx in boxes:
            bx_area = float((bx[2] - bx[0]) * (bx[3] - bx[1]))
            occ = float(union_area / bx_area) if (dyn and len(active_boxes) > 0) else 0.0
            max_biou = 1.0 if (dyn and len(active_boxes) > 0) else 0.0
            dup = float(union_area / bx_area) if (dyn and len(active_boxes) > 0) else 0.0
            dec = evaluate_birth_gate(mkey, 0.9, bx_area, occ, max_biou, dup, nonempty_mask=True)
            if dec in ("P", "N"):
                acc += 1
                if dyn:
                    active_boxes.append(bx)
                    union_area = bx_area
        assert acc == exp_acc, f"Same-frame birth fixture {arm_name}: got {acc} != exp {exp_acc}"

    # 2. Memory ACM read selection & recent FIFO stale omission
    for m_idx, mc in enumerate(fx["memory"]):
        res = select_acm_and_recent_views(mc["t"], mc["birth"], mc["eligible_promotions"], mc["fifo_times"])
        for k in ("read_cond", "read_spatial", "recent_ptr_count", "total_ptr_count_before_split"):
            assert res[k] == mc[k], f"Memory fixture {m_idx} key {k}: got {res[k]} != exp {mc[k]}"

    # 3. Overlap trigger (> 0.80 exact float64 intersection/union, empty union -> 0.0)
    for o_idx, row in enumerate(fx["overlap"]):
        ai, aj, inter, exp_iomin, exp_iou, exp_trig = row
        iomin = (inter / min(ai, aj)) if min(ai, aj) > 0 else 0.0
        union = ai + aj - inter
        iou = (inter / union) if union > 0 else 0.0
        trig = iou > 0.80
        assert abs(iomin - exp_iomin) <= 1e-12
        assert abs(iou - exp_iou) <= 1e-12
        assert trig is bool(exp_trig), f"Overlap fixture {o_idx}: got {trig} != exp {exp_trig}"

    # 4. Arbitration rules
    for a_idx, row in enumerate(fx["arbitration"]):
        ib, jb, isc, jsc, ipm, jpm, dsq, exp_loser = row
        loser_tid, _ = arbitrate_motion_pair(1, 2, ib, jb, isc, jsc, ipm, jpm, dsq, n_shared_motion=8)
        got_name = "i" if loser_tid == 1 else "j"
        assert got_name == exp_loser, f"Arbitration fixture {a_idx}: got {got_name} != exp {exp_loser}"

    # 5. Factorial 2^3 effects
    syn_vals = {f"S{k}": float(v) for k, v in enumerate(fx["factorial_synthetic_hota_by_S0_to_S7"])}
    eff = factorial_effects_from_s0_s7(syn_vals)
    for k, exp_v in fx["factorial_expected"].items():
        mapped_k = f"{k}_main" if f"{k}_main" in eff else k
        assert abs(eff[mapped_k] - float(exp_v)) <= 1e-10, f"Factorial {k}: got {eff[mapped_k]} != exp {exp_v}"

    return {
        "passed": True,
        "birth_rows_checked": len(b["rows"]),
        "same_frame_checked": len(sf["expected_accepted"]),
        "memory_cases_checked": len(fx["memory"]),
        "overlap_cases_checked": len(fx["overlap"]),
        "arbitration_cases_checked": len(fx["arbitration"]),
        "factorial_checked": True,
    }


def _rows_to_mot_text(rows: list[tuple]) -> str:
    return "".join(
        f"{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n"
        for (fr, tid, x, y, w, h, sc) in rows
    )


def verify_s42_004_historical_24_hashes() -> dict[str, Any]:
    """Reproduce S0 MIX, DET, and REF_MK3 from locked S36 cache on dev8 and match all 24 S42-004 SHA256 hashes."""
    from s36_engine import write_mot_txt
    from s36_st_idc import link_tracklets_bounded
    from s42_decoders import build_mix_tracklets_from_cache

    lock004 = read_json(S42_004_LOCK)
    devs = load_motion_dev8()
    results = []
    for seq in devs:
        cnpz = S36_CACHE_TRAIN / f"{seq}.npz"
        views = render_three_views_from_cache(cnpz, alpha=ALPHA_MIX)
        trs_mix, _ = build_mix_tracklets_from_cache(cnpz, alpha=ALPHA_MIX)
        mk3_rows, _ = link_tracklets_bounded(trs_mix, mode="kinematic", threshold=0.35)

        txt_mix = _rows_to_mot_text(views["MIX"])
        txt_det = _rows_to_mot_text(views["DET"])
        txt_raw = _rows_to_mot_text(views["RAW"])
        txt_mk3 = _rows_to_mot_text(mk3_rows)

        sha_mix = sha256_text(txt_mix)
        sha_det = sha256_text(txt_det)
        sha_raw = sha256_text(txt_raw)
        sha_mk3 = sha256_text(txt_mk3)

        disk_keep = sha256_text((S42_004_PRED_ROOT / "KEEP" / f"{seq}.txt").read_text(encoding="utf-8").replace("\r\n", "\n"))
        disk_det = sha256_text((S42_004_PRED_ROOT / "DET" / f"{seq}.txt").read_text(encoding="utf-8").replace("\r\n", "\n"))
        disk_mk3 = sha256_text((S42_004_PRED_ROOT / "MK3" / f"{seq}.txt").read_text(encoding="utf-8").replace("\r\n", "\n"))

        exp_mk3 = lock004["hashes"]["MK3"][seq]["sha256"]
        exp_mix = lock004["hashes"]["MIX"][seq]["sha256"]
        exp_det = lock004["hashes"]["DET"][seq]["sha256"]
        assert sha_mk3 == disk_mk3 == exp_mk3, f"MK3 hash mismatch on {seq}: {sha_mk3} vs {exp_mk3}"
        assert sha_mix == disk_keep == exp_mix, f"MIX hash mismatch on {seq}: {sha_mix} vs {exp_mix}"
        assert sha_det == disk_det == exp_det, f"DET hash mismatch on {seq}: {sha_det} vs {exp_det}"
        results.append(
            {
                "seq": seq,
                "raw_sha256": sha_raw,
                "mix_sha256": sha_mix,
                "det_sha256": sha_det,
                "mk3_sha256": sha_mk3,
                "rows_raw_mix_det": len(views["MIX"]),
                "rows_mk3": len(mk3_rows),
            }
        )
    return {"passed": True, "verified_hashes_count": 24, "sequences": results}
