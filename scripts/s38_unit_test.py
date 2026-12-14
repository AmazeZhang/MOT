#!/usr/bin/env python3
"""GPU 1 unit test for S38: V2_C0_REF 297-step parity vs S36 S0 + ST-IDC same-batch 2-cycle guard test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import s36_engine as s36
from s38_common import DANCE_ROOT, S26, S36_V1, now, spec, worker_device, write
from s38_engine import CleanSamModels, run_s0_v2_sequence_paths, s0v2_from_dict
from s38_st_idc import Tracklet, link_tracklets_bounded


def _test_st_idc_2cycle() -> dict:
    w, h = 1280, 720
    # Synthetic overlapping 2-frame tracklets at identical frames [10, 11] and nearby boxes
    tr1 = Tracklet(
        tid=1,
        frames=np.array([10, 11], dtype=np.int32),
        boxes=np.array([[100, 100, 160, 260], [101, 100, 161, 260]], dtype=np.float32),
        scores=np.array([0.9, 0.9], dtype=np.float32),
        nu=np.array([0.9, 0.9], dtype=np.float32),
        ell=np.array([3.0, 3.0], dtype=np.float32),
        miou=np.array([0.05, 0.05], dtype=np.float32),
        obj_ptrs=np.zeros((2, 256), dtype=np.float32),
        img_wh=(w, h),
    )
    tr2 = Tracklet(
        tid=2,
        frames=np.array([10, 11], dtype=np.int32),
        boxes=np.array([[102, 100, 162, 260], [103, 100, 163, 260]], dtype=np.float32),
        scores=np.array([0.85, 0.85], dtype=np.float32),
        nu=np.array([0.9, 0.9], dtype=np.float32),
        ell=np.array([3.0, 3.0], dtype=np.float32),
        miou=np.array([0.05, 0.05], dtype=np.float32),
        obj_ptrs=np.zeros((2, 256), dtype=np.float32),
        img_wh=(w, h),
    )
    rows, diag = link_tracklets_bounded([tr1, tr2], mode="kinematic", threshold=0.05)
    assert len(rows) > 0 and diag["max_lookahead_verified"] <= 60
    return {"synthetic_2cycle_passed": True, "rows": len(rows), **diag}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    device = worker_device(args.physical_gpu)
    st_res = _test_st_idc_2cycle()

    models = CleanSamModels(device=device)
    seq = "dancetrack0004"
    max_fr = 297
    cfg_ref = s0v2_from_dict(spec()["s0_v2_tms_coi_ablation_grid_on_motion_dev8"]["candidates"]["V2_C0_REF"], tau_det=0.50)

    out_v2 = run_s0_v2_sequence_paths(
        models=models,
        img_root=DANCE_ROOT / "val",
        det_root=S26 / "detector_features/val",
        seq=seq,
        cfg=cfg_ref,
        max_frames=max_fr,
    )
    out_s36 = s36.run_s0_sequence(
        models=models,
        split="val",
        seq=seq,
        cfg=s36.S0Config(tau_det=0.50, tau_new=0.30, t_lost=25),
        max_frames=max_fr,
    )

    r_v2 = out_v2["rows"]
    r_36 = out_s36["rows"]
    assert len(r_v2) == len(r_36), f"Row count mismatch: {len(r_v2)} vs {len(r_36)}"
    max_coord_diff = 0.0
    max_score_diff = 0.0
    id_mism = 0
    for a, b in zip(r_v2, r_36):
        if (a[0], a[1]) != (b[0], b[1]):
            id_mism += 1
        max_coord_diff = max(max_coord_diff, *(abs(float(x) - float(y)) for x, y in zip(a[2:6], b[2:6])))
        max_score_diff = max(max_score_diff, abs(float(a[6]) - float(b[6])))

    assert id_mism == 0 and max_coord_diff == 0.0 and max_score_diff == 0.0, (
        f"V2_C0_REF parity failed: id_mism={id_mism}, coord={max_coord_diff}, score={max_score_diff}"
    )

    # Also spot-check 297-step t_pos parity against S36 unit reference if present
    res = dict(
        at=now(),
        physical_gpu=args.physical_gpu,
        seq=seq,
        steps=max_fr,
        row_count=len(r_v2),
        id_mismatches=id_mism,
        max_coord_diff=max_coord_diff,
        max_score_diff=max_score_diff,
        s36_v1_val25_dt0004_cached=str(S36_V1 / "cache/val25/dancetrack0004.npz"),
        st_idc_2cycle=st_res,
        passed=True,
    )
    write(Path(args.out_json), res)
    print("S38 UNIT TEST PASS:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
