#!/usr/bin/env python3
"""GPU 1 unit & API inspection test for S39: SAM 3.1 Multiplex streaming API, 22-dim feature schema, and ST-IDC 2-cycle guard."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from s39_amodal import FEAT_DIM, build_features_from_cache_npz
from s39_common import DANCE_ROOT, S26, SAM31_CKPT, now, worker_device, write
from s39_sam31_engine import Sam31MultiplexEngine
from s39_st_idc import Tracklet, link_tracklets_bounded


def _test_st_idc_2cycle() -> dict:
    w, h = 1280, 720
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
    p.add_argument("--tmp-npz", required=True)
    args = p.parse_args()

    device = worker_device(args.physical_gpu)
    st_res = _test_st_idc_2cycle()

    from sam3.model_builder import build_sam3_multiplex_video_predictor

    sig_builder = str(inspect.signature(build_sam3_multiplex_video_predictor))
    engine = Sam31MultiplexEngine(device=device, ckpt_path=SAM31_CKPT, max_num_objects=128, multiplex_count=16)
    tmp_npz = Path(args.tmp_npz)
    res = engine.run_sequence(
        img_root=DANCE_ROOT / "val",
        det_root=S26 / "detector_features/val",
        seq="dancetrack0004",
        text_prompt="person",
        max_frames=30,
        save_cache_path=tmp_npz,
    )
    assert res["frames"] == 30, f"Expected 30 frames, got {res['frames']}"
    assert len(res["rows"]) > 0, "Expected non-empty detections on dt0004 30f smoke"
    assert res["telemetry"]["non_finite_events"] == 0

    npz = np.load(tmp_npz)
    feats = build_features_from_cache_npz(npz)
    assert feats.ndim == 2 and feats.shape[1] == FEAT_DIM
    assert np.isfinite(feats).all(), "Non-finite entries in 22-dim M3 feature tensor"
    assert npz["obj_ptrs"].shape == (len(npz["frames"]), 256)

    tel = res["telemetry"]
    ptr_exposed = bool(tel["obj_ptr_found_count"] > 0 and tel["obj_ptr_zero_padded_count"] == 0)

    payload = dict(
        at=now(),
        physical_gpu=args.physical_gpu,
        sam3_builder_signature=sig_builder,
        sam3_predictor_class=type(engine.predictor).__name__,
        sam3_model_class=type(engine.predictor.model).__name__,
        sam3_model_kwargs={
            "max_num_objects": int(engine.predictor.model.max_num_objects),
            "hotstart_delay": int(engine.predictor.model.hotstart_delay),
            "recondition_every_nth_frame": int(engine.predictor.model.recondition_every_nth_frame),
            "masklet_confirmation_enable": bool(engine.predictor.model.masklet_confirmation_enable),
            "use_fa3": False,
            "use_rope_real": True,
        },
        smoke_seq="dancetrack0004",
        smoke_frames=res["frames"],
        smoke_rows=len(res["rows"]),
        smoke_elapsed_seconds=res["elapsed_seconds"],
        smoke_fps=res["fps"],
        smoke_peak_vram_gib=res["peak_vram_gib"],
        m3_feature_shape=list(feats.shape),
        m3_features_all_finite=True,
        sam31_obj_ptr_exposed=ptr_exposed,
        sam31_obj_ptr_zero_padded=not ptr_exposed,
        telemetry=tel,
        st_idc_2cycle=st_res,
        passed=True,
    )
    write(Path(args.out_json), payload)
    print("S39 UNIT TEST PASS:", json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
