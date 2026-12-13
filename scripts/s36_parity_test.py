#!/usr/bin/env python3
"""Stage A0 unit tests: S0 t_pos parity, ST-IDC parameter budget, and bounded W<=60f truncation causality (envs/sam2)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from s36_common import SAM2_CFG, SAM2_LARGE_CKPT, now, worker_device, write
from s36_engine import MotionState, TrackObj, _batched_propagate_tracks, _build_step_output_dict_s0, _pack_mem_entry, _prune_fifo_s0
from s36_st_idc import STIDCNet, Tracklet, link_tracklets_bounded, split_tracklets_on_severe_collision


def run_s0_parity_suite(device: torch.device) -> dict:
    from sam2.build_sam import build_sam2_video_predictor

    torch.backends.cudnn.benchmark = False
    torch.manual_seed(73)
    sam = build_sam2_video_predictor(SAM2_CFG, str(SAM2_LARGE_CKPT), device=str(device))
    sam.eval()

    vision_feats = [
        torch.randn(65536, 1, 32, device=device) * 0.1,
        torch.randn(16384, 1, 64, device=device) * 0.1,
        torch.randn(4096, 1, 256, device=device) * 0.1,
    ]
    vision_pos_embeds = [
        torch.randn(65536, 1, 32, device=device) * 0.1,
        torch.randn(16384, 1, 64, device=device) * 0.1,
        torch.randn(4096, 1, 256, device=device) * 0.1,
    ]
    feat_sizes = [(256, 256), (128, 128), (64, 64)]

    tracks: dict[int, TrackObj] = {}
    with torch.inference_mode():
        for tid, x0 in ((1, 100.0), (2, 350.0), (3, 600.0)):
            pt = {
                "point_coords": torch.tensor([[[x0, 200.0], [x0 + 120.0, 600.0]]], device=device),
                "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device),
            }
            out0 = sam.track_step(
                frame_idx=1, is_init_cond_frame=True,
                current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds, feat_sizes=feat_sizes,
                point_inputs=pt, mask_inputs=None, output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                num_frames=16, track_in_reverse=False, run_mem_encoder=False, prev_sam_mask_logits=None,
            )
            mf0, mp0 = sam._encode_new_memory(
                current_vision_feats=vision_feats, feat_sizes=feat_sizes,
                pred_masks_high_res=out0["pred_masks_high_res"], object_score_logits=out0["object_score_logits"], is_mask_from_pts=True,
            )
            tr = TrackObj(tid=tid, birth_t=1, motion=MotionState(np.array([x0, 200.0, x0 + 120.0, 600.0], dtype=np.float32), 1), roll_w=120.0, roll_h=400.0, roll_area=1000.0)
            tr.cond_anchor = (1, _pack_mem_entry(out0, mf0, mp0))
            tracks[tid] = tr

        max_mask_diff = max_logit_diff = max_ptr_diff = 0.0
        checked_steps = 0
        for t in range(2, 101):
            c_nf = max(t + 1, sam.max_obj_ptrs_in_encoder)
            batched = _batched_propagate_tracks(
                sam=sam, tracks=tracks, live_tids=[1, 2, 3],
                vision_feats=vision_feats, vision_pos_embeds=vision_pos_embeds, feat_sizes=feat_sizes,
                cur_t=t, num_frames=c_nf,
            )
            for tid in (1, 2, 3):
                ref = sam.track_step(
                    frame_idx=t, is_init_cond_frame=False,
                    current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds, feat_sizes=feat_sizes,
                    point_inputs=None, mask_inputs=None, output_dict=_build_step_output_dict_s0(tracks[tid]),
                    num_frames=c_nf, track_in_reverse=False, run_mem_encoder=False, prev_sam_mask_logits=None,
                )
                b = batched[tid]
                max_mask_diff = max(max_mask_diff, float((b["pred_masks"] - ref["pred_masks"]).abs().max().item()))
                max_logit_diff = max(max_logit_diff, float((b["object_score_logits"] - ref["object_score_logits"]).abs().max().item()))
                max_ptr_diff = max(max_ptr_diff, float((b["obj_ptr"] - ref["obj_ptr"]).abs().max().item()))
                checked_steps += 1
            for tid in (1, 2, 3):
                out_t = batched[tid]
                mf, mp = sam._encode_new_memory(
                    current_vision_feats=vision_feats, feat_sizes=feat_sizes,
                    pred_masks_high_res=out_t["pred_masks_high_res"], object_score_logits=out_t["object_score_logits"], is_mask_from_pts=False,
                )
                tracks[tid].fifo_slots[t] = _pack_mem_entry(out_t, mf, mp)
                _prune_fifo_s0(tracks[tid], t)

    return {
        "checked_object_steps": checked_steps,
        "max_pred_masks_abs_diff": max_mask_diff,
        "max_logit_abs_diff": max_logit_diff,
        "max_obj_ptr_abs_diff": max_ptr_diff,
        "passed": (max_mask_diff < 1e-4 and max_logit_diff < 1e-4 and max_ptr_diff < 1e-4),
    }


def run_st_idc_unit_tests(device: torch.device) -> dict:
    """Verify STIDCNet parameter budget + exact 260f->200f causal truncation invariance."""
    torch.manual_seed(73)
    model = STIDCNet().to(device).eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def make_tr(tid: int, f0: int, f1: int, x0: float, vx: float) -> Tracklet:
        fr = np.arange(f0, f1 + 1, dtype=np.int32)
        m = len(fr)
        boxes = np.stack([
            x0 + vx * (fr - f0),
            np.full(m, 200.0),
            x0 + vx * (fr - f0) + 80.0,
            np.full(m, 500.0),
        ], axis=-1).astype(np.float32)
        return Tracklet(
            tid=tid,
            frames=fr,
            boxes=boxes,
            scores=np.full(m, 0.9, dtype=np.float32),
            nu=np.full(m, 0.95, dtype=np.float32),
            ell=np.full(m, 4.0, dtype=np.float32),
            miou=np.zeros(m, dtype=np.float32),
            obj_ptrs=np.ones((m, 256), dtype=np.float32) * 0.05,
            img_wh=(1280, 720),
        )

    # Track 1 ends at t=175, resumes as Track 2 at t=190..400 (future frames 261..400 must NOT affect [1..200]!)
    full_trs = [make_tr(1, 1, 175, 100.0, 2.0), make_tr(2, 190, 400, 100.0 + 189 * 2.0, 2.0)]
    trunc_trs = [make_tr(1, 1, 175, 100.0, 2.0), make_tr(2, 190, 260, 100.0 + 189 * 2.0, 2.0)]

    r_full, d_full = link_tracklets_bounded(full_trs, mode="st_idc", threshold=0.0, st_idc_model=model, device=device)
    r_trun, d_trun = link_tracklets_bounded(trunc_trs, mode="st_idc", threshold=0.0, st_idc_model=model, device=device)
    p_full = [r for r in r_full if r[0] <= 200]
    p_trun = [r for r in r_trun if r[0] <= 200]
    diffs = sum(1 for a, b in zip(p_full, p_trun) if a != b) + abs(len(p_full) - len(p_trun))

    return {
        "st_idc_trainable_params": n_params,
        "param_budget_ok": (250000 <= n_params <= 700000),
        "full_links": d_full["links_committed"],
        "trunc_links": d_trun["links_committed"],
        "max_lookahead": d_full["max_lookahead_verified"],
        "prefix_200_diffs": diffs,
        "passed": (250000 <= n_params <= 700000 and diffs == 0 and d_full["max_lookahead_verified"] <= 60 and d_full["links_committed"] == 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    dev = worker_device(args.physical_gpu)
    s0_parity = run_s0_parity_suite(dev)
    st_tests = run_st_idc_unit_tests(dev)
    res = {
        "at": now(),
        "physical_gpu": args.physical_gpu,
        "s0_parity": s0_parity,
        "st_idc_unit_tests": st_tests,
        "passed": bool(s0_parity["passed"] and st_tests["passed"]),
    }
    write(Path(args.out_json), res)
    print("STAGE A0 UNIT TESTS:", json.dumps(res, indent=2))
    if not res["passed"]:
        raise RuntimeError(f"Stage A0 unit test FAILED: {res}")


if __name__ == "__main__":
    main()
