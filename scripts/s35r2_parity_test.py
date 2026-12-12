#!/usr/bin/env python3
"""Unit test verifying _batched_propagate_tracks matches official sam.track_step over t=1..100 (envs/sam2)."""

import argparse
import json
from pathlib import Path

import torch

from s35r2_common import SAM2_CFG, SAM2_LARGE_CKPT, now, worker_device, write
from s35r2_engine import (
    MotionState,
    TrackObj,
    _add_clean_slot_chrono,
    _batched_propagate_tracks,
    _build_step_output_dict_m1,
    _build_step_output_dict_s0,
    _pack_mem_entry,
    _prune_fifo_s0,
)
import numpy as np


def run_parity_suite(device: torch.device) -> dict:
    from sam2.build_sam import build_sam2_video_predictor

    torch.backends.cudnn.benchmark = False
    torch.manual_seed(73)
    sam = build_sam2_video_predictor(SAM2_CFG, str(SAM2_LARGE_CKPT), device=str(device))
    sam.eval()

    # Deterministic synthetic feature hierarchy matching 1024x1024 frame backbone shapes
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

    results = {}
    for use_m1 in (False, True):
        label = "M1_chronological" if use_m1 else "S0_fifo"
        tracks: dict[int, TrackObj] = {}
        with torch.inference_mode():
            # Init 3 tracks at t=1 with box prompts
            for tid, x0 in ((1, 100.0), (2, 350.0), (3, 600.0)):
                pt = {
                    "point_coords": torch.tensor([[[x0, 200.0], [x0 + 120.0, 600.0]]], device=device),
                    "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device),
                }
                out0 = sam.track_step(
                    frame_idx=1,
                    is_init_cond_frame=True,
                    current_vision_feats=vision_feats,
                    current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes,
                    point_inputs=pt,
                    mask_inputs=None,
                    output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                    num_frames=16,
                    track_in_reverse=False,
                    run_mem_encoder=False,
                    prev_sam_mask_logits=None,
                )
                mf0, mp0 = sam._encode_new_memory(
                    current_vision_feats=vision_feats,
                    feat_sizes=feat_sizes,
                    pred_masks_high_res=out0["pred_masks_high_res"],
                    object_score_logits=out0["object_score_logits"],
                    is_mask_from_pts=True,
                )
                tr = TrackObj(
                    tid=tid,
                    birth_t=1,
                    motion=MotionState(np.array([x0, 200.0, x0 + 120.0, 600.0], dtype=np.float32), 1),
                    roll_w=120.0,
                    roll_h=400.0,
                    roll_area=1000.0,
                    last_clean_t=1,
                    last_anchor_t=1,
                )
                tr.cond_anchor = (1, _pack_mem_entry(out0, mf0, mp0))
                tracks[tid] = tr

            max_mask_diff = 0.0
            max_logit_diff = 0.0
            max_ptr_diff = 0.0
            checked_steps = 0

            # Propagate t = 2 .. 100 (including simulated occlusion gaps where memory isn't written on t=40..50!)
            for t in range(2, 101):
                c_nf = max(t + 1, sam.max_obj_ptrs_in_encoder)
                batched = _batched_propagate_tracks(
                    sam=sam,
                    tracks=tracks,
                    live_tids=[1, 2, 3],
                    vision_feats=vision_feats,
                    vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes,
                    cur_t=t,
                    use_m1=use_m1,
                    num_frames=c_nf,
                )
                for tid in (1, 2, 3):
                    step_d = _build_step_output_dict_m1(tracks[tid], t) if use_m1 else _build_step_output_dict_s0(tracks[tid])
                    ref = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=False,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=None,
                        mask_inputs=None,
                        output_dict=step_d,
                        num_frames=c_nf,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    b = batched[tid]
                    md = float((b["pred_masks"] - ref["pred_masks"]).abs().max().item())
                    ld = float((b["object_score_logits"] - ref["object_score_logits"]).abs().max().item())
                    pd = float((b["obj_ptr"] - ref["obj_ptr"]).abs().max().item())
                    max_mask_diff = max(max_mask_diff, md)
                    max_logit_diff = max(max_logit_diff, ld)
                    max_ptr_diff = max(max_ptr_diff, pd)
                    checked_steps += 1

                # Simulate clean memory writes (skipping t=40..50 on tid=2 in M1 to test gap aliasing!)
                for tid in (1, 2, 3):
                    if use_m1 and tid == 2 and 40 <= t <= 50:
                        continue
                    out_t = batched[tid]
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=out_t["pred_masks_high_res"],
                        object_score_logits=out_t["object_score_logits"],
                        is_mask_from_pts=False,
                    )
                    entry = _pack_mem_entry(out_t, mf, mp)
                    if use_m1:
                        _add_clean_slot_chrono(tracks[tid], t, entry, max_slots=6)
                    else:
                        tracks[tid].fifo_slots[t] = entry
                        _prune_fifo_s0(tracks[tid], t)

        results[label] = {
            "checked_object_steps": checked_steps,
            "max_pred_masks_abs_diff": max_mask_diff,
            "max_logit_abs_diff": max_logit_diff,
            "max_obj_ptr_abs_diff": max_ptr_diff,
            "passed": (max_mask_diff < 1e-4 and max_logit_diff < 1e-4 and max_ptr_diff < 1e-4),
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    dev = worker_device(args.physical_gpu)
    res = {"at": now(), "physical_gpu": args.physical_gpu, "suites": run_parity_suite(dev)}
    res["passed"] = all(v["passed"] for v in res["suites"].values())
    write(Path(args.out_json), res)
    print("PARITY TEST:", json.dumps(res, indent=2))
    if not res["passed"]:
        raise RuntimeError(f"Parity test FAILED: {res}")


if __name__ == "__main__":
    main()
