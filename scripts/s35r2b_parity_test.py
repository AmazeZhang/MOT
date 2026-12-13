#!/usr/bin/env python3
"""Stage A0 unit tests: _batched_propagate_tracks t_pos numerical parity + M2 closed-bijection swap/stitch guard (envs/sam2)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from s35r2b_common import SAM2_CFG, SAM2_LARGE_CKPT, now, worker_device, write
from s35r2b_engine import (
    MotionState,
    TrackObj,
    _add_clean_slot_chrono,
    _batched_propagate_tracks,
    _build_step_output_dict_m1,
    _build_step_output_dict_s0,
    _pack_mem_entry,
    _prune_fifo_s0,
    resolve_bijective_island_actions,
)


def run_bijection_unit_tests() -> dict:
    """Verify Amendment 1 closed-bijection swap guard prevents one-sided track deletions and enforces disjoint stitch."""
    cases = {}

    # Case 1: One-sided asymmetric preference (37->31 strong, 31->37 weak so cycle avg < delta_swap=0.08)
    # MUST NOT commit half-swap 37->31!
    s_asym = np.array([[0.80, 0.72], [0.85, 0.70]], dtype=np.float32)  # 31->37=-0.08, 37->31=+0.15 -> avg=+0.035 < 0.08
    a1, at1, _ = resolve_bijective_island_actions(
        pre_surviving=[31, 37], pre_lost=[], post_newborns=[], s_swap=s_asym, s_stitch=None, delta_swap=0.08, tau_stitch=0.52
    )
    cases["reject_one_sided_half_swap"] = {
        "actions": a1,
        "passed": (a1 == {} and at1 == {}),
    }

    # Case 2: True 2-cycle swap where cycle average margin >= 0.08
    s_cyc2 = np.array([[0.60, 0.78], [0.76, 0.58]], dtype=np.float32)  # margins +0.18, +0.18 -> avg +0.18 >= 0.08
    a2, at2, _ = resolve_bijective_island_actions(
        pre_surviving=[31, 37], pre_lost=[], post_newborns=[], s_swap=s_cyc2, s_stitch=None, delta_swap=0.08, tau_stitch=0.52
    )
    cases["accept_closed_2cycle_swap"] = {
        "actions": a2,
        "passed": (a2 == {31: 37, 37: 31} and set(a2.keys()) == set(a2.values()) and all(v == "swap" for v in at2.values())),
    }

    # Case 3: Closed 3-cycle swap + disjoint LOST->newborn stitch
    s_cyc3 = np.array([
        [0.40, 0.75, 0.30],
        [0.30, 0.42, 0.78],
        [0.72, 0.25, 0.45],
    ], dtype=np.float32)  # 1->2 (+0.35), 2->3 (+0.36), 3->1 (+0.27) => avg +0.327
    s_st = np.array([[0.68, 0.41], [0.40, 0.35]], dtype=np.float32)  # pre_lost=[10, 11], newborns=[50, 51] -> 10->50 (0.68>=0.52)
    a3, at3, _ = resolve_bijective_island_actions(
        pre_surviving=[1, 2, 3], pre_lost=[10, 11], post_newborns=[50, 51], s_swap=s_cyc3, s_stitch=s_st, delta_swap=0.08, tau_stitch=0.52
    )
    swap_keys3 = {k for k, t in at3.items() if t == "swap"}
    swap_vals3 = {a3[k] for k in swap_keys3}
    cases["accept_3cycle_plus_disjoint_stitch"] = {
        "actions": a3,
        "types": at3,
        "passed": (
            swap_keys3 == {1, 2, 3}
            and swap_vals3 == {1, 2, 3}
            and a3.get(10) == 50
            and 11 not in a3
            and at3.get(10) == "stitch"
        ),
    }

    return {"passed": all(v["passed"] for v in cases.values()), "cases": cases}


def run_parity_suite(device: torch.device) -> dict:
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

    results = {}
    for use_m1 in (False, True):
        label = "M1_chronological" if use_m1 else "S0_fifo"
        tracks: dict[int, TrackObj] = {}
        with torch.inference_mode():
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
    bijection = run_bijection_unit_tests()
    parity_suites = run_parity_suite(dev)
    res = {
        "at": now(),
        "physical_gpu": args.physical_gpu,
        "suites": parity_suites,
        "bijection_unit_tests": bijection,
        "passed": all(v["passed"] for v in parity_suites.values()) and bijection["passed"],
    }
    write(Path(args.out_json), res)
    print("STAGE A0 UNIT TESTS:", json.dumps(res, indent=2))
    if not res["passed"]:
        raise RuntimeError(f"Stage A0 unit test FAILED: {res}")


if __name__ == "__main__":
    main()
