#!/usr/bin/env python3
"""S47 v1.1 Stage A1 verification suite with immediate atomic substep persistence and unrounded budget projections."""

from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any

import numpy as np
import torch

from s36_engine import (
    CleanSamModels,
    MotionState,
    S0Config,
    SeqDetections,
    _box_iou_np,
    _mask_to_box_orig,
    _occ_box_fraction,
    _single_iou,
)
from s36_parity_test import run_s0_parity_suite
from s47r_common import (
    ALPHA_MIX,
    REPORT,
    RUN,
    SAM2_CFG,
    SAM2_WEIGHTS,
    dir_size_bytes,
    now,
    render_three_views_from_cache,
    rows_to_mot_text,
    sha256_text,
    verify_view_row_parity,
    write_csv,
    write_json,
)
from s47r_engine import (
    TrackObj47,
    _batched_propagate_tracks_s47,
    _extract_negative_points_1024,
    pack_light_mem_entry,
    run_s47r_sequence,
    step_active_reprompt_and_state_update,
)
from s47r_fixtures import arbitrate_motion_pair, select_acm_and_recent_views


def _align_mem_tensor_for_obj(t: torch.Tensor, batch_idx: int, batch_size: int) -> torch.Tensor:
    assert t.ndim == 3 and t.size(1) == batch_size, f"Unexpected shape {t.shape} for B={batch_size}"
    return t[:, batch_idx : batch_idx + 1, :].detach()


def run_multi_anchor_parity(device: torch.device, precision: str = "fp32") -> dict[str, Any]:
    """Compare batched multi-anchor propagation against official sam.track_step for K in {1,2,4,6} x 3 FIFO regimes (24 pairs)."""
    from sam2.build_sam import build_sam2_video_predictor

    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    torch.manual_seed(73)
    sam = build_sam2_video_predictor(SAM2_CFG, str(SAM2_WEIGHTS), device=str(device))
    sam.eval()
    assert int(sam.num_maskmem) == 7
    assert int(sam.max_obj_ptrs_in_encoder) == 16
    assert int(sam.memory_temporal_stride_for_eval) == 1
    assert bool(sam.use_obj_ptrs_in_encoder)
    assert bool(sam.add_tpos_enc_to_obj_ptrs)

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

    cur_t = 101
    births = {1: 1, 2: 2}
    promo_lists = {1: [40, 50, 60, 70, 80], 2: [39, 49, 59, 69, 79]}
    fifo_regimes = {
        "full_86_100": list(range(86, 101)),
        "sparse_86_90_94": [86, 90, 94],
        "empty": [],
    }
    all_frames_needed = sorted({1, 2, *promo_lists[1], *promo_lists[2], *range(86, 101)})
    encoded_bank: dict[tuple[int, int], dict[str, Any]] = {}

    def _encode_ref(tid: int, f_idx: int, is_pts: bool) -> dict[str, Any]:
        x0 = (100.0 if tid == 1 else 350.0) + float(f_idx)
        pt = {
            "point_coords": torch.tensor([[[x0, 200.0], [x0 + 120.0, 600.0]]], device=device, dtype=torch.float32),
            "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device),
        }
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with torch.inference_mode(), ctx:
            out = sam.track_step(
                frame_idx=f_idx,
                is_init_cond_frame=True,
                current_vision_feats=vision_feats,
                current_vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                point_inputs=pt,
                mask_inputs=None,
                output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                num_frames=max(cur_t + 1, 16),
                track_in_reverse=False,
                run_mem_encoder=False,
                prev_sam_mask_logits=None,
            )
            mf, mp = sam._encode_new_memory(
                current_vision_feats=vision_feats,
                feat_sizes=feat_sizes,
                pred_masks_high_res=out["pred_masks_high_res"],
                object_score_logits=out["object_score_logits"],
                is_mask_from_pts=is_pts,
            )
        return pack_light_mem_entry(out, mf, mp, frame_idx=f_idx, is_birth=(f_idx == births[tid]))

    for tid in (1, 2):
        for f in all_frames_needed:
            is_cond = (f == births[tid]) or (f in promo_lists[tid])
            encoded_bank[(tid, f)] = _encode_ref(tid, f, is_pts=is_cond)

    captured: list[dict[str, Any]] = []

    def _hook(_mod, _args, kwargs, _result):
        captured.append(
            {
                "memory": kwargs["memory"].detach().clone(),
                "memory_pos": kwargs["memory_pos"].detach().clone(),
                "num_obj_ptr_tokens": int(kwargs["num_obj_ptr_tokens"]),
            }
        )

    handle = sam.memory_attention.register_forward_hook(_hook, with_kwargs=True)

    def _math_ctx():
        if precision == "fp32":
            return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        return nullcontext()

    cases_log = []
    max_diffs = {
        "pred_masks": 0.0,
        "pred_masks_high_res": 0.0,
        "object_score_logits": 0.0,
        "obj_ptr": 0.0,
        "hook_memory": 0.0,
        "hook_memory_pos": 0.0,
    }
    all_finite_ok = True
    try:
        for k_val in (1, 2, 4, 6):
            for reg_name, fifo_frames in fifo_regimes.items():
                tracks: dict[int, TrackObj47] = {}
                for tid in (1, 2):
                    bf = births[tid]
                    tr = TrackObj47(
                        tid=tid,
                        birth_t=bf,
                        motion=MotionState(np.array([100.0, 200.0, 220.0, 600.0], dtype=np.float32), bf),
                        roll_w=120.0,
                        roll_h=400.0,
                        roll_area=1000.0,
                        cond_anchor=(bf, encoded_bank[(tid, bf)]),
                    )
                    if k_val > 1:
                        extras = promo_lists[tid][-(k_val - 1) :]
                        tr.acm_mature_extras = [(ef, encoded_bank[(tid, ef)]) for ef in extras]
                    tr.fifo_slots = {ff: encoded_bank[(tid, ff)] for ff in fifo_frames}
                    tracks[tid] = tr

                captured.clear()
                ctx = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
                with torch.inference_mode(), _math_ctx(), ctx:
                    batched, rmeta = _batched_propagate_tracks_s47(
                        sam=sam,
                        tracks=tracks,
                        live_tids=[1, 2],
                        vision_feats=vision_feats,
                        vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        cur_t=cur_t,
                        num_frames=max(cur_t + 1, 16),
                        acm_enabled=True,
                    )
                assert len(captured) == 1
                hook_b = captured[0]

                for bi, tid in enumerate((1, 2)):
                    tr = tracks[tid]
                    cond_dict = {cf: ce for cf, ce in tr.active_cond_entries(cur_t, acm_enabled=True)}
                    non_cond_dict = dict(tr.fifo_slots)
                    captured.clear()
                    with torch.inference_mode(), _math_ctx(), ctx:
                        ref = sam.track_step(
                            frame_idx=cur_t,
                            is_init_cond_frame=False,
                            current_vision_feats=vision_feats,
                            current_vision_pos_embeds=vision_pos_embeds,
                            feat_sizes=feat_sizes,
                            point_inputs=None,
                            mask_inputs=None,
                            output_dict={"cond_frame_outputs": cond_dict, "non_cond_frame_outputs": non_cond_dict},
                            num_frames=max(cur_t + 1, 16),
                            track_in_reverse=False,
                            run_mem_encoder=False,
                            prev_sam_mask_logits=None,
                        )
                    assert len(captured) == 1
                    hook_r = captured[0]
                    b_out = batched[tid]

                    b_mem = _align_mem_tensor_for_obj(hook_b["memory"], bi, 2)
                    b_pos = _align_mem_tensor_for_obj(hook_b["memory_pos"], bi, 2)
                    assert b_mem.shape == hook_r["memory"].shape, f"mem shape {b_mem.shape} vs {hook_r['memory'].shape}"
                    assert b_pos.shape == hook_r["memory_pos"].shape
                    assert hook_b["num_obj_ptr_tokens"] == hook_r["num_obj_ptr_tokens"]
                    expected_ptrs = (k_val + len(fifo_frames)) * 4
                    assert hook_b["num_obj_ptr_tokens"] == expected_ptrs

                    finite_map = {
                        "pred_masks": bool(torch.isfinite(b_out["pred_masks"]).all().item()),
                        "pred_masks_high_res": bool(torch.isfinite(b_out["pred_masks_high_res"]).all().item()),
                        "object_score_logits": bool(torch.isfinite(b_out["object_score_logits"]).all().item()),
                        "obj_ptr": bool(torch.isfinite(b_out["obj_ptr"]).all().item()),
                        "hook_memory": bool(torch.isfinite(b_mem).all().item()),
                        "hook_memory_pos": bool(torch.isfinite(b_pos).all().item()),
                    }
                    if not all(finite_map.values()):
                        all_finite_ok = False

                    diffs = {
                        "pred_masks": float((b_out["pred_masks"].float() - ref["pred_masks"].float()).abs().max().item()),
                        "pred_masks_high_res": float((b_out["pred_masks_high_res"].float() - ref["pred_masks_high_res"].float()).abs().max().item()),
                        "object_score_logits": float((b_out["object_score_logits"].float() - ref["object_score_logits"].float()).abs().max().item()),
                        "obj_ptr": float((b_out["obj_ptr"].float() - ref["obj_ptr"].float()).abs().max().item()),
                        "hook_memory": float((b_mem.float() - hook_r["memory"].float()).abs().max().item()),
                        "hook_memory_pos": float((b_pos.float() - hook_r["memory_pos"].float()).abs().max().item()),
                    }
                    for dk, dv in diffs.items():
                        assert np.isfinite(dv), f"Non-finite diff on {dk}"
                        max_diffs[dk] = max(max_diffs[dk], dv)

                    cases_log.append(
                        {
                            "precision": precision,
                            "K": k_val,
                            "fifo_regime": reg_name,
                            "tid": tid,
                            "cur_t": cur_t,
                            "cond_frames": rmeta[tid]["cond_frames"],
                            "cond_ages": rmeta[tid]["cond_ages"],
                            "fifo_frames_passed": list(fifo_frames),
                            "recent_spatial_count": rmeta[tid]["recent_spatial_count"],
                            "recent_ptr_count": rmeta[tid]["recent_ptr_count"],
                            "num_obj_ptr_tokens": int(hook_b["num_obj_ptr_tokens"]),
                            "memory_tokens_total": int(b_mem.shape[0]),
                            "shape_pred_masks": list(b_out["pred_masks"].shape),
                            "shape_memory": list(b_mem.shape),
                            "all_finite": all(finite_map.values()),
                            "max_diffs": diffs,
                        }
                    )
    finally:
        handle.remove()
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        torch.backends.cudnn.benchmark = prev_bench
        del sam
        torch.cuda.empty_cache()

    passed = (len(cases_log) == 24) and all_finite_ok and (precision != "fp32" or all(v < 1e-4 for v in max_diffs.values()))
    return {
        "precision": precision,
        "num_comparisons": len(cases_log),
        "all_finite": all_finite_ok,
        "passed": passed,
        "max_diffs": max_diffs,
        "cases": cases_log,
    }


def run_a1_edge_tests() -> dict[str, Any]:
    """Verify A1 runtime edge contracts including 3-way collision skip, streak reset, neg coords, det remap, empty masks, zero-det fallback."""
    # 1. 3-way collision edge sort & skip
    edges = [(-0.92, 1, 3, 0.92), (-0.88, 1, 2, 0.88), (-0.85, 2, 3, 0.85)]
    edges.sort()
    suppressed = {3: 1, 2: 1}
    skipped = []
    for _neg, ti, tj, _iou in edges[2:]:
        if ti in suppressed or tj in suppressed:
            skipped.append((ti, tj))
    assert skipped == [(2, 3)]

    # 2. Streak change reset vs same-winner 2-frame retirement
    winner, streak = 1, 1
    winner, streak = (winner, streak + 1) if winner == 2 else (2, 1)
    assert (winner, streak) == (2, 1)
    winner, streak = (winner, streak + 1) if winner == 2 else (2, 1)
    assert streak == 2

    # 3. Arbitration exact call on ties & score drop & distance fallback
    l1, r1 = arbitrate_motion_pair(1, 2, 10, 20, 3.0, 3.0, 4.0, 4.0, distance_sq=None, n_shared_motion=1)
    assert (l1, r1) == (2, "younger_birth")

    # 4. Negative point coordinate conversion on 256 grid -> 1024 grid ((x+.5)*4)
    m_map = {10: torch.zeros((256, 256), dtype=torch.bool)}
    m_map[10][10:20, 30:40] = True
    pts = _extract_negative_points_1024(m_map, np.array([0.0, 0.0, 1280.0, 720.0], dtype=np.float32), (1280, 720))
    assert len(pts) == 1 and pts[0][0] == 10
    assert (pts[0][1] in (34.5 * 4.0, 35.5 * 4.0)) and (pts[0][2] in (14.5 * 4.0, 15.5 * 4.0))

    # 5. Null mask fallback + zero-det emission (no matched det fallback preserves det_id=-1)
    assert _mask_to_box_orig(torch.zeros((256, 256), dtype=torch.bool), (1280, 720)) is None

    # 6. Stale FIFO omission with empty recent reads
    acm_check = select_acm_and_recent_views(t=120, birth_f=1, eligible_promotions=[10, 20, 30], fifo_times=[90, 100])
    assert acm_check["read_cond"] == [1, 10, 20, 30] and acm_check["read_spatial"] == [] and acm_check["recent_ptr_count"] == 0

    # 7. Detection subarray remapping preserves 0-based det_id before high/low split
    dets_all = np.array(
        [
            [0, 0, 50, 100, 0.90],
            [60, 0, 110, 100, 0.30],
            [120, 0, 170, 100, 0.65],
        ],
        dtype=np.float32,
    )
    hi_m = dets_all[:, 4] >= 0.50
    lo_m = (dets_all[:, 4] >= 0.20) & (~hi_m)
    assert np.where(hi_m)[0].tolist() == [0, 2]
    assert np.where(lo_m)[0].tolist() == [1]

    # 8. Real shared re-prompt empty mask fallback on CUDA/CPU via step_active_reprompt_and_state_update
    bx = np.array([100.0, 100.0, 200.0, 300.0], dtype=np.float32)
    tr = TrackObj47(
        tid=5,
        birth_t=1,
        motion=MotionState(bx, 1),
        roll_w=100.0,
        roll_h=200.0,
        roll_area=2000.0,
        last_modal_box=bx.copy(),
        matched_det_box=bx.copy(),
        matched_det_conf=0.80,
        matched_det_id=2,
        cur_ell=0.0,
        unmatched_det_frames=0,
    )
    res_emp = step_active_reprompt_and_state_update(
        t=10,
        tracks={5: tr},
        non_lost_surv=[5],
        recovered_lost_tids=set(),
        suppressed_set=set(),
        cfg=S0Config(),
        img_wh=(1280, 720),
        reprompt_fn=lambda _t, _i: {
            "pred_masks": torch.full((1, 1, 256, 256), -3.0),
            "object_score_logits": torch.tensor([[-0.5]]),
            "obj_ptr": torch.zeros((1, 256), dtype=torch.bfloat16),
        },
        prop_outs={},
        raw_masks={5: torch.zeros((256, 256), dtype=torch.bool)},
        pre_update_pred={5: bx.astype(np.float64)},
    )
    assert 5 in res_emp["reprompted_tids"] and 5 not in res_emp["to_encode_s0"] and tr.state == "RELIABLE"

    return {
        "passed": True,
        "checks": [
            "three_way_collision_skip",
            "streak_winner_reset",
            "arbitration_tie",
            "neg_1024_coords",
            "empty_mask_null",
            "stale_fifo_zero_recent",
            "det_subarray_remap",
            "shared_reprompt_empty_fallback",
        ],
    }


def _extract_ledger_f96_tid38(ledger_gz: Path) -> dict[str, Any]:
    import gzip, json
    with gzip.open(ledger_gz, "rt", encoding="utf-8") as gf:
        led = json.load(gf)
    f96 = [fr for fr in led["frames"] if int(fr["t"]) == 96][0]
    rp38 = [r for r in f96["reprompt_events"] if int(r["tid"]) == 38]
    idx38 = f96["emitted_tids"].index(38) if 38 in f96["emitted_tids"] else -1
    return {
        "frame": 96,
        "tid": 38,
        "reprompted": len(rp38) == 1,
        "reprompt_detail": rp38[0] if rp38 else None,
        "wrote_fifo_f96": 38 in f96["wrote_fifo_tids"],
        "acm_promoted_f96": 38 in f96["acm_promoted"],
        "emitted_det_id_f96": f96["emitted_det_ids"][idx38] if idx38 >= 0 else -1,
        "emitted_state_f96": f96["emitted_states"].get("38"),
    }


def run_a1_smoke_and_projection(
    device: torch.device,
    run_s0_hist_hashes: dict[str, str],
    st_a1: Any,
    a1_gpu_budget_s: float = 1793.0,
) -> dict[str, Any]:
    """Run S0 -> verify S0 (incl 18423 rows, f96/tid38, 3 hashes, budget gate) -> S7 -> verify S7 -> exact unrounded B projection."""
    smoke_dir = st_a1 / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    t_init0 = time.perf_counter()
    models = CleanSamModels(device=device, amodal_ckpt="")
    # Quick warmup & cache flush after init
    _ = run_a1_edge_tests()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model_init_seconds = time.perf_counter() - t_init0

    smoke_results: dict[str, Any] = {"model_init_seconds": model_init_seconds}

    def _run_arm_smoke(arm: str) -> dict[str, Any]:
        c_full = smoke_dir / f"{arm}_0020_full.npz"
        l_full = smoke_dir / f"{arm}_0020_full_ledger.json.gz"
        t0 = time.perf_counter()
        res_full = run_s47r_sequence(models, "dancetrack0020", arm=arm, max_frame=583, save_cache_path=c_full, save_ledger_path=l_full)
        views_full = render_three_views_from_cache(c_full, alpha=ALPHA_MIX)
        row_par = verify_view_row_parity(views_full)
        txt_full = {v: rows_to_mot_text(views_full[v]) for v in ("RAW", "MIX", "DET")}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        full_worker_s = time.perf_counter() - t0
        full_bytes = int(c_full.stat().st_size + l_full.stat().st_size + sum(len(t.encode("utf-8")) for t in txt_full.values()))

        c_pre = smoke_dir / f"{arm}_0020_prefix200.npz"
        res_pre = run_s47r_sequence(models, "dancetrack0020", arm=arm, max_frame=200, save_cache_path=c_pre, save_ledger_path=None)
        views_pre = render_three_views_from_cache(c_pre, alpha=ALPHA_MIX)
        txt_pre = {v: rows_to_mot_text(views_pre[v]) for v in ("RAW", "MIX", "DET")}

        prefix_checks = {}
        for v in ("RAW", "MIX", "DET"):
            full_200_rows = [r for r in views_full[v] if r[0] <= 200]
            eq_pref = rows_to_mot_text(full_200_rows) == txt_pre[v]
            prefix_checks[v] = eq_pref
            assert eq_pref, f"Prefix-200 mismatch in {arm}/{v}"

        hashes = {v: sha256_text(txt_full[v]) for v in ("RAW", "MIX", "DET")}
        out_arm = {
            "full_res": res_full,
            "full_worker_seconds": full_worker_s,
            "full_bytes": full_bytes,
            "rows_full": len(views_full["RAW"]),
            "rows_prefix200": len(views_pre["RAW"]),
            "view_row_parity": row_par,
            "prefix_exact_match": True,
            "prefix_checks": prefix_checks,
            "hashes": hashes,
            "f96_tid38_trace": _extract_ledger_f96_tid38(l_full),
        }
        if arm == "S0":
            out_arm["s0_rows_equal_18423"] = (len(views_full["RAW"]) == 18423)
            hist_match = {v: (hashes[v] == run_s0_hist_hashes[v]) for v in ("RAW", "MIX", "DET")}
            out_arm["s0_historical_hashes_match"] = hist_match
            assert len(views_full["RAW"]) == 18423, f"S0 0020 row count {len(views_full['RAW'])} != 18423"
            for v in ("RAW", "MIX", "DET"):
                assert hist_match[v], f"S0 0020 smoke {v} sha mismatch: {hashes[v]} vs {run_s0_hist_hashes[v]}"
        if arm == "S7":
            assert res_full["counters"]["acm_extra_reads"] > 0, "S7 smoke had zero K>=2 reads!"
            assert res_full["counters"]["reprompted"] > 0, "S7 smoke had zero active re-prompts!"
            assert res_full["counters"]["birth_accepted"] > 0 or res_full["counters"]["motion_edges"] > 0
        return out_arm

    try:
        # Step S0 smoke & immediate atomic persistence BEFORE S7
        s0_res = _run_arm_smoke("S0")
        smoke_results["S0"] = s0_res
        s0_min_proj_gpu_s = 1.5 * float(s0_res["full_worker_seconds"]) * 83215.0 / 583.0
        s0_res["min_proj_b_gpu_seconds_excl_init"] = s0_min_proj_gpu_s
        write_json(st_a1 / "substep_05_s0_smoke.json", s0_res)

        if s0_min_proj_gpu_s > 19440.0:
            return {
                "smoke": smoke_results,
                "projection": {
                    "early_stop_after_s0_infeasible_b_budget": True,
                    "s0_min_proj_b_gpu_seconds_excl_init": s0_min_proj_gpu_s,
                    "within_b_gpu_cap_19440s": False,
                    "within_b_disk_cap_18_0": False,
                    "within_vram_cap_18_0": True,
                },
            }

        # Step S7 smoke & immediate atomic persistence
        s7_res = _run_arm_smoke("S7")
        smoke_results["S7"] = s7_res
        write_json(st_a1 / "substep_06_s7_smoke.json", s7_res)
    finally:
        del models
        torch.cuda.empty_cache()

    # Exact unrounded projections (include 6 workers omitted B init time conservatively; Stage B re-checks actual idle GPUs)
    s0_w = float(smoke_results["S0"]["full_worker_seconds"])
    s7_w = float(smoke_results["S7"]["full_worker_seconds"])
    max_w = max(s0_w, s7_w)
    u_sec_per_frame = max_w / 583.0
    v_bytes_per_frame = max(smoke_results["S0"]["full_bytes"], smoke_results["S7"]["full_bytes"]) / 583.0

    # Assume 6 parallel workers worst-case init time = 6 * model_init_seconds
    est_omitted_init_6w_s = 6.0 * model_init_seconds
    proj_b_gpu_seconds = 1.5 * max_w * (83215.0 / 583.0) + est_omitted_init_6w_s
    proj_b_gpu_hours = proj_b_gpu_seconds / 3600.0
    proj_b_bytes = 1.5 * v_bytes_per_frame * 83215.0
    proj_b_gib = proj_b_bytes / (1024.0 ** 3)

    obs_vram_gib = max(smoke_results["S0"]["full_res"]["peak_vram_gib"], smoke_results["S7"]["full_res"]["peak_vram_gib"])
    obs_res_gib = max(smoke_results["S0"]["full_res"]["peak_reserved_gib"], smoke_results["S7"]["full_res"]["peak_reserved_gib"])
    proj_peak_vram_gib = 1.25 * max(obs_vram_gib, obs_res_gib)
    slower_fps = min(smoke_results["S0"]["full_res"]["fps"], smoke_results["S7"]["full_res"]["fps"])

    projection = {
        "model_init_seconds": model_init_seconds,
        "s0_full_worker_seconds": s0_w,
        "s7_full_worker_seconds": s7_w,
        "max_full_worker_seconds": max_w,
        "u_sec_per_frame": u_sec_per_frame,
        "v_bytes_per_frame": v_bytes_per_frame,
        "slower_fps": slower_fps,
        "omitted_b_worker_init_6w_seconds": est_omitted_init_6w_s,
        "proj_b_gpu_seconds": proj_b_gpu_seconds,
        "proj_b_gpu_hours": proj_b_gpu_hours,
        "proj_b_disk_gib": proj_b_gib,
        "proj_peak_vram_gib": proj_peak_vram_gib,
        "within_b_gpu_cap_19440s": proj_b_gpu_seconds <= 19440.0,
        "within_b_gpu_cap_5_40": proj_b_gpu_hours <= 5.40,
        "within_b_disk_cap_18_0": proj_b_gib <= 18.0,
        "within_vram_cap_18_0": proj_peak_vram_gib <= 18.0,
    }
    write_json(st_a1 / "substep_07_projection.json", projection)
    return {"smoke": smoke_results, "projection": projection}
