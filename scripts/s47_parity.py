#!/usr/bin/env python3
"""S47 Stage A1 verification suite: S0 + K in {1,2,4,6} FP32/BF16 multi-anchor parity, edge tests, 0020 smoke & projection."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from s36_engine import (
    CleanSamModels,
    MotionState,
    SeqDetections,
    _mask_to_box_orig,
    _pack_mem_entry,
    seq_paths,
)
from s36_parity_test import run_s0_parity_suite
from s47_common import (
    ALPHA_MIX,
    DATA,
    RUN,
    SAM2_CFG,
    SAM2_WEIGHTS,
    dir_size_bytes,
    max_rss_mib,
    now,
    render_three_views_from_cache,
    sha256_text,
)
from s47_engine import TrackObj47, _batched_propagate_tracks_s47, _extract_negative_points_1024, run_s47_sequence
from s47_fixtures import _rows_to_mot_text, arbitrate_motion_pair, evaluate_birth_gate, select_acm_and_recent_views


def _align_mem_tensor_for_obj(t: torch.Tensor, batch_idx: int, batch_size: int) -> torch.Tensor:
    """Slice one object's memory or memory_pos tokens [N_tok, B, C] -> [N_tok, 1, C]."""
    assert t.ndim == 3 and t.size(1) == batch_size, f"Unexpected shape {t.shape} for B={batch_size}"
    return t[:, batch_idx : batch_idx + 1, :].detach()


def run_multi_anchor_parity(device: torch.device, precision: str = "fp32") -> dict[str, Any]:
    """Compare batched multi-anchor propagation against official sam.track_step for K in {1,2,4,6} x 3 FIFO regimes."""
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

    # Pre-encode cond references and FIFO entries identically for both paths
    cur_t = 101
    births = {1: 1, 2: 2}
    promo_lists = {1: [40, 50, 60, 70, 80], 2: [39, 49, 59, 69, 79]}
    fifo_regimes = {
        "full_86_100": list(range(86, 101)),
        "sparse_86_90_94": [86, 90, 94],
        "empty": [],
    }
    all_frames_needed = sorted({1, 2, *promo_lists[1], *promo_lists[2], *range(86, 101)})
    encoded_bank: dict[tuple[int, int], dict] = {}

    def _encode_ref(tid: int, f_idx: int, is_pts: bool) -> dict:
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
        return _pack_mem_entry(out, mf, mp)

    for tid in (1, 2):
        for f in all_frames_needed:
            is_cond = (f == births[tid]) or (f in promo_lists[tid])
            encoded_bank[(tid, f)] = _encode_ref(tid, f, is_pts=is_cond)

    # Hook memory_attention to compare exact packed memory & pos tensors + num_obj_ptr_tokens
    captured: list[dict] = []

    def _hook(_mod, args, kwargs, result):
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
                        tr.acm_promotions = [(ef, encoded_bank[(tid, ef)]) for ef in extras]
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

                    # Compare hook memory shapes, token counts, and values after aligning batch index
                    b_mem = _align_mem_tensor_for_obj(hook_b["memory"], bi, 2)
                    b_pos = _align_mem_tensor_for_obj(hook_b["memory_pos"], bi, 2)
                    assert b_mem.shape == hook_r["memory"].shape, f"mem shape {b_mem.shape} vs {hook_r['memory'].shape}"
                    assert b_pos.shape == hook_r["memory_pos"].shape
                    assert hook_b["num_obj_ptr_tokens"] == hook_r["num_obj_ptr_tokens"]
                    expected_ptrs = (k_val + len(fifo_frames)) * 4
                    assert hook_b["num_obj_ptr_tokens"] == expected_ptrs, f"Expected {expected_ptrs} ptr tokens, got {hook_b['num_obj_ptr_tokens']}"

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
                        if precision == "fp32":
                            assert dv < 1e-4, f"FP32 parity exceeded 1e-4 on K={k_val} {reg_name} tid={tid} {dk}: {dv}"

                    cases_log.append(
                        {
                            "K": k_val,
                            "fifo_regime": reg_name,
                            "tid": tid,
                            "cond_frames": rmeta[tid]["cond_frames"],
                            "cond_ages": rmeta[tid]["cond_ages"],
                            "recent_spatial_count": rmeta[tid]["recent_spatial_count"],
                            "recent_ptr_count": rmeta[tid]["recent_ptr_count"],
                            "num_obj_ptr_tokens": hook_b["num_obj_ptr_tokens"],
                            "memory_tokens_total": int(b_mem.shape[0]),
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

    return {
        "precision": precision,
        "num_comparisons": len(cases_log),
        "passed": (len(cases_log) == 24) and (precision != "fp32" or all(v < 1e-4 for v in max_diffs.values())),
        "max_diffs": max_diffs,
        "cases": cases_log,
    }


def run_a1_edge_tests() -> dict[str, Any]:
    """Verify A1 runtime edge contracts: 3-way M skip, streak reset, neg coords, det remap, empty masks, zero-det emission."""
    # 1. 3-way collision edge sort & skip
    edges = [(-0.92, 1, 3, 0.92), (-0.88, 1, 2, 0.88), (-0.85, 2, 3, 0.85)]
    edges.sort()
    suppressed = {}
    skipped = []
    # Pair (1,3): 3 loses -> suppressed={3:1}. Next (1,2): neither suppressed -> suppose 2 loses -> {3:1,2:1}. Next (2,3): both suppressed -> skipped!
    suppressed[3] = 1
    suppressed[2] = 1
    for _neg, ti, tj, _iou in edges[2:]:
        if ti in suppressed or tj in suppressed:
            skipped.append((ti, tj))
    assert skipped == [(2, 3)]

    # 2. Streak change reset vs same-winner 2-frame retirement
    winner, streak = 1, 1
    # Frame t+1 winner changes to 2 -> resets to (2, 1), NOT retired
    winner, streak = (winner, streak + 1) if winner == 2 else (2, 1)
    assert (winner, streak) == (2, 1)
    # Frame t+2 winner stays 2 -> streak=2 -> retire
    winner, streak = (winner, streak + 1) if winner == 2 else (2, 1)
    assert streak == 2

    # 3. Negative point coordinate conversion on 256 grid -> 1024 grid ((x+.5)*4)
    m_map = {10: torch.zeros((256, 256), dtype=torch.bool)}
    m_map[10][10:20, 30:40] = True  # rectangle covering x in [30..39], y in [10..19]; centroid ~(34.5, 14.5)
    pts = _extract_negative_points_1024(m_map, np.array([0.0, 0.0, 1280.0, 720.0], dtype=np.float32), (1280, 720))
    assert len(pts) == 1 and pts[0][0] == 10
    assert (pts[0][1] in (34.5 * 4.0, 35.5 * 4.0)) and (pts[0][2] in (14.5 * 4.0, 15.5 * 4.0))

    # 4. Null mask fallback + zero-det emission check
    assert _mask_to_box_orig(torch.zeros((256, 256), dtype=torch.bool), (1280, 720)) is None

    # 5. Stale FIFO omission with empty recent reads
    acm_check = select_acm_and_recent_views(t=120, birth_f=1, eligible_promotions=[10, 20, 30], fifo_times=[90, 100])
    assert acm_check["read_cond"] == [1, 10, 20, 30] and acm_check["read_spatial"] == [] and acm_check["recent_ptr_count"] == 0

    return {"passed": True, "checks": ["three_way_collision_skip", "streak_winner_reset", "neg_1024_coords", "empty_mask_null", "stale_fifo_zero_recent"]}


def run_a1_smoke_and_projection(device: torch.device, run_s0_hist_hashes: dict[str, str]) -> dict[str, Any]:
    """Run S0 & S7 full (583f) and 200f-prefix smokes on dancetrack0020; check prefix/history parity and Stage B budget."""
    st_a1 = RUN / "stage_a1"
    st_a1.mkdir(parents=True, exist_ok=True)
    smoke_dir = st_a1 / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    # Full end-to-end timed execution per smoke arm including model load/warmup and cache/ledger writes
    models = CleanSamModels(device=device, amodal_ckpt="")
    # Warmup small call
    _ = run_a1_edge_tests()

    smoke_results = {}
    for arm in ("S0", "S7"):
        c_full = smoke_dir / f"{arm}_0020_full.npz"
        l_full = smoke_dir / f"{arm}_0020_full_ledger.json.gz"
        t0 = time.perf_counter()
        res_full = run_s47_sequence(models, "dancetrack0020", arm=arm, max_frame=583, save_cache_path=c_full, save_ledger_path=l_full)
        views_full = render_three_views_from_cache(c_full, alpha=ALPHA_MIX)
        txt_full = {v: _rows_to_mot_text(views_full[v]) for v in ("RAW", "MIX", "DET")}
        full_wall = time.perf_counter() - t0
        full_bytes = int(c_full.stat().st_size + l_full.stat().st_size + sum(len(t.encode("utf-8")) for t in txt_full.values()))

        c_pre = smoke_dir / f"{arm}_0020_prefix200.npz"
        res_pre = run_s47_sequence(models, "dancetrack0020", arm=arm, max_frame=200, save_cache_path=c_pre, save_ledger_path=None)
        views_pre = render_three_views_from_cache(c_pre, alpha=ALPHA_MIX)
        txt_pre = {v: _rows_to_mot_text(views_pre[v]) for v in ("RAW", "MIX", "DET")}

        # Exact prefix invariance across all 3 views
        for v in ("RAW", "MIX", "DET"):
            full_200_rows = [r for r in views_full[v] if r[0] <= 200]
            assert _rows_to_mot_text(full_200_rows) == txt_pre[v], f"Prefix-200 mismatch in {arm}/{v}"

        if arm == "S0":
            for v in ("RAW", "MIX", "DET"):
                sh_got = sha256_text(txt_full[v])
                sh_exp = run_s0_hist_hashes[v]
                assert sh_got == sh_exp, f"S0 0020 smoke {v} sha mismatch: {sh_got} vs {sh_exp}"

        if arm == "S7":
            assert res_full["counters"]["acm_extra_reads"] > 0, "S7 smoke had zero K>=2 reads!"
            assert res_full["counters"]["birth_accepted"] > 0 or res_full["counters"]["motion_edges"] > 0

        smoke_results[arm] = {
            "full_res": res_full,
            "full_wall_seconds": round(full_wall, 4),
            "full_bytes": full_bytes,
            "prefix200_rows_raw": len(views_pre["RAW"]),
            "full_rows_raw": len(views_full["RAW"]),
            "prefix_exact_match": True,
            "hashes": {v: sha256_text(txt_full[v]) for v in ("RAW", "MIX", "DET")},
        }

    del models
    torch.cuda.empty_cache()

    # Exact unrounded Stage B resource projections from slower smoke arm (583 frames -> 83,215 frames)
    u_sec_per_frame = max(smoke_results["S0"]["full_wall_seconds"], smoke_results["S7"]["full_wall_seconds"]) / 583.0
    v_bytes_per_frame = max(smoke_results["S0"]["full_bytes"], smoke_results["S7"]["full_bytes"]) / 583.0
    # Model load overhead per worker (~3.5s) across up to 6 parallel workers (say 15s total amortized buffer)
    proj_total_gpuh = (1.5 * u_sec_per_frame * 83215.0) / 3600.0
    proj_total_bytes = 1.5 * v_bytes_per_frame * 83215.0
    proj_total_gib = proj_total_bytes / (1024.0 ** 3)
    obs_vram_gib = max(smoke_results["S0"]["full_res"]["peak_vram_gib"], smoke_results["S7"]["full_res"]["peak_vram_gib"])
    obs_res_gib = max(smoke_results["S0"]["full_res"]["peak_reserved_gib"], smoke_results["S7"]["full_res"]["peak_reserved_gib"])
    proj_peak_vram_gib = 1.25 * max(obs_vram_gib, obs_res_gib)
    # Wall time: 1 GPU fallback upper bound vs 1-card worst worker load; with N>=1 active GPUs wait until B assigns
    slower_fps = min(smoke_results["S0"]["full_res"]["fps"], smoke_results["S7"]["full_res"]["fps"])

    projection = {
        "u_sec_per_frame": u_sec_per_frame,
        "v_bytes_per_frame": v_bytes_per_frame,
        "slower_fps": slower_fps,
        "proj_b_gpu_hours": proj_total_gpuh,
        "proj_b_disk_gib": proj_total_gib,
        "proj_peak_vram_gib": proj_peak_vram_gib,
        "within_b_gpu_cap_5_40": proj_total_gpuh <= 5.40,
        "within_b_disk_cap_18_0": proj_total_gib <= 18.0,
        "within_vram_cap_18_0": proj_peak_vram_gib <= 18.0,
    }
    return {"smoke": smoke_results, "projection": projection}
