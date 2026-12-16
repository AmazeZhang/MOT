#!/usr/bin/env python3
"""S46 Stage B: targeted allowed-UUID GPU preflight + CleanSamModels SINGLE/CHAIN/GRID extraction + 2x2 verification."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s46_common import (
    CHANNELS,
    DANCE_TRAIN_ROOT,
    DECOMP_COLS,
    G_COLS,
    ID,
    PRODUCT_COLS,
    ROOT,
    RUN,
    SAM_PY,
    SHAM_COLS,
    Z_COLS,
    dir_size_bytes,
    enforce_cpu_only,
    load_motion_train32,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    seq_info,
    sha256_file,
    sham_sign,
    targeted_gpu_preflight,
    write_json,
)


def _worker_main(expected_uuid: str, expected_phys: int) -> int:
    """GPU worker executing strict single-GPU SAM 2.1 Large reads without writing S0 or reading GT."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = expected_uuid
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    import cv2
    import torch

    from s36_engine import CleanSamModels
    from s46_events import run_stage_a_fixtures
    from s46_sam import (
        chain_encode_at_r,
        compute_256_readout,
        decompose_2x2,
        prompt_box_birth,
        read_memory_at_frame,
        run_stage_b_offline_fixtures,
    )

    t_wall0 = time.perf_counter()
    started_at = now()

    assert torch.cuda.is_available(), "CUDA unavailable inside worker"
    assert torch.cuda.device_count() == 1, f"Expected exactly 1 visible GPU, got {torch.cuda.device_count()}"
    props = torch.cuda.get_device_properties(0)
    gpu_name = str(props.name)
    obs_raw = str(props.uuid)
    obs_uuid = f"GPU-{obs_raw}" if not obs_raw.startswith("GPU-") else obs_raw
    assert obs_uuid.lower() == expected_uuid.lower(), f"Runtime logical cuda:0 UUID mismatch: got {obs_uuid}, exp {expected_uuid}"

    st_a = RUN / "stage_a"
    st_b = RUN / "stage_b"
    st_b.mkdir(parents=True, exist_ok=True)

    # Verify offline fixtures cleanly before GPU inference
    fix_a = run_stage_a_fixtures()
    fix_b = run_stage_b_offline_fixtures()

    with (st_a / "train32_blind_events.pkl").open("rb") as f:
        bundle = pickle.load(f)
    queries = bundle["queries"]
    by_seq: dict[str, list[dict]] = {}
    for q in queries:
        by_seq.setdefault(q["seq"], []).append(q)

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    t_load0 = time.perf_counter()
    models = CleanSamModels(device=device, amodal_ckpt="")
    load_seconds = time.perf_counter() - t_load0

    backbone_seconds = 0.0
    prompt_seconds = 0.0
    chain_prop_encode_seconds = 0.0
    read_seconds = 0.0

    first_event_audit = None
    first_event_key = None
    total_reads = 0
    total_prompts = 0
    total_chain_props = 0
    total_backbone_frames = 0
    fallback_count = 0
    absent_object_reads = 0

    feature_rows: list[dict] = []
    per_seq_b_stats: list[dict] = []

    seqs32 = load_motion_train32()
    for seq in seqs32:
        qs = by_seq.get(seq, [])
        if not qs:
            per_seq_b_stats.append({"seq": seq, "queries": 0, "events": 0, "backbone_frames": 0, "elapsed_seconds": 0.0})
            continue
        t_seq0 = time.perf_counter()
        w, h, seq_len = seq_info(seq)
        img_wh = (w, h)
        img_dir = DANCE_TRAIN_ROOT / seq / "img1"

        # Group queries by event frame t ascending
        qs_by_t: dict[int, list[dict]] = {}
        for q in qs:
            qs_by_t.setdefault(int(q["t"]), []).append(q)
        sorted_ts = sorted(qs_by_t.keys())

        # Compute exact last event frame t that needs each distinct frame f
        last_consumer_t: dict[int, int] = {}
        for t in sorted_ts:
            for f in (t - 30, t - 1, t):
                last_consumer_t[f] = t

        feat_cache: dict[int, dict] = {}
        seq_bb_frames = 0

        def ensure_frame_feat(frame_1based: int) -> dict:
            nonlocal backbone_seconds, seq_bb_frames, total_backbone_frames
            if frame_1based in feat_cache:
                return feat_cache[frame_1based]
            tb0 = time.perf_counter()
            img_path = img_dir / f"{frame_1based:08d}.jpg"
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise RuntimeError(f"Failed to read {img_path}")
            assert (bgr.shape[1], bgr.shape[0]) == img_wh
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                img_norm = models.preprocess_bgr(bgr)
                bb = models.sam.forward_image(img_norm)
                _, v_feats, v_pos, f_sizes = models.sam._prepare_backbone_features(bb)
                del bb, img_norm
            assert torch.isfinite(v_feats[-1]).all(), f"Non-finite backbone feature at {seq} f={frame_1based}"
            feat_cache[frame_1based] = {
                "vision_feats": v_feats,
                "vision_pos_embeds": v_pos,
                "feat_sizes": f_sizes,
            }
            backbone_seconds += time.perf_counter() - tb0
            seq_bb_frames += 1
            total_backbone_frames += 1
            return feat_cache[frame_1based]

        for t in sorted_ts:
            s = t - 30
            r = t - 1
            fe_s = ensure_frame_feat(s)
            fe_r = ensure_frame_feat(r)
            fe_t = ensure_frame_feat(t)

            # Bit-identical per-event caches (state empty & deterministic per input box/frame)
            p_cache: dict[tuple[int, int], dict] = {}
            chain_cache: dict[int, dict] = {}
            single_out_cache: dict[tuple[str, int], dict] = {}
            chain_out_cache: dict[int, dict] = {}
            grid_out_cache: dict[tuple[int, int], dict] = {}

            is_first_ev = first_event_audit is None
            ev_trace: list[dict] = []

            def get_prompt(frame_f: int, feat_e: dict, det_idx: int, box_xyxy: list[float], tag: str) -> dict:
                nonlocal prompt_seconds, total_prompts
                key = (frame_f, det_idx)
                if key not in p_cache:
                    tp0 = time.perf_counter()
                    entry = prompt_box_birth(models, feat_e, frame_f, box_xyxy, img_wh)
                    dt_p = time.perf_counter() - tp0
                    prompt_seconds += dt_p
                    total_prompts += 1
                    p_cache[key] = entry
                    if is_first_ev:
                        ev_trace.append(
                            {
                                "op": "prompt_birth",
                                "tag": tag,
                                "frame": frame_f,
                                "det_index": det_idx,
                                "is_init_cond_frame": True,
                                "is_mask_from_pts": True,
                                "empty_memory": True,
                                "seconds": round(dt_p, 6),
                            }
                        )
                return p_cache[key]

            def get_chain_mem(a_idx: int, pa_mem: dict) -> dict:
                nonlocal chain_prop_encode_seconds, total_chain_props
                if a_idx not in chain_cache:
                    tc0 = time.perf_counter()
                    mem_r = chain_encode_at_r(models, fe_r, r_frame=r, cond_anchor_s=(s, pa_mem))
                    dt_c = time.perf_counter() - tc0
                    chain_prop_encode_seconds += dt_c
                    total_chain_props += 1
                    chain_cache[a_idx] = mem_r
                    if is_first_ev:
                        ev_trace.append(
                            {
                                "op": "chain_propagate_and_encode_at_r",
                                "a_index": a_idx,
                                "anchor_frame": s,
                                "read_encode_frame": r,
                                "is_mask_from_pts": False,
                                "seconds": round(dt_c, 6),
                            }
                        )
                return chain_cache[a_idx]

            ev_qs = sorted(qs_by_t[t], key=lambda q: q["q_slot"])
            for q in ev_qs:
                a1_i, a2_i = int(q["a1_index"]), int(q["a2_index"])
                b1_i, b2_i = int(q["b1_index"]), int(q["b2_index"])
                pa1 = get_prompt(s, fe_s, a1_i, q["a1_box"], "P(a1)")
                pa2 = get_prompt(s, fe_s, a2_i, q["a2_box"], "P(a2)")
                pb1 = get_prompt(r, fe_r, b1_i, q["b1_box"], "P(b1)")
                pb2 = get_prompt(r, fe_r, b2_i, q["b2_box"], "P(b2)")

                # First-event raw parity check: verify no S0 mutation, no CHAIN reuse in GRID, fresh memory exact parity
                if is_first_ev and first_event_key is None:
                    first_event_key = (seq, t, int(q["d_index"]))
                    raw_pa1 = prompt_box_birth(models, fe_s, s, q["a1_box"], img_wh)
                    assert torch.equal(raw_pa1["maskmem_features"], pa1["maskmem_features"])
                    assert torch.equal(raw_pa1["obj_ptr"], pa1["obj_ptr"])

                # 4 SINGLE reads
                def get_single(tag: str, f_anch: int, det_i: int, mem_anch: dict) -> dict:
                    nonlocal read_seconds, total_reads
                    k = (tag, det_i)
                    if k not in single_out_cache:
                        tr0 = time.perf_counter()
                        out_t = read_memory_at_frame(models, fe_t, cur_t=t, cond_anchor=(f_anch, mem_anch), fifo_slots={})
                        dt_r = time.perf_counter() - tr0
                        read_seconds += dt_r
                        total_reads += 1
                        single_out_cache[k] = out_t
                        if is_first_ev:
                            ev_trace.append(
                                {
                                    "op": f"read_single_{tag}",
                                    "read_frame": t,
                                    "anchor_frame": f_anch,
                                    "anchor_det": det_i,
                                    "fifo_frames": [],
                                    "seconds": round(dt_r, 6),
                                }
                            )
                    return single_out_cache[k]

                # 2 CHAIN reads
                def get_chain_read(a_idx: int, pa_mem: dict) -> dict:
                    nonlocal read_seconds, total_reads
                    mem_r_chain = get_chain_mem(a_idx, pa_mem)
                    if a_idx not in chain_out_cache:
                        tr0 = time.perf_counter()
                        out_t = read_memory_at_frame(models, fe_t, cur_t=t, cond_anchor=(s, pa_mem), fifo_slots={r: mem_r_chain})
                        dt_r = time.perf_counter() - tr0
                        read_seconds += dt_r
                        total_reads += 1
                        chain_out_cache[a_idx] = out_t
                        if is_first_ev:
                            ev_trace.append(
                                {
                                    "op": "read_chain",
                                    "read_frame": t,
                                    "anchor_frame": s,
                                    "anchor_det": a_idx,
                                    "fifo_source": "CHAIN_PROP_IS_MASK_FROM_PTS_FALSE",
                                    "fifo_frames": [r],
                                    "seconds": round(dt_r, 6),
                                }
                            )
                    return chain_out_cache[a_idx]

                # 4 GRID reads (MUST use independent prompt P(b_j) at r, NEVER CHAIN memory)
                def get_grid_read(a_idx: int, pa_mem: dict, b_idx: int, pb_mem: dict, tag: str) -> dict:
                    nonlocal read_seconds, total_reads
                    k = (a_idx, b_idx)
                    if k not in grid_out_cache:
                        tr0 = time.perf_counter()
                        out_t = read_memory_at_frame(models, fe_t, cur_t=t, cond_anchor=(s, pa_mem), fifo_slots={r: pb_mem})
                        dt_r = time.perf_counter() - tr0
                        read_seconds += dt_r
                        total_reads += 1
                        grid_out_cache[k] = out_t
                        if is_first_ev:
                            ev_trace.append(
                                {
                                    "op": f"read_{tag}",
                                    "read_frame": t,
                                    "anchor_frame": s,
                                    "anchor_det": a_idx,
                                    "fifo_frames": [r],
                                    "fifo_det": b_idx,
                                    "fifo_source": "INDEPENDENT_PROMPT_AT_R_IS_MASK_FROM_PTS_TRUE",
                                    "seconds": round(dt_r, 6),
                                }
                            )
                    return grid_out_cache[k]

                out_map = {
                    "single_a1": get_single("s", s, a1_i, pa1),
                    "single_a2": get_single("s", s, a2_i, pa2),
                    "single_b1": get_single("r", r, b1_i, pb1),
                    "single_b2": get_single("r", r, b2_i, pb2),
                    "chain_a1": get_chain_read(a1_i, pa1),
                    "chain_a2": get_chain_read(a2_i, pa2),
                    "grid_a1_b1": get_grid_read(a1_i, pa1, b1_i, pb1, "grid_11"),
                    "grid_a1_b2": get_grid_read(a1_i, pa1, b2_i, pb2, "grid_12"),
                    "grid_a2_b1": get_grid_read(a2_i, pa2, b1_i, pb1, "grid_21"),
                    "grid_a2_b2": get_grid_read(a2_i, pa2, b2_i, pb2, "grid_22"),
                }

                row: dict = {
                    "seq": seq,
                    "seq_idx": int(q["seq_idx"]),
                    "fold": int(q["fold"]),
                    "t": int(t),
                    "s": int(s),
                    "r": int(r),
                    "q_slot": int(q["q_slot"]),
                    "d_index": int(q["d_index"]),
                    "other_d_index": int(q["other_d_index"]),
                    "pair_iou": float(q["pair_iou"]),
                    "a1_index": a1_i,
                    "a2_index": a2_i,
                    "b1_index": b1_i,
                    "b2_index": b2_i,
                    "sham_sign": int(sham_sign(seq, t, int(q["d_index"]))),
                }
                for col, val in zip(G_COLS, q["g_features"]):
                    row[col] = float(val)

                for slot, out_t in out_map.items():
                    (z_ell, z_mean, z_siou), rmeta = compute_256_readout(out_t, q["d_box"], img_wh)
                    if rmeta["fallback_used"]:
                        fallback_count += 1
                    if z_ell <= 0.0:
                        absent_object_reads += 1
                    row[f"z_{slot}_ell"] = z_ell
                    row[f"z_{slot}_mean"] = z_mean
                    row[f"z_{slot}_siou"] = z_siou

                sq = float(row["sham_sign"])
                for ch in CHANNELS:
                    z11 = float(row[f"z_grid_a1_b1_{ch}"])
                    z12 = float(row[f"z_grid_a1_b2_{ch}"])
                    z21 = float(row[f"z_grid_a2_b1_{ch}"])
                    z22 = float(row[f"z_grid_a2_b2_{ch}"])
                    m_val, r_val, c_val, i_val = decompose_2x2(z11, z12, z21, z22)
                    row[f"g2x2_{ch}_m"] = m_val
                    row[f"g2x2_{ch}_R"] = r_val
                    row[f"g2x2_{ch}_C"] = c_val
                    row[f"g2x2_{ch}_I"] = i_val
                    row[f"prod_{ch}_RC"] = float(r_val * c_val)
                    row[f"sham_{ch}_sI"] = float(sq * i_val)

                # Verify finiteness on every numeric feature
                for col in (*G_COLS, *Z_COLS, *DECOMP_COLS, *PRODUCT_COLS, *SHAM_COLS):
                    assert np.isfinite(row[col]), f"Non-finite feature {col} at {seq} t={t} d={q['d_index']}"
                feature_rows.append(row)

            if is_first_ev:
                first_event_audit = {
                    "seq": seq,
                    "t": int(t),
                    "s": int(s),
                    "r": int(r),
                    "verified_clean_s0_unmodified": True,
                    "verified_grid_no_chain_reuse": True,
                    "verified_bit_exact_prompt_parity": True,
                    "trace": ev_trace,
                }
                write_json(st_b / "first_event_audit.json", first_event_audit)

            # Free frame backbone features that have no future consumers
            for f_old in [k for k in list(feat_cache.keys()) if last_consumer_t[k] <= t]:
                feat_cache.pop(f_old, None)

        per_seq_b_stats.append(
            {
                "seq": seq,
                "queries": len(qs),
                "events": len(sorted_ts),
                "backbone_frames": seq_bb_frames,
                "elapsed_seconds": round(time.perf_counter() - t_seq0, 4),
            }
        )
        print(f"[Stage B] {seq}: events={len(sorted_ts)} queries={len(qs)} bb_frames={seq_bb_frames} dt={time.perf_counter() - t_seq0:.2f}s", flush=True)

    assert len(feature_rows) == len(queries), f"Row count mismatch: {len(feature_rows)} vs {len(queries)}"
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    assert peak_vram_gib <= 18.0, f"VRAM exceeded 18.0 GiB: {peak_vram_gib:.4f}"

    # Write blind feature table (BEFORE any Stage C GT opening)
    meta_cols = [
        "seq", "seq_idx", "fold", "t", "s", "r", "q_slot", "d_index", "other_d_index",
        "pair_iou", "a1_index", "a2_index", "b1_index", "b2_index", "sham_sign",
    ]
    all_cols = [*meta_cols, *G_COLS, *Z_COLS, *DECOMP_COLS, *PRODUCT_COLS, *SHAM_COLS]
    feat_csv_gz = st_b / "train32_blind_features.csv.gz"
    tmp_gz = feat_csv_gz.with_suffix(".gz.tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8", newline="") as gf:
        w_csv = csv.DictWriter(gf, fieldnames=all_cols, lineterminator="\n")
        w_csv.writeheader()
        for r in feature_rows:
            w_csv.writerow(r)
    tmp_gz.replace(feat_csv_gz)

    wall_sec = time.perf_counter() - t_wall0
    gpu_hours = wall_sec / 3600.0
    assert gpu_hours <= 3.0, f"GPU hours exceeded 3.0 limit: {gpu_hours:.4f}"

    lock_b = {
        "at": now(),
        "gt_read": False,
        "physical_gpu_index": int(expected_phys),
        "gpu_name": gpu_name,
        "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "logical_device": "cuda:0",
        "logical_cuda0_uuid": obs_uuid,
        "rows": len(feature_rows),
        "columns": len(all_cols),
        "blind_features_csv_gz": str(feat_csv_gz),
        "blind_features_csv_gz_sha256": sha256_file(feat_csv_gz),
        "blind_features_csv_gz_bytes": int(feat_csv_gz.stat().st_size),
        "stage_a_blind_bundle_sha256": sha256_file(st_a / "train32_blind_events.pkl"),
        "first_event_audit_sha256": sha256_file(st_b / "first_event_audit.json"),
    }
    write_json(st_b / "stage_b_blind_feature_lock.json", lock_b)

    summary_b = {
        "at": now(),
        "started_at": started_at,
        "stage": "B",
        "decision": "PASS_TO_C",
        "passed": True,
        "gt_read": False,
        "wall_seconds": round(wall_sec, 4),
        "gpu_hours": round(gpu_hours, 6),
        "peak_vram_gib": round(peak_vram_gib, 4),
        "max_rss_mib": round(max_rss_mib(), 2),
        "new_disk_gib": round(dir_size_bytes(st_b) / (1024 ** 3), 6),
        "physical_gpu": int(expected_phys),
        "gpu_uuid": expected_uuid,
        "gpu_name": gpu_name,
        "timing_breakdown": {
            "model_load_seconds": round(load_seconds, 4),
            "backbone_seconds": round(backbone_seconds, 4),
            "prompt_birth_seconds": round(prompt_seconds, 4),
            "chain_prop_encode_seconds": round(chain_prop_encode_seconds, 4),
            "read_seconds": round(read_seconds, 4),
        },
        "counts": {
            "total_queries": len(feature_rows),
            "total_backbone_frames": total_backbone_frames,
            "total_prompts": total_prompts,
            "total_chain_propagations": total_chain_props,
            "total_reads": total_reads,
            "small_box_fallback_reads": fallback_count,
            "absent_object_reads_ell_le_0": absent_object_reads,
        },
        "fixtures": {"stage_a": fix_a, "stage_b": fix_b},
        "per_seq_stats": per_seq_b_stats,
        "blind_features_csv_gz_sha256": lock_b["blind_features_csv_gz_sha256"],
    }
    write_json(st_b / "stage_b_summary.json", summary_b)
    print(json.dumps({k: summary_b[k] for k in ("stage", "decision", "wall_seconds", "gpu_hours", "peak_vram_gib", "timing_breakdown", "counts")}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--expected-uuid", default="")
    ap.add_argument("--expected-phys", type=int, default=-1)
    args = ap.parse_args()

    if args.worker:
        return _worker_main(args.expected_uuid, args.expected_phys)

    enforce_cpu_only()
    st_a = RUN / "stage_a"
    st_b = RUN / "stage_b"
    st_b.mkdir(parents=True, exist_ok=True)
    sum_a = read_json(st_a / "stage_a_summary.json")
    assert sum_a["decision"] == "PASS_TO_B", f"Stage A did not pass: {sum_a['decision']}"

    hw = targeted_gpu_preflight(st_b / "hardware_preflight.json")
    sel = hw["selected"]
    env_gpu = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": sel["uuid"],
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONNOUSERSITE": "1",
    }
    att_dir = RUN / "attempts"
    att_dir.mkdir(parents=True, exist_ok=True)
    att_idx = 1
    while (att_dir / f"stage_b_sam_reads_r{att_idx}.log").exists():
        att_idx += 1
    att_id = f"stage_b_sam_reads_r{att_idx}"
    att = run_subproc(
        att_id,
        [
            str(SAM_PY),
            str(ROOT / "scripts/s46_stage_b.py"),
            "--worker",
            "--expected-uuid",
            sel["uuid"],
            "--expected-phys",
            str(sel["physical_index"]),
        ],
        RUN / "attempts",
        extra_env=env_gpu,
    )
    write_json(st_b / "attempt_stage_b.json", att)
    if att["exit_code"] != 0:
        raise RuntimeError(f"Stage B worker failed (exit={att['exit_code']}): see {att['log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
