#!/usr/bin/env python3
"""S43 Stage A (100% CPU-only): Provenance locks, unit/contract/graph tests, MK3 replay, blind graphs, and train32 BASE vs WITNESS opportunity gate."""

from collections import Counter
import csv
from fractions import Fraction
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from s42_features_and_targets import boxes_iou_matrix_f64
from s43_common import (
    DANCE_ROOT,
    DINO_REPO,
    DINO_WEIGHT,
    ID,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S33_HW_PREFLIGHT,
    S35_REV2B_LOCK,
    S36_CACHE_DIR,
    S40_FIT_JSON,
    S42_LOCK_JSON,
    S42_004_ARTIFACTS,
    S42_004_R2_LOCK,
    SAM_PY,
    SCORER_PY,
    SPLIT_MANIFEST,
    TASK_DOC,
    TRACKEVAL_ROOT,
    dir_size_bytes,
    enforce_cpu_only,
    env_metadata,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    seq_length_ini,
    sha256_file,
    spec,
    splits,
    write_json,
)
from s43_features import (
    compute_motion_edge_tick,
    load_frozen_dinov2,
    run_rendering_and_feature_unit_tests,
)
from s43_graph import block_ranges, build_sequence_candidate_graph, propagate_ids_from_cut_cycles
from s43_mk3 import replay_mk3_with_source_keys, verify_dev8_locked_mk3_exact, write_relabelled_mk3
from s43_solver import round_even_ticks, run_solver_unit_tests, solve_component_exact


def _git_repo_info(repo_dir: Path, diff_out: Path | None = None) -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True)
    diff = subprocess.check_output(["git", "diff"], cwd=repo_dir, text=True)
    res = {
        "repo": str(repo_dir),
        "commit": head,
        "dirty": bool(status.strip()),
        "status_lines": [ln for ln in status.splitlines() if ln.strip()],
    }
    if diff_out is not None:
        diff_out.parent.mkdir(parents=True, exist_ok=True)
        diff_out.write_text(diff)
        res["dirty_diff_path"] = str(diff_out)
        res["dirty_diff_sha256"] = sha256_file(diff_out)
    return res


def _run_graph_and_propagation_unit_tests(dev8_mk3_0: dict, dev8_graph_0: dict) -> dict:
    """Verify oversized >8 component skip, swap+restore propagation, out-of-order determinism, and dancetrack0012 prefix truncation."""
    # 1. Synthetic swap + restore bijection sequence over 3 blocks (45 frames)
    rows = []
    for fr in range(1, 46):
        rows.append((fr, 2, 10.0, 10.0, 50.0, 100.0, 0.9, 2))
        rows.append((fr, 5, 15.0, 10.0, 50.0, 100.0, 0.9, 5))
    synth = {
        "seq": "SYNTH_BIJ",
        "frames": np.array([r[0] for r in rows], dtype=np.int32),
        "mk3_ids": np.array([r[1] for r in rows], dtype=np.int32),
        "boxes_xywh": np.array([[r[2], r[3], r[4], r[5]] for r in rows], dtype=np.float64),
        "scores": np.array([r[6] for r in rows], dtype=np.float64),
        "s0_tids": np.array([r[7] for r in rows], dtype=np.int32),
    }
    g = build_sequence_candidate_graph(synth, 45)
    assert len(g["cuts"]) == 2
    assert g["cuts"][0]["components"][0]["cycles"] == [(2, 5)]
    prop = propagate_ids_from_cut_cycles(synth, g, {1: [(2, 5)], 2: [(2, 5)]})
    out_ids = prop["out_ids"]
    # Block 0 [1..15]: 2->2, 5->5; Block 1 [16..30]: 2->5, 5->2; Block 2 [31..45]: restored 2->2, 5->5!
    b0_mask = synth["frames"] <= 15
    b1_mask = (synth["frames"] >= 16) & (synth["frames"] <= 30)
    b2_mask = synth["frames"] >= 31
    assert np.array_equal(out_ids[b0_mask & (synth["mk3_ids"] == 2)], np.full(15, 2))
    assert np.array_equal(out_ids[b0_mask & (synth["mk3_ids"] == 5)], np.full(15, 5))
    assert np.array_equal(out_ids[b1_mask & (synth["mk3_ids"] == 2)], np.full(15, 5))
    assert np.array_equal(out_ids[b1_mask & (synth["mk3_ids"] == 5)], np.full(15, 2))
    assert np.array_equal(out_ids[b2_mask & (synth["mk3_ids"] == 2)], np.full(15, 2))
    assert np.array_equal(out_ids[b2_mask & (synth["mk3_ids"] == 5)], np.full(15, 5))

    # 2. Oversized connected component (>8 vertices) skipped cleanly, empty blocks tolerated
    rows_big = []
    for fr in list(range(1, 16)) + list(range(31, 61)):  # block [16, 30] is empty; [31,45]<->[46,60] form 9-vertex cut!
        for vid in range(1, 10):  # 9 vertices all overlapping at exact same box
            rows_big.append((fr, vid, 10.0, 10.0, 50.0, 100.0, 0.9, vid))
    synth_big = {
        "seq": "SYNTH_BIG",
        "frames": np.array([r[0] for r in rows_big], dtype=np.int32),
        "mk3_ids": np.array([r[1] for r in rows_big], dtype=np.int32),
        "boxes_xywh": np.array([[r[2], r[3], r[4], r[5]] for r in rows_big], dtype=np.float64),
        "scores": np.array([r[6] for r in rows_big], dtype=np.float64),
        "s0_tids": np.array([r[7] for r in rows_big], dtype=np.int32),
    }
    g_big = build_sequence_candidate_graph(synth_big, 60)
    assert g_big["stats"]["skipped_components_gt8"] == 1
    assert g_big["stats"]["eligible_components_le8"] == 0

    # 3. 3-cycle & 4-cycle dual orientation check + out-of-order edge determinism
    rows_4 = []
    # Pairwise overlapping ring 1-2-3-4-1 + triangle 1-2-3 -> edges {1,2}, {2,3}, {3,4}, {4,1}, {1,3}
    # Place boxes overlapping adjacent neighbors in frames 1..3 and 16..18
    boxes_map = {
        1: [(100.0, 100.0, 100.0, 100.0), (100.0, 100.0, 100.0, 100.0), (100.0, 100.0, 100.0, 100.0)],
        2: [(150.0, 100.0, 100.0, 100.0), (150.0, 100.0, 100.0, 100.0), (500.0, 500.0, 50.0, 50.0)],
        3: [(180.0, 100.0, 100.0, 100.0), (180.0, 100.0, 100.0, 100.0), (180.0, 100.0, 100.0, 100.0)],
        4: [(220.0, 100.0, 100.0, 100.0), (500.0, 500.0, 50.0, 50.0), (500.0, 500.0, 50.0, 50.0)],
    }
    for b_off in (0, 15):
        for k_f in range(3):
            fr = b_off + k_f + 1
            for vid in (4, 1, 3, 2):  # deliberately out-of-order IDs
                bx = boxes_map[vid][k_f]
                rows_4.append((fr, vid, bx[0], bx[1], bx[2], bx[3], 0.9, vid))
    # Sort by (fr, vid) as MK3 does
    rows_4.sort(key=lambda r: (r[0], r[1]))
    synth_4 = {
        "seq": "SYNTH_K34",
        "frames": np.array([r[0] for r in rows_4], dtype=np.int32),
        "mk3_ids": np.array([r[1] for r in rows_4], dtype=np.int32),
        "boxes_xywh": np.array([[r[2], r[3], r[4], r[5]] for r in rows_4], dtype=np.float64),
        "scores": np.array([r[6] for r in rows_4], dtype=np.float64),
        "s0_tids": np.array([r[7] for r in rows_4], dtype=np.int32),
    }
    g4 = build_sequence_candidate_graph(synth_4, 30)
    cycs4 = g4["cuts"][0]["components"][0]["cycles"]
    # Check both orientations of 3-cycle (1,2,3) and (1,3,2) exist when edges {1,2},{2,3},{1,3} exist
    assert (1, 2, 3) in cycs4 and (1, 3, 2) in cycs4

    # 4. Prefix truncation consistency on dancetrack0012 at every completed block for MOTION (deterministic causal edge scorer)
    slen = dev8_graph_0["seq_len"]
    full_cuts = dev8_graph_0["cuts"]
    # Run MOTION across full dancetrack0012
    def _run_motion_decisions(mk3_seq: dict, g_seq: dict) -> dict[int, list[tuple[int, ...]]]:
        decs: dict[int, list[tuple[int, ...]]] = {}
        for cut in g_seq["cuts"]:
            lb, rb = cut["left_block"], cut["right_block"]
            lmap, rmap = g_seq["block_by_id"][lb], g_seq["block_by_id"][rb]
            chosen_cut = []
            for comp in cut["components"]:
                cyc_gains = []
                for cyc in comp["cycles"]:
                    k = len(cyc)
                    g_ticks = 0
                    for i in range(k):
                        u = cyc[i]
                        v_new = cyc[(i + 1) % k]
                        lu = lmap[u]
                        ru_old = rmap[u]
                        rv_new = rmap[v_new]
                        s_new = compute_motion_edge_tick(
                            mk3_seq["boxes_xywh"][lu[0]], mk3_seq["frames"][lu[0]],
                            mk3_seq["boxes_xywh"][lu[-1]], mk3_seq["frames"][lu[-1]],
                            mk3_seq["boxes_xywh"][rv_new[0]], mk3_seq["frames"][rv_new[0]],
                        )
                        s_old = compute_motion_edge_tick(
                            mk3_seq["boxes_xywh"][lu[0]], mk3_seq["frames"][lu[0]],
                            mk3_seq["boxes_xywh"][lu[-1]], mk3_seq["frames"][lu[-1]],
                            mk3_seq["boxes_xywh"][ru_old[0]], mk3_seq["frames"][ru_old[0]],
                        )
                        g_ticks += s_new - s_old
                    cyc_gains.append((cyc, Fraction(g_ticks, 1)))
                chosen_cut.extend(solve_component_exact(cyc_gains, tau=Fraction(0, 1)))
            decs[cut["cut_idx"]] = sorted(chosen_cut)
        return decs

    full_decs = _run_motion_decisions(dev8_mk3_0, dev8_graph_0)
    full_prop = propagate_ids_from_cut_cycles(dev8_mk3_0, dev8_graph_0, full_decs)["out_ids"]

    # Truncate MK3 stream to every completed block end b_end and verify exact cut decisions + emitted out_ids
    checked_blocks = 0
    for b_idx, (_bs, b_end) in enumerate(block_ranges(slen)):
        keep_m = dev8_mk3_0["frames"] <= b_end
        trunc_mk3 = {
            "seq": dev8_mk3_0["seq"],
            "frames": dev8_mk3_0["frames"][keep_m],
            "mk3_ids": dev8_mk3_0["mk3_ids"][keep_m],
            "boxes_xywh": dev8_mk3_0["boxes_xywh"][keep_m],
            "scores": dev8_mk3_0["scores"][keep_m],
            "s0_tids": dev8_mk3_0["s0_tids"][keep_m],
        }
        g_tr = build_sequence_candidate_graph(trunc_mk3, b_end)
        tr_decs = _run_motion_decisions(trunc_mk3, g_tr)
        for c_i, c_dec in tr_decs.items():
            assert c_dec == full_decs[c_i], f"Truncation decision mismatch at block={b_idx} cut={c_i}"
        tr_out = propagate_ids_from_cut_cycles(trunc_mk3, g_tr, tr_decs)["out_ids"]
        assert np.array_equal(tr_out, full_prop[keep_m]), f"Truncation out_ids mismatch at b_end={b_end}"
        checked_blocks += 1

    return {
        "bijective_swap_restore": True,
        "oversized_gt8_skipped": True,
        "k3_k4_orientations_canonical": True,
        "dt0012_motion_truncation_blocks_checked": checked_blocks,
        "passed": True,
    }


def _match_node_gt_counts(mk3_seq: dict, gt_frames: np.ndarray, gt_ids: np.ndarray, gt_boxes_xyxy: np.ndarray, seq_len: int) -> np.ndarray:
    """Official TrackEval pedestrian GT frame matching (sorted MK3 ID & GT ID, Hungarian 1-IoU, keep >= 0.50)."""
    frames = mk3_seq["frames"]
    mk3_ids = mk3_seq["mk3_ids"]
    boxes_xywh = mk3_seq["boxes_xywh"]
    boxes_xyxy = np.column_stack([boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 0] + boxes_xywh[:, 2], boxes_xywh[:, 1] + boxes_xywh[:, 3]])
    matched_gt = np.full(len(frames), -1, dtype=np.int32)

    gt_by_fr: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if len(gt_frames) > 0:
        for fr in np.unique(gt_frames):
            ifr = int(fr)
            if 1 <= ifr <= seq_len:
                m = gt_frames == fr
                g_ids = gt_ids[m].astype(np.int32)
                g_bxs = gt_boxes_xyxy[m].astype(np.float64)
                ord_g = np.argsort(g_ids, kind="mergesort")
                gt_by_fr[ifr] = (g_ids[ord_g], g_bxs[ord_g])

    uniq_f, start_idx = np.unique(frames, return_index=True)
    for k, fr in enumerate(uniq_f):
        ifr = int(fr)
        if ifr not in gt_by_fr:
            continue
        end_k = start_idx[k + 1] if k + 1 < len(uniq_f) else len(frames)
        p_slice = np.arange(start_idx[k], end_k, dtype=np.int64)
        ord_p = np.argsort(mk3_ids[p_slice], kind="mergesort")
        p_slice = p_slice[ord_p]
        g_ids, g_bxs = gt_by_fr[ifr]
        iou = boxes_iou_matrix_f64(boxes_xyxy[p_slice], g_bxs)
        ri, ci = linear_sum_assignment(1.0 - iou)
        for r, c in zip(ri, ci):
            if iou[r, c] >= 0.50:
                matched_gt[p_slice[r]] = int(g_ids[c])

    return matched_gt


def run_stage_a() -> dict:
    """Execute S43 Stage A completely on CPU (provenance, unit tests, blind graphs, train32 WITNESS check)."""
    enforce_cpu_only(torch)
    t0 = time.perf_counter()
    started_at = now()

    st_a = RUN / "stage_a"
    st_a.mkdir(parents=True, exist_ok=True)
    attempts: list[dict] = []

    proto = spec()
    # 1. Verify exact protocol/fixture/upstream SHA-256 locks
    for rel_path, exp_sha in proto["locks"].items():
        fp = ROOT / rel_path
        assert fp.exists(), f"Missing locked file {fp}"
        got = sha256_file(fp)
        assert got == exp_sha, f"Lock SHA-256 mismatch on {rel_path}: {got} != {exp_sha}"

    assert sha256_file(S40_FIT_JSON) == proto["inputs"]["fit_sha256"], "S40 fit SHA mismatch"
    assert sha256_file(DINO_WEIGHT) == proto["inputs"]["dino"]["sha256"], "DINOv2 weight SHA mismatch"
    assert DINO_WEIGHT.stat().st_size == proto["inputs"]["dino"]["bytes"], "DINOv2 weight size mismatch"

    s42_lock = read_json(S42_LOCK_JSON)
    alpha = float(read_json(S40_FIT_JSON)["analytic"]["MIX"]["clamped_alpha"])
    assert abs(alpha - float(proto["inputs"]["mix_alpha"])) <= 1e-12

    # Check offline DINOv2 hub repo readability + CPU load verification (ZERO GPU touch)
    dino_cpu = load_frozen_dinov2(torch.device("cpu"))
    n_dino_params = sum(p.numel() for p in dino_cpu.parameters())
    del dino_cpu

    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]
    all40 = train32 + dev8
    assert len(train32) == 32 and len(dev8) == 8

    # Record image frame inventory hashes & seqinfo/cache hashes (without reading dev8 GT values)
    frame_index = {}
    for seq in all40:
        slen = seq_length_ini(seq)
        assert sha256_file(S36_CACHE_DIR / f"{seq}.npz") == s42_lock["caches_train40"][seq]["sha256"]
        assert sha256_file(DANCE_ROOT / "train" / seq / "seqinfo.ini") == s42_lock["dancetrack_train40_seqinfo"][seq]["sha256"]
        img_dir = DANCE_ROOT / "train" / seq / "img1"
        img_files = sorted(img_dir.glob("*.jpg"))
        assert len(img_files) == slen, f"Image frame count mismatch {seq}: {len(img_files)} vs {slen}"
        frame_index[seq] = {"seq_len": slen, "img1_count": len(img_files), "first": img_files[0].name, "last": img_files[-1].name}

    # 2. Verify dev8 locked MK3 byte parity (78,531 rows) & replay train32 MK3
    dev8_verify = verify_dev8_locked_mk3_exact(dev8, alpha=alpha)
    dev8_mk3 = dev8_verify["mk3_data"]

    train32_mk3 = {}
    for seq in train32:
        train32_mk3[seq] = replay_mk3_with_source_keys(seq, alpha=alpha)

    # 3. Build blind candidate graphs & freeze crop request manifests for train32 and dev8 BEFORE any GT!
    train32_graphs = {}
    dev8_graphs = {}
    train32_crop_reqs = []
    dev8_crop_reqs = []

    def _collect_crop_manifest(split_seqs: list[str], mk3_map: dict, graph_map: dict, req_out: list[dict]) -> dict:
        agg_stats = {
            "total_blocks": 0,
            "total_cuts": 0,
            "cuts_with_candidates": 0,
            "eligible_components_le8": 0,
            "skipped_components_gt8": 0,
            "skipped_vertices_gt8": 0,
            "cycles_by_k": {"2": 0, "3": 0, "4": 0},
            "unique_participating_nodes": 0,
            "unique_crop_rows": 0,
        }
        for man_pos, seq in enumerate(split_seqs):
            slen = frame_index[seq]["seq_len"]
            mk = mk3_map[seq]
            gr = build_sequence_candidate_graph(mk, slen)
            graph_map[seq] = gr
            st = gr["stats"]
            for k in ("total_blocks", "total_cuts", "cuts_with_candidates", "eligible_components_le8", "skipped_components_gt8", "skipped_vertices_gt8"):
                agg_stats[k] += st[k]
            for ck in ("2", "3", "4"):
                agg_stats["cycles_by_k"][ck] += st["cycles_by_k"][ck]
            agg_stats["unique_participating_nodes"] += len(gr["participating_nodes"])

            # Pre-index frame -> list of (row_idx, box_xywh) to record other_boxes_xywh efficiently
            by_fr_rows: dict[int, list[int]] = {}
            for r_i, fr in enumerate(mk["frames"]):
                by_fr_rows.setdefault(int(fr), []).append(r_i)

            # Collect unique crop rows ordered deterministically by (manifest_pos, frame, mk3_id)
            seq_rows = []
            for (_b_idx, mid), nd in gr["participating_nodes"].items():
                for r_i, fr, box_xywh, s0_tid in zip(nd["sample_row_indices"], nd["sample_frames"], nd["sample_boxes_xywh"], nd["sample_s0_tids"]):
                    other_boxes = [mk["boxes_xywh"][oj].tolist() for oj in by_fr_rows[fr] if oj != r_i]
                    seq_rows.append((man_pos, seq, int(fr), int(mid), int(nd["block_idx"]), int(r_i), int(s0_tid), box_xywh, other_boxes))
            seq_rows.sort(key=lambda t: (t[0], t[2], t[3]))
            for tup in seq_rows:
                req_out.append(
                    {
                        "manifest_pos": tup[0],
                        "seq": tup[1],
                        "frame": tup[2],
                        "mk3_id": tup[3],
                        "block_idx": tup[4],
                        "row_idx": tup[5],
                        "s0_tid": tup[6],
                        "box_xywh": tup[7],
                        "other_boxes_xywh": tup[8],
                    }
                )
            agg_stats["unique_crop_rows"] += len(seq_rows)
        return agg_stats

    train32_graph_stats = _collect_crop_manifest(train32, train32_mk3, train32_graphs, train32_crop_reqs)
    dev8_graph_stats = _collect_crop_manifest(dev8, dev8_mk3, dev8_graphs, dev8_crop_reqs)

    # 4. Run ALL Stage A unit/contract/graph tests
    solver_tests = run_solver_unit_tests()
    render_tests = run_rendering_and_feature_unit_tests()
    graph_tests = _run_graph_and_propagation_unit_tests(dev8_mk3[dev8[0]], dev8_graphs[dev8[0]])

    # Freeze blind graphs & crop manifests BEFORE loading ANY train32 GT!
    write_json(st_a / "train32_graph_stats.json", train32_graph_stats)
    write_json(st_a / "dev8_graph_stats.json", dev8_graph_stats)
    write_json(st_a / "train32_crop_requests.json", train32_crop_reqs)
    write_json(st_a / "dev8_crop_requests.json", dev8_crop_reqs)
    # Persist full candidate graph structures cleanly for C/D reuse
    torch.save({"train32_graphs": train32_graphs, "dev8_graphs": dev8_graphs}, st_a / "candidate_graphs.pt")
    torch.save({"train32_mk3": train32_mk3}, st_a / "train32_mk3.pt")

    lock_doc = {
        "at": now(),
        "run_id": ID,
        "protocol_sha256": sha256_file(PROTOCOL),
        "task_sha256": sha256_file(TASK_DOC),
        "dino_repo_info": {"exists": DINO_REPO.exists(), "params_count": n_dino_params, "weight_sha256": sha256_file(DINO_WEIGHT)},
        "trackeval_repo": _git_repo_info(TRACKEVAL_ROOT.parent, st_a / "motip_dirty.diff"),
        "mot_repo": _git_repo_info(ROOT, st_a / "mot_dirty.diff"),
        "env": env_metadata(),
        "clamped_alpha": alpha,
        "dev8_mk3_byte_parity": dev8_verify["per_sequence"],
        "frame_index": frame_index,
        "blind_graph_locks": {
            "train32_crop_requests_sha256": sha256_file(st_a / "train32_crop_requests.json"),
            "dev8_crop_requests_sha256": sha256_file(st_a / "dev8_crop_requests.json"),
            "candidate_graphs_sha256": sha256_file(st_a / "candidate_graphs.pt"),
        },
        "source_hashes": {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s43_*.py"))},
    }
    write_json(st_a / "stage_a_lock.json", lock_doc)

    # 5. Isolated train32 GT export & BASE vs WITNESS evaluation on train32 (ZERO dev8 GT!)
    train_gt_npz = st_a / "train32_gt.npz"
    att_gt = run_subproc(
        "stage_a_export_train32_gt",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "export-gt",
            "--seqs",
            ",".join(train32),
            "--out-npz",
            str(train_gt_npz),
            "--tmp-dir",
            str(st_a / "_tmp_gt_train32"),
        ],
        RUN / "attempts",
    )
    attempts.append(att_gt)
    assert att_gt["returncode"] == 0, f"train32 GT export failed: {att_gt}"

    gt_npz = np.load(train_gt_npz)
    pred_tr_dir = st_a / "train32_predictions"
    witness_chosen_total = 0
    witness_moved_total = 0

    for seq in train32:
        mk = train32_mk3[seq]
        gr = train32_graphs[seq]
        slen = frame_index[seq]["seq_len"]

        # BASE (identity MK3)
        write_relabelled_mk3(mk["raw_lines"], mk["mk3_ids"], pred_tr_dir / "BASE" / f"{seq}.txt")

        # WITNESS: GT matched counts per node -> tick dot product -> solve tau=0 -> propagate
        matched_gt = _match_node_gt_counts(mk, gt_npz[f"{seq}__frames"], gt_npz[f"{seq}__ids"], gt_npz[f"{seq}__boxes"], slen)

        node_gt_vecs: dict[tuple[int, int], Counter[int]] = {}
        node_sizes: dict[tuple[int, int], int] = {}
        for b_idx in range(len(gr["block_by_id"])):
            for mid, rlist in gr["block_by_id"][b_idx].items():
                cnt: Counter[int] = Counter()
                for ri in rlist:
                    gi = int(matched_gt[ri])
                    if gi >= 0:
                        cnt[gi] += 1
                node_gt_vecs[(b_idx, mid)] = cnt
                node_sizes[(b_idx, mid)] = len(rlist)

        chosen_by_cut: dict[int, list[tuple[int, ...]]] = {}
        for cut in gr["cuts"]:
            lb, rb = cut["left_block"], cut["right_block"]
            cut_chosen = []
            for comp in cut["components"]:
                cyc_gains = []
                for cyc in comp["cycles"]:
                    k = len(cyc)
                    g_ticks = 0
                    for i in range(k):
                        u = cyc[i]
                        v_new = cyc[(i + 1) % k]
                        nu = node_gt_vecs[(lb, u)]
                        su = node_sizes[(lb, u)]
                        # New edge: u -> v_new
                        nv_new = node_gt_vecs[(rb, v_new)]
                        sv_new = node_sizes[(rb, v_new)]
                        dot_new = sum(nu[g] * nv_new[g] for g in nu.keys() & nv_new.keys())
                        sc_new = round_even_ticks(float(dot_new) / float(su * sv_new), clamp_cos=True)
                        # Old edge: u -> u
                        nv_old = node_gt_vecs[(rb, u)]
                        sv_old = node_sizes[(rb, u)]
                        dot_old = sum(nu[g] * nv_old[g] for g in nu.keys() & nv_old.keys())
                        sc_old = round_even_ticks(float(dot_old) / float(su * sv_old), clamp_cos=True)
                        g_ticks += sc_new - sc_old
                    cyc_gains.append((cyc, Fraction(g_ticks, 1)))
                sel = solve_component_exact(cyc_gains, tau=Fraction(0, 1))
                cut_chosen.extend(sel)
                witness_chosen_total += len(sel)
                witness_moved_total += sum(len(c) for c in sel)
            chosen_by_cut[cut["cut_idx"]] = sorted(cut_chosen)

        prop_w = propagate_ids_from_cut_cycles(mk, gr, chosen_by_cut)
        write_relabelled_mk3(mk["raw_lines"], prop_w["out_ids"], pred_tr_dir / "WITNESS" / f"{seq}.txt")

    # Separate TrackEval calls for BASE (1+32) and WITNESS (1+32)
    base_tr_json = st_a / "train32_base_scores.json"
    wit_tr_json = st_a / "train32_witness_scores.json"

    att_base = run_subproc(
        "stage_a_score_train32_base",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "score",
            "--tracker-root",
            str(pred_tr_dir),
            "--conditions",
            "BASE",
            "--seqs",
            ",".join(train32),
            "--eval-dir",
            str(st_a / "eval_train32_base"),
            "--out-json",
            str(base_tr_json),
        ],
        RUN / "attempts",
    )
    attempts.append(att_base)
    assert att_base["returncode"] == 0, f"Stage A BASE scoring failed: {att_base}"

    att_wit = run_subproc(
        "stage_a_score_train32_witness",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "score",
            "--tracker-root",
            str(pred_tr_dir),
            "--conditions",
            "WITNESS",
            "--seqs",
            ",".join(train32),
            "--eval-dir",
            str(st_a / "eval_train32_witness"),
            "--out-json",
            str(wit_tr_json),
        ],
        RUN / "attempts",
    )
    attempts.append(att_wit)
    assert att_wit["returncode"] == 0, f"Stage A WITNESS scoring failed: {att_wit}"

    base_sc = read_json(base_tr_json)["scores"]["BASE"]
    wit_sc = read_json(wit_tr_json)["scores"]["WITNESS"]
    b_c = base_sc["COMBINED_SEQ"]
    w_c = wit_sc["COMBINED_SEQ"]

    d_hota = float(w_c["HOTA"]) - float(b_c["HOTA"])
    d_assa = float(w_c["AssA"]) - float(b_c["AssA"])
    strict_wins = sum(
        1 for seq in train32 if float(wit_sc["per_sequence"][seq]["HOTA"]) > float(base_sc["per_sequence"][seq]["HOTA"])
    )
    opp_checks = {
        "WITNESS_minus_BASE_HOTA_ge_2_0": d_hota >= 2.0,
        "WITNESS_minus_BASE_AssA_ge_3_0": d_assa >= 3.0,
        "WITNESS_strict_wins_ge_8_of_32": strict_wins >= 8,
    }
    opp_passed = all(opp_checks.values())

    stage_a_summary = {
        "at": now(),
        "started_at": started_at,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "stage": "A",
        "engineering_passed": True,
        "opportunity_gate_passed": opp_passed,
        "decision": "AUTO_PROCEED_STAGE_B" if opp_passed else "STOP_SUPPORT",
        "passed": opp_passed,
        "solver_tests": solver_tests,
        "render_tests": render_tests,
        "graph_tests": graph_tests,
        "train32_graph_stats": train32_graph_stats,
        "dev8_graph_stats": dev8_graph_stats,
        "witness_actions": {"chosen_cycles": witness_chosen_total, "moved_vertices": witness_moved_total},
        "train32_BASE": b_c,
        "train32_WITNESS": w_c,
        "opportunity_deltas": {"HOTA": d_hota, "AssA": d_assa, "strict_HOTA_wins_of_32": strict_wins},
        "opportunity_checks": opp_checks,
        "base_scores_full": base_sc,
        "witness_scores_full": wit_sc,
        "attempts": attempts,
        "disk_bytes": dir_size_bytes(st_a),
        "max_rss_mib": max_rss_mib(),
    }
    write_json(st_a / "stage_a_summary.json", stage_a_summary)
    return stage_a_summary


if __name__ == "__main__":
    res = run_stage_a()
    print(json.dumps({k: res[k] for k in ("stage", "engineering_passed", "opportunity_gate_passed", "decision", "opportunity_deltas", "opportunity_checks", "elapsed_seconds")}, indent=2))
