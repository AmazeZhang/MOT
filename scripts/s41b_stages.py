#!/usr/bin/env python3
"""S41-B CPU stages B0 (lock & parity), B1 (unit & witness controls), B2 (TrackEval scoring & 19-alpha parity), B3 (prefix audit)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

from s41b_common import (
    CONDITIONS,
    COND_SPEC,
    DANCE_ROOT,
    MOTIP_ROOT,
    METRICS,
    PAIRS,
    PROTOCOL,
    REF_TRACKEVAL,
    RUN,
    S40_BUNDLE,
    S40_RUN,
    S40_TRACKEVAL,
    S41A_BUNDLE,
    SEQS,
    SPLIT,
    enforce_cpu_only,
    git_info,
    now,
    read_json,
    sha256_bytes,
    sha256_file,
    spec,
    write_json,
)
from s41b_matcher import (
    ALPHAS,
    ALPHA_050_IDX,
    STRICT_GAP_TOL,
    audit_pair_sequence,
    certify_prefix_edges,
    clear_prefix_replay,
    combine_sequences_independent,
    eval_sequence_independent,
    forbid_edge_and_resolve,
    validate_frame_unique_ids,
)


def _trackeval_dataset(tracker_root: Path, eval_dir: Path, conditions: list[str]):
    if str(S40_TRACKEVAL) not in sys.path:
        sys.path.insert(0, str(S40_TRACKEVAL))
    import trackeval

    eval_dir.mkdir(parents=True, exist_ok=True)
    seqmap = eval_dir / "seqmap.txt"
    seqmap.write_text("name\n" + "".join(f"{s}\n" for s in SEQS), encoding="utf-8")

    cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    cfg.update({
        "GT_FOLDER": str(DANCE_ROOT / "train"),
        "TRACKERS_FOLDER": str(tracker_root),
        "TRACKERS_TO_EVAL": conditions,
        "TRACKER_DISPLAY_NAMES": conditions,
        "TRACKER_SUB_FOLDER": "",
        "BENCHMARK": "MOT17",
        "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True,
        "SEQMAP_FILE": str(seqmap),
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
    })
    return trackeval.datasets.MotChallenge2DBox(cfg)


def _remapping_for_seq(dataset, raw_data: dict, cls_name: str = "pedestrian") -> tuple[list[int], list[int]]:
    data = dataset.get_preprocessed_seq_data(raw_data, cls_name)
    distractor_names = ["person_on_vehicle", "static_person", "distractor", "reflection"]
    distractor_classes = [dataset.class_name_to_class_id[x] for x in distractor_names]
    cls_id = dataset.class_name_to_class_id[cls_name]

    unique_gt_ids = []
    unique_tracker_ids = []
    for t in range(raw_data["num_timesteps"]):
        gt_ids = raw_data["gt_ids"][t]
        gt_classes = raw_data["gt_classes"][t]
        gt_zero_marked = raw_data["gt_extras"][t]["zero_marked"]
        tracker_ids = raw_data["tracker_ids"][t]
        similarity_scores = raw_data["similarity_scores"][t]

        if len(tracker_ids) > 0 and len(gt_ids) > 0:
            matching_scores = similarity_scores.copy()
            matching_scores[matching_scores < 0.5 - np.finfo("float").eps] = 0
            match_rows, match_cols = linear_sum_assignment(-matching_scores)
            actually_matched_mask = matching_scores[match_rows, match_cols] > 0 + np.finfo("float").eps
            match_rows = match_rows[actually_matched_mask]
            match_cols = match_cols[actually_matched_mask]
            is_distractor = np.isin(gt_classes[match_rows], distractor_classes)
            to_remove_tracker = match_cols[is_distractor]
        else:
            to_remove_tracker = np.array([], dtype=np.int64)

        kept_trk_ids = np.delete(tracker_ids, to_remove_tracker, axis=0) if len(tracker_ids) > 0 else tracker_ids
        gt_keep = (np.not_equal(gt_zero_marked, 0)) & (np.equal(gt_classes, cls_id))
        kept_gt_ids = gt_ids[gt_keep]
        unique_gt_ids.extend(np.unique(kept_gt_ids).tolist())
        unique_tracker_ids.extend(np.unique(kept_trk_ids).tolist())

    orig_gt_ids = sorted(set(int(x) for x in unique_gt_ids))
    orig_trk_ids = sorted(set(int(x) for x in unique_tracker_ids))
    assert len(orig_gt_ids) == int(data["num_gt_ids"])
    assert len(orig_trk_ids) == int(data["num_tracker_ids"])
    return orig_gt_ids, orig_trk_ids


def stage_b0() -> None:
    t0 = time.perf_counter()
    enforce_cpu_only()
    proto = spec()
    seq_lengths = {str(k): int(v) for k, v in proto["source"]["sequence_lengths"].items()}
    cutoffs = {s: math.floor(seq_lengths[s] / 2) for s in SEQS}

    # 1. Verify S41-A receipt & S40 locks
    s41a_art_sha = sha256_file(S41A_BUNDLE / "artifacts.json")
    s40_art_sha = sha256_file(S40_BUNDLE / "artifacts.json")
    split_sha = sha256_file(SPLIT)
    s40_score_sha = sha256_file(S40_RUN / "score_summary.json")
    s40_fit_sha = sha256_file(S40_RUN / "fit_summary.json")

    assert s41a_art_sha == "3c837d042d90ecbaa6db42eec223d5d622c8d0ae3c3ca726f9c8418c2b287b9c", f"S41-A receipt mismatch: {s41a_art_sha}"
    assert s40_art_sha == proto["source"]["artifacts_sha256"]
    assert split_sha == proto["source"]["split_sha256"]
    assert s40_score_sha == proto["source"]["score_sha256"]
    assert s40_fit_sha == proto["source"]["fit_sha256"]

    fit_s = read_json(S40_RUN / "fit_summary.json")
    src_pred_hashes = {}
    for arm in ("A0", "M3", "MIX"):
        src_pred_hashes[arm] = {}
        for seq in SEQS:
            p = S40_RUN / "predictions" / arm / f"{seq}.txt"
            h = sha256_file(p)
            exp = fit_s["locked_prediction_sha256"][arm][seq]
            assert h == exp, f"Source prediction hash mismatch for {arm}/{seq}: {h} != {exp}"
            src_pred_hashes[arm][seq] = h

    # 2. Resolve evaluator commits & file hashes
    motip_git = git_info(MOTIP_ROOT)
    ref_te_git = git_info(REF_TRACKEVAL)
    eval_hashes = {}
    for label, base in (("s40_runtime_trackeval", S40_TRACKEVAL), ("third_party_ref_trackeval", REF_TRACKEVAL)):
        eval_hashes[label] = {
            rel: {"bytes": (base / "trackeval" / rel).stat().st_size, "sha256": sha256_file(base / "trackeval" / rel)}
            for rel in ("eval.py", "datasets/mot_challenge_2d_box.py", "metrics/hota.py", "metrics/clear.py", "metrics/identity.py")
        }

    # 3. Generate 4 x 8 condition files (MOT cols 3-6 replaced cleanly on suffix lines without re-rounding)
    pred_dir = RUN / "predictions"
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    cond_hashes = {}
    cond_rows = {}
    for cond in CONDITIONS:
        pref_arm = COND_SPEC[cond]["prefix"]
        suff_arm = COND_SPEC[cond]["suffix"]
        cond_hashes[cond] = {}
        cond_rows[cond] = 0
        (pred_dir / cond).mkdir(parents=True, exist_ok=True)
        for seq in SEQS:
            k = cutoffs[seq]
            p_lines = (S40_RUN / "predictions" / pref_arm / f"{seq}.txt").read_text(encoding="utf-8").splitlines()
            s_lines = (S40_RUN / "predictions" / suff_arm / f"{seq}.txt").read_text(encoding="utf-8").splitlines()
            assert len(p_lines) == len(s_lines), f"Line count mismatch {cond}/{seq}"
            out_lines = []
            for p_ln, s_ln in zip(p_lines, s_lines):
                pp = p_ln.split(",")
                sp = s_ln.split(",")
                fr = int(pp[0])
                assert pp[0] == sp[0] and pp[1] == sp[1] and pp[6:] == sp[6:], f"Key/score/tail mismatch in {cond}/{seq} frame {fr}"
                if fr <= k:
                    out_lines.append(p_ln)
                else:
                    merged = pp[:2] + sp[2:6] + pp[6:]
                    out_lines.append(",".join(merged))
            out_path = pred_dir / cond / f"{seq}.txt"
            out_blob = ("\n".join(out_lines) + "\n").encode("utf-8")
            out_path.write_bytes(out_blob)
            cond_hashes[cond][seq] = {"bytes": len(out_blob), "sha256": sha256_bytes(out_blob), "rows": len(out_lines)}
            cond_rows[cond] += len(out_lines)
        assert cond_rows[cond] == int(proto["source"]["rows_per_arm"])

    # 4. Run offline TrackEval preprocessing parity check across all 4 conditions x 8 sequences
    b0_eval_dir = RUN / "b0_preproc_check"
    if b0_eval_dir.exists():
        shutil.rmtree(b0_eval_dir)
    dataset = _trackeval_dataset(pred_dir, b0_eval_dir, list(CONDITIONS))
    preproc_checks = {}
    for seq in SEQS:
        k = cutoffs[seq]
        raw_by_c = {}
        data_by_c = {}
        remaps = {}
        for cond in CONDITIONS:
            raw_by_c[cond] = dataset.get_raw_seq_data(cond, seq)
            data_by_c[cond] = dataset.get_preprocessed_seq_data(raw_by_c[cond], "pedestrian")
            remaps[cond] = _remapping_for_seq(dataset, raw_by_c[cond], "pedestrian")

        # Exact ID remapping and preprocessed IDs/GT/prefix similarity parity
        for cond in CONDITIONS[1:]:
            assert remaps[cond] == remaps["R0"], f"ID remap differed for {cond}/{seq}"
            for t in range(seq_lengths[seq]):
                assert np.array_equal(data_by_c[cond]["gt_ids"][t], data_by_c["R0"]["gt_ids"][t]), f"gt_ids mismatch {cond}/{seq} t={t}"
                assert np.array_equal(data_by_c[cond]["gt_dets"][t], data_by_c["R0"]["gt_dets"][t]), f"gt_dets mismatch {cond}/{seq} t={t}"
                assert np.array_equal(data_by_c[cond]["tracker_ids"][t], data_by_c["R0"]["tracker_ids"][t]), f"tracker_ids mismatch {cond}/{seq} t={t}"
        for base_c, intv_c in (("R0", "X0"), ("R3", "X3")):
            for t in range(k):
                assert np.array_equal(data_by_c[intv_c]["similarity_scores"][t], data_by_c[base_c]["similarity_scores"][t]), (
                    f"Prefix similarity mismatch {base_c} vs {intv_c} on {seq} frame {t+1}"
                )
        preproc_checks[seq] = {
            "T": seq_lengths[seq],
            "k": k,
            "num_gt_ids": int(data_by_c["R0"]["num_gt_ids"]),
            "num_tracker_ids": int(data_by_c["R0"]["num_tracker_ids"]),
            "id_remap_identical_all_4": True,
            "gt_and_tracker_ids_identical_all_frames": True,
            "prefix_similarity_elementwise_equal": True,
        }

    write_json(RUN / "b0_summary.json", {
        "stage": "B0",
        "status": "COMPLETED",
        "passed": True,
        "at": now(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "peak_ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 4),
        "s41a_artifacts_sha256": s41a_art_sha,
        "s40_artifacts_sha256": s40_art_sha,
        "split_sha256": split_sha,
        "source_prediction_sha256_24": src_pred_hashes,
        "evaluator_resolution": {
            "runtime_used_by_s40": str(S40_TRACKEVAL),
            "motip_git": motip_git,
            "ref_trackeval_12c8791b_git": ref_te_git,
            "file_hashes": eval_hashes,
            "note": "S40 used MOTIP/TrackEval (commit ffc0e905) which matches third_party/TrackEval (12c8791b) HOTA algorithm cleanly and uses np.float32 box inputs in MotChallenge2DBox.",
        },
        "cutoffs": cutoffs,
        "rows_per_condition": cond_rows,
        "generated_predictions_32": cond_hashes,
        "preprocessing_parity": preproc_checks,
    })
    print("STAGE B0 COMPLETED: 32 prediction files locked & prefix preprocessing parity verified")


def stage_b1() -> None:
    t0 = time.perf_counter()
    enforce_cpu_only()
    if str(S40_TRACKEVAL) not in sys.path:
        sys.path.insert(0, str(S40_TRACKEVAL))
    import trackeval

    hota_metric = trackeval.metrics.HOTA({"PRINT_CONFIG": False})
    checks = {}

    # 1. Empty frames (empty GT / empty tracker / mixed empty)
    empty_data = {
        "num_timesteps": 2,
        "num_gt_ids": 1,
        "num_tracker_ids": 1,
        "num_gt_dets": 0,
        "num_tracker_dets": 2,
        "gt_ids": [np.array([], dtype=np.int32), np.array([], dtype=np.int32)],
        "tracker_ids": [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)],
        "similarity_scores": [np.zeros((0, 1)), np.zeros((0, 1))],
    }
    te_empty = hota_metric.eval_sequence(empty_data)
    ind_empty = eval_sequence_independent(empty_data)
    assert np.array_equal(te_empty["HOTA_FP"], ind_empty["HOTA_FP"])
    assert np.array_equal(te_empty["HOTA_FN"], ind_empty["HOTA_FN"])
    checks["empty_frame"] = {"passed": True}

    # 2. Exact tie
    tie_mat = np.array([[0.4, 0.4], [0.4, 0.4]], dtype=np.float64)
    rows, cols = linear_sum_assignment(-tie_mat)
    opt_w = float(tie_mat[rows, cols].sum())
    gap_tie, inf_tie = forbid_edge_and_resolve(tie_mat, int(rows[0]), int(cols[0]), opt_w)
    assert (not inf_tie) and abs(gap_tie) <= 1e-12 and (gap_tie <= STRICT_GAP_TOL)
    checks["exact_tie"] = {"passed": True, "gap": gap_tie, "strict_flagged": gap_tie > STRICT_GAP_TOL}

    # 3. Rectangular 2x3 and 3x2
    rect_23 = np.array([[0.9, 0.1, 0.2], [0.3, 0.85, 0.1]], dtype=np.float64)
    r23, c23 = linear_sum_assignment(-rect_23)
    gap_23, inf_23 = forbid_edge_and_resolve(rect_23, int(r23[0]), int(c23[0]), float(rect_23[r23, c23].sum()))
    assert (not inf_23) and gap_23 > 0.5
    rect_32 = rect_23.T.copy()
    r32, c32 = linear_sum_assignment(-rect_32)
    gap_32, inf_32 = forbid_edge_and_resolve(rect_32, int(r32[0]), int(c32[0]), float(rect_32[r32, c32].sum()))
    assert (not inf_32) and gap_32 > 0.5
    checks["rectangular_2x3_3x2"] = {"passed": True, "gap_23": gap_23, "gap_32": gap_32}

    # 4. Duplicate original IDs raise ValueError
    dup_raised = False
    try:
        validate_frame_unique_ids([np.array([1, 1])], [np.array([1])])
    except ValueError:
        dup_raised = True
    assert dup_raised
    checks["duplicate_id_error"] = {"passed": True}

    # 5. Infeasible 1x1 exclusion returns +inf
    one_by_one = np.array([[0.75]], dtype=np.float64)
    gap_11, inf_11 = forbid_edge_and_resolve(one_by_one, 0, 0, 0.75)
    assert inf_11 and math.isinf(gap_11) and gap_11 > 0
    checks["infeasible_1x1_exclusion"] = {"passed": True, "infeasible": inf_11, "gap": "+inf"}

    # 6. Exact 2-frame positive witness from docs/research/s41 & tests/test_s41_evidence.py
    def _witness_data(second_iou_id2: float) -> dict:
        s1 = np.array([[0.75, 0.70]], dtype=np.float64)
        s2 = np.array([[0.70, second_iou_id2]], dtype=np.float64)
        return {
            "num_timesteps": 2,
            "num_gt_ids": 1,
            "num_tracker_ids": 2,
            "num_gt_dets": 2,
            "num_tracker_dets": 4,
            "gt_ids": [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)],
            "tracker_ids": [np.array([0, 1], dtype=np.int32), np.array([0, 1], dtype=np.int32)],
            "gt_dets": [np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([[0.0, 0.0, 1.0, 1.0]])],
            "tracker_dets": [np.array([[0.0, 0.0, 0.75, 1.0], [0.0, 0.0, 0.70, 1.0]]), np.array([[0.0, 0.0, 0.70, 1.0], [0.0, 0.0, second_iou_id2, 1.0]])],
            "similarity_scores": [s1, s2],
        }

    w_before = _witness_data(0.55)
    w_after = _witness_data(0.90)
    ind_b = eval_sequence_independent(w_before)
    ind_a = eval_sequence_independent(w_after)
    te_b = hota_metric.eval_sequence(w_before)
    te_a = hota_metric.eval_sequence(w_after)
    assert np.max(np.abs(ind_b["HOTA"] - te_b["HOTA"])) < 1e-6
    assert np.max(np.abs(ind_a["HOTA"] - te_a["HOTA"])) < 1e-6

    audit_w = audit_pair_sequence("witness_2f", 1, w_before, ind_b, [1], [1, 2], w_after, ind_a)
    row_050 = audit_w["per_alpha"][ALPHA_050_IDX]
    assert row_050["diff_id"] == 1 and row_050["strict_diff_id"] == 1
    assert row_050["ref_prefix_AssA"] == 100.0 and row_050["intv_prefix_AssA"] == 100.0
    checks["positive_witness_2frame"] = {
        "passed": True,
        "before_frame1_col": int(ind_b["frame_assignments"][0]["cols"][0]),
        "after_frame1_col": int(ind_a["frame_assignments"][0]["cols"][0]),
        "strict_diff_id_at_050": row_050["strict_diff_id"],
        "case": audit_w["cases_at_050"]["strict_switch"],
    }

    write_json(RUN / "b1_summary.json", {
        "stage": "B1",
        "status": "COMPLETED",
        "passed": True,
        "at": now(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "peak_ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 4),
        "checks": checks,
    })
    print("STAGE B1 COMPLETED: all 6 unit & positive-witness checks passed")


def stage_b2() -> None:
    t0 = time.perf_counter()
    enforce_cpu_only()
    b0 = read_json(RUN / "b0_summary.json")
    assert b0.get("passed") is True, "B0 must pass before B2"

    if str(MOTIP_ROOT / "TrackEval") not in sys.path:
        sys.path.insert(0, str(MOTIP_ROOT / "TrackEval"))
    import trackeval

    pred_dir = RUN / "predictions"
    eval_dir = RUN / "official_dev8"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    seqmap = eval_dir / "seqmap.txt"
    seqmap.write_text("name\n" + "".join(f"{s}\n" for s in SEQS), encoding="utf-8")

    # Official TrackEval run ONCE per condition across all 4 conditions
    ev_cfg = trackeval.Evaluator.get_default_eval_config()
    ev_cfg.update({
        "USE_PARALLEL": False,
        "PRINT_RESULTS": False,
        "PRINT_ONLY_COMBINED": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True,
        "PLOT_CURVES": False,
        "DISPLAY_LESS_PROGRESS": True,
        "OUTPUT_FOLDER": str(eval_dir / "official"),
    })
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": str(DANCE_ROOT / "train"),
        "TRACKERS_FOLDER": str(pred_dir),
        "OUTPUT_FOLDER": str(eval_dir / "official"),
        "TRACKERS_TO_EVAL": list(CONDITIONS),
        "TRACKER_DISPLAY_NAMES": list(CONDITIONS),
        "TRACKER_SUB_FOLDER": "",
        "OUTPUT_SUB_FOLDER": "",
        "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": "MOT17",
        "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True,
        "SEQMAP_FILE": str(seqmap),
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
    })
    hota_m = trackeval.metrics.HOTA({"PRINT_CONFIG": False})
    clear_m = trackeval.metrics.CLEAR({"PRINT_CONFIG": False})
    id_m = trackeval.metrics.Identity({"PRINT_CONFIG": False})
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    raw_res, messages = trackeval.Evaluator(ev_cfg).evaluate([dataset], [hota_m, clear_m, id_m])

    def _proj(blk: dict) -> dict:
        h, c, i = blk["HOTA"], blk["CLEAR"], blk["Identity"]
        return {
            "HOTA": float(np.mean(h["HOTA"]) * 100.0),
            "DetA": float(np.mean(h["DetA"]) * 100.0),
            "AssA": float(np.mean(h["AssA"]) * 100.0),
            "IDF1": float(i["IDF1"] * 100.0),
            "MOTA": float(c["MOTA"] * 100.0),
            "IDSW": int(c["IDSW"]),
            "FP": int(c["CLR_FP"]),
            "FN": int(c["CLR_FN"]),
            "Frag": int(c["Frag"]),
        }

    official_scores = {}
    for cond in CONDITIONS:
        assert messages["MotChallenge2DBox"][cond] == "Success", f"TrackEval failed: {messages}"
        val = raw_res["MotChallenge2DBox"][cond]
        official_scores[cond] = {
            "COMBINED_SEQ": _proj(val["COMBINED_SEQ"]["pedestrian"]),
            "per_sequence": {s: _proj(val[s]["pedestrian"]) for s in SEQS},
        }

    # 1. Verify R0 == S40 A0 and R3 == S40 M3 across COMBINED_SEQ and all 16 per-seq rows
    s40_score = read_json(S40_RUN / "score_summary.json")
    s40_parity = {}
    max_s40_ratio_diff = 0.0
    max_s40_count_diff = 0
    for cond, s40_arm in (("R0", "A0"), ("R3", "M3")):
        s40_parity[cond] = {"against_s40_arm": s40_arm, "rows": {}}
        for scope_key in ("COMBINED_SEQ", *SEQS):
            obs = official_scores[cond]["COMBINED_SEQ"] if scope_key == "COMBINED_SEQ" else official_scores[cond]["per_sequence"][scope_key]
            exp = s40_score["scores"][s40_arm]["COMBINED_SEQ"] if scope_key == "COMBINED_SEQ" else s40_score["scores"][s40_arm]["per_sequence"][scope_key]
            rdiffs = {k: abs(float(obs[k]) - float(exp[k])) for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA")}
            cdiffs = {k: abs(int(obs[k]) - int(exp[k])) for k in ("IDSW", "FP", "FN", "Frag")}
            max_s40_ratio_diff = max(max_s40_ratio_diff, max(rdiffs.values()))
            max_s40_count_diff = max(max_s40_count_diff, max(cdiffs.values()))
            ok_row = max(rdiffs.values()) <= 1e-5 and max(cdiffs.values()) == 0
            assert ok_row, f"S40 parity failed on {cond}/{scope_key}: rdiffs={rdiffs} cdiffs={cdiffs}"
            s40_parity[cond]["rows"][scope_key] = {"max_ratio_diff": max(rdiffs.values()), "max_count_diff": max(cdiffs.values()), "passed": ok_row}

    # 2. Check 19-threshold parity between TrackEval HOTA and independent matcher across all 4 x 9 x 19 = 684 rows
    threshold_parity_rows = []
    max_tp_fp_fn_diff = 0
    max_th_ratio_diff = 0.0
    all_th_ok = True

    for cond in CONDITIONS:
        seq_ind_res = {}
        for seq in SEQS:
            raw_d = dataset.get_raw_seq_data(cond, seq)
            data = dataset.get_preprocessed_seq_data(raw_d, "pedestrian")
            seq_ind_res[seq] = eval_sequence_independent(data)
        comb_ind = combine_sequences_independent(seq_ind_res)

        for scope in (*SEQS, "COMBINED_SEQ"):
            off_h = raw_res["MotChallenge2DBox"][cond][scope]["pedestrian"]["HOTA"]
            ind_h = comb_ind if scope == "COMBINED_SEQ" else seq_ind_res[scope]
            for a_idx, alpha in enumerate(ALPHAS):
                tp_o, fn_o, fp_o = int(off_h["HOTA_TP"][a_idx]), int(off_h["HOTA_FN"][a_idx]), int(off_h["HOTA_FP"][a_idx])
                tp_i, fn_i, fp_i = int(ind_h["HOTA_TP"][a_idx]), int(ind_h["HOTA_FN"][a_idx]), int(ind_h["HOTA_FP"][a_idx])
                d_tp, d_fn, d_fp = abs(tp_o - tp_i), abs(fn_o - fn_i), abs(fp_o - fp_i)
                max_tp_fp_fn_diff = max(max_tp_fp_fn_diff, d_tp, d_fn, d_fp)

                deta_o, assa_o, hota_o = float(off_h["DetA"][a_idx]) * 100.0, float(off_h["AssA"][a_idx]) * 100.0, float(off_h["HOTA"][a_idx]) * 100.0
                deta_i, assa_i, hota_i = float(ind_h["DetA"][a_idx]) * 100.0, float(ind_h["AssA"][a_idx]) * 100.0, float(ind_h["HOTA"][a_idx]) * 100.0
                d_deta, d_assa, d_hota = abs(deta_o - deta_i), abs(assa_o - assa_i), abs(hota_o - hota_i)
                max_th_ratio_diff = max(max_th_ratio_diff, d_deta, d_assa, d_hota)
                row_ok = (d_tp == 0 and d_fn == 0 and d_fp == 0 and max(d_deta, d_assa, d_hota) <= 1e-5)
                if not row_ok:
                    all_th_ok = False
                threshold_parity_rows.append({
                    "condition": cond,
                    "sequence": scope,
                    "alpha": f"{float(alpha):.2f}",
                    "official_TP": tp_o, "ind_TP": tp_i, "diff_TP": d_tp,
                    "official_FN": fn_o, "ind_FN": fn_i, "diff_FN": d_fn,
                    "official_FP": fp_o, "ind_FP": fp_i, "diff_FP": d_fp,
                    "official_DetA": deta_o, "ind_DetA": deta_i, "diff_DetA": d_deta,
                    "official_AssA": assa_o, "ind_AssA": assa_i, "diff_AssA": d_assa,
                    "official_HOTA": hota_o, "ind_HOTA": hota_i, "diff_HOTA": d_hota,
                    "passed": row_ok,
                })

    assert all_th_ok, f"19-threshold parity failed! max_tp_fp_fn={max_tp_fp_fn_diff}, max_ratio={max_th_ratio_diff}"
    write_json(RUN / "b2_threshold_parity.json", {"rows": threshold_parity_rows})
    write_json(RUN / "b2_summary.json", {
        "stage": "B2",
        "status": "COMPLETED",
        "passed": True,
        "at": now(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "peak_ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 4),
        "official_scores": official_scores,
        "s40_parity": {
            "passed": True,
            "max_ratio_abs_diff": max_s40_ratio_diff,
            "max_count_abs_diff": max_s40_count_diff,
            "details": s40_parity,
        },
        "threshold_parity_684": {
            "row_count": len(threshold_parity_rows),
            "passed": all_th_ok,
            "max_count_diff": max_tp_fp_fn_diff,
            "max_ratio_diff_points": max_th_ratio_diff,
        },
    })
    print(f"STAGE B2 COMPLETED: S40 parity max_diff={max_s40_ratio_diff:.3e}, 684-row parity max_ratio_diff={max_th_ratio_diff:.3e}")


def stage_b3() -> None:
    t0 = time.perf_counter()
    enforce_cpu_only()
    b2 = read_json(RUN / "b2_summary.json")
    assert b2.get("passed") is True, "B2 must pass before B3"

    proto = spec()
    seq_lengths = {str(k): int(v) for k, v in proto["source"]["sequence_lengths"].items()}
    cutoffs = {s: math.floor(seq_lengths[s] / 2) for s in SEQS}

    dataset = _trackeval_dataset(RUN / "predictions", RUN / "b3_preproc_eval", list(CONDITIONS))
    data_cache = {}
    remaps = {}
    full_res = {}
    for cond in CONDITIONS:
        data_cache[cond] = {}
        remaps[cond] = {}
        full_res[cond] = {}
        for seq in SEQS:
            raw_d = dataset.get_raw_seq_data(cond, seq)
            d = dataset.get_preprocessed_seq_data(raw_d, "pedestrian")
            data_cache[cond][seq] = d
            remaps[cond][seq] = _remapping_for_seq(dataset, raw_d, "pedestrian")
            full_res[cond][seq] = eval_sequence_independent(d)

    prefix_pair_rows = []
    certificate_rows = []
    loo_rows = []
    controls_out = {}
    all_cases = []
    pair_gate_summaries = {}
    zero_strata_summary = {}

    for pair_id, ref_c, intv_c in PAIRS:
        pair_seq_audits = {}
        cert_seq_list = []
        cert_maps_by_seq = {}
        neg_ctrl = {
            "identity_copy": {"max_diff_matches_all_alphas": 0, "passed": True},
            "prefix_only": {"max_diff_matches_all_alphas": 0, "passed": True},
            "frozen_global_alignment": {"max_diff_matches_all_alphas": 0, "passed": True},
            "clear_prefix": {"mismatched_gt_frames": 0, "checked_gt_frames": 0, "passed": True},
        }
        chosen_cases = {k: None for k in ("strict_switch", "non_strict_diff_id", "entrant", "exit", "unchanged_same_id")}

        for seq in SEQS:
            k = cutoffs[seq]
            orig_gids, orig_tids = remaps[ref_c][seq]
            d_ref = data_cache[ref_c][seq]
            d_intv = data_cache[intv_c][seq]
            r_ref = full_res[ref_c][seq]
            r_intv = full_res[intv_c][seq]

            # 1. Primary prefix assignment audit across all 19 thresholds
            aud = audit_pair_sequence(pair_id, k, d_ref, r_ref, orig_gids, orig_tids, d_intv, r_intv)
            pair_seq_audits[seq] = aud

            # 2. Certificates at alpha = 0.50
            cert = certify_prefix_edges(pair_id, k, d_ref, r_ref, orig_gids, orig_tids, d_intv, r_intv)
            cert_seq_list.append(cert)
            cert_maps_by_seq[seq] = cert.pop("certified_edge_map")

            # Attach certificate flag & exact source locators to any chosen first case
            for cat, cobj in aud["cases_at_050"].items():
                if chosen_cases[cat] is None and cobj is not None:
                    fr = cobj["frame"]
                    gid = cobj["original_gt_id"]
                    cobj["certified_stable"] = cert_maps_by_seq[seq].get((fr, gid), False) if cobj["ref"]["matched_accepted"] else None
                    cobj["pair"] = pair_id
                    cobj["stratum"] = cat
                    cobj["alpha"] = 0.50
                    cobj["seq_length"] = seq_lengths[seq]
                    cobj["prefix_cutoff_k"] = k
                    cobj["case_id"] = f"s41b_{pair_id}_{cat}_{seq}_f{fr}_gt{gid}"
                    cobj["source_locators"] = [
                        f"predictions/{ref_c}/{seq}.txt#frame={fr}",
                        f"predictions/{intv_c}/{seq}.txt#frame={fr}",
                        f"datasets/dancetrack/train/{seq}/gt/gt.txt#frame={fr},gt_id={gid}",
                    ]
                    cobj["gt_role"] = "offline_hota_prefix_audit_only"
                    chosen_cases[cat] = cobj

            # 3. Four negative controls
            # 3a. identity_copy (ref vs ref)
            aud_id = audit_pair_sequence("ctrl_id", k, d_ref, r_ref, orig_gids, orig_tids, d_ref, r_ref)
            d_id_cnt = max(r["diff_id"] + r["ref_only_matched"] + r["int_only_matched"] for r in aud_id["per_alpha"])
            neg_ctrl["identity_copy"]["max_diff_matches_all_alphas"] = max(neg_ctrl["identity_copy"]["max_diff_matches_all_alphas"], d_id_cnt)
            if d_id_cnt != 0:
                neg_ctrl["identity_copy"]["passed"] = False

            # 3b. prefix_only (0..k-1 only on ref vs intv -> identical byte-for-byte prefix inputs)
            r_ref_pre = eval_sequence_independent(d_ref, frame_end=k)
            r_intv_pre = eval_sequence_independent(d_intv, frame_end=k)
            aud_po = audit_pair_sequence("ctrl_po", k, d_ref, r_ref_pre, orig_gids, orig_tids, d_intv, r_intv_pre)
            d_po_cnt = max(r["diff_id"] + r["ref_only_matched"] + r["int_only_matched"] for r in aud_po["per_alpha"])
            neg_ctrl["prefix_only"]["max_diff_matches_all_alphas"] = max(neg_ctrl["prefix_only"]["max_diff_matches_all_alphas"], d_po_cnt)
            if d_po_cnt != 0:
                neg_ctrl["prefix_only"]["passed"] = False

            # 3c. frozen_global_alignment (intv evaluated with ref's G)
            r_intv_fg = eval_sequence_independent(d_intv, override_G=r_ref["G"])
            aud_fg = audit_pair_sequence("ctrl_fg", k, d_ref, r_ref, orig_gids, orig_tids, d_intv, r_intv_fg)
            d_fg_cnt = max(r["diff_id"] + r["ref_only_matched"] + r["int_only_matched"] for r in aud_fg["per_alpha"])
            neg_ctrl["frozen_global_alignment"]["max_diff_matches_all_alphas"] = max(neg_ctrl["frozen_global_alignment"]["max_diff_matches_all_alphas"], d_fg_cnt)
            if d_fg_cnt != 0:
                neg_ctrl["frozen_global_alignment"]["passed"] = False

            # 3d. clear_prefix replay
            clr_r = clear_prefix_replay(d_ref, k, orig_gids, orig_tids, threshold=0.5)
            clr_i = clear_prefix_replay(d_intv, k, orig_gids, orig_tids, threshold=0.5)
            assert clr_r.keys() == clr_i.keys()
            mm = sum(1 for key in clr_r if clr_r[key] != clr_i[key])
            neg_ctrl["clear_prefix"]["checked_gt_frames"] += len(clr_r)
            neg_ctrl["clear_prefix"]["mismatched_gt_frames"] += mm
            if mm != 0:
                neg_ctrl["clear_prefix"]["passed"] = False

            # Format per-seq prefix_pairs rows & certificate row
            for r_a in aud["per_alpha"]:
                prefix_pair_rows.append({
                    "pair": pair_id, "ref": ref_c, "intv": intv_c,
                    "sequence": seq, "cutoff_k": k, "alpha": f"{r_a['alpha']:.2f}",
                    "gt_frames_prefix": r_a["gt_frames_prefix"],
                    "same_id": r_a["same_id"], "diff_id": r_a["diff_id"],
                    "strict_diff_id": r_a["strict_diff_id"], "ambiguous_diff_id": r_a["ambiguous_diff_id"],
                    "ref_only_matched": r_a["ref_only_matched"], "int_only_matched": r_a["int_only_matched"],
                    "both_unmatched": r_a["both_unmatched"], "both_accepted": r_a["both_accepted"],
                    "rate_per_1000": "" if r_a["rate_per_1000"] is None else r_a["rate_per_1000"],
                    "ref_prefix_AssA": r_a["ref_prefix_AssA"] if r_a["ref_prefix_TP"] > 0 else "",
                    "intv_prefix_AssA": r_a["intv_prefix_AssA"] if r_a["intv_prefix_TP"] > 0 else "",
                    "delta_prefix_AssA": "" if r_a["delta_prefix_AssA"] is None else r_a["delta_prefix_AssA"],
                    "ref_prefix_TP": r_a["ref_prefix_TP"], "intv_prefix_TP": r_a["intv_prefix_TP"],
                })

            certificate_rows.append({
                "pair": pair_id, "ref": ref_c, "intv": intv_c, "sequence": cert["sequence"],
                "ref_accepted_edges": cert["ref_accepted_edges"],
                "certified": cert["certified"], "uncertified": cert["uncertified"],
                "certified_rate": round(cert["certified"] / cert["ref_accepted_edges"], 6) if cert["ref_accepted_edges"] else "",
                "changed_edges": cert["changed_edges"], "switched_edges": cert["switched_edges"],
                "lost_match_edges": cert["lost_match_edges"], "violations": cert["violations"],
                "s1_total": cert["s1_total"], "s1_certified": cert["s1_certified"], "s1_uncertified": cert["s1_uncertified"],
                "s1_changed": cert["s1_changed"], "s1_violations": cert["s1_violations"],
                "s2_total": cert["s2_total"], "s2_certified": cert["s2_certified"], "s2_uncertified": cert["s2_uncertified"],
                "s2_changed": cert["s2_changed"], "s2_violations": cert["s2_violations"],
                "certificate_seconds": cert["certificate_seconds"],
            })

        # Pooled COMBINED_SEQ across all 8 sequences for each of 19 alphas
        for a_idx, alpha_val in enumerate(ALPHAS):
            seq_rows_a = [pair_seq_audits[s]["per_alpha"][a_idx] for s in SEQS]
            gt_tot = sum(r["gt_frames_prefix"] for r in seq_rows_a)
            same_t = sum(r["same_id"] for r in seq_rows_a)
            diff_t = sum(r["diff_id"] for r in seq_rows_a)
            str_t = sum(r["strict_diff_id"] for r in seq_rows_a)
            amb_t = sum(r["ambiguous_diff_id"] for r in seq_rows_a)
            ro_t = sum(r["ref_only_matched"] for r in seq_rows_a)
            io_t = sum(r["int_only_matched"] for r in seq_rows_a)
            bu_t = sum(r["both_unmatched"] for r in seq_rows_a)
            ba_t = same_t + diff_t
            tp_r_t = sum(r["ref_prefix_TP"] for r in seq_rows_a)
            tp_i_t = sum(r["intv_prefix_TP"] for r in seq_rows_a)
            num_r_t = sum(r["ref_prefix_AssA_num"] for r in seq_rows_a)
            num_i_t = sum(r["intv_prefix_AssA_num"] for r in seq_rows_a)
            assa_r_t = (100.0 * num_r_t / tp_r_t) if tp_r_t > 0 else None
            assa_i_t = (100.0 * num_i_t / tp_i_t) if tp_i_t > 0 else None
            prefix_pair_rows.append({
                "pair": pair_id, "ref": ref_c, "intv": intv_c,
                "sequence": "COMBINED_SEQ", "cutoff_k": sum(cutoffs.values()), "alpha": f"{float(alpha_val):.2f}",
                "gt_frames_prefix": gt_tot,
                "same_id": same_t, "diff_id": diff_t,
                "strict_diff_id": str_t, "ambiguous_diff_id": amb_t,
                "ref_only_matched": ro_t, "int_only_matched": io_t,
                "both_unmatched": bu_t, "both_accepted": ba_t,
                "rate_per_1000": (1000.0 * str_t / ba_t) if ba_t > 0 else "",
                "ref_prefix_AssA": "" if assa_r_t is None else assa_r_t,
                "intv_prefix_AssA": "" if assa_i_t is None else assa_i_t,
                "delta_prefix_AssA": "" if (assa_r_t is None or assa_i_t is None) else (assa_i_t - assa_r_t),
                "ref_prefix_TP": tp_r_t, "intv_prefix_TP": tp_i_t,
            })

        # Pooled COMBINED_SEQ certificates row
        c_keys = ("ref_accepted_edges", "certified", "uncertified", "changed_edges", "switched_edges",
                  "lost_match_edges", "violations", "s1_total", "s1_certified", "s1_uncertified", "s1_changed", "s1_violations",
                  "s2_total", "s2_certified", "s2_uncertified", "s2_changed", "s2_violations")
        comb_c = {k_c: sum(x[k_c] for x in cert_seq_list) for k_c in c_keys}
        certificate_rows.append({
            "pair": pair_id, "ref": ref_c, "intv": intv_c, "sequence": "COMBINED_SEQ",
            **comb_c,
            "certified_rate": round(comb_c["certified"] / comb_c["ref_accepted_edges"], 6) if comb_c["ref_accepted_edges"] else "",
            "certificate_seconds": round(sum(x["certificate_seconds"] for x in cert_seq_list), 4),
        })

        # Leave-one-out at alpha = 0.50
        for held_seq in SEQS:
            rem_rows = [pair_seq_audits[s]["per_alpha"][ALPHA_050_IDX] for s in SEQS if s != held_seq]
            str_loo = sum(r["strict_diff_id"] for r in rem_rows)
            ba_loo = sum(r["both_accepted"] for r in rem_rows)
            wins_loo = sum(1 for r in rem_rows if r["both_accepted"] > 0 and r["strict_diff_id"] > 0)
            tp_r_l = sum(r["ref_prefix_TP"] for r in rem_rows)
            tp_i_l = sum(r["intv_prefix_TP"] for r in rem_rows)
            num_r_l = sum(r["ref_prefix_AssA_num"] for r in rem_rows)
            num_i_l = sum(r["intv_prefix_AssA_num"] for r in rem_rows)
            assa_r_l = 100.0 * num_r_l / tp_r_l
            assa_i_l = 100.0 * num_i_l / tp_i_l
            d_assa_l = assa_i_l - assa_r_l
            rate_l = 1000.0 * str_loo / ba_loo
            loo_rows.append({
                "pair": pair_id, "held_out_sequence": held_seq,
                "strict_diff_id": str_loo, "both_accepted": ba_loo, "rate_per_1000": rate_l,
                "seqs_with_strict_change_of_7": wins_loo,
                "ref_prefix_AssA": assa_r_l, "intv_prefix_AssA": assa_i_l,
                "delta_prefix_AssA": d_assa_l, "abs_delta_prefix_AssA": abs(d_assa_l),
            })

        # Pair alpha=0.50 summary
        seq050 = [pair_seq_audits[s]["per_alpha"][ALPHA_050_IDX] for s in SEQS]
        str_all = sum(r["strict_diff_id"] for r in seq050)
        amb_all = sum(r["ambiguous_diff_id"] for r in seq050)
        diff_all = sum(r["diff_id"] for r in seq050)
        ba_all = sum(r["both_accepted"] for r in seq050)
        seqs_with_strict = sum(1 for r in seq050 if r["both_accepted"] > 0 and r["strict_diff_id"] > 0)
        tp_r_all = sum(r["ref_prefix_TP"] for r in seq050)
        tp_i_all = sum(r["intv_prefix_TP"] for r in seq050)
        assa_r_all = 100.0 * sum(r["ref_prefix_AssA_num"] for r in seq050) / tp_r_all
        assa_i_all = 100.0 * sum(r["intv_prefix_AssA_num"] for r in seq050) / tp_i_all
        d_assa_all = assa_i_all - assa_r_all
        rate_all = 1000.0 * str_all / ba_all

        pair_gate_summaries[pair_id] = {
            "strict_diff_id": str_all,
            "ambiguous_diff_id": amb_all,
            "diff_id": diff_all,
            "both_accepted": ba_all,
            "rate_per_1000": rate_all,
            "sequences_with_strict_change": seqs_with_strict,
            "ref_prefix_AssA": assa_r_all,
            "intv_prefix_AssA": assa_i_all,
            "delta_prefix_AssA": d_assa_all,
            "abs_delta_prefix_AssA": abs(d_assa_all),
            "ref_only_matched_exits": sum(r["ref_only_matched"] for r in seq050),
            "int_only_matched_entrants": sum(r["int_only_matched"] for r in seq050),
            "both_unmatched": sum(r["both_unmatched"] for r in seq050),
            "same_id": sum(r["same_id"] for r in seq050),
            "gt_frames_prefix": sum(r["gt_frames_prefix"] for r in seq050),
            "certificates_combined": comb_c,
        }
        controls_out[pair_id] = neg_ctrl
        zero_strata_summary[pair_id] = [cat for cat, obj in chosen_cases.items() if obj is None]
        for cat in ("strict_switch", "non_strict_diff_id", "entrant", "exit", "unchanged_same_id"):
            if chosen_cases[cat] is not None:
                all_cases.append(chosen_cases[cat])

    # Check primary scientific gates (R0_vs_X0 at alpha = 0.50) AND integrity invariants
    r0_sum = pair_gate_summaries["R0_vs_X0"]
    neg_controls_ok = all(v["passed"] for p_nc in controls_out.values() for v in p_nc.values())
    zero_cert_violations = all(int(r["violations"]) == 0 for r in certificate_rows if r["sequence"] == "COMBINED_SEQ")
    integrity_ok = neg_controls_ok and zero_cert_violations

    req = proto["B"]["primary"]["required_all"]
    gate_checks = {
        "min_rate_per_1000_ge_1_0": r0_sum["rate_per_1000"] >= float(req["min_rate_per_1000"]),
        "min_sequences_with_strict_change_ge_4": r0_sum["sequences_with_strict_change"] >= int(req["min_sequences_with_strict_change"]),
        "abs_delta_prefix_AssA_ge_0_10": r0_sum["abs_delta_prefix_AssA"] >= float(req["min_abs_prefix_AssA_points"]),
    }
    sci_pass = all(gate_checks.values())
    if not integrity_ok:
        decision = proto["B"]["missing_or_parity_failure"]
    elif sci_pass:
        decision = proto["B"]["pass"]
    else:
        decision = proto["B"]["fail"]

    write_json(RUN / "b3_tables.json", {
        "prefix_pairs_rows": prefix_pair_rows,
        "certificates_rows": certificate_rows,
        "leave_one_out_rows": loo_rows,
        "cases": all_cases,
    })
    write_json(RUN / "b3_summary.json", {
        "stage": "B3",
        "status": "COMPLETED",
        "passed_integrity": integrity_ok,
        "decision": decision,
        "gate_checks_R0_vs_X0": gate_checks,
        "scientific_gate_passed": sci_pass,
        "pair_summaries_alpha_050": pair_gate_summaries,
        "negative_controls": controls_out,
        "zero_certificate_violations": zero_cert_violations,
        "zero_strata_at_050": zero_strata_summary,
        "at": now(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "peak_ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 4),
    })
    print(f"STAGE B3 COMPLETED: decision={decision}, R0_vs_X0 rate={r0_sum['rate_per_1000']:.4f}/1000, seqs={r0_sum['sequences_with_strict_change']}/8, |dAssA|={r0_sum['abs_delta_prefix_AssA']:.4f}")


def main():
    p = argparse.ArgumentParser(description="S41-B CPU Stages")
    p.add_argument("--stage", required=True, choices=["B0", "B1", "B2", "B3"])
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == "B0":
        stage_b0()
    elif args.stage == "B1":
        stage_b1()
    elif args.stage == "B2":
        stage_b2()
    elif args.stage == "B3":
        stage_b3()


if __name__ == "__main__":
    main()
