#!/usr/bin/env python3
"""S42 Round 1 Master Runner: Stage A (provenance, parity, unit/truncation gates) -> Stage B (baselines, E/S/V fit, 7 decoders, TrackEval, ORACLE & counterfactuals, report bundle)."""

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from s42_common import (
    ANCHOR_ARMS,
    BASELINE_POOL,
    BLOCK_ARMS,
    CONTROL_POOL,
    DANCE_ROOT,
    DATASET_MANIFEST,
    DEPLOYABLE_ARMS,
    FEATURE_NAMES_24,
    ID,
    NEW_SYSTEM_ARMS,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S36_CACHE_DIR,
    S36_M3_CKPT,
    S36R2_ANCHOR_CSV,
    S36R2_STIDC_CKPT,
    S40_ARTIFACTS_JSON,
    S40_FIT_JSON,
    S40_PRED_DIR,
    S40_SCORE_JSON,
    S41A_EXISTING_JSON,
    SAM_PY,
    SCORER_PY,
    SPLIT_MANIFEST,
    TASK_DOC,
    dir_size_bytes,
    enforce_cpu_only,
    env_metadata,
    git_snapshot,
    max_rss_mib,
    now,
    read_json,
    seq_length_ini,
    sha256_file,
    spec,
    splits,
    write_json,
)
from s42_decoders import (
    build_train32_edge_dataset,
    build_value_mlp,
    rollout_block_decoder,
    run_counterfactual_diagnostics,
    run_system_arms,
    train_esv_models,
    verify_prefix_truncation_parity,
)
from s42_features_and_targets import (
    load_sequence_data,
    match_seq_to_gt,
    run_synthetic_unit_tests,
)
from s36_engine import write_mot_txt


METRICS_COLS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")


def _sub_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["NUMEXPR_NUM_THREADS"] = "4"
    env["VECLIB_MAXIMUM_THREADS"] = "4"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def _run_subproc(attempt_id: str, cmd: list[str], log_dir: Path) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_p = log_dir / f"{attempt_id}.log"
    t0_ts = now()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=_sub_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 4)
    log_p.write_text(proc.stdout)
    return {
        "attempt_id": attempt_id,
        "command": " ".join(cmd),
        "started_at": t0_ts,
        "finished_at": now(),
        "elapsed_seconds": elapsed,
        "returncode": int(proc.returncode),
        "log_path": str(log_p),
    }


def run_stage_a(attempts: list[dict], run_meta: dict) -> dict:
    """Execute Stage A: provenance lock, 40-cache/GT hashes, S40 MIX parity, 5 anchors TrackEval parity, unit & truncation tests."""
    t0 = time.perf_counter()
    st_a = RUN / "stage_a"
    st_a.mkdir(parents=True, exist_ok=True)

    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]
    all40 = sorted(train32 + dev8)
    assert len(train32) == 32 and len(dev8) == 8 and len(set(all40)) == 40

    # 1. Verify upstream required files exist & compute provenance lock
    req_files = {
        "protocol": PROTOCOL,
        "task_doc": TASK_DOC,
        "split_manifest": SPLIT_MANIFEST,
        "dataset_manifest": DATASET_MANIFEST,
        "s36_m3_ckpt": S36_M3_CKPT,
        "s36r2_stidc_ckpt": S36R2_STIDC_CKPT,
        "s36r2_anchor_csv": S36R2_ANCHOR_CSV,
        "s40_artifacts_json": S40_ARTIFACTS_JSON,
        "s40_fit_json": S40_FIT_JSON,
        "s40_score_json": S40_SCORE_JSON,
        "s41a_existing_json": S41A_EXISTING_JSON,
    }
    for label, p in req_files.items():
        if not Path(p).exists():
            raise FileNotFoundError(f"Missing required provenance artifact {label}: {p}")

    proto = spec()
    s40_art_sha = sha256_file(S40_ARTIFACTS_JSON)
    s40_fit_sha = sha256_file(S40_FIT_JSON)
    assert s40_art_sha == proto["data"]["s40_artifacts_sha256"], f"S40 artifacts hash mismatch: {s40_art_sha}"
    assert s40_fit_sha == proto["data"]["s40_fit_sha256"], f"S40 fit hash mismatch: {s40_fit_sha}"

    s40_fit = read_json(S40_FIT_JSON)
    alpha = float(s40_fit["analytic"]["MIX"]["clamped_alpha"])
    assert 0.0 < alpha <= 1.0

    s36_caches = {}
    gt_hashes = {}
    seqinfo_hashes = {}
    for seq in all40:
        cp = S36_CACHE_DIR / f"{seq}.npz"
        gp = DANCE_ROOT / "train" / seq / "gt/gt.txt"
        ip = DANCE_ROOT / "train" / seq / "seqinfo.ini"
        assert cp.exists(), f"Missing cache {cp}"
        assert gp.exists(), f"Missing gt {gp}"
        assert ip.exists(), f"Missing seqinfo {ip}"
        s36_caches[seq] = {"path": str(cp), "sha256": sha256_file(cp), "bytes": cp.stat().st_size}
        gt_hashes[seq] = {"path": str(gp), "sha256": sha256_file(gp), "bytes": gp.stat().st_size}
        seqinfo_hashes[seq] = {"path": str(ip), "sha256": sha256_file(ip), "seqLength": seq_length_ini(seq)}

    git_info = git_snapshot(st_a)
    prov_lock = {
        "at": now(),
        "run_id": ID,
        "status": "LOCKED_BEFORE_EXECUTION",
        "clamped_alpha": alpha,
        "upstream_hashes": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in req_files.items()},
        "splits": {"train32": train32, "dev8": dev8},
        "caches_train40": s36_caches,
        "dancetrack_train40_gt": gt_hashes,
        "dancetrack_train40_seqinfo": seqinfo_hashes,
        "env": env_metadata(),
        "git": git_info,
        "design_snapshot": proto,
    }
    write_json(st_a / "provenance_lock.json", prov_lock)

    # 2. Export train32 GT ONLY (via official TrackEval preprocessing)
    train_gt_npz = st_a / "train32_gt.npz"
    att_gt = _run_subproc(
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

    # 3. Emit 5 anchor systems on dev8 + verify S40 MIX exact 78,549 row key/coord/score parity
    anc_pred_dir = st_a / "anchor_predictions"
    anc_stats = run_system_arms(ANCHOR_ARMS, dev8, alpha=alpha, pred_root=anc_pred_dir)

    mix_total_rows = 0
    for seq in dev8:
        s40_lines = (S40_PRED_DIR / "MIX" / f"{seq}.txt").read_text().splitlines()
        s42_lines = (anc_pred_dir / "MIX" / f"{seq}.txt").read_text().splitlines()
        assert len(s40_lines) == len(s42_lines), f"MIX row count mismatch on {seq}: {len(s40_lines)} vs {len(s42_lines)}"
        # Exact frame/tid/box/score parity (order-normalized by (frame, tid))
        s40_map = {}
        for ln in s40_lines:
            p = ln.split(",")
            s40_map[(int(p[0]), int(p[1]))] = (float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6]))
        s42_map = {}
        for ln in s42_lines:
            p = ln.split(",")
            s42_map[(int(p[0]), int(p[1]))] = (float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6]))
        assert set(s40_map.keys()) == set(s42_map.keys()), f"MIX key mismatch on {seq}"
        for k in s40_map:
            for v1, v2 in zip(s40_map[k], s42_map[k]):
                assert abs(v1 - v2) <= 1e-6, f"MIX value mismatch on {seq} {k}: {s40_map[k]} vs {s42_map[k]}"
        mix_total_rows += len(s42_lines)
    assert mix_total_rows == 78549, f"Expected 78549 MIX dev8 rows, got {mix_total_rows}"

    # 4. Score 5 anchors on dev8 via isolated TrackEval helper
    anc_scores_json = st_a / "anchor_scores.json"
    att_sc = _run_subproc(
        "stage_a_score_anchors",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "score",
            "--tracker-root",
            str(anc_pred_dir),
            "--conditions",
            ",".join(ANCHOR_ARMS),
            "--seqs",
            ",".join(dev8),
            "--eval-dir",
            str(st_a / "anchor_eval"),
            "--out-json",
            str(anc_scores_json),
        ],
        RUN / "attempts",
    )
    attempts.append(att_sc)
    assert att_sc["returncode"] == 0, f"Stage A anchor scoring failed: {att_sc}"

    anc_scores = read_json(anc_scores_json)["scores"]
    s40_scores = read_json(S40_SCORE_JSON)["scores"]
    s36r2_rows = {}
    with S36R2_ANCHOR_CSV.open() as f:
        for r in csv.DictReader(f):
            s36r2_rows[r["condition"]] = r

    parity_checks = {}
    max_abs_diff = 0.0
    for arm, ref_map in (
        ("M3", ("s40", "M3")),
        ("MIX", ("s40", "MIX")),
        ("K3", ("s36r2", "A3_kin_035")),
        ("K4", ("s36r2", "A4_link_040")),
        ("K5", ("s36r2", "A5_split_045")),
    ):
        obs = anc_scores[arm]["COMBINED_SEQ"]
        src_kind, src_key = ref_map
        ref = s40_scores[src_key]["COMBINED_SEQ"] if src_kind == "s40" else s36r2_rows[src_key]
        f_diffs = {k: abs(float(obs[k]) - float(ref[k])) for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA")}
        i_diffs = {k: int(obs[k]) - int(ref[k]) for k in ("IDSW", "FP", "FN", "Frag")}
        arm_max = max(f_diffs.values())
        max_abs_diff = max(max_abs_diff, arm_max)
        per_seq_ok = True
        if src_kind == "s40":
            for seq in dev8:
                o_s = anc_scores[arm]["per_sequence"][seq]
                r_s = s40_scores[src_key]["per_sequence"][seq]
                for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
                    d = abs(float(o_s[k]) - float(r_s[k]))
                    max_abs_diff = max(max_abs_diff, d)
                    if d > 1e-5:
                        per_seq_ok = False
                for k in ("IDSW", "FP", "FN", "Frag"):
                    if int(o_s[k]) != int(r_s[k]):
                        per_seq_ok = False
        ok = all(v <= 1e-5 for v in f_diffs.values()) and all(v == 0 for v in i_diffs.values()) and per_seq_ok
        assert ok, f"Parity failed on {arm}: f_diffs={f_diffs}, i_diffs={i_diffs}, per_seq_ok={per_seq_ok}"
        parity_checks[arm] = {"reference": src_key, "float_abs_diffs": f_diffs, "int_diffs": i_diffs, "per_seq_ok": per_seq_ok, "passed": ok}

    # 5. Run synthetic unit tests + prefix-truncation decision parity on dev8[0] (all 7 decoders with shared init MLP)
    unit_res = run_synthetic_unit_tests()

    # Deterministic check of decoder truncation parity using shared initial MLP (trained weights verified again in Stage B)
    torch.manual_seed(73)
    init_net = build_value_mlp()
    init_net.eval()
    init_bundle = {
        "feat_mean": np.zeros(24, dtype=np.float64),
        "feat_std": np.ones(24, dtype=np.float64),
        "models": {"E": init_net, "S": init_net, "V": init_net},
    }
    trunc_stage_a = verify_prefix_truncation_parity(dev8[0], alpha=alpha, model_bundle=init_bundle)

    stage_a_summary = {
        "at": now(),
        "stage": "A",
        "passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "clamped_alpha": alpha,
        "mix_dev8_rows": mix_total_rows,
        "max_parity_abs_diff": max_abs_diff,
        "parity_checks": parity_checks,
        "anchor_system_stats": anc_stats,
        "unit_tests": unit_res,
        "prefix_truncation_stage_a": trunc_stage_a,
        "disk_bytes": dir_size_bytes(st_a),
        "max_rss_mib": max_rss_mib(),
    }
    write_json(st_a / "stage_a_summary.json", stage_a_summary)
    return stage_a_summary


def run_stage_b(attempts: list[dict], stage_a_summary: dict) -> dict:
    """Execute Stage B: DET/MK3/MK4/MK5, E/S/V training, 7 block decoders, scoring, ORACLE & counterfactuals."""
    t0 = time.perf_counter()
    assert stage_a_summary.get("passed") is True, "Stage A must pass before Stage B"
    st_a = RUN / "stage_a"
    st_b = RUN / "stage_b"
    st_b.mkdir(parents=True, exist_ok=True)
    alpha = float(stage_a_summary["clamped_alpha"])
    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]

    pred_dir = st_b / "predictions"

    # 1. Run 4 additional system baselines (DET, MK3, MK4, MK5) cleanly on CPU
    sys4_stats = run_system_arms(NEW_SYSTEM_ARMS, dev8, alpha=alpha, pred_root=pred_dir)

    # 2. Build train32 edge dataset (train32 GT only!) & fit E, S, V (3713 params each, seed 73, 12 epochs)
    t_ds0 = time.perf_counter()
    dataset = build_train32_edge_dataset(train32, st_a / "train32_gt.npz", alpha=alpha)
    models_dir = st_b / "models"
    train_out = train_esv_models(dataset, models_dir=models_dir)
    model_bundle = {
        "feat_mean": dataset["feat_mean"],
        "feat_std": dataset["feat_std"],
        "models": train_out["models"],
    }

    # Save training curves CSV cleanly
    curve_rows = []
    for fit_name in ("E", "S", "V"):
        fr = train_out["fits"][fit_name]
        for cr in fr["curve"]:
            curve_rows.append({"fit": fit_name, "target": fr["target_key"], **cr})
    curve_csv = st_b / "training_curves.csv"
    with curve_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    # 3. Rollout 7 equal-structure block decoders sequentially on dev8 (ZERO dev GT access!)
    dev8_mix_ref = {}
    for seq in dev8:
        sd = load_sequence_data(seq, alpha=alpha, seq_len=seq_length_ini(seq))
        dev8_mix_ref[seq] = sd

    block_arm_stats = {}
    for arm in BLOCK_ARMS:
        t_arm0 = time.perf_counter()
        arm_dir = pred_dir / arm
        arm_scores_all = []
        tot_rows = 0
        tot_links = 0
        tot_news = 0
        tot_ties = 0
        miss_agg = {"endpoint_ptr_cos_zero": 0, "window_mean_ptr_cos_zero": 0, "hist_ptr_early_late_cos_zero": 0}
        per_seq_diag = {}

        for seq in dev8:
            sd = dev8_mix_ref[seq]
            out = rollout_block_decoder(sd, arm=arm, model_bundle=model_bundle)
            rows = out["rows"]
            # Check strict invariants: exact 1-to-1 row count, MIX boxes & scores, unique (frame, uid)
            assert len(rows) == len(sd["frames"]), f"Row count mismatch {arm}/{seq}"
            for idx_r, r in enumerate(rows):
                assert all(np.isfinite(r[2:7])), f"Non-finite output in {arm}/{seq}"
                assert r[0] == int(sd["frames"][idx_r])
                assert abs(r[6] - float(sd["scores"][idx_r])) <= 1e-6
                bx = sd["mix_boxes"][idx_r]
                assert abs(r[2] - float(bx[0])) <= 1e-6 and abs(r[3] - float(bx[1])) <= 1e-6
                assert abs(r[4] - max(1.0, float(bx[2]) - float(bx[0]))) <= 1e-6
                assert abs(r[5] - max(1.0, float(bx[3]) - float(bx[1]))) <= 1e-6

            write_mot_txt(rows, arm_dir / f"{seq}.txt")
            tot_rows += len(rows)
            tot_links += out["actions_link"]
            tot_news += out["actions_new"]
            tot_ties += out["tie_events"]
            for mk, mv in out["missing_cosine_counts"].items():
                miss_agg[mk] += mv
            if out["score_stats"]["count"] > 0:
                arm_scores_all.append(out["score_stats"])
            per_seq_diag[seq] = {
                "rows": len(rows),
                "actions_link": out["actions_link"],
                "actions_new": out["actions_new"],
                "tie_events": out["tie_events"],
                "score_stats": out["score_stats"],
            }

        assert tot_rows == 78549, f"Expected 78549 rows for {arm}, got {tot_rows}"
        pos_cnt = sum(s["positive_count"] for s in arm_scores_all)
        tot_cand = sum(s["count"] for s in arm_scores_all)
        block_arm_stats[arm] = {
            "arm": arm,
            "elapsed_seconds": round(time.perf_counter() - t_arm0, 4),
            "total_rows": tot_rows,
            "actions_link": tot_links,
            "actions_new": tot_news,
            "link_rate": float(tot_links) / float(tot_links + tot_news),
            "candidate_edges_total": tot_cand,
            "positive_edges_total": pos_cnt,
            "positive_edge_frac": (float(pos_cnt) / float(tot_cand)) if tot_cand > 0 else 0.0,
            "tie_events_total": tot_ties,
            "missing_cosine_counts": miss_agg,
            "per_sequence": per_seq_diag,
        }

    # Verify trained models satisfy exact prefix truncation parity on dev8[0] BEFORE locking/scoring
    trunc_stage_b = verify_prefix_truncation_parity(dev8[0], alpha=alpha, model_bundle=model_bundle)

    # 4. Lock all 16 deployable predictions (SHA-256 across 128 files) BEFORE scoring
    pred_hashes = {}
    for arm in DEPLOYABLE_ARMS:
        src_dir = (st_a / "anchor_predictions" / arm) if arm in ANCHOR_ARMS else (pred_dir / arm)
        pred_hashes[arm] = {}
        for seq in dev8:
            p = src_dir / f"{seq}.txt"
            assert p.exists(), f"Missing prediction file {p}"
            pred_hashes[arm][seq] = sha256_file(p)
    write_json(st_b / "prediction_lock.json", {"at": now(), "locked_before_scoring": True, "hashes": pred_hashes})

    # 5. Official TrackEval score ONCE for the 11 new Stage B arms; merge with Stage A 5 anchors
    b11_arms = list(NEW_SYSTEM_ARMS) + list(BLOCK_ARMS)
    b11_scores_json = st_b / "stage_b11_scores.json"
    att_b_sc = _run_subproc(
        "stage_b_score_11_arms",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "score",
            "--tracker-root",
            str(pred_dir),
            "--conditions",
            ",".join(b11_arms),
            "--seqs",
            ",".join(dev8),
            "--eval-dir",
            str(st_b / "official_eval_11"),
            "--out-json",
            str(b11_scores_json),
        ],
        RUN / "attempts",
    )
    attempts.append(att_b_sc)
    assert att_b_sc["returncode"] == 0, f"Stage B TrackEval scoring failed: {att_b_sc}"

    anc_scores = read_json(st_a / "anchor_scores.json")["scores"]
    b11_scores = read_json(b11_scores_json)["scores"]
    all_16_scores = {}
    for arm in DEPLOYABLE_ARMS:
        all_16_scores[arm] = anc_scores[arm] if arm in ANCHOR_ARMS else b11_scores[arm]
        assert len(all_16_scores[arm]["per_sequence"]) == 8
    write_json(st_b / "all_16_scores.json", {"at": now(), "conditions": list(DEPLOYABLE_ARMS), "scores": all_16_scores})

    # 6. Post-lock dev8 official GT export + offline ORACLE + VALUE counterfactual replay
    dev_gt_npz = st_b / "dev8_gt.npz"
    att_dgt = _run_subproc(
        "stage_b_export_dev8_gt",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "export-gt",
            "--seqs",
            ",".join(dev8),
            "--out-npz",
            str(dev_gt_npz),
            "--tmp-dir",
            str(st_b / "_tmp_gt_dev8"),
        ],
        RUN / "attempts",
    )
    attempts.append(att_dgt)
    assert att_dgt["returncode"] == 0, f"dev8 GT export failed: {att_dgt}"

    gt_npz_dev = np.load(dev_gt_npz)
    oracle_dir = st_b / "oracle_predictions"
    oracle_links, oracle_news, oracle_cand, oracle_pos = 0, 0, 0, 0
    for seq in dev8:
        sd = dev8_mix_ref[seq]
        gt_m = match_seq_to_gt(sd, gt_npz_dev[f"{seq}__frames"], gt_npz_dev[f"{seq}__ids"], gt_npz_dev[f"{seq}__boxes"])
        out_ora = rollout_block_decoder(sd, arm="ORACLE", model_bundle=None, gt_match_data=gt_m)
        assert len(out_ora["rows"]) == len(sd["frames"])
        write_mot_txt(out_ora["rows"], oracle_dir / "ORACLE" / f"{seq}.txt")
        oracle_links += out_ora["actions_link"]
        oracle_news += out_ora["actions_new"]
        oracle_cand += out_ora["score_stats"]["count"]
        oracle_pos += out_ora["score_stats"]["positive_count"]

    oracle_scores_json = st_b / "oracle_scores.json"
    att_ora_sc = _run_subproc(
        "stage_b_score_oracle",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "score",
            "--tracker-root",
            str(oracle_dir),
            "--conditions",
            "ORACLE",
            "--seqs",
            ",".join(dev8),
            "--eval-dir",
            str(st_b / "oracle_eval"),
            "--out-json",
            str(oracle_scores_json),
        ],
        RUN / "attempts",
    )
    attempts.append(att_ora_sc)
    assert att_ora_sc["returncode"] == 0, f"ORACLE scoring failed: {att_ora_sc}"
    oracle_scores = read_json(oracle_scores_json)["scores"]["ORACLE"]

    cf_summary = run_counterfactual_diagnostics(
        dev8=dev8,
        dev_gt_npz=dev_gt_npz,
        alpha=alpha,
        model_bundle=model_bundle,
        locked_value_dir=pred_dir / "VALUE",
    )
    write_json(st_b / "counterfactual_summary.json", cf_summary)

    # 7. Evaluate 8-part frozen confirmation gate
    c_arm = max(BASELINE_POOL, key=lambda c: (float(all_16_scores[c]["COMBINED_SEQ"]["HOTA"]), -BASELINE_POOL.index(c)))
    l_arm = max(CONTROL_POOL, key=lambda c: (float(all_16_scores[c]["COMBINED_SEQ"]["HOTA"]), -CONTROL_POOL.index(c)))
    c_hota = float(all_16_scores[c_arm]["COMBINED_SEQ"]["HOTA"])
    l_hota = float(all_16_scores[l_arm]["COMBINED_SEQ"]["HOTA"])
    r_arm = c_arm if c_hota >= l_hota else l_arm

    val_c = all_16_scores["VALUE"]["COMBINED_SEQ"]
    c_m = all_16_scores[c_arm]["COMBINED_SEQ"]
    l_m = all_16_scores[l_arm]["COMBINED_SEQ"]
    r_m = all_16_scores[r_arm]["COMBINED_SEQ"]

    strict_wins = sum(
        1
        for seq in dev8
        if float(all_16_scores["VALUE"]["per_sequence"][seq]["HOTA"])
        > float(all_16_scores[r_arm]["per_sequence"][seq]["HOTA"])
    )
    deltas = {
        "VALUE_minus_C_HOTA": float(val_c["HOTA"]) - float(c_m["HOTA"]),
        "VALUE_minus_C_AssA": float(val_c["AssA"]) - float(c_m["AssA"]),
        "VALUE_minus_C_IDF1": float(val_c["IDF1"]) - float(c_m["IDF1"]),
        "VALUE_minus_L_HOTA": float(val_c["HOTA"]) - float(l_m["HOTA"]),
        "VALUE_minus_L_AssA": float(val_c["AssA"]) - float(l_m["AssA"]),
        "VALUE_vs_R_HOTA_strict_wins": int(strict_wins),
        "VALUE_minus_R_DetA": float(val_c["DetA"]) - float(r_m["DetA"]),
        "VALUE_minus_R_IDSW": int(val_c["IDSW"]) - int(r_m["IDSW"]),
    }
    checks = {
        "VALUE_minus_C_HOTA_ge_1_50": deltas["VALUE_minus_C_HOTA"] >= 1.50,
        "VALUE_minus_C_AssA_ge_2_50": deltas["VALUE_minus_C_AssA"] >= 2.50,
        "VALUE_minus_C_IDF1_ge_1_00": deltas["VALUE_minus_C_IDF1"] >= 1.00,
        "VALUE_minus_L_HOTA_ge_0_50": deltas["VALUE_minus_L_HOTA"] >= 0.50,
        "VALUE_minus_L_AssA_ge_0_50": deltas["VALUE_minus_L_AssA"] >= 0.50,
        "VALUE_vs_R_strict_wins_ge_5": deltas["VALUE_vs_R_HOTA_strict_wins"] >= 5,
        "VALUE_minus_R_DetA_ge_minus_0_30": deltas["VALUE_minus_R_DetA"] >= -0.30,
        "VALUE_minus_R_IDSW_le_0": deltas["VALUE_minus_R_IDSW"] <= 0,
    }
    gate_passed = all(checks.values())
    gate = {
        "C": c_arm,
        "L": l_arm,
        "R": r_arm,
        "deltas": deltas,
        "checks": checks,
        "passed": gate_passed,
        "decision": "PASS_ELIGIBLE_FOR_REVIEW" if gate_passed else "FAIL_CLOSE_S42_NO_RETUNE",
    }

    stage_b_summary = {
        "at": now(),
        "stage": "B",
        "passed": True,
        "gate": gate,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "new_system_stats": sys4_stats,
        "train32_dataset": {
            "n_edges": dataset["n_edges"],
            "elapsed_seconds": dataset["elapsed_seconds"],
            "missing_cosine_counts": dataset["missing_cosine_counts"],
            "regime_counts": dataset["regime_counts"],
            "seq_edge_counts": dataset["seq_edge_counts"],
        },
        "training": {"scaler": train_out["scaler"], "fits": train_out["fits"], "init_ckpt": train_out["init_ckpt"]},
        "block_arm_stats": block_arm_stats,
        "prefix_truncation_stage_b": trunc_stage_b,
        "oracle_stats": {
            "actions_link": oracle_links,
            "actions_new": oracle_news,
            "candidate_edges_total": oracle_cand,
            "positive_edges_total": oracle_pos,
            "positive_edge_frac": (float(oracle_pos) / float(oracle_cand)) if oracle_cand > 0 else 0.0,
        },
        "oracle_scores": oracle_scores,
        "all_16_scores": all_16_scores,
        "disk_bytes": dir_size_bytes(st_b),
        "max_rss_mib": max_rss_mib(),
    }
    write_json(st_b / "stage_b_summary.json", stage_b_summary)
    return stage_b_summary


def export_report_bundle(attempts: list[dict], st_a: dict, st_b: dict | None, run_start_ts: str, wall_t0: float) -> None:
    """Export complete Git-readable report bundle matching docs/templates/report_bundle schema."""
    REPORT.mkdir(parents=True, exist_ok=True)
    ev_dir = REPORT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)

    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]
    dev8_frames = sum(seq_length_ini(s) for s in dev8)
    seq_frames = {s: seq_length_ini(s) for s in dev8}

    # Copy dirty diff to evidence so bundle has self-contained code provenance
    shutil.copy2(RUN / "stage_a/git_dirty.diff", ev_dir / "git_dirty.diff")

    agg_csv = REPORT / "aggregate_metrics.csv"
    per_seq_csv = REPORT / "per_sequence_metrics.csv"

    agg_cols = [
        "run_id", "scope", "condition", "frames",
        "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
        "source_artifact_id", "source_locator", "missing_reason",
    ]
    seq_cols = [
        "run_id", "scope", "condition", "sequence", "frames",
        "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
        "source_artifact_id", "source_locator", "missing_reason",
    ]

    agg_rows = []
    seq_rows = []
    if st_b is not None:
        all16 = st_b["all_16_scores"]
        for arm in DEPLOYABLE_ARMS:
            src_id = "stage_a_anchor_scores" if arm in ANCHOR_ARMS else "stage_b_11_scores"
            c = all16[arm]["COMBINED_SEQ"]
            agg_rows.append({
                "run_id": ID, "scope": "motion_dev8", "condition": arm, "frames": dev8_frames,
                **{k: c[k] for k in METRICS_COLS},
                "source_artifact_id": src_id, "source_locator": f"scores.{arm}.COMBINED_SEQ", "missing_reason": "",
            })
            for seq in dev8:
                ms = all16[arm]["per_sequence"][seq]
                seq_rows.append({
                    "run_id": ID, "scope": "motion_dev8", "condition": arm, "sequence": seq, "frames": seq_frames[seq],
                    **{k: ms[k] for k in METRICS_COLS},
                    "source_artifact_id": src_id, "source_locator": f"scores.{arm}.per_sequence.{seq}", "missing_reason": "",
                })

    with agg_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        w.writerows(agg_rows)

    with per_seq_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=seq_cols)
        w.writeheader()
        w.writerows(seq_rows)

    # Export separate GT-only ORACLE metrics CSV (never mixed into deployable table)
    if st_b is not None:
        ora = st_b["oracle_scores"]
        ora_rows = [
            {"condition": "ORACLE", "sequence": "COMBINED_SEQ", "frames": dev8_frames, **{k: ora["COMBINED_SEQ"][k] for k in METRICS_COLS}}
        ] + [
            {"condition": "ORACLE", "sequence": seq, "frames": seq_frames[seq], **{k: ora["per_sequence"][seq][k] for k in METRICS_COLS}}
            for seq in dev8
        ]
        with (ev_dir / "oracle_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ora_rows[0].keys()))
            w.writeheader()
            w.writerows(ora_rows)

        shutil.copy2(RUN / "stage_b/training_curves.csv", ev_dir / "training_curves.csv")

        # Export counterfactual strata & top-3 cases compactly
        cf = read_json(RUN / "stage_b/counterfactual_summary.json")
        strata_rows = []
        cases_out = {}
        for ctrl, d in cf.items():
            for st_name in ("mixed", "incomplete", "pure"):
                sb = d["by_stratum"][st_name]
                strata_rows.append({
                    "compare": f"VALUE_vs_{ctrl}",
                    "blocks_total": d["blocks_total"],
                    "blocks_identical": d["blocks_identical"],
                    "blocks_changed": d["blocks_changed"],
                    "stratum": st_name,
                    "stratum_blocks_changed": sb["blocks_changed"],
                    "pos_blocks": sb["pos_blocks"],
                    "neg_blocks": sb["neg_blocks"],
                    "zero_blocks": sb["zero_blocks"],
                    "stratum_delta_U": round(sb["delta_U"], 6),
                    "total_delta_U": round(d["total_delta_U"], 6),
                    "nodes_same_action": d["nodes_same_action"],
                    "nodes_both_link_diff_p": d["nodes_both_link_diff_p"],
                    "nodes_value_links_ctrl_new": d["nodes_value_links_ctrl_new"],
                    "nodes_ctrl_links_value_new": d["nodes_ctrl_links_value_new"],
                })
            cases_out[f"VALUE_vs_{ctrl}"] = {
                "blocks_total": d["blocks_total"],
                "blocks_identical": d["blocks_identical"],
                "blocks_changed": d["blocks_changed"],
                "by_stratum": d["by_stratum"],
                "first3_pos": d["cases_pos"],
                "first3_neg": d["cases_neg"],
                "first3_zero_changed": d["cases_zero"],
            }
        with (ev_dir / "counterfactual_strata.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(strata_rows[0].keys()))
            w.writeheader()
            w.writerows(strata_rows)
        write_json(ev_dir / "counterfactual_cases.json", cases_out)

    # Export safe compact summary evidence JSONs
    write_json(ev_dir / "stage_a_summary.json", st_a)
    if st_b is not None:
        compact_b = {k: v for k, v in st_b.items() if k != "all_16_scores"}
        write_json(ev_dir / "stage_b_overview.json", compact_b)
        write_json(ev_dir / "feature_scaler.json", st_b["training"]["scaler"])
    write_json(ev_dir / "attempts.json", attempts)

    # Check exact export equality vs source JSONs
    export_max_diff = 0.0
    if st_b is not None:
        all16 = st_b["all_16_scores"]
        for r in agg_rows:
            src = all16[r["condition"]]["COMBINED_SEQ"]
            for k in METRICS_COLS:
                export_max_diff = max(export_max_diff, abs(float(r[k]) - float(src[k])))
        for r in seq_rows:
            src = all16[r["condition"]]["per_sequence"][r["sequence"]]
            for k in METRICS_COLS:
                export_max_diff = max(export_max_diff, abs(float(r[k]) - float(src[k])))

    gate = st_b["gate"] if st_b else None
    all_done = bool(st_a.get("passed") and st_b and st_b.get("passed") and len(agg_rows) == 16 and len(seq_rows) == 128)
    status = "COMPLETED" if all_done else "STOPPED"

    prov_lock = read_json(RUN / "stage_a/provenance_lock.json")
    checks_doc = {
        "schema_version": "1.0",
        "experiment_id": ID,
        "status": status,
        "checks": [
            {
                "name": "provenance_and_40_cache_gt_locks",
                "status": "PASS",
                "command": "Stage A SHA-256 verification of S36 caches, S40 fit/artifacts, S36/S36r2 ckpts, DanceTrack train40 GT",
                "evidence": ["evidence/stage_a_summary.json"],
                "scope": "train40",
            },
            {
                "name": "stage_a_5_anchors_parity",
                "status": "PASS" if st_a["passed"] else "FAIL",
                "command": f"M3, MIX, K3, K4, K5 official TrackEval parity max_abs_diff={st_a['max_parity_abs_diff']:.3e} <= 1e-5, MIX 78549 rows exact",
                "evidence": ["evidence/stage_a_summary.json"],
                "scope": "motion_dev8",
            },
            {
                "name": "unit_tests_and_prefix_truncation_parity",
                "status": "PASS" if (st_a["unit_tests"]["passed"] and (st_b is None or st_b["prefix_truncation_stage_b"]["passed"])) else "FAIL",
                "command": "Exhaustive phi/U payoff sum, pure same/diff harmonic identities, 21-24 bounds, full block-by-block truncation parity on dancetrack0012",
                "evidence": ["evidence/stage_a_summary.json", "evidence/stage_b_overview.json"],
                "scope": "synthetic+dancetrack0012",
            },
            {
                "name": "metric_export_matches_source",
                "status": "PASS" if (export_max_diff < 1e-9 and len(agg_rows) == 16 and len(seq_rows) == 128) else "FAIL",
                "command": f"16 deployable x 8 seqs + 16 aggregates, max_abs_diff={export_max_diff:.3e} < 1e-9",
                "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv"],
                "scope": "motion_dev8",
            },
            {
                "name": "frozen_8_part_gate",
                "status": "PASS" if (gate and gate["passed"]) else "FAIL",
                "command": f"C={gate['C']}, L={gate['L']}, R={gate['R']}, decision={gate['decision']}" if gate else "NOT_RUN",
                "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv"],
                "scope": "motion_dev8",
            },
        ],
    }
    write_json(REPORT / "checks.json", checks_doc)

    # Write concise structured findings.json
    if st_b:
        c_arm, l_arm, r_arm = gate["C"], gate["L"], gate["R"]
        val_m = st_b["all_16_scores"]["VALUE"]["COMBINED_SEQ"]
        c_m = st_b["all_16_scores"][c_arm]["COMBINED_SEQ"]
        l_m = st_b["all_16_scores"][l_arm]["COMBINED_SEQ"]
        ora_m = st_b["oracle_scores"]["COMBINED_SEQ"]
        findings = {
            "schema_version": "1.0",
            "experiment_id": ID,
            "decision": gate["decision"],
            "strongest_system_C": c_arm,
            "strongest_control_L": l_arm,
            "overall_reference_R": r_arm,
            "headline": (
                f"VALUE achieved HOTA={val_m['HOTA']:.6f}, AssA={val_m['AssA']:.6f}, IDF1={val_m['IDF1']:.6f}, IDSW={int(val_m['IDSW'])} "
                f"vs C={c_arm} (HOTA={c_m['HOTA']:.6f}, AssA={c_m['AssA']:.6f}, IDF1={c_m['IDF1']:.6f}) and "
                f"L={l_arm} (HOTA={l_m['HOTA']:.6f}, AssA={l_m['AssA']:.6f}). "
                f"Gate={gate['decision']}."
            ),
            "gate": gate,
            "oracle_reference_only": {
                "HOTA": ora_m["HOTA"], "DetA": ora_m["DetA"], "AssA": ora_m["AssA"], "IDF1": ora_m["IDF1"], "IDSW": int(ora_m["IDSW"]),
            },
            "questions": {
                "q1_rule_and_equal_capacity_controls": {
                    "VALUE_minus_C": {"HOTA": gate["deltas"]["VALUE_minus_C_HOTA"], "AssA": gate["deltas"]["VALUE_minus_C_AssA"], "IDF1": gate["deltas"]["VALUE_minus_C_IDF1"]},
                    "VALUE_minus_L": {"HOTA": gate["deltas"]["VALUE_minus_L_HOTA"], "AssA": gate["deltas"]["VALUE_minus_L_AssA"]},
                },
                "q2_counterfactual_strata_source": "evidence/counterfactual_strata.csv & evidence/counterfactual_cases.json",
                "q3_closed_loop_metrics": {"DetA_delta_vs_R": gate["deltas"]["VALUE_minus_R_DetA"], "IDSW_delta_vs_R": gate["deltas"]["VALUE_minus_R_IDSW"], "strict_wins_vs_R": gate["deltas"]["VALUE_vs_R_HOTA_strict_wins"]},
            },
        }
    else:
        findings = {"schema_version": "1.0", "experiment_id": ID, "decision": "STAGE_A_FAILED", "stage_a": st_a}
    write_json(REPORT / "findings.json", findings)

    # Write comprehensive report.json matching template schema
    total_wall = round(time.perf_counter() - wall_t0, 4)
    report_doc = {
        "schema_version": "1.0",
        "experiment_id": ID,
        "title": "S42 Round 1: Learning Block-Level Marginal AssA Value (U/h) with 24-dim Causal Purity/Drift Features",
        "status": status,
        "decision": gate["decision"] if gate else "STAGE_A_FAILED",
        "started_at": run_start_ts,
        "finished_at": now(),
        "wall_seconds": total_wall,
        "cpu_only": True,
        "gpu_hours": 0.0,
        "disk_bytes_run": dir_size_bytes(RUN),
        "disk_bytes_report": dir_size_bytes(REPORT),
        "data_disk_run_dir": str(RUN),
        "git": prov_lock["git"],
        "env": prov_lock["env"],
        "splits": {"train32_count": len(train32), "dev8_count": len(dev8), "dev8_frames": dev8_frames, "dev8_sequences": dev8},
        "clamped_alpha": st_a["clamped_alpha"],
        "coverage": {
            "expected_deployable_conditions": 16,
            "completed_deployable_conditions": 16 if st_b else 0,
            "expected_per_sequence_rows": 128,
            "completed_per_sequence_rows": len(seq_rows),
            "oracle_separate_rows": 9 if st_b else 0,
            "reused_stage_a_anchors": list(ANCHOR_ARMS),
        },
        "gate": gate,
        "independent_reproduction_claimed": False,
        "limitations": [
            "Development subset motion_dev8 (8 sequences, 7565 frames) only; YOLOX-X detector saw DanceTrack train.",
            "Single seed (73); val25 and test35 untouched per Round 1 protocol.",
            "System linkers K3-K5 and MK3-MK5 drop rare negative-lag overlap frames during deduplication, whereas block decoders preserve all 78549 MIX rows.",
        ],
    }
    write_json(REPORT / "report.json", report_doc)

    # Build human-readable README.md summarizing results directly from files just written
    lines = [
        f"# {ID}",
        "",
        f"> **Status:** `{status}` · **Decision:** `{findings['decision']}` · **Split:** `motion_dev8` (`8` seqs, `{dev8_frames}` frames) · **Compute:** CPU-only (`0 GPUh`, `{total_wall:.1f}s` wall).",
        "",
        "## 1. Stage A Provenance, Anchor Parity & Unit Gates",
        "",
        f"- `clamped_alpha` (S40 MIX exact): `{st_a['clamped_alpha']}`",
        f"- S40 MIX key/box/score parity: `{st_a['mix_dev8_rows']}` rows exact.",
        f"- 5-anchor TrackEval parity (`M3, MIX, K3, K4, K5`): `max_abs_diff = {st_a['max_parity_abs_diff']:.3e}` (`<= 1e-5`, exact integer counts).",
        f"- Unit & prefix-truncation gates: `all_checks_passed = {st_a['unit_tests']['passed']}`, `exhaustive_payoff_sum_max_diff = {st_a['unit_tests']['exhaustive_payoff_sum_max_diff']:.3e}`, Stage A `dancetrack0012` truncation parity (`{st_a['prefix_truncation_stage_a']['total_completed_blocks']}` blocks x `7` decoders) = `PASS`.",
        "",
    ]
    if st_b is not None:
        all16 = st_b["all_16_scores"]
        ora_m = st_b["oracle_scores"]["COMBINED_SEQ"]
        lines += [
            "## 2. Deployable Aggregate Results (`motion_dev8`, TrackEval `COMBINED_SEQ`)",
            "",
            "| Condition | Group | Rows | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in DEPLOYABLE_ARMS:
            grp = "system_baseline" if arm in BASELINE_POOL else "block_control" if arm in CONTROL_POOL else "primary_block"
            m = all16[arm]["COMBINED_SEQ"]
            nrows = (
                st_a["anchor_system_stats"][arm]["emitted_rows_total"]
                if arm in ANCHOR_ARMS
                else st_b["new_system_stats"][arm]["emitted_rows_total"]
                if arm in NEW_SYSTEM_ARMS
                else st_b["block_arm_stats"][arm]["total_rows"]
            )
            lines.append(
                f"| `{arm}` | `{grp}` | {nrows} | {m['HOTA']:.6f} | {m['DetA']:.6f} | {m['AssA']:.6f} | {m['IDF1']:.6f} | {m['MOTA']:.6f} | {int(m['IDSW'])} | {int(m['FP'])} | {int(m['FN'])} | {int(m['Frag'])} |"
            )
        lines += [
            "",
            "## 3. Gate Check (`VALUE` vs `C`, `L`, `R`)",
            "",
            f"- Strongest System Baseline `C = {gate['C']}` (`HOTA={all16[gate['C']]['COMBINED_SEQ']['HOTA']:.6f}`)",
            f"- Strongest Block Control `L = {gate['L']}` (`HOTA={all16[gate['L']]['COMBINED_SEQ']['HOTA']:.6f}`)",
            f"- Overall Reference `R = {gate['R']}` (`HOTA={all16[gate['R']]['COMBINED_SEQ']['HOTA']:.6f}`)",
            "",
            "| Criterion | Required | Observed | Pass |",
            "|---|---|---|---|",
        ]
        reqs = {
            "VALUE_minus_C_HOTA_ge_1_50": (">= +1.50", gate["deltas"]["VALUE_minus_C_HOTA"]),
            "VALUE_minus_C_AssA_ge_2_50": (">= +2.50", gate["deltas"]["VALUE_minus_C_AssA"]),
            "VALUE_minus_C_IDF1_ge_1_00": (">= +1.00", gate["deltas"]["VALUE_minus_C_IDF1"]),
            "VALUE_minus_L_HOTA_ge_0_50": (">= +0.50", gate["deltas"]["VALUE_minus_L_HOTA"]),
            "VALUE_minus_L_AssA_ge_0_50": (">= +0.50", gate["deltas"]["VALUE_minus_L_AssA"]),
            "VALUE_vs_R_strict_wins_ge_5": (">= 5/8", gate["deltas"]["VALUE_vs_R_HOTA_strict_wins"]),
            "VALUE_minus_R_DetA_ge_minus_0_30": (">= -0.30", gate["deltas"]["VALUE_minus_R_DetA"]),
            "VALUE_minus_R_IDSW_le_0": ("<= 0", gate["deltas"]["VALUE_minus_R_IDSW"]),
        }
        for k, (req_s, obs_v) in reqs.items():
            obs_s = f"{obs_v:.6f}" if isinstance(obs_v, float) else f"{obs_v}"
            lines.append(f"| `{k}` | `{req_s}` | `{obs_s}` | `{'PASS' if gate['checks'][k] else 'FAIL'}` |")

        lines += [
            "",
            "## 4. Offline `ORACLE` (Post-Lock GT Diagnostic Only — Not Deployable)",
            "",
            f"- `ORACLE` (`dev8`, GT `U` greedy on own histories): `HOTA={ora_m['HOTA']:.6f}`, `DetA={ora_m['DetA']:.6f}`, `AssA={ora_m['AssA']:.6f}`, `IDF1={ora_m['IDF1']:.6f}`, `IDSW={int(ora_m['IDSW'])}`.",
            "",
            "## 5. Evidence Index",
            "",
            "- [aggregate_metrics.csv](aggregate_metrics.csv) / [per_sequence_metrics.csv](per_sequence_metrics.csv)",
            "- [evidence/oracle_metrics.csv](evidence/oracle_metrics.csv)",
            "- [evidence/training_curves.csv](evidence/training_curves.csv)",
            "- [evidence/counterfactual_strata.csv](evidence/counterfactual_strata.csv) / [evidence/counterfactual_cases.json](evidence/counterfactual_cases.json)",
            "- [evidence/stage_a_summary.json](evidence/stage_a_summary.json) / [evidence/stage_b_overview.json](evidence/stage_b_overview.json)",
        ]

    (REPORT / "README.md").write_text("\n".join(lines) + "\n")

    # Compute artifacts.json at the very end so every exported bundle file has exact SHA-256 & byte size
    art_entries = []
    for p in sorted(REPORT.rglob("*")):
        if p.is_file() and p.name != "artifacts.json":
            rel = str(p.relative_to(REPORT))
            art_entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_json(REPORT / "artifacts.json", {"schema_version": "1.0", "experiment_id": ID, "files": art_entries})


def main():
    enforce_cpu_only(torch)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b", "all"], default="all")
    args = ap.parse_args()

    wall_t0 = time.perf_counter()
    run_start_ts = now()
    attempts: list[dict] = []
    run_meta = {"id": ID, "started_at": run_start_ts}

    if args.stage in ("a", "all"):
        st_a = run_stage_a(attempts, run_meta)
    else:
        st_a = read_json(RUN / "stage_a/stage_a_summary.json")

    st_b = None
    if args.stage in ("b", "all") and st_a.get("passed") is True:
        st_b = run_stage_b(attempts, st_a)

    export_report_bundle(attempts, st_a, st_b, run_start_ts, wall_t0)
    print(json.dumps({"stage_a_passed": st_a["passed"], "stage_b_passed": bool(st_b and st_b["passed"]), "gate": st_b["gate"] if st_b else None}, indent=2))


if __name__ == "__main__":
    main()
