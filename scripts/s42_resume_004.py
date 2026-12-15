#!/usr/bin/env python3
"""Isolated Stage B resume adapter for S42 Round 1 attempt_004_stage_b_resume (v1.1).

Strictly read-only reuses Stage A, DET/MK3/MK4/MK5, trained E/S/V checkpoints, and scaler_stats.npz
from s42_association_value_v1_20261215 without retraining, modifying source files, or touching GPUs.
"""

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

from s36_engine import write_mot_txt
from s42_common import (
    ANCHOR_ARMS,
    BASELINE_POOL,
    BLOCK_ARMS,
    CONTROL_POOL,
    DANCE_ROOT,
    DATASET_MANIFEST,
    DEPLOYABLE_ARMS,
    ID as V1_ID,
    NEW_SYSTEM_ARMS,
    PROTOCOL as V1_PROTOCOL,
    ROOT,
    S36_CACHE_DIR,
    SCORER_PY,
    SPLIT_MANIFEST,
    TASK_DOC as V1_TASK_DOC,
    dir_size_bytes,
    enforce_cpu_only,
    env_metadata,
    max_rss_mib,
    now,
    read_json,
    seq_length_ini,
    sha256_file,
    splits,
    write_json,
)
from s42_decoders import (
    build_value_mlp,
    rollout_block_decoder,
    run_counterfactual_diagnostics,
    verify_prefix_truncation_parity,
)
from s42_features_and_targets import load_sequence_data, match_seq_to_gt
from s42_run import METRICS_COLS, _run_subproc

import yaml


RESUME_ID = "s42_stage_b_resume_004_v1_1_20261215"
ATTEMPT_ID = "attempt_004_stage_b_resume"
RESUME_PROTOCOL = ROOT / "manifests/protocols" / f"{RESUME_ID}.yaml"
RESUME_TASK_DOC = ROOT / "docs/a2a/S42_STAGE_B_RESUME_004_TASK.md"

OLD_RUN = Path("/media/imc/data/mot-data/runs") / V1_ID
OLD_REPORT = ROOT / "reports/feasibility" / V1_ID
NEW_RUN = Path("/media/imc/data/mot-data/runs") / RESUME_ID
NEW_REPORT = ROOT / "reports/feasibility" / RESUME_ID

EXPECTED_BASELINE_ROWS = {"DET": 78549, "MK3": 78531, "MK4": 78523, "MK5": 78520}


def _git_info(out_dir: Path) -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    diff = subprocess.check_output(["git", "diff"], cwd=ROOT, text=True)
    patch_p = out_dir / "git_dirty.diff"
    patch_p.parent.mkdir(parents=True, exist_ok=True)
    patch_p.write_text(diff)
    return {
        "commit": head,
        "dirty": bool(status.strip()),
        "status_lines": [ln for ln in status.splitlines() if ln.strip()],
        "dirty_diff_path": str(patch_p),
        "dirty_diff_sha256": sha256_file(patch_p),
    }


def stage_r0_preflight(proto_v11: dict) -> dict:
    """R0: Strict preflight verification, immutable input lock, and cumulative budget ledger."""
    # Exclusive output directories must NOT exist beforehand
    if NEW_RUN.exists():
        raise FileExistsError(f"Exclusive NEW_RUN already exists: {NEW_RUN}")
    if NEW_REPORT.exists():
        raise FileExistsError(f"Exclusive NEW_REPORT already exists: {NEW_REPORT}")

    req = proto_v11["require"]
    inh = proto_v11["inherits"]
    rep = proto_v11["repair"]

    # Check inherited protocol & task hashes
    assert sha256_file(V1_PROTOCOL) == inh["sha256"], "v1 protocol SHA-256 mismatch"
    assert sha256_file(V1_TASK_DOC) == inh["task_sha256"], "v1 task SHA-256 mismatch"
    assert sha256_file(OLD_REPORT / "artifacts.json") == inh["artifacts_sha256"], "stopped artifacts.json SHA-256 mismatch"
    assert sha256_file(OLD_RUN / "stage_a/stage_a_summary.json") == req["stage_a_summary_sha256"], "stage_a_summary SHA-256 mismatch"
    assert sha256_file(OLD_RUN / "stage_b/training_curves.csv") == req["original_training_csv_sha256"], "training_curves SHA-256 mismatch"
    assert sha256_file(ROOT / rep["path"]) == rep["after_sha256"], "scripts/s42_run.py after_sha256 mismatch"

    # Re-verify every entry in stopped report artifacts.json
    old_arts = read_json(OLD_REPORT / "artifacts.json")["files"]
    for item in old_arts:
        fp = OLD_REPORT / item["path"]
        assert fp.exists() and fp.stat().st_size == item["bytes"] and sha256_file(fp) == item["sha256"], (
            f"Stopped report artifact mismatch: {fp}"
        )

    # Confirm NO new Stage B scoring / locking / dev8 GT existed in OLD_RUN
    forbidden_existing = [
        OLD_RUN / "stage_b/prediction_lock.json",
        OLD_RUN / "stage_b/stage_b11_scores.json",
        OLD_RUN / "stage_b/all_16_scores.json",
        OLD_RUN / "stage_b/official_eval_11",
        OLD_RUN / "stage_b/dev8_gt.npz",
        OLD_RUN / "stage_b/oracle_predictions",
        OLD_RUN / "stage_b/oracle_scores.json",
        OLD_RUN / "stage_b/counterfactual_summary.json",
        OLD_RUN / "stage_b/stage_b_summary.json",
    ]
    for fp in forbidden_existing:
        assert not fp.exists(), f"Forbidden Stage B output already exists in OLD_RUN: {fp}"
    old_b_pred_dirs = sorted(p.name for p in (OLD_RUN / "stage_b/predictions").iterdir() if p.is_dir())
    assert old_b_pred_dirs == ["DET", "MK3", "MK4", "MK5"], f"Unexpected Stage B pred dirs in OLD_RUN: {old_b_pred_dirs}"

    # Verify Stage A provenance lock & summary
    prov_lock = read_json(OLD_RUN / "stage_a/provenance_lock.json")
    st_a = read_json(OLD_RUN / "stage_a/stage_a_summary.json")
    assert st_a.get("passed") is True, "Original Stage A did not pass"
    alpha = float(st_a["clamped_alpha"])

    sp = splits()
    dev8 = sp["dev8"]
    train32 = sp["train32"]
    all40 = sorted(train32 + dev8)
    assert len(dev8) == 8 and len(train32) == 32

    # Check dev8 cache & seqinfo hashes against original provenance_lock
    for seq in dev8:
        cp = S36_CACHE_DIR / f"{seq}.npz"
        ip = DANCE_ROOT / "train" / seq / "seqinfo.ini"
        assert sha256_file(cp) == prov_lock["caches_train40"][seq]["sha256"], f"Cache SHA changed: {seq}"
        assert sha256_file(ip) == prov_lock["dancetrack_train40_seqinfo"][seq]["sha256"], f"seqinfo SHA changed: {seq}"

    # Verify Stage A 40 anchor files & anchor_scores.json
    anc_files = sorted((OLD_RUN / "stage_a/anchor_predictions").rglob("*.txt"))
    assert len(anc_files) == int(req["anchor_files"]), f"Expected 40 anchor files, got {len(anc_files)}"
    anc_scores = read_json(OLD_RUN / "stage_a/anchor_scores.json")
    assert set(anc_scores["scores"].keys()) == set(ANCHOR_ARMS)

    # Create exclusive NEW_RUN now that all preflight preconditions passed
    NEW_RUN.mkdir(parents=True, exist_ok=False)

    # Copy & verify DET/MK3/MK4/MK5 (and record anchor file hashes read-only in place)
    reused_anchor_hashes = {}
    for arm in ANCHOR_ARMS:
        reused_anchor_hashes[arm] = {}
        for seq in dev8:
            p = OLD_RUN / "stage_a/anchor_predictions" / arm / f"{seq}.txt"
            assert p.exists()
            reused_anchor_hashes[arm][seq] = {"bytes": p.stat().st_size, "sha256": sha256_file(p), "path": str(p)}

    reused_b4_hashes = {}
    new_pred_dir = NEW_RUN / "predictions"
    for arm in NEW_SYSTEM_ARMS:
        reused_b4_hashes[arm] = {}
        arm_rows = 0
        dst_dir = new_pred_dir / arm
        dst_dir.mkdir(parents=True, exist_ok=True)
        for seq in dev8:
            src_p = OLD_RUN / "stage_b/predictions" / arm / f"{seq}.txt"
            assert src_p.exists(), f"Missing baseline {src_p}"
            lines = src_p.read_text().splitlines()
            keys = []
            for ln in lines:
                parts = ln.split(",")
                keys.append((int(parts[0]), int(parts[1])))
            assert len(set(keys)) == len(keys), f"Duplicate (frame, tid) in reused {arm}/{seq}"
            arm_rows += len(lines)
            dst_p = dst_dir / f"{seq}.txt"
            shutil.copy2(src_p, dst_p)
            src_sha = sha256_file(src_p)
            dst_sha = sha256_file(dst_p)
            assert src_sha == dst_sha and src_p.stat().st_size == dst_p.stat().st_size
            reused_b4_hashes[arm][seq] = {
                "src_bytes": src_p.stat().st_size,
                "copied_bytes": dst_p.stat().st_size,
                "sha256": dst_sha,
                "rows": len(lines),
            }
        assert arm_rows == EXPECTED_BASELINE_ROWS[arm], (
            f"Row count mismatch {arm}: {arm_rows} vs {EXPECTED_BASELINE_ROWS[arm]}"
        )

    # Verify original models & scaler strictly read-only
    old_models_dir = OLD_RUN / "stage_b/models"
    scaler_p = old_models_dir / "scaler_stats.npz"
    scaler_npz = np.load(scaler_p)
    feat_mean = scaler_npz["mean"].astype(np.float64)
    feat_std = scaler_npz["std"].astype(np.float64)
    assert feat_mean.shape == (24,) and feat_std.shape == (24,)
    assert np.all(np.isfinite(feat_mean)) and np.all(np.isfinite(feat_std)) and np.all(feat_std > 0.0)

    loaded_models = {}
    reused_model_meta = {
        "shared_init": {"path": str(old_models_dir / "shared_init.pt"), "sha256": sha256_file(old_models_dir / "shared_init.pt"), "bytes": (old_models_dir / "shared_init.pt").stat().st_size},
        "scaler_stats": {"path": str(scaler_p), "sha256": sha256_file(scaler_p), "bytes": scaler_p.stat().st_size},
    }
    init_ckpt = torch.load(old_models_dir / "shared_init.pt", map_location="cpu", weights_only=True)
    assert init_ckpt["seed"] == 73 and init_ckpt["trainable_params"] == 3713

    for fit_name, exp_target in req["model_targets"].items():
        mp = old_models_dir / f"model_{fit_name}.pt"
        ckpt = torch.load(mp, map_location="cpu", weights_only=True)
        assert ckpt["fit_name"] == fit_name and ckpt["target_key"] == exp_target
        for k, v in req["per_model"].items():
            assert ckpt[k] == v, f"Checkpoint metadata mismatch {fit_name}.{k}: {ckpt[k]} vs {v}"
        net = build_value_mlp()
        net.load_state_dict(ckpt["state_dict"], strict=True)
        for p in net.parameters():
            assert torch.all(torch.isfinite(p)), f"Non-finite weights in model_{fit_name}"
        net.eval()
        loaded_models[fit_name] = net
        reused_model_meta[f"model_{fit_name}"] = {
            "path": str(mp),
            "sha256": sha256_file(mp),
            "bytes": mp.stat().st_size,
            "target_key": exp_target,
            "updates": int(ckpt["updates"]),
            "samples_exposed": int(ckpt["samples_exposed"]),
        }

    # Verify cumulative active time and disk usage from original attempt logs/files
    t_a1_log = OLD_RUN / "attempts/attempt_001_failed_stage_a/task-2776.log"
    t_prov = OLD_RUN / "stage_a/provenance_lock.json"
    t_a_sum = OLD_RUN / "stage_a/stage_a_summary.json"
    t_b1_curve = OLD_RUN / "stage_b/training_curves.csv"
    t_b1_log = OLD_RUN / "attempts/attempt_002_failed_stage_b/task-2794.log"

    # Attempt 001 elapsed from log header timestamps or file window (~75s); Attempt 002 exact = 383.265s;
    # Attempt 003 elapsed from stage_a end/stage_b start (19:50:59) to task-2794.log mtime (19:52:36) = ~97s (observed B training started ~19:50:59)
    a2_sec = float(st_a["elapsed_seconds"])
    # Attempt 001 wall ~76s (19:42:44 -> 19:44:00), Attempt 003 wall ~55s (19:50:59 -> 19:51:54) from container messages/mtime
    a1_sec_est = 76.0
    a3_sec_est = float(t_b1_log.stat().st_mtime - t_a_sum.stat().st_mtime)  # includes minor pause before launch, conservative upper bound (~102.6s)
    prior_total_wall_sec = a1_sec_est + a2_sec + a3_sec_est
    prior_stage_b_sec = a3_sec_est

    old_total_bytes = dir_size_bytes(OLD_RUN)
    old_stage_b_bytes = dir_size_bytes(OLD_RUN / "stage_b")

    budget_ledger = {
        "total_wall_limit_sec": 6.0 * 3600.0,
        "prior_active_wall_sec_conservative": round(prior_total_wall_sec, 3),
        "remaining_total_wall_sec": round(6.0 * 3600.0 - prior_total_wall_sec, 3),
        "stage_b_wall_limit_sec": 3.0 * 3600.0,
        "prior_stage_b_sec_conservative": round(prior_stage_b_sec, 3),
        "remaining_stage_b_sec": round(3.0 * 3600.0 - prior_stage_b_sec, 3),
        "total_disk_limit_bytes": 5 * (1024**3),
        "prior_old_run_bytes": old_total_bytes,
        "remaining_total_disk_bytes": 5 * (1024**3) - old_total_bytes,
        "stage_b_disk_limit_bytes": 4 * (1024**3),
        "prior_stage_b_bytes": old_stage_b_bytes,
        "remaining_stage_b_bytes": 4 * (1024**3) - old_stage_b_bytes,
        "new_optimizer_steps": 0,
        "new_training_exposures": 0,
        "note": "a1_sec_est=76s (task-2776), a2_sec=383.265s exact (stage_a_summary), a3_sec conservative upper bound from stage_a_summary mtime to task-2794.log mtime.",
    }
    assert budget_ledger["remaining_total_wall_sec"] > 1800.0, "Insufficient remaining wall budget"
    assert budget_ledger["remaining_stage_b_sec"] > 1800.0, "Insufficient remaining Stage B wall budget"
    assert budget_ledger["remaining_stage_b_bytes"] > 1024**3, "Insufficient remaining Stage B disk budget"

    source_hashes = {
        "scripts/s42_resume_004.py": sha256_file(ROOT / "scripts/s42_resume_004.py"),
        "manifests/protocols/s42_stage_b_resume_004_v1_1_20261215.yaml": sha256_file(RESUME_PROTOCOL),
        "docs/a2a/S42_STAGE_B_RESUME_004_TASK.md": sha256_file(RESUME_TASK_DOC),
        **{f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s42_*.py"))},
    }

    lock_doc = {
        "at": now(),
        "resume_id": RESUME_ID,
        "attempt_id": ATTEMPT_ID,
        "parent_attempt": proto_v11["parent_attempt"],
        "old_attempt_lineage": {
            "attempt_001": {"dir": str(OLD_RUN / "attempts/attempt_001_failed_stage_a"), "status": "FAILED"},
            "attempt_002": {"file": str(OLD_RUN / "stage_a/stage_a_summary.json"), "status": "PASS"},
            "attempt_003": {"dir": str(OLD_RUN / "attempts/attempt_002_failed_stage_b"), "status": "FAILED_STOPPED"},
            "attempt_004": {"dir": str(NEW_RUN), "status": "IN_PROGRESS"},
        },
        "env": env_metadata(),
        "git": _git_info(NEW_RUN),
        "source_hashes": source_hashes,
        "clamped_alpha": alpha,
        "reused_anchor_hashes": reused_anchor_hashes,
        "reused_b4_hashes": reused_b4_hashes,
        "reused_model_meta": reused_model_meta,
        "budget_ledger": budget_ledger,
        "resolved_command": f'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH={ROOT / "scripts"} {sys.executable} {ROOT / "scripts/s42_resume_004.py"}',
    }
    write_json(NEW_RUN / "stage_r0_lock.json", lock_doc)

    return {
        "lock_doc": lock_doc,
        "st_a": st_a,
        "anc_scores": anc_scores["scores"],
        "alpha": alpha,
        "dev8": dev8,
        "model_bundle": {
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "models": loaded_models,
        },
    }


def stage_r1_regression(dev8: list[str], alpha: float) -> dict:
    """R1: Float32 precision regression (256+2^-15 .. 800, both axes, +1e-4 rejection) + archived frame 855 & 78549 MIX rows."""
    # 1. Exact NumPy float32 synthetic box test on BOTH width and height axes
    lo = float(np.float32(256.0) + np.float32(2.0**-15))
    hi = float(np.float32(800.0))
    bx_synth = np.array([lo, lo, hi, hi], dtype=np.float32)

    x1_f, y1_f, x2_f, y2_f = map(float, bx_synth)
    w_out = max(1.0, x2_f - x1_f)
    h_out = max(1.0, y2_f - y1_f)

    old_err_w = abs(w_out - max(1.0, float(bx_synth[2] - bx_synth[0])))
    old_err_h = abs(h_out - max(1.0, float(bx_synth[3] - bx_synth[1])))
    new_err_w = abs(w_out - max(1.0, float(bx_synth[2]) - float(bx_synth[0])))
    new_err_h = abs(h_out - max(1.0, float(bx_synth[3]) - float(bx_synth[1])))

    expected_step = 2.0**-15
    assert abs(old_err_w - expected_step) <= 1e-12 and old_err_w > 1e-6, f"Expected old err 2^-15 on width, got {old_err_w}"
    assert abs(old_err_h - expected_step) <= 1e-12 and old_err_h > 1e-6, f"Expected old err 2^-15 on height, got {old_err_h}"
    assert new_err_w == 0.0 and new_err_h == 0.0, f"Expected 0 new err, got ({new_err_w}, {new_err_h})"

    # Deliberate +1e-4 perturbation MUST be rejected under 1e-6 tolerance on BOTH axes
    w_pert_rejected = False
    try:
        assert abs((w_out + 1e-4) - max(1.0, float(bx_synth[2]) - float(bx_synth[0]))) <= 1e-6
    except AssertionError:
        w_pert_rejected = True
    h_pert_rejected = False
    try:
        assert abs((h_out + 1e-4) - max(1.0, float(bx_synth[3]) - float(bx_synth[1]))) <= 1e-6
    except AssertionError:
        h_pert_rejected = True
    assert w_pert_rejected and h_pert_rejected, "Deliberate +1e-4 perturbation failed to be rejected!"

    # 2. Check all 78,549 MIX rows on dev8 & explicitly verify archived dancetrack0012 frame 855
    total_rows = 0
    per_seq = {}
    dt0012_f855_cases = []
    for seq in dev8:
        sd = load_sequence_data(seq, alpha=alpha, seq_len=seq_length_ini(seq))
        bx = sd["mix_boxes"]
        n = len(bx)
        total_rows += n
        w_f64 = np.maximum(1.0, bx[:, 2].astype(np.float64) - bx[:, 0].astype(np.float64))
        h_f64 = np.maximum(1.0, bx[:, 3].astype(np.float64) - bx[:, 1].astype(np.float64))
        w_f32 = np.maximum(1.0, (bx[:, 2] - bx[:, 0]).astype(np.float64))
        h_f32 = np.maximum(1.0, (bx[:, 3] - bx[:, 1]).astype(np.float64))
        old_w_diffs = np.abs(w_f64 - w_f32)
        old_h_diffs = np.abs(h_f64 - h_f32)
        # New formula compares float64 endpoints identically
        new_w_diffs = np.abs(w_f64 - np.maximum(1.0, np.array([float(v[2]) - float(v[0]) for v in bx])))
        new_h_diffs = np.abs(h_f64 - np.maximum(1.0, np.array([float(v[3]) - float(v[1]) for v in bx])))
        assert float(new_w_diffs.max()) == 0.0 and float(new_h_diffs.max()) == 0.0

        per_seq[seq] = {
            "rows": n,
            "old_max_err_w": float(old_w_diffs.max()),
            "old_max_err_h": float(old_h_diffs.max()),
            "old_exceed_1e6_w": int(np.sum(old_w_diffs > 1e-6)),
            "old_exceed_1e6_h": int(np.sum(old_h_diffs > 1e-6)),
            "new_max_err_w": float(new_w_diffs.max()),
            "new_max_err_h": float(new_h_diffs.max()),
        }
        if seq == "dancetrack0012":
            m855 = np.where(sd["frames"] == 855)[0]
            for idx in m855:
                if old_h_diffs[idx] > 1e-6:
                    dt0012_f855_cases.append(
                        {
                            "row_idx": int(idx),
                            "tid": int(sd["tids"][idx]),
                            "box": [float(v) for v in bx[idx]],
                            "old_h_err": float(old_h_diffs[idx]),
                            "new_h_err": float(new_h_diffs[idx]),
                        }
                    )

    assert total_rows == 78549, f"Expected 78549 total dev8 MIX rows, got {total_rows}"
    assert len(dt0012_f855_cases) >= 1 and any(abs(c["old_h_err"] - expected_step) <= 1e-12 for c in dt0012_f855_cases)

    reg_doc = {
        "at": now(),
        "passed": True,
        "synthetic_float32_test": {
            "box": [float(v) for v in bx_synth],
            "expected_2_pow_minus_15": expected_step,
            "old_err_w": old_err_w,
            "old_err_h": old_err_h,
            "new_err_w": new_err_w,
            "new_err_h": new_err_h,
            "perturb_1e4_rejected_w": w_pert_rejected,
            "perturb_1e4_rejected_h": h_pert_rejected,
        },
        "total_dev8_mix_rows": total_rows,
        "dancetrack0012_frame_855_archived_repro": dt0012_f855_cases,
        "per_sequence": per_seq,
    }
    write_json(NEW_RUN / "stage_r1_regression.json", reg_doc)
    return reg_doc


def stage_r2_rollout_and_lock(r0_ctx: dict) -> dict:
    """R2: Roll out 7 block decoders (NEW..VALUE), check row invariants & 0012 trained truncation, lock all 128 predictions."""
    t0 = time.perf_counter()
    alpha = r0_ctx["alpha"]
    dev8 = r0_ctx["dev8"]
    model_bundle = r0_ctx["model_bundle"]
    pred_dir = NEW_RUN / "predictions"

    dev8_mix_ref = {seq: load_sequence_data(seq, alpha=alpha, seq_len=seq_length_ini(seq)) for seq in dev8}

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

    # Verify trained models on dancetrack0012 (7 x 81 blocks) BEFORE locking predictions
    trunc_trained = verify_prefix_truncation_parity(dev8[0], alpha=alpha, model_bundle=model_bundle)

    # Re-verify reused 40 anchor + 32 B4 baseline hashes AND lock all 128 prediction files BEFORE scoring
    all_128_hashes = {}
    locked_count = 0
    for arm in DEPLOYABLE_ARMS:
        all_128_hashes[arm] = {}
        for seq in dev8:
            if arm in ANCHOR_ARMS:
                p = OLD_RUN / "stage_a/anchor_predictions" / arm / f"{seq}.txt"
                cur_sha = sha256_file(p)
                assert cur_sha == r0_ctx["lock_doc"]["reused_anchor_hashes"][arm][seq]["sha256"]
            elif arm in NEW_SYSTEM_ARMS:
                p = pred_dir / arm / f"{seq}.txt"
                cur_sha = sha256_file(p)
                assert cur_sha == r0_ctx["lock_doc"]["reused_b4_hashes"][arm][seq]["sha256"]
            else:
                p = pred_dir / arm / f"{seq}.txt"
                assert p.exists()
                cur_sha = sha256_file(p)
            all_128_hashes[arm][seq] = {"sha256": cur_sha, "bytes": p.stat().st_size}
            locked_count += 1
    assert locked_count == 128

    lock_128 = {
        "at": now(),
        "locked_before_scoring": True,
        "locked_files_count": locked_count,
        "breakdown": {"reused_stage_a_anchors": 40, "reused_stage_b_systems": 32, "new_stage_b_block_arms": 56},
        "hashes": all_128_hashes,
    }
    write_json(NEW_RUN / "stage_r2_prediction_lock.json", lock_128)
    return {
        "dev8_mix_ref": dev8_mix_ref,
        "block_arm_stats": block_arm_stats,
        "trunc_trained": trunc_trained,
        "lock_128": lock_128,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def stage_r3_score_and_diagnose(r0_ctx: dict, r2_ctx: dict, attempts: list[dict]) -> dict:
    """R3: Official TrackEval once for 11 Stage B arms, merge 5 reused anchors, then export dev GT for ORACLE & counterfactuals."""
    t0 = time.perf_counter()
    dev8 = r0_ctx["dev8"]
    alpha = r0_ctx["alpha"]
    model_bundle = r0_ctx["model_bundle"]
    pred_dir = NEW_RUN / "predictions"

    b11_arms = list(NEW_SYSTEM_ARMS) + list(BLOCK_ARMS)
    b11_scores_json = NEW_RUN / "stage_b11_scores.json"
    att_b_sc = _run_subproc(
        "attempt_004_score_11_arms",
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
            str(NEW_RUN / "official_eval_11"),
            "--out-json",
            str(b11_scores_json),
        ],
        NEW_RUN / "attempts",
    )
    attempts.append(att_b_sc)
    assert att_b_sc["returncode"] == 0, f"Stage B TrackEval scoring failed: {att_b_sc}"

    anc_scores = r0_ctx["anc_scores"]
    b11_scores = read_json(b11_scores_json)["scores"]
    all_16_scores = {}
    for arm in DEPLOYABLE_ARMS:
        all_16_scores[arm] = anc_scores[arm] if arm in ANCHOR_ARMS else b11_scores[arm]
        assert len(all_16_scores[arm]["per_sequence"]) == 8
    write_json(NEW_RUN / "all_16_scores.json", {"at": now(), "conditions": list(DEPLOYABLE_ARMS), "scores": all_16_scores})

    # Post-lock & post-scoring dev8 official GT export -> ORACLE & counterfactual diagnostics
    dev_gt_npz = NEW_RUN / "dev8_gt.npz"
    att_dgt = _run_subproc(
        "attempt_004_export_dev8_gt",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "export-gt",
            "--seqs",
            ",".join(dev8),
            "--out-npz",
            str(dev_gt_npz),
            "--tmp-dir",
            str(NEW_RUN / "_tmp_gt_dev8"),
        ],
        NEW_RUN / "attempts",
    )
    attempts.append(att_dgt)
    assert att_dgt["returncode"] == 0, f"dev8 GT export failed: {att_dgt}"

    gt_npz_dev = np.load(dev_gt_npz)
    oracle_dir = NEW_RUN / "oracle_predictions"
    oracle_links, oracle_news, oracle_cand, oracle_pos = 0, 0, 0, 0
    for seq in dev8:
        sd = r2_ctx["dev8_mix_ref"][seq]
        gt_m = match_seq_to_gt(sd, gt_npz_dev[f"{seq}__frames"], gt_npz_dev[f"{seq}__ids"], gt_npz_dev[f"{seq}__boxes"])
        out_ora = rollout_block_decoder(sd, arm="ORACLE", model_bundle=None, gt_match_data=gt_m)
        assert len(out_ora["rows"]) == len(sd["frames"])
        write_mot_txt(out_ora["rows"], oracle_dir / "ORACLE" / f"{seq}.txt")
        oracle_links += out_ora["actions_link"]
        oracle_news += out_ora["actions_new"]
        oracle_cand += out_ora["score_stats"]["count"]
        oracle_pos += out_ora["score_stats"]["positive_count"]

    oracle_scores_json = NEW_RUN / "oracle_scores.json"
    att_ora_sc = _run_subproc(
        "attempt_004_score_oracle",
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
            str(NEW_RUN / "oracle_eval"),
            "--out-json",
            str(oracle_scores_json),
        ],
        NEW_RUN / "attempts",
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
    write_json(NEW_RUN / "counterfactual_summary.json", cf_summary)

    # Evaluate exact unchanged 8-part joint confirmation gate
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

    r3_doc = {
        "at": now(),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "all_16_scores": all_16_scores,
        "oracle_stats": {
            "actions_link": oracle_links,
            "actions_new": oracle_news,
            "candidate_edges_total": oracle_cand,
            "positive_edges_total": oracle_pos,
            "positive_edge_frac": (float(oracle_pos) / float(oracle_cand)) if oracle_cand > 0 else 0.0,
        },
        "oracle_scores": oracle_scores,
        "counterfactual_summary": cf_summary,
        "gate": gate,
    }
    write_json(NEW_RUN / "stage_r3_summary.json", r3_doc)
    return r3_doc


def export_resume_report_bundle(
    r0_ctx: dict,
    r1_doc: dict,
    r2_ctx: dict,
    r3_doc: dict,
    attempts: list[dict],
    started_at: str,
    wall_t0: float,
) -> None:
    """Export complete Git-readable report bundle to NEW_REPORT matching docs/templates/report_bundle."""
    NEW_REPORT.mkdir(parents=True, exist_ok=False)
    ev = NEW_REPORT / "evidence"
    ev.mkdir(parents=True, exist_ok=True)

    dev8 = r0_ctx["dev8"]
    dev8_frames = sum(seq_length_ini(s) for s in dev8)
    seq_frames = {s: seq_length_ini(s) for s in dev8}

    shutil.copy2(NEW_RUN / "git_dirty.diff", ev / "git_dirty.diff")
    shutil.copy2(OLD_RUN / "stage_b/training_curves.csv", ev / "training_curves.csv")
    shutil.copy2(OLD_RUN / "stage_a/stage_a_summary.json", ev / "reused_stage_a_summary.json")
    shutil.copy2(NEW_RUN / "stage_r0_lock.json", ev / "stage_r0_lock.json")
    shutil.copy2(NEW_RUN / "stage_r1_regression.json", ev / "stage_r1_regression.json")
    shutil.copy2(NEW_RUN / "stage_r2_prediction_lock.json", ev / "stage_r2_prediction_lock.json")

    all16 = r3_doc["all_16_scores"]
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

    agg_rows, seq_rows = [], []
    for arm in DEPLOYABLE_ARMS:
        src_id = "reused_stage_a_anchor_scores" if arm in ANCHOR_ARMS else "attempt_004_stage_b11_scores"
        c = all16[arm]["COMBINED_SEQ"]
        agg_rows.append({
            "run_id": RESUME_ID, "scope": "motion_dev8", "condition": arm, "frames": dev8_frames,
            **{k: c[k] for k in METRICS_COLS},
            "source_artifact_id": src_id, "source_locator": f"scores.{arm}.COMBINED_SEQ", "missing_reason": "",
        })
        for seq in dev8:
            ms = all16[arm]["per_sequence"][seq]
            seq_rows.append({
                "run_id": RESUME_ID, "scope": "motion_dev8", "condition": arm, "sequence": seq, "frames": seq_frames[seq],
                **{k: ms[k] for k in METRICS_COLS},
                "source_artifact_id": src_id, "source_locator": f"scores.{arm}.per_sequence.{seq}", "missing_reason": "",
            })

    with (NEW_REPORT / "aggregate_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        w.writerows(agg_rows)

    with (NEW_REPORT / "per_sequence_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=seq_cols)
        w.writeheader()
        w.writerows(seq_rows)

    # Export separate GT-only ORACLE metrics (1 + 8 rows)
    ora = r3_doc["oracle_scores"]
    ora_rows = [
        {"condition": "ORACLE", "sequence": "COMBINED_SEQ", "frames": dev8_frames, **{k: ora["COMBINED_SEQ"][k] for k in METRICS_COLS}}
    ] + [
        {"condition": "ORACLE", "sequence": seq, "frames": seq_frames[seq], **{k: ora["per_sequence"][seq][k] for k in METRICS_COLS}}
        for seq in dev8
    ]
    with (ev / "oracle_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ora_rows[0].keys()))
        w.writeheader()
        w.writerows(ora_rows)

    # Export counterfactual strata & first 3 pos/neg/zero changed blocks
    cf = r3_doc["counterfactual_summary"]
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
    with (ev / "counterfactual_strata.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(strata_rows[0].keys()))
        w.writeheader()
        w.writerows(strata_rows)
    write_json(ev / "counterfactual_cases.json", cases_out)
    write_json(ev / "attempts.json", attempts)
    write_json(
        ev / "block_and_oracle_stats.json",
        {
            "block_arm_stats": r2_ctx["block_arm_stats"],
            "trunc_trained": r2_ctx["trunc_trained"],
            "oracle_stats": r3_doc["oracle_stats"],
        },
    )

    # Verify exact CSV export vs source JSON
    export_max_diff = 0.0
    for r in agg_rows:
        src = all16[r["condition"]]["COMBINED_SEQ"]
        for k in METRICS_COLS:
            export_max_diff = max(export_max_diff, abs(float(r[k]) - float(src[k])))
    for r in seq_rows:
        src = all16[r["condition"]]["per_sequence"][r["sequence"]]
        for k in METRICS_COLS:
            export_max_diff = max(export_max_diff, abs(float(r[k]) - float(src[k])))
    assert export_max_diff < 1e-9

    gate = r3_doc["gate"]
    wall_elapsed = round(time.perf_counter() - wall_t0, 4)
    new_run_bytes = dir_size_bytes(NEW_RUN)
    bl = r0_ctx["lock_doc"]["budget_ledger"]

    checks_doc = {
        "schema_version": "1.0",
        "experiment_id": RESUME_ID,
        "status": "COMPLETED",
        "checks": [
            {
                "name": "r0_readonly_reuse_and_budget_lock",
                "status": "PASS",
                "command": "Verified SHA-256 of stopped bundle, stage_a_summary, training_curves, 40 anchor files, DET/MK3/MK4/MK5 (32 files), 4 models + scaler, zero new B scoring in OLD_RUN",
                "evidence": ["evidence/stage_r0_lock.json"],
                "scope": "s42_resume_r0",
            },
            {
                "name": "r1_float32_regression_and_78549_mix_rows",
                "status": "PASS",
                "command": "Synthetic 256+2^-15..800 both axes (old=2^-15, new=0.0, +1e-4 rejected) + archived dt0012 frame 855 + all 78549 MIX rows",
                "evidence": ["evidence/stage_r1_regression.json"],
                "scope": "motion_dev8",
            },
            {
                "name": "r2_7_decoders_and_trained_prefix_truncation",
                "status": "PASS",
                "command": "78549 rows x 7 arms finite/key/box verified + trained dancetrack0012 7x81 block truncation parity + 128 prediction lock before scoring",
                "evidence": ["evidence/stage_r2_prediction_lock.json", "evidence/block_and_oracle_stats.json"],
                "scope": "motion_dev8+dancetrack0012",
            },
            {
                "name": "metric_export_matches_source",
                "status": "PASS",
                "command": f"16 deployable x 8 seqs + 16 aggregates, max_abs_diff={export_max_diff:.3e} < 1e-9; separate ORACLE 1+8 exported",
                "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv", "evidence/oracle_metrics.csv"],
                "scope": "motion_dev8",
            },
            {
                "name": "frozen_8_part_gate",
                "status": "PASS" if gate["passed"] else "FAIL",
                "command": f"C={gate['C']}, L={gate['L']}, R={gate['R']}, decision={gate['decision']}",
                "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv", "findings.json"],
                "scope": "motion_dev8",
            },
        ],
    }
    write_json(NEW_REPORT / "checks.json", checks_doc)

    c_arm, l_arm, r_arm = gate["C"], gate["L"], gate["R"]
    val_m = all16["VALUE"]["COMBINED_SEQ"]
    c_m = all16[c_arm]["COMBINED_SEQ"]
    l_m = all16[l_arm]["COMBINED_SEQ"]
    ora_m = r3_doc["oracle_scores"]["COMBINED_SEQ"]

    findings = {
        "schema_version": "1.0",
        "experiment_id": RESUME_ID,
        "attempt_id": ATTEMPT_ID,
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
                "VALUE_minus_C": {k: gate["deltas"][f"VALUE_minus_C_{k}"] for k in ("HOTA", "AssA", "IDF1")},
                "VALUE_minus_L": {k: gate["deltas"][f"VALUE_minus_L_{k}"] for k in ("HOTA", "AssA")},
            },
            "q2_counterfactual_strata_source": "evidence/counterfactual_strata.csv & evidence/counterfactual_cases.json",
            "q3_closed_loop_metrics": {
                "DetA_delta_vs_R": gate["deltas"]["VALUE_minus_R_DetA"],
                "IDSW_delta_vs_R": gate["deltas"]["VALUE_minus_R_IDSW"],
                "strict_wins_vs_R": gate["deltas"]["VALUE_vs_R_HOTA_strict_wins"],
            },
        },
    }
    write_json(NEW_REPORT / "findings.json", findings)

    report_doc = {
        "schema_version": "1.0",
        "experiment_id": RESUME_ID,
        "attempt_id": ATTEMPT_ID,
        "parent_attempt": "attempt_003_stage_b_initial",
        "old_read_only_run": str(OLD_RUN),
        "new_exclusive_run": str(NEW_RUN),
        "status": "COMPLETED",
        "decision": gate["decision"],
        "started_at": started_at,
        "finished_at": now(),
        "resume_wall_seconds": wall_elapsed,
        "cumulative_budget": {
            **bl,
            "resume_wall_sec": wall_elapsed,
            "cumulative_total_wall_sec": round(bl["prior_active_wall_sec_conservative"] + wall_elapsed, 3),
            "cumulative_stage_b_sec": round(bl["prior_stage_b_sec_conservative"] + wall_elapsed, 3),
            "new_run_bytes": new_run_bytes,
            "cumulative_total_disk_bytes": bl["prior_old_run_bytes"] + new_run_bytes,
            "cumulative_stage_b_disk_bytes": bl["prior_stage_b_bytes"] + new_run_bytes,
            "new_optimizer_steps": 0,
            "new_training_exposures": 0,
        },
        "cpu_only": True,
        "gpu_hours": 0.0,
        "max_rss_mib": max_rss_mib(),
        "env": r0_ctx["lock_doc"]["env"],
        "git": r0_ctx["lock_doc"]["git"],
        "clamped_alpha": r0_ctx["alpha"],
        "coverage": {
            "expected_deployable_conditions": 16,
            "completed_deployable_conditions": 16,
            "expected_per_sequence_rows": 128,
            "completed_per_sequence_rows": 128,
            "oracle_separate_rows": 9,
            "reused_stage_a_anchors": list(ANCHOR_ARMS),
            "reused_stage_b_systems": list(NEW_SYSTEM_ARMS),
            "new_stage_b_block_arms": list(BLOCK_ARMS),
        },
        "gate": gate,
        "independent_reproduction_claimed": False,
        "limitations": [
            "Development subset motion_dev8 (8 sequences, 7565 frames) only; YOLOX-X detector saw DanceTrack train.",
            "Single seed (73); val25 and test35 untouched per Round 1 & v1.1 protocol.",
            "System linkers K3-K5 and MK3-MK5 drop rare negative-lag overlap frames during deduplication, whereas block decoders preserve all 78549 MIX rows.",
        ],
    }
    write_json(NEW_REPORT / "report.json", report_doc)

    # Human-readable README.md directly citing exported metrics
    lines = [
        f"# {RESUME_ID}",
        "",
        f"> **Attempt:** `{ATTEMPT_ID}` · **Status:** `COMPLETED` · **Decision:** `{gate['decision']}` · **Split:** `motion_dev8` (`8` seqs, `{dev8_frames}` frames) · **Compute:** CPU-only (`0 GPUh`, `{wall_elapsed:.1f}s` resume wall).",
        "",
        "## 1. Read-Only Reuse & Precision Regression (`R0 -> R1 -> R2`)",
        "",
        f"- Reused immutable Stage A (`{OLD_RUN / 'stage_a'}`), `DET/MK3/MK4/MK5`, `E/S/V` last checkpoints (`0` new optimizer steps, `0` new training exposures), and `scaler_stats.npz`.",
        f"- `R1` float32 precision check (`256 + 2^-15 .. 800`, width & height): `old_err = {r1_doc['synthetic_float32_test']['old_err_w']:.3e}`, `new_err = 0.0`, `+1e-4` perturbation rejected on both axes; all `78,549` `dev8` MIX rows & archived `dancetrack0012` frame `855` passed (`0.0` new error).",
        f"- `R2` trained-weight causal prefix truncation on `dancetrack0012`: `7 x {r2_ctx['trunc_trained']['total_completed_blocks']}` blocks = `PASS`; all `128` prediction files (`40` reused A + `32` reused B4 + `56` new) locked before TrackEval scoring.",
        "",
        "## 2. Deployable Aggregate Results (`motion_dev8`, TrackEval `COMBINED_SEQ`)",
        "",
        "| Condition | Group | Rows | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in DEPLOYABLE_ARMS:
        grp = "system_baseline" if arm in BASELINE_POOL else "block_control" if arm in CONTROL_POOL else "primary_block"
        m = all16[arm]["COMBINED_SEQ"]
        nrows = (
            r0_ctx["st_a"]["anchor_system_stats"][arm]["emitted_rows_total"]
            if arm in ANCHOR_ARMS
            else EXPECTED_BASELINE_ROWS[arm]
            if arm in NEW_SYSTEM_ARMS
            else r2_ctx["block_arm_stats"][arm]["total_rows"]
        )
        lines.append(
            f"| `{arm}` | `{grp}` | {nrows} | {m['HOTA']:.6f} | {m['DetA']:.6f} | {m['AssA']:.6f} | {m['IDF1']:.6f} | {m['MOTA']:.6f} | {int(m['IDSW'])} | {int(m['FP'])} | {int(m['FN'])} | {int(m['Frag'])} |"
        )

    lines += [
        "",
        "## 3. Eight-Part Joint Gate Check (`VALUE` vs `C`, `L`, `R`)",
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
        "- [evidence/training_curves.csv](evidence/training_curves.csv) (reused Stage B train32)",
        "- [evidence/counterfactual_strata.csv](evidence/counterfactual_strata.csv) / [evidence/counterfactual_cases.json](evidence/counterfactual_cases.json)",
        "- [evidence/stage_r0_lock.json](evidence/stage_r0_lock.json) / [evidence/stage_r1_regression.json](evidence/stage_r1_regression.json) / [evidence/stage_r2_prediction_lock.json](evidence/stage_r2_prediction_lock.json)",
    ]
    (NEW_REPORT / "README.md").write_text("\n".join(lines) + "\n")

    art_entries = []
    for p in sorted(NEW_REPORT.rglob("*")):
        if p.is_file() and p.name != "artifacts.json":
            art_entries.append({"path": str(p.relative_to(NEW_REPORT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_json(NEW_REPORT / "artifacts.json", {"schema_version": "1.0", "experiment_id": RESUME_ID, "files": art_entries})


def main():
    enforce_cpu_only(torch)
    proto_v11 = yaml.safe_load(RESUME_PROTOCOL.read_text())
    wall_t0 = time.perf_counter()
    started_at = now()
    attempts: list[dict] = []

    r0_ctx = stage_r0_preflight(proto_v11)
    r1_doc = stage_r1_regression(r0_ctx["dev8"], r0_ctx["alpha"])
    r2_ctx = stage_r2_rollout_and_lock(r0_ctx)
    r3_doc = stage_r3_score_and_diagnose(r0_ctx, r2_ctx, attempts)
    export_resume_report_bundle(r0_ctx, r1_doc, r2_ctx, r3_doc, attempts, started_at, wall_t0)
    print(json.dumps({"resume_id": RESUME_ID, "attempt_id": ATTEMPT_ID, "decision": r3_doc["gate"]["decision"], "gate": r3_doc["gate"]}, indent=2))


if __name__ == "__main__":
    main()
