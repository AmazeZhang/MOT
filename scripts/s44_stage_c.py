#!/usr/bin/env python3
"""S44 Stage C (CPU-only): train32 GT labels, WITNESS, 4-fold ridge fitting, 20-arm calibration, S43 parity & Gate C."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONNOUSERSITE"] = "1"

import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s44_common import (  # noqa: E402
    CAL_THRESHOLDS,
    CAL_TH_MAP,
    FIT_METHODS,
    ROOT,
    RUN,
    S43_TRAIN_GT_NPZ,
    SCORER_PY,
    dir_bytes,
    load_splits,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    sha256_file,
    sha256_text,
    write_json,
)
from s44_fit import (  # noqa: E402
    eval_heldout_loss,
    fit_ridge_head,
    generate_shared_W,
    predict_head,
    select_rule_from_calibration,
)
from s44_graph import parse_mot_txt, trace_output_ids  # noqa: E402
from s44_mk3 import write_text_file  # noqa: E402
from s44_utility import compute_video_utility_labels, match_f_rows_to_gt  # noqa: E402

S43_BASE_SCORES_JSON = Path("/media/imc/data/mot-data/runs/s43_shared_view_cycles_v1_20261215/stage_a/train32_base_scores.json")


def _render_condition(
    cond_name: str,
    bits_by_seq: dict[str, np.ndarray],
    graphs_by_seq: dict[str, dict],
    f_raw_by_seq: dict[str, list[str]],
    out_dir: Path,
    seq_list: list[str],
) -> tuple[str, dict]:
    """Write or trace all sequences for a candidate arm and return canonical signature + summary stats."""
    sig_parts = []
    n_b_switches = 0
    n_rows_changed = 0
    f_dir = RUN / "predictions/F"
    r_dir = RUN / "predictions/R"
    c_dir = out_dir / cond_name

    # F and R already exist in RUN/predictions/{F,R}; materialize hard/symlinkless copies or track directly
    for seq in seq_list:
        if cond_name == "F":
            txt = (f_dir / f"{seq}.txt").read_text(encoding="utf-8")
            sha = write_text_file(txt, c_dir / f"{seq}.txt")
            sig_parts.append(f"{seq}:{sha}")
        elif cond_name == "R":
            txt = (r_dir / f"{seq}.txt").read_text(encoding="utf-8")
            sha = write_text_file(txt, c_dir / f"{seq}.txt")
            sig_parts.append(f"{seq}:{sha}")
        else:
            bits = bits_by_seq[seq]
            n_b_switches += int(np.sum(bits))
            res = trace_output_ids(graphs_by_seq[seq], bits, f_raw_by_seq[seq])
            sha = write_text_file(res["text"], c_dir / f"{seq}.txt")
            sig_parts.append(f"{seq}:{sha}")
            # Count changed IDs vs F
            f_ids = graphs_by_seq[seq].get("_f_pids")
            if f_ids is not None:
                n_rows_changed += int(np.sum(res["out_ids"] != f_ids))

    return sha256_text("|".join(sig_parts)), {
        "n_b_switches": n_b_switches,
        "n_rows_changed": n_rows_changed,
    }


def _check_s43_base_parity(f_scores: dict, train32: list[str]) -> float:
    ref = read_json(S43_BASE_SCORES_JSON)["scores"]["BASE"]
    max_diff = 0.0
    for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
        max_diff = max(max_diff, abs(float(f_scores["COMBINED_SEQ"][m]) - float(ref["COMBINED_SEQ"][m])))
    for m in ("IDSW", "FP", "FN", "Frag"):
        assert int(f_scores["COMBINED_SEQ"][m]) == int(ref["COMBINED_SEQ"][m]), f"Agg {m} int diff"
    for seq in train32:
        for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
            max_diff = max(max_diff, abs(float(f_scores["per_sequence"][seq][m]) - float(ref["per_sequence"][seq][m])))
        for m in ("IDSW", "FP", "FN", "Frag"):
            assert int(f_scores["per_sequence"][seq][m]) == int(ref["per_sequence"][seq][m]), f"{seq} {m} int diff"
    assert max_diff <= 1e-9, f"Stage C F parity diff {max_diff} > 1e-9"
    return max_diff


def run_stage_c() -> int:
    t0 = time.perf_counter()
    st_b = read_json(RUN / "stage_b/stage_b_summary.json")
    assert st_b["decision"] == "PASS_TO_C", f"Stage B did not pass: {st_b['decision']}"
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    seq_lens = {k: int(v["seq_len"]) for k, v in lock_a["sequences_40"].items()}
    assert sha256_file(RUN / "stage_b/train32_blind_bundle.pkl") == st_b["blind_bundle_sha256"]

    st_c = RUN / "stage_c"
    st_c.mkdir(parents=True, exist_ok=True)
    disk_before = dir_bytes(RUN)

    train32, _dev8, _all40 = load_splits()
    with (RUN / "stage_b/train32_blind_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    graphs_by_seq: dict[str, dict] = bundle["graphs_by_seq"]
    feats_by_seq: dict[str, np.ndarray] = bundle["features_by_seq"]
    smooth_by_seq: dict[str, np.ndarray] = bundle["smooth_by_seq"]

    # Parse immutable F rows & attach _f_pids cleanly (no GT yet)
    f_data_by_seq: dict[str, dict] = {}
    f_raw_by_seq: dict[str, list[str]] = {}
    for seq in train32:
        fd = parse_mot_txt(RUN / f"predictions/F/{seq}.txt")
        f_data_by_seq[seq] = fd
        f_raw_by_seq[seq] = fd["raw_lines"]
        graphs_by_seq[seq]["_f_pids"] = fd["pids"]

    # 1. Load locked train32 GT npz ONLY (never dev8 GT!)
    assert sha256_file(S43_TRAIN_GT_NPZ) == lock_a["train_gt_npz_sha256"]
    gt_npz = np.load(S43_TRAIN_GT_NPZ)

    labels_by_method: dict[str, dict[str, np.ndarray]] = {m: {} for m in FIT_METHODS}
    weak_diags: list[dict] = []
    switch_meta_rows: list[dict] = []
    witness_bits_by_seq: dict[str, np.ndarray] = {}

    for seq in train32:
        fd = f_data_by_seq[seq]
        gr = graphs_by_seq[seq]
        matched_gt, g_counts = match_f_rows_to_gt(
            fd,
            gt_npz[f"{seq}__frames"],
            gt_npz[f"{seq}__ids"],
            gt_npz[f"{seq}__boxes"],
            seq_lens[seq],
        )
        u_res = compute_video_utility_labels(seq, gr, fd, matched_gt, g_counts)
        for m in FIT_METHODS:
            labels_by_method[m][seq] = u_res["labels"][m]
        weak_diags.extend(u_res["weak_records"])
        witness_bits_by_seq[seq] = (u_res["labels"]["PHI"] > 1e-9).astype(np.int32)

        for si, sw in enumerate(gr["switches"]):
            switch_meta_rows.append(
                {
                    "seq": seq,
                    "switch_idx": si,
                    "weak_idx": sw["weak_idx"],
                    "w_key": sw["w_key"],
                    "within_weak_rank": sw["within_weak_rank"],
                    "m_in_weak": next(w["m"] for w in gr["weak_components"] if w["weak_idx"] == sw["weak_idx"]),
                    "n_f": sw["n_f"],
                    "n_b": sw["n_b"],
                    "type": sw["type"],
                    "min_edge_u_key": sw["min_edge_key"][0],
                    "min_edge_v_key": sw["min_edge_key"][1],
                    "has_true_gap_b_candidate": int(sw["has_true_gap_b_candidate"]),
                    "smooth_margin": float(smooth_by_seq[seq][si]),
                    "EDGE": float(u_res["labels"]["EDGE"][si]),
                    "SOLO": float(u_res["labels"]["SOLO"][si]),
                    "END": float(u_res["labels"]["END"][si]),
                    "HALF": float(u_res["labels"]["HALF"][si]),
                    "PHI": float(u_res["labels"]["PHI"][si]),
                    "witness_bit": int(witness_bits_by_seq[seq][si]),
                }
            )

    # 2. Generate shared W once & run 4-fold OOF cross-fitting
    W = generate_shared_W()
    oof_scores: dict[str, dict[str, np.ndarray]] = {m: {} for m in FIT_METHODS}
    fold_fit_records = []

    for fold in range(4):
        fit_seqs = [s for i, s in enumerate(train32) if i % 4 != fold]
        held_seqs = [s for i, s in enumerate(train32) if i % 4 == fold]
        for m in FIT_METHODS:
            mod = fit_ridge_head(feats_by_seq, labels_by_method[m], fit_seqs, W)
            held_info = eval_heldout_loss(feats_by_seq, labels_by_method[m], held_seqs, mod, W)
            for hs in held_seqs:
                oof_scores[m][hs] = predict_head(feats_by_seq[hs], mod, W)
            fold_fit_records.append(
                {
                    "fold": fold,
                    "method": m,
                    "n_samples": mod["n_samples"],
                    "n_nonempty_videos": mod["n_nonempty_videos"],
                    "exposures": mod["exposures"],
                    "optimizer_steps": mod["optimizer_steps"],
                    "params_count": mod["params_count"],
                    "rank": mod["rank"],
                    "effective_df": mod["effective_df"],
                    "train_weighted_mse": mod["train_weighted_mse"],
                    "heldout_samples": held_info["n_samples"],
                    "heldout_weighted_mse": held_info["weighted_mse"],
                    "w_sha256": mod["w_sha256"],
                    "scaler_sha256": mod["scaler_sha256"],
                    "beta_sha256": mod["beta_sha256"],
                }
            )

    # 3. Render & LOCK ALL candidate Stage C prediction sets BEFORE ANY TrackEval scoring!
    pred_root = st_c / "predictions"
    arm_bits: dict[str, dict[str, np.ndarray]] = {}
    arm_bits["B"] = {s: np.ones(len(graphs_by_seq[s]["switches"]), dtype=np.int32) for s in train32}
    arm_bits["JOIN"] = {
        s: np.array([1 if sw["n_b"] > sw["n_f"] else 0 for sw in graphs_by_seq[s]["switches"]], dtype=np.int32)
        for s in train32
    }
    arm_bits["SMOOTH"] = {s: (smooth_by_seq[s] > 0.0).astype(np.int32) for s in train32}
    for m in FIT_METHODS:
        for th_val, th_lbl in CAL_TH_MAP.items():
            arm_bits[f"{m}_{th_lbl}"] = {s: (oof_scores[m][s] > th_val).astype(np.int32) for s in train32}
    arm_bits["WITNESS"] = witness_bits_by_seq

    all_cal_conds = ["F", "R", "B", "JOIN", "SMOOTH"]
    for m in FIT_METHODS:
        for th_lbl in ("m010", "zero", "p010"):
            all_cal_conds.append(f"{m}_{th_lbl}")
    all_cal_conds.append("WITNESS")

    sig_to_canon: dict[str, str] = {}
    arm_provenance: dict[str, dict] = {}
    unique_to_score: list[str] = []

    for cond in all_cal_conds:
        sig, stats = _render_condition(cond, arm_bits.get(cond, {}), graphs_by_seq, f_raw_by_seq, pred_root, train32)
        if sig not in sig_to_canon:
            sig_to_canon[sig] = cond
            unique_to_score.append(cond)
        canon = sig_to_canon[sig]
        arm_provenance[cond] = {
            "signature_sha256": sig,
            "canonical_scored_arm": canon,
            "is_alias": (canon != cond),
            **stats,
        }

    # Add explicit OFF alias provenance referencing F
    for m in FIT_METHODS:
        arm_provenance[f"{m}_OFF"] = {
            "signature_sha256": arm_provenance["F"]["signature_sha256"],
            "canonical_scored_arm": "F",
            "is_alias": True,
            "n_b_switches": 0,
            "n_rows_changed": 0,
        }

    write_json(st_c / "stage_c_prediction_lock.json", {"at": now(), "unique_to_score": unique_to_score, "arms": arm_provenance})

    # 4. Score EACH unique trajectory output ONCE in an isolated unique empty eval dir!
    scores_by_canon: dict[str, dict] = {}
    score_attempts: list[dict] = []
    scores_dir = st_c / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    for idx_u, canon in enumerate(unique_to_score):
        out_json = scores_dir / f"{canon}.json"
        eval_dir = st_c / f"eval_u{idx_u:02d}_{canon}"
        att = run_subproc(
            f"stage_c_score_{canon}",
            [
                str(SCORER_PY),
                str(ROOT / "scripts/s42_score_helper.py"),
                "score",
                "--tracker-root",
                str(pred_root),
                "--conditions",
                canon,
                "--seqs",
                ",".join(train32),
                "--eval-dir",
                str(eval_dir),
                "--out-json",
                str(out_json),
            ],
            RUN / "attempts",
            cpu_only=True,
        )
        score_attempts.append(att)
        assert att["returncode"] == 0, f"Stage C scoring failed on {canon}: {att}"
        scores_by_canon[canon] = read_json(out_json)["scores"][canon]

    # Verify F vs S43 BASE exact parity <= 1e-9
    f_parity_diff = _check_s43_base_parity(scores_by_canon["F"], train32)

    # 5. Select threshold / OFF per method and verify Gate C
    selected_rules: dict[str, dict] = {}
    selected_bits_train32: dict[str, dict[str, np.ndarray]] = {}
    zeros_bits = {s: np.zeros(len(graphs_by_seq[s]["switches"]), dtype=np.int32) for s in train32}

    for m in FIT_METHODS:
        arm_hota = {}
        arm_b_cnt = {}
        for lbl in ("OFF", "m010", "zero", "p010"):
            cond_key = f"{m}_{lbl}"
            canon = arm_provenance[cond_key]["canonical_scored_arm"]
            arm_hota[lbl] = float(scores_by_canon[canon]["COMBINED_SEQ"]["HOTA"])
            arm_b_cnt[lbl] = int(arm_provenance[cond_key]["n_b_switches"])
        best_lbl = select_rule_from_calibration(arm_hota, arm_b_cnt)
        best_cond_key = f"{m}_{best_lbl}"
        best_canon = arm_provenance[best_cond_key]["canonical_scored_arm"]
        selected_rules[m] = {
            "selected_rule": best_lbl,
            "selected_condition": best_cond_key,
            "canonical_scored_arm": best_canon,
            "threshold_value": None if best_lbl == "OFF" else {"m010": -0.10, "zero": 0.0, "p010": 0.10}[best_lbl],
            "oof_hota": float(scores_by_canon[best_canon]["COMBINED_SEQ"]["HOTA"]),
            "oof_assa": float(scores_by_canon[best_canon]["COMBINED_SEQ"]["AssA"]),
            "n_b_switches": int(arm_provenance[best_cond_key]["n_b_switches"]),
            "all_threshold_hota": arm_hota,
        }
        selected_bits_train32[m] = zeros_bits if best_lbl == "OFF" else arm_bits[best_cond_key]

    f_comb = scores_by_canon["F"]["COMBINED_SEQ"]
    phi_sel = selected_rules["PHI"]
    phi_vs_end_diff_seqs = [
        seq for seq in train32 if not np.array_equal(selected_bits_train32["PHI"][seq], selected_bits_train32["END"][seq])
    ]

    gate_phi_not_off = phi_sel["selected_rule"] != "OFF"
    gate_hota_020 = (phi_sel["oof_hota"] - float(f_comb["HOTA"])) >= 0.20
    gate_assa_strict = phi_sel["oof_assa"] > float(f_comb["AssA"])
    gate_diff_end_ge2 = len(phi_vs_end_diff_seqs) >= 2
    gate_c_pass = bool(gate_phi_not_off and gate_hota_020 and gate_assa_strict and gate_diff_end_ge2)

    # 6. Refit on ALL 32 train32 videos ONCE iff Gate C passes
    final_models = None
    final_fit_records = []
    if gate_c_pass:
        final_models = {}
        for m in FIT_METHODS:
            mod = fit_ridge_head(feats_by_seq, labels_by_method[m], train32, W)
            final_models[m] = mod
            final_fit_records.append(
                {
                    "fold": "FULL_TRAIN32",
                    "method": m,
                    "n_samples": mod["n_samples"],
                    "n_nonempty_videos": mod["n_nonempty_videos"],
                    "exposures": mod["exposures"],
                    "optimizer_steps": mod["optimizer_steps"],
                    "params_count": mod["params_count"],
                    "rank": mod["rank"],
                    "effective_df": mod["effective_df"],
                    "train_weighted_mse": mod["train_weighted_mse"],
                    "heldout_samples": None,
                    "heldout_weighted_mse": None,
                    "w_sha256": mod["w_sha256"],
                    "scaler_sha256": mod["scaler_sha256"],
                    "beta_sha256": mod["beta_sha256"],
                }
            )
        with (st_c / "final_models_train32.pkl").open("wb") as f:
            pickle.dump({"W": W, "models": final_models, "selected_rules": selected_rules}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Persist compressed Stage C bundle (OOF + labels + switch table)
    with (st_c / "stage_c_oof_and_labels.pkl").open("wb") as f:
        pickle.dump(
            {
                "W": W,
                "labels_by_method": labels_by_method,
                "oof_scores": oof_scores,
                "selected_bits_train32": selected_bits_train32,
                "switch_meta_rows": switch_meta_rows,
                "weak_diags": weak_diags,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    wall_sec = time.perf_counter() - t0
    new_gib = float(dir_bytes(RUN) - disk_before) / (1024 ** 3)
    budget_ok = wall_sec <= 3.25 * 3600.0 and new_gib <= 5.0
    decision = "PASS_TO_D" if (gate_c_pass and budget_ok) else "STOP_CAL"

    summary = {
        "at": now(),
        "stage": "C",
        "decision": decision,
        "passed": bool(gate_c_pass and budget_ok),
        "wall_seconds": wall_sec,
        "gpu_hours": 0.0,
        "new_disk_gib": new_gib,
        "max_rss_mib": max_rss_mib(),
        "f_parity_max_diff": f_parity_diff,
        "selected_rules": selected_rules,
        "gate_c_checks": {
            "phi_not_off": gate_phi_not_off,
            "phi_oof_hota_ge_f_plus_020": gate_hota_020,
            "phi_oof_hota_minus_f": phi_sel["oof_hota"] - float(f_comb["HOTA"]),
            "phi_oof_assa_gt_f": gate_assa_strict,
            "phi_oof_assa_minus_f": phi_sel["oof_assa"] - float(f_comb["AssA"]),
            "phi_diff_from_end_videos_count": len(phi_vs_end_diff_seqs),
            "phi_diff_from_end_videos": phi_vs_end_diff_seqs,
            "budget_ok": budget_ok,
        },
        "witness_hota_train32": float(scores_by_canon[arm_provenance["WITNESS"]["canonical_scored_arm"]]["COMBINED_SEQ"]["HOTA"]),
        "fold_fits": fold_fit_records,
        "final_fits": final_fit_records,
        "weak_component_diagnostics": weak_diags,
        "arm_provenance": arm_provenance,
        "unique_scored_count": len(unique_to_score),
        "score_attempts": score_attempts,
    }
    write_json(st_c / "stage_c_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("fold_fits", "final_fits", "weak_component_diagnostics", "arm_provenance", "score_attempts")}, indent=2))
    return 0 if decision == "PASS_TO_D" else 1


if __name__ == "__main__":
    raise SystemExit(run_stage_c())
