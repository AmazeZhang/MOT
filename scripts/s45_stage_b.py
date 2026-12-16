#!/usr/bin/env python3
"""S45 Stage B (CPU-only): train32 fixed-match GT labeling, 4-fold OOF fit, 13-arm decoding/locking, TrackEval & Gate B."""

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
from s44_graph import parse_mot_txt  # noqa: E402
from s45_common import (  # noqa: E402
    DIAG_ANCHOR_ARMS,
    NATIVE_ARMS,
    ROOT,
    RUN,
    S43_TRAIN_GT_NPZ,
    S44_F_DIR,
    S44_R_DIR,
    SCORER_PY,
    TRAIN_ONLY_ARMS,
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
from s45_cut import decode_all_policies_from_pred_r, quantize_ticks_nonneg  # noqa: E402
from s45_features import eval_partition_lb_and_q, label_common_positions_and_terms  # noqa: E402
from s45_fit import eval_s45_heldout_loss, fit_s45_quadratic_ridge, predict_s45_rewards  # noqa: E402
from s45_partition import render_anchor_only_output, render_partition_output  # noqa: E402

S44_SCORES_DIR = Path("/media/imc/data/mot-data/runs/s44_exchange_credit_v1_20261215/stage_c/scores")


def _verify_s44_fr_parity(scores_map: dict, train32: list[str]) -> float:
    max_diff = 0.0
    for arm in ("F", "R"):
        ref = read_json(S44_SCORES_DIR / f"{arm}.json")["scores"][arm]
        got = scores_map[arm]
        for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
            max_diff = max(max_diff, abs(float(got["COMBINED_SEQ"][m]) - float(ref["COMBINED_SEQ"][m])))
        for m in ("IDSW", "FP", "FN", "Frag"):
            assert int(got["COMBINED_SEQ"][m]) == int(ref["COMBINED_SEQ"][m]), f"{arm} agg {m} int diff"
        for seq in train32:
            for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
                max_diff = max(max_diff, abs(float(got["per_sequence"][seq][m]) - float(ref["per_sequence"][seq][m])))
            for m in ("IDSW", "FP", "FN", "Frag"):
                assert int(got["per_sequence"][seq][m]) == int(ref["per_sequence"][seq][m]), f"{arm} {seq} {m} int diff"
    assert max_diff <= 1e-9, f"Stage B F/R parity diff {max_diff} > 1e-9"
    return max_diff


def run_stage_b() -> int:
    t0 = time.perf_counter()
    st_a = read_json(RUN / "stage_a/stage_a_summary.json")
    assert st_a["passed"], "Cannot run Stage B: Stage A did not pass"
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    assert sha256_file(RUN / "stage_a/train32_blind_bundle.pkl") == st_a["blind_bundle_sha256"]

    st_b = RUN / "stage_b"
    st_b.mkdir(parents=True, exist_ok=True)
    disk_before = dir_bytes(RUN)

    train32, _dev8, _all40 = load_splits()
    with (RUN / "stage_a/train32_blind_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    parts_by_seq: dict[str, dict] = bundle["parts_by_seq"]
    terms_by_seq: dict[str, list[dict]] = bundle["terms_by_seq"]
    feats_by_seq: dict[str, np.ndarray] = bundle["feats_by_seq"]

    f_data_by_seq = {s: parse_mot_txt(S44_F_DIR / f"{s}.txt") for s in train32}
    r_data_by_seq = {s: parse_mot_txt(S44_R_DIR / f"{s}.txt") for s in train32}

    # 1. Load locked train32 GT npz ONLY (after partitions & features are frozen!)
    assert sha256_file(S43_TRAIN_GT_NPZ) == lock_a["train_gt_npz_sha256"]
    gt_npz = np.load(S43_TRAIN_GT_NPZ)

    labels_by_seq: dict[str, dict] = {}
    targets_y_by_seq: dict[str, np.ndarray] = {}
    gt_decoded_by_seq: dict[str, dict] = {}
    oracle_checks: list[dict] = []

    for seq in train32:
        pt = parts_by_seq[seq]
        terms = terms_by_seq[seq]
        fd = f_data_by_seq[seq]
        rd = r_data_by_seq[seq]
        lbl = label_common_positions_and_terms(
            pt, terms, fd, rd, gt_npz[f"{seq}__frames"], gt_npz[f"{seq}__ids"], gt_npz[f"{seq}__boxes"]
        )
        labels_by_seq[seq] = lbl
        targets_y_by_seq[seq] = lbl["targets_y"]

        # Exact pre-quantization LB/Q checks & GT_CUT / GT_SPLIT decoding
        gt_decs = decode_all_policies_from_pred_r(pt, terms, lbl["rewards_r"])
        gt_decoded_by_seq[seq] = gt_decs

        n_cells = pt["n_cells"]
        bits_f = [0] * n_cells
        bits_r = [1] * n_cells
        bits_gs = gt_decs["SPLIT"]["bits"]
        bits_gc = gt_decs["CUT"]["bits"]

        lb_f, q_f = eval_partition_lb_and_q(pt, lbl, bits_f)
        lb_r, q_r = eval_partition_lb_and_q(pt, lbl, bits_r)
        lb_gs, q_gs = eval_partition_lb_and_q(pt, lbl, bits_gs)
        lb_gc, q_gc = eval_partition_lb_and_q(pt, lbl, bits_gc)

        tol_sum = 1e-8 * float(pt["n_f_rows"] + pt["n_r_rows"])
        quant_bound = float(len(terms)) * 1e-6
        assert abs(lb_f - q_f) <= tol_sum and abs(lb_r - q_r) <= tol_sum, f"{seq}: endpoint LB!=Q"
        assert lb_f <= q_f + tol_sum and lb_r <= q_r + tol_sum
        assert lb_gs <= q_gs + tol_sum and lb_gc <= q_gc + tol_sum
        assert q_gc >= max(q_f, q_r) - quant_bound - tol_sum, f"{seq}: GT_CUT Q {q_gc} < max({q_f},{q_r}) - {quant_bound}"

        oracle_checks.append(
            {
                "seq": seq,
                "n_terms": len(terms),
                "q_f": q_f,
                "q_r": q_r,
                "lb_gt_split": lb_gs,
                "q_gt_split": q_gs,
                "lb_gt_cut": lb_gc,
                "q_gt_cut": q_gc,
                "quant_bound": quant_bound,
            }
        )

    # 2. 4-fold OOF fitting (single shared 300-coeff quadratic weighted ridge model)
    fold_records: list[dict] = []
    oof_pred_y: dict[str, np.ndarray] = {}
    oof_pred_r: dict[str, np.ndarray] = {}
    oof_decoded_by_seq: dict[str, dict] = {}
    oof_fold_of_seq: dict[str, int] = {}

    for fold in range(4):
        fit_seqs = [s for i, s in enumerate(train32) if i % 4 != fold]
        held_seqs = [s for i, s in enumerate(train32) if i % 4 == fold]
        mod = fit_s45_quadratic_ridge(feats_by_seq, terms_by_seq, targets_y_by_seq, fit_seqs)
        ho = eval_s45_heldout_loss(feats_by_seq, terms_by_seq, targets_y_by_seq, held_seqs, mod)
        fold_records.append(
            {
                "fold": fold,
                "n_samples": mod["n_samples"],
                "exposures": mod["exposures"],
                "optimizer_steps": mod["optimizer_steps"],
                "params_total": mod["params_total"],
                "params_nonintercept": mod["params_nonintercept"],
                "rank": mod["rank"],
                "effective_df": mod["effective_df"],
                "train_weighted_mse": mod["train_weighted_mse"],
                "heldout_samples": ho["n_samples"],
                "heldout_weighted_mse": ho["weighted_mse"],
                "scaler_sha256": mod["scaler_sha256"],
                "beta_sha256": mod["beta_sha256"],
            }
        )
        for hs in held_seqs:
            oof_fold_of_seq[hs] = fold
            masses = np.array([t["mass"] for t in terms_by_seq[hs]], dtype=np.float64)
            yhat, pr = predict_s45_rewards(feats_by_seq[hs], masses, mod)
            oof_pred_y[hs] = yhat
            oof_pred_r[hs] = pr
            oof_decoded_by_seq[hs] = decode_all_policies_from_pred_r(parts_by_seq[hs], terms_by_seq[hs], pr)

    # 3. Render & LOCK ALL 13 train32 conditions BEFORE any TrackEval scoring!
    all_13 = list(NATIVE_ARMS) + list(DIAG_ANCHOR_ARMS) + list(TRAIN_ONLY_ARMS)
    assert len(all_13) == 13
    pred_root = st_b / "predictions"
    sig_to_canon: dict[str, str] = {}
    unique_to_score: list[str] = []
    arm_provenance: dict[str, dict] = {}
    per_seq_arm_stats: dict[tuple[str, str], dict] = {}

    for arm in all_13:
        sig_parts = []
        file_shas = {}
        c_dir = pred_root / arm
        c_dir.mkdir(parents=True, exist_ok=True)
        tot_r_cells = 0
        tot_rows_chg = 0
        tot_high_ov = 0
        tot_cross_ov = 0

        for seq in train32:
            pt = parts_by_seq[seq]
            fd = f_data_by_seq[seq]
            rd = r_data_by_seq[seq]

            if arm in NATIVE_ARMS:
                bits = oof_decoded_by_seq[seq][arm]["bits"]
                ren = render_partition_output(pt, fd, rd, bits)
            elif arm in TRAIN_ONLY_ARMS:
                src_k = "SPLIT" if arm == "GT_SPLIT" else "CUT"
                bits = gt_decoded_by_seq[seq][src_k]["bits"]
                ren = render_partition_output(pt, fd, rd, bits)
            elif arm in DIAG_ANCHOR_ARMS:
                src_k = arm.replace("ANCHOR_", "")
                bits = oof_decoded_by_seq[seq][src_k]["bits"]
                ares = render_anchor_only_output(pt, fd, rd, bits)
                ren = {
                    "text": ares["text"],
                    "sha256": ares["sha256"],
                    "rows": ares["rows"],
                    "f_rows_kept": 0,
                    "r_rows_kept": 0,
                    "changed_rows_vs_f": 0,
                    "same_frame_iou_ge080_pairs": 0,
                    "same_frame_cross_dir_iou_ge080_pairs": 0,
                }
            else:
                raise ValueError(arm)

            out_txt = c_dir / f"{seq}.txt"
            out_txt.write_text(ren["text"], encoding="utf-8")
            sig_parts.append(f"{seq}:{ren['sha256']}")
            file_shas[seq] = ren["sha256"]
            tot_r_cells += int(sum(bits))
            tot_rows_chg += int(ren["changed_rows_vs_f"])
            tot_high_ov += int(ren["same_frame_iou_ge080_pairs"])
            tot_cross_ov += int(ren["same_frame_cross_dir_iou_ge080_pairs"])
            per_seq_arm_stats[(arm, seq)] = {
                "n_r_cells": int(sum(bits)),
                "rows": int(ren["rows"]),
                "changed_rows_vs_f": int(ren["changed_rows_vs_f"]),
                "same_frame_iou_ge080_pairs": int(ren["same_frame_iou_ge080_pairs"]),
                "same_frame_cross_dir_iou_ge080_pairs": int(ren["same_frame_cross_dir_iou_ge080_pairs"]),
            }

        sig = "|".join(sig_parts)
        import hashlib

        sig_sha = hashlib.sha256(sig.encode("utf-8")).hexdigest()
        if sig_sha not in sig_to_canon:
            sig_to_canon[sig_sha] = arm
            unique_to_score.append(arm)
        canon = sig_to_canon[sig_sha]
        arm_provenance[arm] = {
            "signature_sha256": sig_sha,
            "canonical_scored_arm": canon,
            "is_alias": (canon != arm),
            "n_r_cells": tot_r_cells,
            "changed_rows_vs_f": tot_rows_chg,
            "same_frame_iou_ge080_pairs": tot_high_ov,
            "same_frame_cross_dir_iou_ge080_pairs": tot_cross_ov,
            "file_sha256s": file_shas,
        }

    write_json(
        st_b / "stage_b_prediction_lock.json",
        {"at": now(), "unique_to_score": unique_to_score, "arms": arm_provenance},
    )

    # 4. Score EACH unique trajectory output ONCE in an isolated unique empty eval dir!
    scores_by_canon: dict[str, dict] = {}
    score_attempts: list[dict] = []
    scores_dir = st_b / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    for idx_u, canon in enumerate(unique_to_score):
        out_json = scores_dir / f"{canon}.json"
        eval_dir = st_b / f"eval_u{idx_u:02d}_{canon}"
        att = run_subproc(
            f"stage_b_score_{canon}",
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
        assert att["returncode"] == 0, f"Stage B scoring failed on {canon}: {att}"
        scores_by_canon[canon] = read_json(out_json)["scores"][canon]

    def _sc(arm: str) -> dict:
        return scores_by_canon[arm_provenance[arm]["canonical_scored_arm"]]

    # Verify F & R parity vs S44
    fr_parity_diff = _verify_s44_fr_parity({"F": _sc("F"), "R": _sc("R")}, train32)

    # 5. Evaluate Gate B (5 conjunctive gates, zero tolerance!)
    f_comb = _sc("F")["COMBINED_SEQ"]
    r_comb = _sc("R")["COMBINED_SEQ"]
    best_parent = "F" if float(f_comb["HOTA"]) >= float(r_comb["HOTA"]) else "R"
    bp_comb = _sc(best_parent)["COMBINED_SEQ"]

    controls_6 = ["F", "R", "VIDEO", "GROUP", "SPLIT", "FLAT"]
    best_ctrl = max(controls_6, key=lambda a: (float(_sc(a)["COMBINED_SEQ"]["HOTA"]), -controls_6.index(a)))
    bc_comb = _sc(best_ctrl)["COMBINED_SEQ"]
    cut_comb = _sc("CUT")["COMBINED_SEQ"]
    split_comb = _sc("SPLIT")["COMBINED_SEQ"]

    # Count videos where anchored cells (excluding extra cell) take BOTH F (0) and R (1)
    mixed_anchor_videos = []
    for seq in train32:
        pt = parts_by_seq[seq]
        bits = oof_decoded_by_seq[seq]["CUT"]["bits"]
        anch_bits = [bits[c["cell_idx"]] for c in pt["cells"] if not c["is_extra"]]
        if 0 in anch_bits and 1 in anch_bits:
            mixed_anchor_videos.append(seq)

    g1 = (float(cut_comb["HOTA"]) - float(bp_comb["HOTA"])) >= 0.25
    g2 = (float(cut_comb["AssA"]) - float(bp_comb["AssA"])) > 0.0
    g3 = (float(cut_comb["HOTA"]) - float(split_comb["HOTA"])) >= 0.15
    g4 = float(cut_comb["HOTA"]) > float(bc_comb["HOTA"])
    g5 = len(mixed_anchor_videos) >= 4
    gate_b_pass = bool(g1 and g2 and g3 and g4 and g5)

    # 6. Refit on ALL 32 train32 videos ONCE iff Gate B passes
    final_fit_record = None
    if gate_b_pass:
        fin_mod = fit_s45_quadratic_ridge(feats_by_seq, terms_by_seq, targets_y_by_seq, train32)
        final_fit_record = {
            "fold": "FULL_TRAIN32",
            "n_samples": fin_mod["n_samples"],
            "exposures": fin_mod["exposures"],
            "optimizer_steps": fin_mod["optimizer_steps"],
            "params_total": fin_mod["params_total"],
            "params_nonintercept": fin_mod["params_nonintercept"],
            "rank": fin_mod["rank"],
            "effective_df": fin_mod["effective_df"],
            "train_weighted_mse": fin_mod["train_weighted_mse"],
            "scaler_sha256": fin_mod["scaler_sha256"],
            "beta_sha256": fin_mod["beta_sha256"],
        }
        with (st_b / "final_model_train32.pkl").open("wb") as f:
            pickle.dump({"model": fin_mod}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Save bundle for exporter
    with (st_b / "stage_b_oof_bundle.pkl").open("wb") as f:
        pickle.dump(
            {
                "labels_by_seq": labels_by_seq,
                "oof_pred_y": oof_pred_y,
                "oof_pred_r": oof_pred_r,
                "oof_decoded_by_seq": oof_decoded_by_seq,
                "gt_decoded_by_seq": gt_decoded_by_seq,
                "oof_fold_of_seq": oof_fold_of_seq,
                "per_seq_arm_stats": per_seq_arm_stats,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    wall_sec = time.perf_counter() - t0
    new_gib = float(dir_bytes(RUN) - disk_before) / (1024 ** 3)
    budget_ok = wall_sec <= 1.75 * 3600.0 and new_gib <= 3.0
    decision = "PASS_TO_C" if (gate_b_pass and budget_ok) else "STOP_TRAIN"

    summary = {
        "at": now(),
        "stage": "B",
        "decision": decision,
        "passed": bool(gate_b_pass and budget_ok),
        "gpu_hours": 0.0,
        "wall_seconds": wall_sec,
        "new_disk_gib": new_gib,
        "max_rss_mib": max_rss_mib(),
        "s44_fr_parity_max_diff": fr_parity_diff,
        "best_parent": best_parent,
        "best_native_control": best_ctrl,
        "gate_b_checks": {
            "g1_cut_minus_best_parent_hota_ge_025": g1,
            "g1_val": float(cut_comb["HOTA"]) - float(bp_comb["HOTA"]),
            "g2_cut_minus_best_parent_assa_strict": g2,
            "g2_val": float(cut_comb["AssA"]) - float(bp_comb["AssA"]),
            "g3_cut_minus_split_hota_ge_015": g3,
            "g3_val": float(cut_comb["HOTA"]) - float(split_comb["HOTA"]),
            "g4_cut_beats_all_6_controls_strict": g4,
            "g4_val": float(cut_comb["HOTA"]) - float(bc_comb["HOTA"]),
            "g5_mixed_anchor_videos_ge_4": g5,
            "g5_count": len(mixed_anchor_videos),
            "g5_videos": mixed_anchor_videos,
            "budget_ok": budget_ok,
        },
        "unique_scored_count": len(unique_to_score),
        "fold_fits": fold_records,
        "final_fit": final_fit_record,
        "oracle_checks": oracle_checks,
        "arm_provenance": arm_provenance,
        "score_attempts": score_attempts,
    }
    write_json(st_b / "stage_b_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("fold_fits", "oracle_checks", "arm_provenance", "score_attempts")}, indent=2))
    return 0 if decision == "PASS_TO_C" else 1


if __name__ == "__main__":
    raise SystemExit(run_stage_b())
