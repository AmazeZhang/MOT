#!/usr/bin/env python3
"""S44 Stage D: conditional dev8 GPU reverse, lock 88 predictions BEFORE dev GT, TrackEval once, 9-gate check & post-lock Q diag."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s44_common import (  # noqa: E402
    DEV_ORDER,
    FIT_METHODS,
    ROOT,
    RUN,
    SAM_PY,
    SCORER_PY,
    dir_bytes,
    enforce_cpu_only,
    load_protocol,
    load_splits,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    sha256_file,
    sha256_text,
    targeted_gpu_preflight,
    write_json,
)
from s44_fit import predict_head, select_count_matched_bits  # noqa: E402
from s44_graph import build_sequence_exchange_graph, extract_switch_features_and_smooth, parse_mot_txt, trace_output_ids  # noqa: E402
from s44_mk3 import replay_mk3_from_npz, write_text_file  # noqa: E402
from s44_utility import WeakCompIncrementalEngine, compute_video_utility_labels, match_f_rows_to_gt  # noqa: E402


def _check_dev8_f_parity(f_scores: dict, dev8: list[str], spec: dict) -> float:
    ref_comb = spec["inputs"]["dev_F"]
    s42_agg_rows = (ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/aggregate_metrics.csv").read_text(encoding="utf-8")
    import csv
    import io

    agg_dict = {r["condition"]: r for r in csv.DictReader(io.StringIO(s42_agg_rows))}["MK3"]
    max_diff = 0.0
    for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
        d1 = abs(float(f_scores["COMBINED_SEQ"][m]) - float(ref_comb[m]))
        d2 = abs(float(f_scores["COMBINED_SEQ"][m]) - float(agg_dict[m]))
        max_diff = max(max_diff, d1, d2)
    for m in ("IDSW", "FP", "FN", "Frag"):
        assert int(f_scores["COMBINED_SEQ"][m]) == int(ref_comb[m]) == int(agg_dict[m])

    # Also check all 8 per-sequence MK3 rows from S42-004 per_sequence_metrics.csv
    s42_seq_rows = (ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/per_sequence_metrics.csv").read_text(encoding="utf-8")
    seq_dict = {r["sequence"]: r for r in csv.DictReader(io.StringIO(s42_seq_rows)) if r["condition"] == "MK3"}
    for seq in dev8:
        for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
            max_diff = max(max_diff, abs(float(f_scores["per_sequence"][seq][m]) - float(seq_dict[seq][m])))
        for m in ("IDSW", "FP", "FN", "Frag"):
            assert int(f_scores["per_sequence"][seq][m]) == int(seq_dict[seq][m])
    assert max_diff <= 1e-9, f"Stage D dev8 F parity diff {max_diff} > 1e-9"
    return max_diff


def run_stage_d() -> int:
    enforce_cpu_only()
    t0 = time.perf_counter()
    st_c = read_json(RUN / "stage_c/stage_c_summary.json")
    assert st_c["decision"] == "PASS_TO_D", f"Cannot run Stage D: Stage C decision={st_c['decision']}"

    spec = load_protocol()
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    alpha = float(lock_a["alpha"])
    seq_lens = {k: int(v["seq_len"]) for k, v in lock_a["sequences_40"].items()}
    _train32, dev8, _all40 = load_splits()

    st_d = RUN / "stage_d"
    st_d.mkdir(parents=True, exist_ok=True)
    disk_before = dir_bytes(RUN)

    # 1. Re-verify GPU before Stage D reverse SAM on dev8
    preflight = targeted_gpu_preflight(st_d / "gpu_preflight_stage_d.json")
    sel = preflight["selected"]
    phys_idx = int(sel["physical_index"])
    uuid = sel["uuid"]

    rev_cache_dir = st_d / "reverse_cache"
    rev_meta_dir = st_d / "reverse_meta"
    att_rev = run_subproc(
        "stage_d_reverse_dev8",
        [
            str(SAM_PY),
            str(ROOT / "scripts/s44_sam_reverse.py"),
            "--physical-gpu",
            str(phys_idx),
            "--expected-uuid",
            uuid,
            "--seqs",
            ",".join(dev8),
            "--cache-dir",
            str(rev_cache_dir),
            "--meta-dir",
            str(rev_meta_dir),
            "--skip-existing",
        ],
        RUN / "attempts",
        env_override={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid},
        cpu_only=False,
    )
    assert att_rev["returncode"] == 0, f"Stage D reverse SAM failed: {att_rev}"

    # 2. Decode R & build blind dev8 graphs + 74-dim features (ZERO dev8 GT!)
    r_dir = RUN / "predictions/R"
    f_dir = RUN / "predictions/F"
    graphs_by_seq: dict[str, dict] = {}
    feats_by_seq: dict[str, np.ndarray] = {}
    smooth_by_seq: dict[str, np.ndarray] = {}
    f_data_by_seq: dict[str, dict] = {}
    f_raw_by_seq: dict[str, list[str]] = {}
    per_seq_graph_stats: list[dict] = []

    for seq in dev8:
        slen = seq_lens[seq]
        t_dec0 = time.perf_counter()
        rep_r = replay_mk3_from_npz(seq, rev_cache_dir / f"{seq}.npz", alpha=alpha, reverse_f_end=slen)
        r_sha = write_text_file(rep_r["text"], r_dir / f"{seq}.txt")
        fd = parse_mot_txt(f_dir / f"{seq}.txt")
        rd = parse_mot_txt(r_dir / f"{seq}.txt")
        gr = build_sequence_exchange_graph(seq, fd, rd)
        fs = extract_switch_features_and_smooth(gr, fd, rd)
        tr0 = trace_output_ids(gr, [0] * len(gr["switches"]), fd["raw_lines"])
        assert tr0["text"] == fd["text"]
        tr1 = trace_output_ids(gr, [1] * len(gr["switches"]), fd["raw_lines"])
        meta_seq = read_json(rev_meta_dir / f"{seq}.json")

        gr["_f_pids"] = fd["pids"]
        graphs_by_seq[seq] = gr
        feats_by_seq[seq] = fs["features_74"]
        smooth_by_seq[seq] = fs["smooth_margins"]
        f_data_by_seq[seq] = fd
        f_raw_by_seq[seq] = fd["raw_lines"]

        per_seq_graph_stats.append(
            {
                "seq": seq,
                "frames": slen,
                "f_rows": gr["n_f_rows"],
                "r_rows": gr["n_r_rows"],
                "anchors": gr["anchors"],
                "unmatched_f": gr["unmatched_f"],
                "unmatched_r": gr["unmatched_r"],
                "packets": len(gr["packets"]),
                "private_packets": gr["private_packets"],
                "anchored_packets": gr["anchored_packets"],
                "f_edges": len(gr["f_edges"]),
                "b_edges": len(gr["b_edges"]),
                "dropped_overlap_b_edges": gr["dropped_overlap_b_edges"],
                "common_edges": len(gr["common_edges"]),
                "switches": len(gr["switches"]),
                "open_port_components": gr["open_port_components"],
                "cycle_port_components": gr["cycle_port_components"],
                "weak_components_gt0": len(gr["weak_components"]),
                "max_weak_m": max((int(w["m"]) for w in gr["weak_components"]), default=0),
                "true_gap_b_candidates": sum(1 for sw in gr["switches"] if sw["has_true_gap_b_candidate"]),
                "f_sha256": fd["sha256"],
                "r_sha256": r_sha,
                "b_sha256": tr1["sha256"],
                "gpu_elapsed_seconds": meta_seq["elapsed_seconds"],
                "gpu_fps": meta_seq["fps"],
                "peak_vram_gib": meta_seq["peak_vram_gib"],
                "cpu_graph_feat_seconds": time.perf_counter() - t_dec0,
            }
        )

    # 3. Load final train32 refitted models, predict dev8 raw head scores, apply frozen thresholds, compute COUNT
    with (RUN / "stage_c/final_models_train32.pkl").open("rb") as f:
        final_pack = pickle.load(f)
    W = final_pack["W"]
    models = final_pack["models"]
    selected_rules = final_pack["selected_rules"]

    head_scores_dev8: dict[str, dict[str, np.ndarray]] = {m: {} for m in FIT_METHODS}
    arm_bits_dev8: dict[str, dict[str, np.ndarray]] = {}
    arm_bits_dev8["B"] = {s: np.ones(len(graphs_by_seq[s]["switches"]), dtype=np.int32) for s in dev8}
    arm_bits_dev8["JOIN"] = {
        s: np.array([1 if sw["n_b"] > sw["n_f"] else 0 for sw in graphs_by_seq[s]["switches"]], dtype=np.int32)
        for s in dev8
    }
    arm_bits_dev8["SMOOTH"] = {s: (smooth_by_seq[s] > 0.0).astype(np.int32) for s in dev8}

    for m in FIT_METHODS:
        rule_info = selected_rules[m]
        th_val = rule_info["threshold_value"]
        arm_bits_dev8[m] = {}
        for seq in dev8:
            sc = predict_head(feats_by_seq[seq], models[m], W)
            head_scores_dev8[m][seq] = sc
            if th_val is None:
                arm_bits_dev8[m][seq] = np.zeros(len(sc), dtype=np.int32)
            else:
                arm_bits_dev8[m][seq] = (sc > float(th_val)).astype(np.int32)

    # COUNT uses unthresholded final END continuous scores within ordered (#F-only, #B-only) strata matching PHI
    count_bits, count_meta = select_count_matched_bits(
        graphs_by_seq, dev8, arm_bits_dev8["PHI"], head_scores_dev8["END"]
    )
    arm_bits_dev8["COUNT"] = count_bits

    # 4. Materialize & LOCK ALL 88 dev8 prediction files BEFORE ANY dev8 GT read!
    pred_root = st_d / "predictions"
    sig_to_canon: dict[str, str] = {}
    unique_to_score: list[str] = []
    arm_provenance: dict[str, dict] = {}
    total_locked_files = 0

    for arm in DEV_ORDER:
        sig_parts = []
        n_b_sw = 0
        n_rows_chg = 0
        a_dir = pred_root / arm
        file_shas = {}
        for seq in dev8:
            if arm == "F":
                txt = (f_dir / f"{seq}.txt").read_text(encoding="utf-8")
                sha = write_text_file(txt, a_dir / f"{seq}.txt")
            elif arm == "R":
                txt = (r_dir / f"{seq}.txt").read_text(encoding="utf-8")
                sha = write_text_file(txt, a_dir / f"{seq}.txt")
            else:
                bits = arm_bits_dev8[arm][seq]
                n_b_sw += int(np.sum(bits))
                tr = trace_output_ids(graphs_by_seq[seq], bits, f_raw_by_seq[seq])
                sha = write_text_file(tr["text"], a_dir / f"{seq}.txt")
                n_rows_chg += int(np.sum(tr["out_ids"] != graphs_by_seq[seq]["_f_pids"]))
            sig_parts.append(f"{seq}:{sha}")
            file_shas[seq] = sha
            total_locked_files += 1

        sig = sha256_text("|".join(sig_parts))
        if sig not in sig_to_canon:
            sig_to_canon[sig] = arm
            unique_to_score.append(arm)
        canon = sig_to_canon[sig]
        arm_provenance[arm] = {
            "signature_sha256": sig,
            "canonical_scored_arm": canon,
            "is_alias": (canon != arm),
            "n_b_switches": n_b_sw,
            "n_rows_changed": n_rows_chg,
            "file_sha256s": file_shas,
        }

    assert total_locked_files == 88
    lock_d_path = st_d / "stage_d_prediction_lock.json"
    write_json(
        lock_d_path,
        {
            "at": now(),
            "total_locked_files": total_locked_files,
            "unique_to_score": unique_to_score,
            "count_stratum_meta": count_meta,
            "arms": arm_provenance,
            "dev_gt_read_yet": False,
        },
    )

    # Persist blind dev8 graph/scores pack before touching GT
    with (st_d / "dev8_blind_bundle.pkl").open("wb") as f:
        pickle.dump(
            {
                "graphs_by_seq": graphs_by_seq,
                "feats_by_seq": feats_by_seq,
                "smooth_by_seq": smooth_by_seq,
                "head_scores_dev8": head_scores_dev8,
                "arm_bits_dev8": arm_bits_dev8,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # 5. NOW read/export dev8 GT cleanly in isolated CPU subprocess and score each unique output ONCE
    dev_gt_npz = st_d / "dev8_gt.npz"
    att_gt = run_subproc(
        "stage_d_export_dev8_gt",
        [
            str(SCORER_PY),
            str(ROOT / "scripts/s42_score_helper.py"),
            "export-gt",
            "--seqs",
            ",".join(dev8),
            "--out-npz",
            str(dev_gt_npz),
            "--tmp-dir",
            str(st_d / "_tmp_gt_dev8"),
        ],
        RUN / "attempts",
        cpu_only=True,
    )
    assert att_gt["returncode"] == 0, f"Stage D dev8 GT export failed: {att_gt}"

    scores_by_canon: dict[str, dict] = {}
    score_attempts: list[dict] = []
    scores_dir = st_d / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    for idx_u, canon in enumerate(unique_to_score):
        out_json = scores_dir / f"{canon}.json"
        eval_dir = st_d / f"eval_u{idx_u:02d}_{canon}"
        att = run_subproc(
            f"stage_d_score_{canon}",
            [
                str(SCORER_PY),
                str(ROOT / "scripts/s42_score_helper.py"),
                "score",
                "--tracker-root",
                str(pred_root),
                "--conditions",
                canon,
                "--seqs",
                ",".join(dev8),
                "--eval-dir",
                str(eval_dir),
                "--out-json",
                str(out_json),
            ],
            RUN / "attempts",
            cpu_only=True,
        )
        score_attempts.append(att)
        assert att["returncode"] == 0, f"Stage D scoring failed on {canon}: {att}"
        scores_by_canon[canon] = read_json(out_json)["scores"][canon]

    f_parity_diff = _check_dev8_f_parity(scores_by_canon["F"], dev8, spec)

    # 6. Evaluate the 9 conjunctive promotion gates (no rounding tolerance!)
    def _comb(arm: str) -> dict:
        return scores_by_canon[arm_provenance[arm]["canonical_scored_arm"]]["COMBINED_SEQ"]

    def _pseq(arm: str, seq: str) -> dict:
        return scores_by_canon[arm_provenance[arm]["canonical_scored_arm"]]["per_sequence"][seq]

    first10 = list(DEV_ORDER[:10])  # [F, R, B, JOIN, SMOOTH, EDGE, SOLO, END, HALF, COUNT]
    ref_arm = max(first10, key=lambda a: (float(_comb(a)["HOTA"]), -first10.index(a)))
    fixed_row_cands = [a for a in first10 if a != "R"]
    best_fixed_row_arm = max(fixed_row_cands, key=lambda a: (float(_comb(a)["HOTA"]), -fixed_row_cands.index(a)))

    phi_c = _comb("PHI")
    f_c = _comb("F")
    ref_c = _comb(ref_arm)

    phi_vs_f_wins = sum(1 for s in dev8 if float(_pseq("PHI", s)["HOTA"]) > float(_pseq("F", s)["HOTA"]))
    phi_vs_end_wins = sum(1 for s in dev8 if float(_pseq("PHI", s)["HOTA"]) > float(_pseq("END", s)["HOTA"]))

    gates = {
        "g1_phi_minus_f_hota_ge_1_00": (float(phi_c["HOTA"]) - float(f_c["HOTA"])) >= 1.00,
        "g2_phi_minus_f_assa_ge_1_50": (float(phi_c["AssA"]) - float(f_c["AssA"])) >= 1.50,
        "g3_phi_minus_f_idf1_ge_1_00": (float(phi_c["IDF1"]) - float(f_c["IDF1"])) >= 1.00,
        "g4_phi_minus_f_deta_ge_m030": (float(phi_c["DetA"]) - float(f_c["DetA"])) >= -0.30,
        "g5_phi_minus_f_idsw_le_0": (int(phi_c["IDSW"]) - int(f_c["IDSW"])) <= 0,
        "g6_phi_vs_f_strict_wins_ge_5": phi_vs_f_wins >= 5,
        "g7_phi_minus_ref_hota_ge_0_30": (float(phi_c["HOTA"]) - float(ref_c["HOTA"])) >= 0.30,
        "g8_phi_minus_ref_assa_ge_0_30": (float(phi_c["AssA"]) - float(ref_c["AssA"])) >= 0.30,
        "g9_phi_vs_end_strict_wins_ge_4": phi_vs_end_wins >= 4,
    }
    gates_passed_count = sum(1 for v in gates.values() if v)
    all_9_pass = gates_passed_count == 9
    decision = "REVIEW_ONLY_FOR_SEPARATE_CONFIRMATION" if all_9_pass else "CLOSE_S44_NO_RETUNE"

    # 7. Post-lock dev8 diagnostic Q computation (ONLY on locked predictions; ZERO recalibration!)
    gt_npz = np.load(dev_gt_npz)
    dev8_switch_rows: list[dict] = []
    dev8_disagree_q_summary = {"n_disagree_switches": 0, "sum_same_state_delta_q_phi_vs_end": 0.0, "n_pos_q": 0, "n_neg_q": 0, "n_zero_q": 0}

    for seq in dev8:
        fd = f_data_by_seq[seq]
        gr = graphs_by_seq[seq]
        mgt, g_cnt = match_f_rows_to_gt(fd, gt_npz[f"{seq}__frames"], gt_npz[f"{seq}__ids"], gt_npz[f"{seq}__boxes"], seq_lens[seq])
        # Compute oracle Q utilities per switch cleanly + same-state Q diff where PHI != END
        u_dev = compute_video_utility_labels(seq, gr, fd, mgt, g_cnt)
        pkts = gr["packets"]
        pkt_lens = [len(p["row_indices"]) for p in pkts]
        pkt_cnts = []
        for p in pkts:
            cnt = {}
            for ri in p["row_indices"]:
                gi = int(mgt[ri])
                if gi >= 0:
                    cnt[gi] = cnt.get(gi, 0) + 1
            pkt_cnts.append(cnt)

        # Evaluate weak components on dev8 for PHI vs END same-state counterfactual
        phi_b = arm_bits_dev8["PHI"][seq]
        end_b = arm_bits_dev8["END"][seq]
        same_state_dq = np.zeros(len(gr["switches"]), dtype=np.float64)
        for wc in gr["weak_components"]:
            if wc["m"] == 0:
                continue
            w_sws = [gr["switches"][idx] for idx in wc["switch_indices"]]
            eng = WeakCompIncrementalEngine(wc["packet_indices"], w_sws, gr["common_edges"], pkt_lens, pkt_cnts, g_cnt)
            base_bits = [int(end_b[idx]) for idx in wc["switch_indices"]]
            q_end_state = eng.set_bits(base_bits)
            for j, sw_idx in enumerate(wc["switch_indices"]):
                if phi_b[sw_idx] != end_b[sw_idx]:
                    q_new = eng.flip(j)
                    dq = q_new - q_end_state
                    same_state_dq[sw_idx] = dq
                    dev8_disagree_q_summary["n_disagree_switches"] += 1
                    dev8_disagree_q_summary["sum_same_state_delta_q_phi_vs_end"] += dq
                    if dq > 1e-12:
                        dev8_disagree_q_summary["n_pos_q"] += 1
                    elif dq < -1e-12:
                        dev8_disagree_q_summary["n_neg_q"] += 1
                    else:
                        dev8_disagree_q_summary["n_zero_q"] += 1
                    eng.flip(j)

        for si, sw in enumerate(gr["switches"]):
            # Record affected F/GT identities for case auditing
            aff_fids = sorted({pkts[u]["fid"] for (u, _v) in sw["edges_all"]} | {pkts[v]["fid"] for (_u, v) in sw["edges_all"]})
            aff_gids = sorted(
                {int(mgt[ri]) for (u, v) in sw["edges_all"] for pk in (u, v) for ri in pkts[pk]["row_indices"] if int(mgt[ri]) >= 0}
            )
            dev8_switch_rows.append(
                {
                    "seq": seq,
                    "switch_idx": si,
                    "weak_idx": sw["weak_idx"],
                    "w_key": sw["w_key"],
                    "n_f": sw["n_f"],
                    "n_b": sw["n_b"],
                    "type": sw["type"],
                    "has_true_gap_b_candidate": int(sw["has_true_gap_b_candidate"]),
                    "smooth_margin": float(smooth_by_seq[seq][si]),
                    "EDGE_score": float(head_scores_dev8["EDGE"][seq][si]),
                    "SOLO_score": float(head_scores_dev8["SOLO"][seq][si]),
                    "END_score": float(head_scores_dev8["END"][seq][si]),
                    "HALF_score": float(head_scores_dev8["HALF"][seq][si]),
                    "PHI_score": float(head_scores_dev8["PHI"][seq][si]),
                    "END_bit": int(end_b[si]),
                    "PHI_bit": int(phi_b[si]),
                    "COUNT_bit": int(count_bits[seq][si]),
                    "phi_label_diag_only": float(u_dev["labels"]["PHI"][si]),
                    "end_label_diag_only": float(u_dev["labels"]["END"][si]),
                    "same_state_dq_phi_over_end": float(same_state_dq[si]),
                    "affected_f_ids": "|".join(str(x) for x in aff_fids),
                    "affected_gt_ids": "|".join(str(x) for x in aff_gids),
                }
            )

    with (st_d / "dev8_post_lock_diag.pkl").open("wb") as f:
        pickle.dump({"dev8_switch_rows": dev8_switch_rows}, f, protocol=pickle.HIGHEST_PROTOCOL)

    wall_sec = time.perf_counter() - t0
    gpu_h = float(att_rev["elapsed_seconds"]) / 3600.0
    new_gib = float(dir_bytes(RUN) - disk_before) / (1024 ** 3)
    budget_ok = wall_sec <= 2.00 * 3600.0 and gpu_h <= 1.00 and new_gib <= 4.0

    summary = {
        "at": now(),
        "stage": "D",
        "decision": decision,
        "all_9_gates_passed": all_9_pass,
        "gates_passed_count": gates_passed_count,
        "gates": gates,
        "reference_arm": ref_arm,
        "best_fixed_row_arm": best_fixed_row_arm,
        "phi_vs_f_strict_wins": phi_vs_f_wins,
        "phi_vs_end_strict_wins": phi_vs_end_wins,
        "deltas": {
            "phi_minus_f_hota": float(phi_c["HOTA"]) - float(f_c["HOTA"]),
            "phi_minus_f_assa": float(phi_c["AssA"]) - float(f_c["AssA"]),
            "phi_minus_f_idf1": float(phi_c["IDF1"]) - float(f_c["IDF1"]),
            "phi_minus_f_deta": float(phi_c["DetA"]) - float(f_c["DetA"]),
            "phi_minus_f_idsw": int(phi_c["IDSW"]) - int(f_c["IDSW"]),
            "phi_minus_ref_hota": float(phi_c["HOTA"]) - float(ref_c["HOTA"]),
            "phi_minus_ref_assa": float(phi_c["AssA"]) - float(ref_c["AssA"]),
        },
        "f_parity_max_diff": f_parity_diff,
        "dev8_disagree_q_summary": dev8_disagree_q_summary,
        "wall_seconds": wall_sec,
        "gpu_seconds": float(att_rev["elapsed_seconds"]),
        "gpu_hours": gpu_h,
        "new_disk_gib": new_gib,
        "max_rss_mib": max_rss_mib(),
        "budget_ok": budget_ok,
        "per_sequence_graphs": per_seq_graph_stats,
        "arm_provenance": arm_provenance,
        "unique_scored_count": len(unique_to_score),
        "gpu_attempt": att_rev,
        "score_attempts": score_attempts,
    }
    write_json(st_d / "stage_d_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_sequence_graphs", "arm_provenance", "gpu_attempt", "score_attempts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage_d())
