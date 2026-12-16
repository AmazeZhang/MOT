#!/usr/bin/env python3
"""S45 Stage C: conditional dev8 96f smoke + GPU reverse, blind partition/features, lock 88 preds BEFORE dev GT, TrackEval & 9 gates."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s44_graph import parse_mot_txt  # noqa: E402
from s44_mk3 import replay_mk3_from_npz, write_text_file  # noqa: E402
from s45_common import (  # noqa: E402
    ALPHA,
    DATA,
    DIAG_ANCHOR_ARMS,
    NATIVE_ARMS,
    ROOT,
    RUN,
    S44_F_DIR,
    SAM_PY,
    SCORER_PY,
    dir_bytes,
    enforce_cpu_only,
    load_splits,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    sha256_bytes,
    sha256_file,
    targeted_gpu_preflight,
    write_json,
)
from s45_cut import decode_all_policies_from_pred_r  # noqa: E402
from s45_features import extract_pair_features_and_terms  # noqa: E402
from s45_fit import predict_s45_rewards  # noqa: E402
from s45_partition import build_s45_partition, render_anchor_only_output, render_partition_output  # noqa: E402

DANCE_TRAIN_ROOT = DATA / "datasets/dancetrack/train"
S26_DET_TRAIN = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209/detector_features/train"


def _verify_dev8_f_parity(f_scores: dict, dev8: list[str]) -> float:
    agg_txt = (ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/aggregate_metrics.csv").read_text(encoding="utf-8")
    seq_txt = (ROOT / "reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/per_sequence_metrics.csv").read_text(encoding="utf-8")
    agg_mk3 = {r["condition"]: r for r in csv.DictReader(io.StringIO(agg_txt))}["MK3"]
    seq_mk3 = {r["sequence"]: r for r in csv.DictReader(io.StringIO(seq_txt)) if r["condition"] == "MK3"}

    max_diff = 0.0
    for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
        max_diff = max(max_diff, abs(float(f_scores["COMBINED_SEQ"][m]) - float(agg_mk3[m])))
    for m in ("IDSW", "FP", "FN", "Frag"):
        assert int(f_scores["COMBINED_SEQ"][m]) == int(agg_mk3[m])
    for seq in dev8:
        for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
            max_diff = max(max_diff, abs(float(f_scores["per_sequence"][seq][m]) - float(seq_mk3[seq][m])))
        for m in ("IDSW", "FP", "FN", "Frag"):
            assert int(f_scores["per_sequence"][seq][m]) == int(seq_mk3[seq][m])
    assert max_diff <= 1e-9, f"Stage C dev8 F parity diff {max_diff} > 1e-9"
    return max_diff


def run_stage_c() -> int:
    enforce_cpu_only()
    t0 = time.perf_counter()
    st_b = read_json(RUN / "stage_b/stage_b_summary.json")
    assert st_b["decision"] == "PASS_TO_C", f"Cannot run Stage C: Stage B decision={st_b['decision']}"
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    seq_lens = lock_a["seq_lens"]
    _train32, dev8, _all40 = load_splits()

    st_c = RUN / "stage_c"
    st_c.mkdir(parents=True, exist_ok=True)
    disk_before = dir_bytes(RUN)

    # 1. Targeted GPU preflight & isolated 96f reverse smoke on dancetrack0012 (frames 1203..1108 -> internal 1..96)
    pre_smoke = targeted_gpu_preflight(st_c / "gpu_preflight_stage_c_smoke.json")
    sel_s = pre_smoke["selected"]
    smoke_dir = st_c / "smoke_0012_96f"
    smoke_trace_json = smoke_dir / "smoke_trace.json"

    att_smoke = run_subproc(
        "stage_c_smoke_0012_96f",
        [
            str(SAM_PY),
            str(ROOT / "scripts/s44_sam_reverse.py"),
            "--physical-gpu",
            str(sel_s["physical_index"]),
            "--expected-uuid",
            sel_s["uuid"],
            "--seqs",
            "dancetrack0012",
            "--cache-dir",
            str(smoke_dir / "cache"),
            "--meta-dir",
            str(smoke_dir / "meta"),
            "--f-start",
            "1108",
            "--f-end",
            "1203",
            "--smoke-trace-out",
            str(smoke_trace_json),
        ],
        RUN / "attempts",
        env_override={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": sel_s["uuid"]},
        cpu_only=False,
    )
    assert att_smoke["returncode"] == 0, f"Stage C 0012 96f smoke failed: {att_smoke}"

    # Verify smoke trace vs direct S26 offsets/boxes & images
    smoke_trace = json.loads(smoke_trace_json.read_text(encoding="utf-8"))
    assert len(smoke_trace["rows"]) == 96
    det_dir = S26_DET_TRAIN / "dancetrack0012"
    det_offsets = np.load(det_dir / "index.npz")["offsets"]
    det_sum = json.loads((det_dir / "summary.json").read_text(encoding="utf-8"))
    det_boxes = np.memmap(det_dir / "boxes.bin", dtype=np.float32, mode="r", shape=(int(det_sum["boxes"]), 5))
    img_files = sorted((DANCE_TRAIN_ROOT / "dancetrack0012/img1").glob("*.jpg"))
    for idx_r, row in enumerate(smoke_trace["rows"]):
        t_int = idx_r + 1
        phys = 1203 + 1 - t_int
        assert row["internal_t"] == t_int and row["phys_frame"] == phys
        assert row["img_name"] == img_files[phys - 1].name
        se, ee = int(det_offsets[phys - 1]), int(det_offsets[phys])
        assert row["det_offset_start"] == se and row["det_offset_end"] == ee
        raw_sha = sha256_bytes(np.array(det_boxes[se:ee], dtype=np.float32, copy=True).tobytes())
        assert row["raw_boxes_sha256"] == raw_sha

    smoke_npz = smoke_dir / "cache/dancetrack0012.npz"
    r_sm = replay_mk3_from_npz("dancetrack0012", smoke_npz, alpha=ALPHA, reverse_f_end=1203)
    assert r_sm["rows"] > 0
    write_text_file(r_sm["text"], smoke_dir / "R_smoke/dancetrack0012.txt")
    smoke_meta = read_json(smoke_dir / "meta/dancetrack0012.json")
    proj_dev8_gpu_h = 7565.0 / max(float(smoke_meta["fps"]), 0.1) / 3600.0
    assert float(smoke_meta["peak_vram_gib"]) <= 18.0 and proj_dev8_gpu_h <= 1.00

    # 2. Re-verify GPU preflight & run full dev8 reverse SAM 2.1 Large once
    pre_dev = targeted_gpu_preflight(st_c / "gpu_preflight_stage_c_dev8.json")
    sel_d = pre_dev["selected"]
    rev_cache_dir = st_c / "reverse_cache"
    rev_meta_dir = st_c / "reverse_meta"

    att_rev = run_subproc(
        "stage_c_reverse_dev8",
        [
            str(SAM_PY),
            str(ROOT / "scripts/s44_sam_reverse.py"),
            "--physical-gpu",
            str(sel_d["physical_index"]),
            "--expected-uuid",
            sel_d["uuid"],
            "--seqs",
            ",".join(dev8),
            "--cache-dir",
            str(rev_cache_dir),
            "--meta-dir",
            str(rev_meta_dir),
            "--skip-existing",
        ],
        RUN / "attempts",
        env_override={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": sel_d["uuid"]},
        cpu_only=False,
    )
    assert att_rev["returncode"] == 0, f"Stage C dev8 reverse failed: {att_rev}"

    # 3. CPU decode R, build blind dev8 partitions & features, predict with final train32 model, and LOCK ALL 88 files BEFORE dev8 GT!
    with (RUN / "stage_b/final_model_train32.pkl").open("rb") as f:
        fin_model = pickle.load(f)["model"]

    r_native_dir = st_c / "native_r"
    parts_dev: dict[str, dict] = {}
    terms_dev: dict[str, list[dict]] = {}
    feats_dev: dict[str, np.ndarray] = {}
    decoded_dev: dict[str, dict] = {}
    f_data_dev: dict[str, dict] = {}
    r_data_dev: dict[str, dict] = {}
    dev_graph_stats: list[dict] = []

    for seq in dev8:
        slen = int(seq_lens[seq])
        rep_r = replay_mk3_from_npz(seq, rev_cache_dir / f"{seq}.npz", alpha=ALPHA, reverse_f_end=slen)
        write_text_file(rep_r["text"], r_native_dir / f"{seq}.txt")
        fd = parse_mot_txt(S44_F_DIR / f"{seq}.txt")
        rd = parse_mot_txt(r_native_dir / f"{seq}.txt")
        pt = build_s45_partition(seq, fd, rd, slen)
        ft = extract_pair_features_and_terms(pt, fd, rd)
        masses = np.array([t["mass"] for t in ft["terms"]], dtype=np.float64)
        _yhat, pr = predict_s45_rewards(ft["features_23"], masses, fin_model)
        decs = decode_all_policies_from_pred_r(pt, ft["terms"], pr)

        parts_dev[seq] = pt
        terms_dev[seq] = ft["terms"]
        feats_dev[seq] = ft["features_23"]
        decoded_dev[seq] = decs
        f_data_dev[seq] = fd
        r_data_dev[seq] = rd
        dev_graph_stats.append(
            {
                "seq": seq,
                "frames": slen,
                "n_f_rows": pt["n_f_rows"],
                "n_r_rows": pt["n_r_rows"],
                "n_anchors": pt["n_anchors"],
                "n_cells": pt["n_cells"],
                "n_anchored_cells": pt["n_anchored_cells"],
                "has_extra_cell": pt["has_extra_cell"],
                "n_groups": len(pt["cell_groups"]),
                "total_terms": len(ft["terms"]),
                "r_sha256": rd["sha256"],
            }
        )

    all_11 = list(NATIVE_ARMS) + list(DIAG_ANCHOR_ARMS)
    assert len(all_11) == 11
    pred_root = st_c / "predictions"
    sig_to_canon: dict[str, str] = {}
    unique_to_score: list[str] = []
    arm_provenance: dict[str, dict] = {}
    per_seq_arm_stats: dict[tuple[str, str], dict] = {}
    total_locked = 0

    for arm in all_11:
        sig_parts = []
        file_shas = {}
        c_dir = pred_root / arm
        c_dir.mkdir(parents=True, exist_ok=True)
        tot_r_cells = 0
        tot_chg = 0
        tot_ov = 0
        tot_cov = 0
        for seq in dev8:
            pt = parts_dev[seq]
            fd = f_data_dev[seq]
            rd = r_data_dev[seq]
            if arm in NATIVE_ARMS:
                bits = decoded_dev[seq][arm]["bits"]
                ren = render_partition_output(pt, fd, rd, bits)
            else:
                src_k = arm.replace("ANCHOR_", "")
                bits = decoded_dev[seq][src_k]["bits"]
                ares = render_anchor_only_output(pt, fd, rd, bits)
                ren = {
                    "text": ares["text"],
                    "sha256": ares["sha256"],
                    "rows": ares["rows"],
                    "changed_rows_vs_f": 0,
                    "same_frame_iou_ge080_pairs": 0,
                    "same_frame_cross_dir_iou_ge080_pairs": 0,
                }
            (c_dir / f"{seq}.txt").write_text(ren["text"], encoding="utf-8")
            sig_parts.append(f"{seq}:{ren['sha256']}")
            file_shas[seq] = ren["sha256"]
            total_locked += 1
            tot_r_cells += int(sum(bits))
            tot_chg += int(ren["changed_rows_vs_f"])
            tot_ov += int(ren["same_frame_iou_ge080_pairs"])
            tot_cov += int(ren["same_frame_cross_dir_iou_ge080_pairs"])
            per_seq_arm_stats[(arm, seq)] = {
                "n_r_cells": int(sum(bits)),
                "rows": int(ren["rows"]),
                "changed_rows_vs_f": int(ren["changed_rows_vs_f"]),
                "same_frame_iou_ge080_pairs": int(ren["same_frame_iou_ge080_pairs"]),
                "same_frame_cross_dir_iou_ge080_pairs": int(ren["same_frame_cross_dir_iou_ge080_pairs"]),
            }

        sig_sha = hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()
        if sig_sha not in sig_to_canon:
            sig_to_canon[sig_sha] = arm
            unique_to_score.append(arm)
        canon = sig_to_canon[sig_sha]
        arm_provenance[arm] = {
            "signature_sha256": sig_sha,
            "canonical_scored_arm": canon,
            "is_alias": (canon != arm),
            "n_r_cells": tot_r_cells,
            "changed_rows_vs_f": tot_chg,
            "same_frame_iou_ge080_pairs": tot_ov,
            "same_frame_cross_dir_iou_ge080_pairs": tot_cov,
            "file_sha256s": file_shas,
        }

    assert total_locked == 88
    write_json(
        st_c / "stage_c_prediction_lock.json",
        {"at": now(), "total_locked_files": total_locked, "unique_to_score": unique_to_score, "arms": arm_provenance},
    )
    with (st_c / "stage_c_dev8_bundle.pkl").open("wb") as f:
        pickle.dump(
            {"parts_dev": parts_dev, "decoded_dev": decoded_dev, "per_seq_arm_stats": per_seq_arm_stats},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # 4. Score EACH unique output ONCE via isolated TrackEval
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
        assert att["returncode"] == 0, f"Stage C scoring failed on {canon}: {att}"
        scores_by_canon[canon] = read_json(out_json)["scores"][canon]

    def _sc(arm: str) -> dict:
        return scores_by_canon[arm_provenance[arm]["canonical_scored_arm"]]

    f_parity_diff = _verify_dev8_f_parity(_sc("F"), dev8)

    # 5. Evaluate 9 conjunctive Stage C gates
    controls_6 = ["F", "R", "VIDEO", "GROUP", "SPLIT", "FLAT"]
    best_ctrl = max(controls_6, key=lambda a: (float(_sc(a)["COMBINED_SEQ"]["HOTA"]), -controls_6.index(a)))
    bc_c = _sc(best_ctrl)["COMBINED_SEQ"]
    cut_c = _sc("CUT")["COMBINED_SEQ"]
    f_c = _sc("F")["COMBINED_SEQ"]
    acut_c = _sc("ANCHOR_CUT")["COMBINED_SEQ"]
    aspl_c = _sc("ANCHOR_SPLIT")["COMBINED_SEQ"]

    cut_vs_f_wins = sum(1 for s in dev8 if float(_sc("CUT")["per_sequence"][s]["HOTA"]) > float(_sc("F")["per_sequence"][s]["HOTA"]))

    gates = {
        "g1_cut_minus_f_hota_ge_1_00": (float(cut_c["HOTA"]) - float(f_c["HOTA"])) >= 1.00,
        "g2_cut_minus_f_assa_ge_1_50": (float(cut_c["AssA"]) - float(f_c["AssA"])) >= 1.50,
        "g3_cut_minus_f_idf1_ge_1_00": (float(cut_c["IDF1"]) - float(f_c["IDF1"])) >= 1.00,
        "g4_cut_minus_f_deta_ge_m030": (float(cut_c["DetA"]) - float(f_c["DetA"])) >= -0.30,
        "g5_cut_minus_f_idsw_le_0": (int(cut_c["IDSW"]) - int(f_c["IDSW"])) <= 0,
        "g6_cut_vs_f_strict_wins_ge_5": cut_vs_f_wins >= 5,
        "g7_cut_minus_best_ctrl_hota_ge_0_30": (float(cut_c["HOTA"]) - float(bc_c["HOTA"])) >= 0.30,
        "g8_cut_minus_best_ctrl_assa_ge_0_30": (float(cut_c["AssA"]) - float(bc_c["AssA"])) >= 0.30,
        "g9_anchor_cut_minus_anchor_split_assa_strict": float(acut_c["AssA"]) > float(aspl_c["AssA"]),
    }
    all_9 = all(gates.values())
    decision = "STOP_REVIEW_ONLY" if all_9 else "CLOSE_S45_NO_RETUNE"

    wall_sec = time.perf_counter() - t0
    gpu_h = (float(att_smoke["elapsed_seconds"]) + float(att_rev["elapsed_seconds"])) / 3600.0
    new_gib = float(dir_bytes(RUN) - disk_before) / (1024 ** 3)
    budget_ok = wall_sec <= 1.75 * 3600.0 and gpu_h <= 1.00 and new_gib <= 4.0

    summary = {
        "at": now(),
        "stage": "C",
        "decision": decision,
        "all_9_gates_passed": all_9,
        "gates_passed_count": sum(1 for v in gates.values() if v),
        "gates": gates,
        "best_native_control": best_ctrl,
        "cut_vs_f_strict_wins": cut_vs_f_wins,
        "deltas": {
            "cut_minus_f_hota": float(cut_c["HOTA"]) - float(f_c["HOTA"]),
            "cut_minus_f_assa": float(cut_c["AssA"]) - float(f_c["AssA"]),
            "cut_minus_f_idf1": float(cut_c["IDF1"]) - float(f_c["IDF1"]),
            "cut_minus_f_deta": float(cut_c["DetA"]) - float(f_c["DetA"]),
            "cut_minus_f_idsw": int(cut_c["IDSW"]) - int(f_c["IDSW"]),
            "cut_minus_best_ctrl_hota": float(cut_c["HOTA"]) - float(bc_c["HOTA"]),
            "cut_minus_best_ctrl_assa": float(cut_c["AssA"]) - float(bc_c["AssA"]),
            "anchor_cut_minus_anchor_split_assa": float(acut_c["AssA"]) - float(aspl_c["AssA"]),
        },
        "dev8_f_parity_max_diff": f_parity_diff,
        "smoke_0012_96f": {**smoke_meta, "projected_dev8_gpu_h": proj_dev8_gpu_h, "subproc_wall_s": att_smoke["elapsed_seconds"]},
        "wall_seconds": wall_sec,
        "gpu_hours": gpu_h,
        "new_disk_gib": new_gib,
        "max_rss_mib": max_rss_mib(),
        "budget_ok": budget_ok,
        "dev_graph_stats": dev_graph_stats,
        "arm_provenance": arm_provenance,
        "unique_scored_count": len(unique_to_score),
        "attempts": [att_smoke, att_rev, *score_attempts],
    }
    write_json(st_c / "stage_c_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("dev_graph_stats", "arm_provenance", "attempts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage_c())
