#!/usr/bin/env python3
"""S40 SCORE stage: Official TrackEval scoring + anchor parity + per-GT CLEAR reconciliation (CPU-only)."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from s40_common import (
    ARMS,
    DANCE_ROOT,
    RUN,
    S36_REV2_ANCHOR_CSV,
    STRONGEST_POOL,
    enforce_cpu_only,
    now,
    read_json,
    splits,
    write_json,
)


def _remapping_for_seq(dataset, raw_data: dict, cls_name: str = "pedestrian") -> tuple[list[int], list[int]]:
    """Mirror TrackEval MotChallenge2DBox.get_preprocessed_seq_data ID remapping to retain original IDs."""
    # Recompute exact unique_gt_ids & unique_tracker_ids before contiguous remapping.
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
        tracker_classes = raw_data["tracker_classes"][t]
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


def _replay_clear_per_gt_frame(data: dict, orig_gt_ids: list[int], orig_trk_ids: list[int], threshold: float = 0.5) -> tuple[dict, int]:
    """Replay TrackEval CLEAR matching and emit per-(frame, orig_gt_id) state."""
    num_gt_ids = int(data["num_gt_ids"])
    prev_tracker_id = np.full(num_gt_ids, np.nan)
    prev_timestep_tracker_id = np.full(num_gt_ids, np.nan)
    last_matched_frame = np.full(num_gt_ids, -1, dtype=np.int64)
    last_matched_box = [None] * num_gt_ids
    last_matched_iou = [None] * num_gt_ids

    per_gt_frame = {}
    idsw_count = 0

    for t in range(int(data["num_timesteps"])):
        frame = t + 1
        gt_ids_t = data["gt_ids"][t]
        tracker_ids_t = data["tracker_ids"][t]
        gt_dets_t = data["gt_dets"][t]
        trk_dets_t = data["tracker_dets"][t]
        similarity = data["similarity_scores"][t]

        matched_map = {}
        if len(gt_ids_t) > 0 and len(tracker_ids_t) > 0:
            score_matrix = 1000 * (tracker_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]]) + similarity
            score_matrix[similarity < threshold - np.finfo("float").eps] = 0
            rows, cols = linear_sum_assignment(-score_matrix)
            keep = score_matrix[rows, cols] > np.finfo("float").eps
            for r, c in zip(rows[keep], cols[keep]):
                matched_map[int(gt_ids_t[r])] = (int(tracker_ids_t[c]), float(similarity[r, c]), trk_dets_t[c].tolist())

        matched_gt_list = []
        matched_trk_list = []
        for idx_g, g_val in enumerate(gt_ids_t):
            g_int = int(g_val)
            orig_gid = int(orig_gt_ids[g_int])
            prev_trk = None if np.isnan(prev_tracker_id[g_int]) else int(prev_tracker_id[g_int])
            prev_trk_orig = None if prev_trk is None else int(orig_trk_ids[prev_trk])
            prior_fr = None if last_matched_frame[g_int] < 0 else int(last_matched_frame[g_int] + 1)
            gt_box = gt_dets_t[idx_g].tolist()

            if g_int in matched_map:
                trk_int, iou_val, trk_box = matched_map[g_int]
                trk_orig = int(orig_trk_ids[trk_int])
                is_idsw = (prev_trk is not None) and (trk_int != prev_trk)
                is_cont = (prev_trk is not None) and (trk_int == prev_trk)
                if is_idsw:
                    idsw_count += 1
                per_gt_frame[(frame, orig_gid)] = {
                    "matched": True,
                    "gt_box_xywh": [float(x) for x in gt_box],
                    "tracker_id": trk_orig,
                    "pred_box_xywh": [float(x) for x in trk_box],
                    "iou": iou_val,
                    "prev_tracker_id": prev_trk_orig,
                    "prior_matched_frame": prior_fr,
                    "prior_pred_box_xywh": last_matched_box[g_int],
                    "prior_iou": last_matched_iou[g_int],
                    "is_idsw": is_idsw,
                    "is_cont": is_cont,
                }
                matched_gt_list.append(g_int)
                matched_trk_list.append(trk_int)
                last_matched_frame[g_int] = t
                last_matched_box[g_int] = [float(x) for x in trk_box]
                last_matched_iou[g_int] = iou_val
            else:
                per_gt_frame[(frame, orig_gid)] = {
                    "matched": False,
                    "gt_box_xywh": [float(x) for x in gt_box],
                    "tracker_id": None,
                    "pred_box_xywh": None,
                    "iou": None,
                    "prev_tracker_id": prev_trk_orig,
                    "prior_matched_frame": prior_fr,
                    "prior_pred_box_xywh": last_matched_box[g_int],
                    "prior_iou": last_matched_iou[g_int],
                    "is_idsw": False,
                    "is_cont": False,
                }

        if matched_gt_list:
            mg = np.asarray(matched_gt_list, dtype=np.int32)
            mt = np.asarray(matched_trk_list, dtype=np.int32)
            prev_tracker_id[mg] = mt
        prev_timestep_tracker_id[:] = np.nan
        if matched_gt_list:
            prev_timestep_tracker_id[np.asarray(matched_gt_list, dtype=np.int32)] = np.asarray(matched_trk_list, dtype=np.int32)

    return per_gt_frame, idsw_count


def _reconcile_pair(base_name: str, method_name: str, seqs: list[str], replay_data: dict, official_scores: dict) -> dict:
    per_seq = {}
    cases = {"new_idsw": None, "removed_idsw": None, "same_correct_continuation": None}
    totals = {
        "total_gt_frames": 0,
        "both_matched": 0,
        "baseline_only_matched": 0,
        "m3_only_matched": 0,
        "both_unmatched": 0,
        "new_idsw": 0,
        "removed_idsw": 0,
        "shared_idsw": 0,
        "same_correct_continuation_count": 0,
    }

    for seq in sorted(seqs):
        base_map = replay_data[base_name][seq]["per_gt_frame"]
        meth_map = replay_data[method_name][seq]["per_gt_frame"]
        assert set(base_map.keys()) == set(meth_map.keys()), f"GT frame key mismatch on {seq} ({base_name} vs {method_name})"

        seq_cnt = {k: 0 for k in totals}
        for key in sorted(base_map.keys()):
            fr, orig_gid = key
            b = base_map[key]
            m = meth_map[key]
            seq_cnt["total_gt_frames"] += 1
            if b["matched"] and m["matched"]:
                seq_cnt["both_matched"] += 1
            elif b["matched"] and not m["matched"]:
                seq_cnt["baseline_only_matched"] += 1
            elif not b["matched"] and m["matched"]:
                seq_cnt["m3_only_matched"] += 1
            else:
                seq_cnt["both_unmatched"] += 1

            b_sw = b["is_idsw"]
            m_sw = m["is_idsw"]
            if (not b_sw) and m_sw:
                seq_cnt["new_idsw"] += 1
                cat = "new_idsw"
            elif b_sw and (not m_sw):
                seq_cnt["removed_idsw"] += 1
                cat = "removed_idsw"
            elif b_sw and m_sw:
                seq_cnt["shared_idsw"] += 1
                cat = None
            elif b["is_cont"] and m["is_cont"] and (b["tracker_id"] == m["tracker_id"]) and (b["prev_tracker_id"] == m["prev_tracker_id"]):
                seq_cnt["same_correct_continuation_count"] += 1
                cat = "same_correct_continuation"
            else:
                cat = None

            if cat is not None and cases[cat] is None:
                cases[cat] = {
                    "case_id": f"s40_{method_name}_vs_{base_name}_{cat}_{seq}_f{fr}_gt{orig_gid}",
                    "comparison": f"{method_name}_vs_{base_name}",
                    "stratum": cat,
                    "sequence": seq,
                    "frame": fr,
                    "original_gt_id": orig_gid,
                    "gt_box_xywh": b["gt_box_xywh"],
                    "baseline": b,
                    "method": m,
                    "source_locators": [
                        f"predictions/{base_name}/{seq}.txt#frame={fr}",
                        f"predictions/{method_name}/{seq}.txt#frame={fr}",
                        f"datasets/dancetrack/train/{seq}/gt/gt.txt#frame={fr},gt_id={orig_gid}",
                    ],
                }

        off_b = official_scores[base_name]["per_sequence"][seq]
        off_m = official_scores[method_name]["per_sequence"][seq]
        net_clear = seq_cnt["new_idsw"] - seq_cnt["removed_idsw"]
        net_off = int(off_m["IDSW"]) - int(off_b["IDSW"])
        assert net_clear == net_off, f"CLEAR net diff mismatch {seq}: {net_clear} != {net_off}"
        seq_cnt["official_idsw_baseline"] = int(off_b["IDSW"])
        seq_cnt["official_idsw_method"] = int(off_m["IDSW"])
        seq_cnt["official_idsw_delta"] = net_off
        seq_cnt["metric_deltas_method_minus_base"] = {
            k: (float(off_m[k]) - float(off_b[k]) if isinstance(off_m[k], float) else int(off_m[k]) - int(off_b[k]))
            for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")
        }
        per_seq[seq] = seq_cnt
        for k in totals:
            totals[k] += seq_cnt[k]

    off_cb = official_scores[base_name]["COMBINED_SEQ"]
    off_cm = official_scores[method_name]["COMBINED_SEQ"]
    assert (totals["new_idsw"] - totals["removed_idsw"]) == (int(off_cm["IDSW"]) - int(off_cb["IDSW"]))

    return {
        "pair": f"{method_name}_vs_{base_name}",
        "combined": {
            **totals,
            "official_idsw_baseline": int(off_cb["IDSW"]),
            "official_idsw_method": int(off_cm["IDSW"]),
            "official_idsw_delta": int(off_cm["IDSW"]) - int(off_cb["IDSW"]),
            "metric_deltas_method_minus_base": {
                k: (float(off_cm[k]) - float(off_cb[k]) if isinstance(off_cm[k], float) else int(off_cm[k]) - int(off_cb[k]))
                for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")
            },
        },
        "per_sequence": per_seq,
        "cases": {k: (v if v is not None else {"status": "EMPTY_ZERO_COUNT", "count": 0}) for k, v in cases.items()},
    }


def main():
    enforce_cpu_only()
    t0 = time.perf_counter()

    fit_p = RUN / "fit_summary.json"
    assert fit_p.exists() and read_json(fit_p).get("passed") is True, "FIT must pass before SCORE"

    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    sp = splits()
    dev8 = sorted(sp["dev8"])
    pred_root = RUN / "predictions"
    eval_dir = RUN / "official_dev8"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)

    data_root = DANCE_ROOT / "train"
    scores = evaluate_trackers(pred_root, list(ARMS), dev8, eval_dir, data_root=data_root)

    # 1. Mandatory anchor parity check on M3 vs S36-rev2 dev8_internal_metrics.csv BEFORE interpreting new arms
    anchor_row = None
    with S36_REV2_ANCHOR_CSV.open() as f:
        for r in csv.DictReader(f):
            if r["condition"] == "A2_S0_M3_ONLINE":
                anchor_row = r
                break
    assert anchor_row is not None, "Missing A2_S0_M3_ONLINE in S36-rev2 anchor CSV"

    m3_obs = scores["M3"]["COMBINED_SEQ"]
    ratio_diffs = {
        k: abs(float(m3_obs[k]) - float(anchor_row[k]))
        for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA")
    }
    count_diffs = {
        k: int(m3_obs[k]) - int(anchor_row[k])
        for k in ("IDSW", "FP", "FN", "Frag")
    }
    anchor_parity_ok = all(v <= 1e-5 for v in ratio_diffs.values()) and all(v == 0 for v in count_diffs.values())
    assert anchor_parity_ok, f"Anchor parity failed! ratio_diffs={ratio_diffs} count_diffs={count_diffs}"

    # 2. Identify strongest simple control C among {A0, A1, SCALE, MIX, LIN22} (ties broken in listed order)
    strongest_arm = max(STRONGEST_POOL, key=lambda c: (float(scores[c]["COMBINED_SEQ"]["HOTA"]), -STRONGEST_POOL.index(c)))
    strongest_m = scores[strongest_arm]["COMBINED_SEQ"]

    # 3. Run TrackEval dataset preprocessing + CLEAR event verification across all 7 arms & detailed per-GT replay
    dataset = trackeval_dataset(pred_root, eval_dir, data_root=data_root, conditions=list(ARMS))
    clear_summary = {}
    gt_sigs = {}
    replay_data = {}
    id_remapping_ref = {}

    for cond in ARMS:
        clear_summary[cond] = {}
        gt_sigs[cond] = {}
        replay_data[cond] = {}
        if cond in ("A0", strongest_arm, "M3"):
            id_remapping_ref[cond] = {}
        for seq in dev8:
            raw_data = dataset.get_raw_seq_data(cond, seq)
            data = dataset.get_preprocessed_seq_data(raw_data, "pedestrian")
            gt_sigs[cond][seq] = hashlib.sha256(
                json.dumps([(ids.tolist(), boxes.tolist()) for ids, boxes in zip(data["gt_ids"], data["gt_dets"])], separators=(",", ":")).encode()
            ).hexdigest()
            trace = clear_event_trace(data)
            assert len(trace["idsw_events"]) == int(scores[cond]["per_sequence"][seq]["IDSW"])
            clear_summary[cond][seq] = {
                "idsw": len(trace["idsw_events"]),
                "high_overlap_iou030": sum(r["heavy_gt_overlap_iou030"] for r in trace["idsw_events"]),
                "after_gap": sum((r["gap_unmatched_frames"] or 0) > 0 for r in trace["idsw_events"]),
            }
            if cond in ("A0", strongest_arm, "M3"):
                orig_gids, orig_tids = _remapping_for_seq(dataset, raw_data, "pedestrian")
                per_gt_fr, r_idsw = _replay_clear_per_gt_frame(data, orig_gids, orig_tids)
                assert r_idsw == int(scores[cond]["per_sequence"][seq]["IDSW"]), f"Replay IDSW mismatch {cond}/{seq}"
                replay_data[cond][seq] = {"per_gt_frame": per_gt_fr}
                id_remapping_ref[cond][seq] = {
                    "internal_to_original_gt_id": orig_gids,
                    "internal_to_original_tracker_id": orig_tids,
                }

    rec_vs_a0 = _reconcile_pair("A0", "M3", dev8, replay_data, scores)
    rec_vs_c = _reconcile_pair(strongest_arm, "M3", dev8, replay_data, scores) if strongest_arm != "A0" else rec_vs_a0

    # 4. Evaluate frozen Stage 1 Gate (requirements_all)
    nc_obs = scores["NO_CONTEXT"]["COMBINED_SEQ"]
    d_hota_c = float(m3_obs["HOTA"]) - float(strongest_m["HOTA"])
    d_assa_c = float(m3_obs["AssA"]) - float(strongest_m["AssA"])
    d_idf1_c = float(m3_obs["IDF1"]) - float(strongest_m["IDF1"])
    d_hota_nc = float(m3_obs["HOTA"]) - float(nc_obs["HOTA"])
    seq_wins_vs_c = sum(
        1 for seq in dev8
        if float(scores["M3"]["per_sequence"][seq]["HOTA"]) > float(scores[strongest_arm]["per_sequence"][seq]["HOTA"])
    )

    gate_checks = {
        "M3_minus_C_HOTA_ge_050": d_hota_c >= 0.50,
        "M3_minus_C_AssA_ge_000": d_assa_c >= 0.0,
        "M3_minus_C_IDF1_ge_000": d_idf1_c >= 0.0,
        "M3_strict_seq_wins_vs_C_ge_6": seq_wins_vs_c >= 6,
        "M3_minus_NO_CONTEXT_HOTA_ge_020": d_hota_nc >= 0.20,
    }
    gate_passed = all(gate_checks.values())
    decision = "ELIGIBLE_FOR_RESEARCH_REVIEW_ONLY" if gate_passed else "STOP_MECHANISM_ROUTE_NO_RETUNING"

    payload = {
        "at": now(),
        "stage": "SCORE",
        "status": "PASS",
        "passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "anchor_parity": {
            "passed": anchor_parity_ok,
            "reference_hota": float(anchor_row["HOTA"]),
            "observed_hota": float(m3_obs["HOTA"]),
            "ratio_abs_diffs": ratio_diffs,
            "count_diffs": count_diffs,
        },
        "strongest_simple_control": strongest_arm,
        "gate": {
            "passed": gate_passed,
            "decision": decision,
            "checks": gate_checks,
            "deltas": {
                "M3_minus_C_HOTA": d_hota_c,
                "M3_minus_C_AssA": d_assa_c,
                "M3_minus_C_IDF1": d_idf1_c,
                "M3_strict_seq_wins_vs_C": seq_wins_vs_c,
                "M3_minus_NO_CONTEXT_HOTA": d_hota_nc,
            },
        },
        "scores": scores,
        "clear_overlap": clear_summary,
        "gt_sigs": gt_sigs,
        "reconciliation_M3_vs_A0": rec_vs_a0,
        "reconciliation_M3_vs_C": rec_vs_c,
    }
    write_json(RUN / "score_summary.json", payload)
    write_json(RUN / "reconciliation_id_maps.json", id_remapping_ref)
    print("S40 SCORE PASS:", json.dumps({
        "strongest_C": strongest_arm,
        "C_HOTA": strongest_m["HOTA"],
        "M3_HOTA": m3_obs["HOTA"],
        "NO_CONTEXT_HOTA": nc_obs["HOTA"],
        "gate_passed": gate_passed,
        "decision": decision,
        "gate_checks": gate_checks,
    }, indent=2))


if __name__ == "__main__":
    main()
