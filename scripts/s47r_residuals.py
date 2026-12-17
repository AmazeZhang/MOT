#!/usr/bin/env python3
"""S47 v1.1 Stage C descriptive residual diagnostics: exact post-preproc CLEAR replay, birth checks, flags, & chronological worst cases."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from s36_engine import SeqDetections, seq_paths
from s47r_common import (
    DANCE_TRAIN_ROOT,
    EXECUTION_ORDER,
    RUN,
    TRACKEVAL_ROOT,
    box_iou_matrix_f64,
    seq_info,
)


def _gap_bin(gap: int) -> str:
    if gap == 0:
        return "0"
    if 1 <= gap <= 6:
        return "1-6"
    if 7 <= gap <= 15:
        return "7-15"
    if 16 <= gap <= 25:
        return "16-25"
    return "26+"


def _load_ledger(arm: str, seq: str) -> dict[str, Any]:
    p = RUN / "stage_b/ledgers" / arm / f"{seq}_ledger.json.gz"
    with gzip.open(p, "rt", encoding="utf-8") as gf:
        return json.load(gf)


def _load_cache_det_map(arm: str, seq: str) -> tuple[dict[tuple[int, int], int], dict[int, list[tuple[int, int]]], dict[tuple[int, int], int]]:
    npz = np.load(RUN / "stage_b/caches" / arm / f"{seq}.npz")
    frames = npz["frames"].astype(np.int32)
    tids = npz["tids"].astype(np.int32)
    det_ids = npz["det_ids"].astype(np.int32)
    ft_to_det: dict[tuple[int, int], int] = {}
    by_f: dict[int, list[tuple[int, int]]] = {}
    fd_to_tid: dict[tuple[int, int], int] = {}
    for fr, tid, did in zip(frames.tolist(), tids.tolist(), det_ids.tolist()):
        ft_to_det[(fr, tid)] = did
        by_f.setdefault(fr, []).append((tid, did))
        if did >= 0:
            fd_to_tid[(fr, did)] = tid
    return ft_to_det, by_f, fd_to_tid


def build_uniform_det_gt_maps(gt_npz: Any, dev8: list[str]) -> dict[str, dict[str, Any]]:
    """Compute uniform 1-to-1 Hungarian IoU>=0.50 (S26 >=0.20 dets vs GT) and single-box ownership GT maps."""
    out: dict[str, dict[str, Any]] = {}
    for seq in dev8:
        w, h, slen = seq_info(seq)
        img_wh = (w, h)
        _, feat_dir = seq_paths("train", seq)
        det_reader = SeqDetections(feat_dir)

        gt_f = gt_npz[f"{seq}__frames"].astype(np.int32)
        gt_i = gt_npz[f"{seq}__ids"].astype(np.int32)
        gt_b = gt_npz[f"{seq}__boxes"].astype(np.float64)

        gt_by_f: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for f in np.unique(gt_f):
            fi = int(f)
            m = gt_f == f
            gids = gt_i[m]
            gbxs = gt_b[m]
            ord_g = np.argsort(gids, kind="mergesort")
            gt_by_f[fi] = (gids[ord_g], gbxs[ord_g])

        det_to_gt_1to1: dict[tuple[int, int], int] = {}
        gt_to_det_1to1: dict[tuple[int, int], int] = {}
        eligible_gt_frames = 0
        detector_miss_frames = 0
        gt_cand_avail: set[tuple[int, int]] = set()

        for f in range(1, slen + 1):
            arr = det_reader.get(f, img_wh)
            if len(arr) > 0:
                arr64 = np.asarray(arr, dtype=np.float64)
                keep = arr64[:, 4] >= 0.20
                d_ids = np.where(keep)[0].astype(np.int32)
                d_bxs = arr64[keep, :4]
            else:
                d_ids = np.zeros((0,), dtype=np.int32)
                d_bxs = np.zeros((0, 4), dtype=np.float64)

            if f not in gt_by_f:
                continue
            gids, gbxs = gt_by_f[f]
            eligible_gt_frames += int(len(gids))

            if len(d_bxs) == 0:
                detector_miss_frames += int(len(gids))
                continue

            iou = box_iou_matrix_f64(d_bxs, gbxs)
            max_g = iou.max(axis=0)
            for gi_pos, gid in enumerate(gids.tolist()):
                if float(max_g[gi_pos]) >= 0.50:
                    gt_cand_avail.add((f, int(gid)))
                else:
                    detector_miss_frames += 1

            ri, ci = linear_sum_assignment(-iou)
            for r, c in zip(ri, ci):
                if float(iou[r, c]) >= 0.50:
                    did = int(d_ids[r])
                    gid = int(gids[c])
                    det_to_gt_1to1[(f, did)] = gid
                    gt_to_det_1to1[(f, gid)] = did

        out[seq] = {
            "img_wh": img_wh,
            "seq_len": slen,
            "gt_by_f": gt_by_f,
            "det_to_gt_1to1": det_to_gt_1to1,
            "gt_to_det_1to1": gt_to_det_1to1,
            "eligible_gt_frames": eligible_gt_frames,
            "detector_miss_frames": detector_miss_frames,
            "gt_cand_avail": gt_cand_avail,
        }
    return out


def _single_box_owner(box_xyxy: np.ndarray, gids: np.ndarray, gbxs: np.ndarray) -> int | None:
    if len(gids) == 0:
        return None
    iou = box_iou_matrix_f64(box_xyxy.reshape(1, 4), gbxs)[0]
    best_i = -1
    best_v = 0.50 - 1e-15
    for idx, val in enumerate(iou.tolist()):
        if val >= 0.50 and (best_i < 0 or val > best_v or (val == best_v and int(gids[idx]) < int(gids[best_i]))):
            best_i = idx
            best_v = val
    return int(gids[best_i]) if best_i >= 0 else None


def _parse_mix_rows_by_frame(arm: str, seq: str) -> dict[int, dict[int, np.ndarray]]:
    p = RUN / "stage_b/predictions" / f"{arm}_MIX" / f"{seq}.txt"
    by_f: dict[int, dict[int, np.ndarray]] = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ps = ln.split(",")
        fr = int(ps[0])
        tid = int(ps[1])
        x, y, w, h = float(ps[2]), float(ps[3]), float(ps[4]), float(ps[5])
        by_f.setdefault(fr, {})[tid] = np.array([x, y, x + w, y + h], dtype=np.float64)
    return by_f


def _build_verified_clear_id_maps(dataset: Any, raw: dict[str, Any], data: dict[str, Any]) -> tuple[dict[int, int], dict[int, int]]:
    """Replicate exact TrackEval post-distractor preprocessing & assert row-by-row bidirectional ID correspondence."""
    distractor_names = ["person_on_vehicle", "static_person", "distractor", "reflection"]
    distractor_classes = [dataset.class_name_to_class_id[x] for x in distractor_names]
    cls_id = int(dataset.class_name_to_class_id["pedestrian"])

    g_int_to_orig: dict[int, int] = {}
    t_int_to_orig: dict[int, int] = {}

    for t0 in range(int(raw["num_timesteps"])):
        g_ids_raw = raw["gt_ids"][t0]
        g_cls_raw = raw["gt_classes"][t0]
        g_zero_raw = raw["gt_extras"][t0]["zero_marked"]
        t_ids_raw = raw["tracker_ids"][t0]
        sim = raw["similarity_scores"][t0]

        to_remove_t = np.array([], dtype=np.int32)
        if g_ids_raw.shape[0] > 0 and t_ids_raw.shape[0] > 0:
            ms = sim.copy()
            ms[ms < 0.5 - np.finfo("float").eps] = 0
            mr, mc = linear_sum_assignment(-ms)
            matched_m = ms[mr, mc] > 0 + np.finfo("float").eps
            is_dist = np.isin(g_cls_raw[mr[matched_m]], distractor_classes)
            to_remove_t = mc[matched_m][is_dist]

        kept_t_orig = np.delete(t_ids_raw, to_remove_t, axis=0)
        kept_g_mask = (np.not_equal(g_zero_raw, 0)) & (np.equal(g_cls_raw, cls_id))
        kept_g_orig = g_ids_raw[kept_g_mask]

        pre_t_int = data["tracker_ids"][t0]
        pre_g_int = data["gt_ids"][t0]
        assert len(kept_t_orig) == len(pre_t_int), f"Tracker row count drift at t0={t0}: {len(kept_t_orig)} vs {len(pre_t_int)}"
        assert len(kept_g_orig) == len(pre_g_int), f"GT row count drift at t0={t0}: {len(kept_g_orig)} vs {len(pre_g_int)}"

        for ti, to in zip(pre_t_int.tolist(), kept_t_orig.tolist()):
            prev = t_int_to_orig.get(int(ti))
            if prev is not None:
                assert prev == int(to), f"Inconsistent internal->orig tracker map {ti}: {prev} vs {to}"
            t_int_to_orig[int(ti)] = int(to)

        for gi, go in zip(pre_g_int.tolist(), kept_g_orig.tolist()):
            prev = g_int_to_orig.get(int(gi))
            if prev is not None:
                assert prev == int(go), f"Inconsistent internal->orig GT map {gi}: {prev} vs {go}"
            g_int_to_orig[int(gi)] = int(go)

    assert len(g_int_to_orig) == int(data["num_gt_ids"])
    assert len(t_int_to_orig) == int(data["num_tracker_ids"])
    return g_int_to_orig, t_int_to_orig


def compute_coverage_and_k_tables(dev8: list[str]) -> tuple[list[dict], list[dict]]:
    cov_rows = []
    k_rows = []
    for arm in EXECUTION_ORDER:
        for seq in dev8:
            led = _load_ledger(arm, seq)
            c = led["counters"]
            cov_rows.append(
                {
                    "arm": arm,
                    "sequence": seq,
                    "frames": c["frames"],
                    "det_hi": c["det_hi"],
                    "det_lo": c["det_lo"],
                    "matched_hi": c["matched_hi"],
                    "matched_lo": c["matched_lo"],
                    "recoveries": c["recoveries"],
                    "reprompted": c.get("reprompted", 0),
                    "birth_candidates": c["birth_candidates"],
                    "birth_accepted": c["birth_accepted"],
                    "birth_reject_area": c["birth_reject_area"],
                    "birth_reject_box": c["birth_reject_box"],
                    "birth_reject_occ": c["birth_reject_occ"],
                    "birth_reject_empty": c["birth_reject_empty"],
                    "birth_reject_dup": c["birth_reject_dup"],
                    "birth_occ_pass_but_box_fail": c.get("birth_occ_pass_but_box_fail", 0),
                    "negative_boxes": c["negative_boxes"],
                    "negative_points": c["negative_points"],
                    "same_frame_rechecks": c["same_frame_rechecks"],
                    "emitted_rows": c["emitted_rows"],
                    "emitted_without_det": c["emitted_without_det"],
                    "acm_promotions": c["acm_promotions"],
                    "acm_extra_reads": c["acm_extra_reads"],
                    "no_recent_spatial_reads": c["no_recent_spatial_reads"],
                    "no_recent_ptr_reads": c["no_recent_ptr_reads"],
                    "motion_edges": c["motion_edges"],
                    "motion_suppressions": c["motion_suppressions"],
                    "motion_retirements": c["motion_retirements"],
                    "active_object_steps": c["active_object_steps"],
                    "missing_reason": "",
                }
            )
            kc = c["k_counts"]
            k_rows.append(
                {
                    "arm": arm,
                    "sequence": seq,
                    "k1_reads": kc["1"],
                    "k2_reads": kc["2"],
                    "k3_reads": kc["3"],
                    "k4_reads": kc["4"],
                    "k5_reads": kc["5"],
                    "k6_reads": kc["6"],
                    "no_recent_spatial_reads": c["no_recent_spatial_reads"],
                    "no_recent_ptr_reads": c["no_recent_ptr_reads"],
                    "recoveries": c["recoveries"],
                    "acm_extra_with_recovery": c["acm_extra_with_recovery"],
                    "acm_no_recent_spatial_with_recovery": c["acm_no_recent_spatial_with_recovery"],
                    "lost_recovery_attempts": c.get("lost_recovery_attempts", 0),
                    "lost_recovery_reject_no_mask_ell": c.get("lost_recovery_reject_no_mask_ell", 0),
                    "lost_recovery_reject_below_028": c.get("lost_recovery_reject_below_028", 0),
                }
            )
    return cov_rows, k_rows


def compute_common_detection_and_pairs(
    dev8: list[str], uniform_maps: dict[str, dict[str, Any]]
) -> tuple[list[dict], dict[tuple[str, str], list[dict]]]:
    s0_fd_maps = {}
    for seq in dev8:
        _ft, _bf, fd = _load_cache_det_map("S0", seq)
        s0_fd_maps[seq] = fd

    common_rows = []
    pair_events: dict[tuple[str, str], list[dict]] = {}

    for arm in EXECUTION_ORDER:
        for seq in dev8:
            u = uniform_maps[seq]
            det_to_gt = u["det_to_gt_1to1"]
            s0_fd = s0_fd_maps[seq]
            if arm == "S0":
                arm_fd = s0_fd
            else:
                _, _, arm_fd = _load_cache_det_map(arm, seq)

            s0_keys = set(s0_fd.keys())
            arm_keys = set(arm_fd.keys())
            inter_keys = sorted(s0_keys & arm_keys)

            hits_by_gt: dict[int, list[tuple[int, int, int, int]]] = {}
            gt_common = 0
            for (fr, did) in inter_keys:
                gid = det_to_gt.get((fr, did))
                if gid is not None:
                    gt_common += 1
                    hits_by_gt.setdefault(gid, []).append((fr, did, s0_fd[(fr, did)], arm_fd[(fr, did)]))

            elig = c_s0 = c_arm = corr = harmed = b_wrong = b_corr = 0
            ev_list = []
            for gid, hlist in sorted(hits_by_gt.items()):
                hlist.sort()
                for idx in range(len(hlist) - 1):
                    f1, d1, t1_s0, t1_a = hlist[idx]
                    f2, d2, t2_s0, t2_a = hlist[idx + 1]
                    df = f2 - f1
                    if not (1 <= df <= 30):
                        continue
                    elig += 1
                    ok_s0 = t1_s0 == t2_s0
                    ok_a = t1_a == t2_a
                    if ok_s0:
                        c_s0 += 1
                    if ok_a:
                        c_arm += 1
                    if (not ok_s0) and ok_a:
                        corr += 1
                        stratum = "corrected"
                    elif ok_s0 and (not ok_a):
                        harmed += 1
                        stratum = "harmed"
                    elif ok_s0 and ok_a:
                        b_corr += 1
                        stratum = "both_correct"
                    else:
                        b_wrong += 1
                        stratum = "both_wrong"
                    if arm != "S0":
                        key_str = f"73|{arm}|{seq}|{gid}|{f1}|{f2}"
                        sha = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
                        ev_list.append(
                            {
                                "sha_key": sha,
                                "arm": arm,
                                "sequence": seq,
                                "gt_id": gid,
                                "frame1": f1,
                                "frame2": f2,
                                "det_key1": d1,
                                "det_key2": d2,
                                "s0_tid1": t1_s0,
                                "s0_tid2": t2_s0,
                                "arm_tid1": t1_a,
                                "arm_tid2": t2_a,
                                "stratum": stratum,
                            }
                        )

            common_rows.append(
                {
                    "arm": arm,
                    "sequence": seq,
                    "s0_det_rows": len(s0_keys),
                    "arm_det_rows": len(arm_keys),
                    "intersection": len(inter_keys),
                    "s0_only": len(s0_keys - arm_keys),
                    "arm_only": len(arm_keys - s0_keys),
                    "gt_matched_common": gt_common,
                    "eligible_pairs": elig,
                    "correct_s0": c_s0,
                    "correct_arm": c_arm,
                    "corrected": corr,
                    "harmed": harmed,
                    "both_wrong": b_wrong,
                    "both_correct": b_corr,
                    "missing_reason": "",
                }
            )
            if arm != "S0":
                pair_events[(arm, seq)] = ev_list
    return common_rows, pair_events


def compute_residual_profile_and_cases(
    profile_arms: list[str],
    dev8: list[str],
    uniform_maps: dict[str, dict[str, Any]],
    pair_events: dict[tuple[str, str], list[dict]],
    arm_hota_deltas_vs_s0: dict[str, dict[str, float]],
    official_seq_scores: dict[str, dict[str, dict]],
) -> tuple[list[dict], list[dict], list[dict]]:
    sys.path.insert(0, str(TRACKEVAL_ROOT))
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    tmp_te = RUN / "stage_c/_tmp_clear_te"
    tmp_te.mkdir(parents=True, exist_ok=True)
    seqmap = tmp_te / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(dev8) + "\n", encoding="utf-8")

    mix_conds = [f"{a}_MIX" for a in profile_arms]
    dataset = trackeval_dataset(
        RUN / "stage_b/predictions",
        tmp_te,
        data_root=DANCE_TRAIN_ROOT,
        conditions=mix_conds,
    )

    residual_rows: list[dict] = []
    idsw_flag_rows: list[dict] = []

    for arm in profile_arms:
        cond = f"{arm}_MIX"
        for seq in dev8:
            u = uniform_maps[seq]
            gt_by_f = u["gt_by_f"]
            det_to_gt = u["det_to_gt_1to1"]
            gt_cand_avail = u["gt_cand_avail"]
            led = _load_ledger(arm, seq)
            mix_boxes_by_f = _parse_mix_rows_by_frame(arm, seq)

            writes_by_tid: dict[int, list[tuple[int, int]]] = {}
            for w_fr, w_tid, w_did, _is_b in led["write_events"]:
                writes_by_tid.setdefault(int(w_tid), []).append((int(w_fr), int(w_did)))
            flog_by_t = {int(fr["t"]): fr for fr in led["frames"]}

            # 1) Exact TrackEval CLEAR replay & verified row-by-row post-preprocessing ID maps
            raw = dataset.get_raw_seq_data(cond, seq)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            g_int_to_orig, t_int_to_orig = _build_verified_clear_id_maps(dataset, raw, data)

            ctrace = clear_event_trace(data, threshold=0.5)
            idsw_evs = ctrace["idsw_events"]
            reacq_evs = ctrace["reacquisition_events"]
            off_idsw = int(official_seq_scores[cond][seq]["IDSW"])
            assert len(idsw_evs) == off_idsw, f"CLEAR IDSW mismatch {cond}/{seq}: replay={len(idsw_evs)} vs official={off_idsw}"

            # 2) Single-pass offline birth checks (rejected_true_birth, duplicate_birth)
            rej_true_birth_cnt = 0
            rej_birth_gt_set: set[tuple[int, int]] = set()
            dup_birth_cnt = 0
            dup_birth_gt_set: set[tuple[int, int]] = set()
            birth_cand_denom = 0
            accepted_birth_cnt = 0

            for t, f_rec in sorted(flog_by_t.items()):
                gids_t, gbxs_t = gt_by_f.get(t, (np.zeros((0,), dtype=np.int32), np.zeros((0, 4), dtype=np.float64)))
                b_list = f_rec["births"]
                if not b_list:
                    continue
                newborn_tids_t = {int(b["tid"]) for b in b_list if b["reason"] == "accepted"}
                fr_mix = mix_boxes_by_f.get(t, {})
                existing_gt_owners: set[int] = set()
                for tid_e, mbox_e in fr_mix.items():
                    if tid_e not in newborn_tids_t:
                        ow = _single_box_owner(mbox_e, gids_t, gbxs_t)
                        if ow is not None:
                            existing_gt_owners.add(ow)

                for b in b_list:
                    did = int(b["det_id"])
                    g1 = det_to_gt.get((t, did))
                    if b["reason"] == "accepted":
                        accepted_birth_cnt += 1
                        if g1 is not None and (g1 not in existing_gt_owners):
                            birth_cand_denom += 1
                        new_tid = int(b["tid"])
                        mbox_new = fr_mix[new_tid]
                        ow_new = _single_box_owner(mbox_new, gids_t, gbxs_t)
                        if ow_new is not None:
                            if ow_new in existing_gt_owners:
                                dup_birth_cnt += 1
                                dup_birth_gt_set.add((t, ow_new))
                            existing_gt_owners.add(ow_new)
                    else:
                        if g1 is not None and (g1 not in existing_gt_owners):
                            birth_cand_denom += 1
                            rej_true_birth_cnt += 1
                            rej_birth_gt_set.add((t, g1))

            # 3) Reacquisition gap >= 16 long_gap_new_id
            lg_denom = 0
            lg_new_id = 0
            for rv in reacq_evs:
                gap = int(rv["gap_unmatched_frames"])
                if gap >= 16:
                    lg_denom += 1
                    prev_tid = rv["previous_tracker_internal_id"]
                    cur_tid = rv["tracker_internal_id"]
                    if prev_tid is not None and int(cur_tid) != int(prev_tid):
                        lg_new_id += 1

            # 4) Raw collisions on active unordered pairs BEFORE M suppression
            active_unordered_pairs = 0
            raw_collision_edges_total = int(led["counters"]["motion_edges"])
            raw_coll_tids_by_f: dict[int, set[int]] = {}
            for fr in led["frames"]:
                k_act = int(fr.get("pre_m_active_count", len(fr["read_k"])))
                active_unordered_pairs += (k_act * (k_act - 1)) // 2
                t_val = int(fr["t"])
                s_c = set()
                for ed in fr["raw_collision_edges"]:
                    s_c.add(int(ed["i"]))
                    s_c.add(int(ed["j"]))
                if s_c:
                    raw_coll_tids_by_f[t_val] = s_c

            # 5) Map all IDSW events using verified post-preproc IDs
            idsw_mapped = []
            by_frame_zero_gap: dict[int, list[dict]] = {}
            for idx_e, ev in enumerate(idsw_evs):
                fr = int(ev["frame"])
                orig_g = g_int_to_orig[int(ev["gt_internal_id"])]
                orig_cur_t = t_int_to_orig[int(ev["tracker_internal_id"])]
                orig_prev_t = t_int_to_orig[int(ev["previous_tracker_internal_id"])]
                gap = int(ev["gap_unmatched_frames"]) if ev["gap_unmatched_frames"] is not None else 0
                item = {
                    "idx": idx_e,
                    "frame": fr,
                    "gt_id": orig_g,
                    "prev_tid": orig_prev_t,
                    "cur_tid": orig_cur_t,
                    "gap": gap,
                }
                idsw_mapped.append(item)
                if gap == 0:
                    by_frame_zero_gap.setdefault(fr, []).append(item)

            swap_indices: set[int] = set()
            for fr, lst in by_frame_zero_gap.items():
                if len(lst) < 2:
                    continue
                for a_i in range(len(lst)):
                    for b_i in range(a_i + 1, len(lst)):
                        ea, eb = lst[a_i], lst[b_i]
                        if ea["prev_tid"] == eb["cur_tid"] and ea["cur_tid"] == eb["prev_tid"]:
                            swap_indices.add(ea["idx"])
                            swap_indices.add(eb["idx"])

            rec_swap_cnt = 0
            prior_dis_cnt = 0
            unclass_cnt = 0
            for item in idsw_mapped:
                fr = item["frame"]
                gid = item["gt_id"]
                pt = item["prev_tid"]
                ct = item["cur_tid"]
                gap = item["gap"]

                cand_avail = (fr, gid) in gt_cand_avail
                b_rej = (fr, gid) in rej_birth_gt_set
                d_dup = (fr, gid) in dup_birth_gt_set
                coll_tids = raw_coll_tids_by_f.get(fr, set())
                is_raw_coll = (pt in coll_tids) or (ct in coll_tids)
                is_swap = item["idx"] in swap_indices

                is_prior_dis = False
                for w_fr, w_did in writes_by_tid.get(ct, []):
                    if (fr - 15) <= w_fr <= (fr - 1) and w_did >= 0:
                        matched_g = det_to_gt.get((w_fr, w_did))
                        if matched_g is not None and int(matched_g) != gid:
                            is_prior_dis = True
                            break

                is_unclass = not (
                    (not cand_avail)
                    or b_rej
                    or d_dup
                    or (gap >= 16)
                    or is_raw_coll
                    or is_swap
                    or is_prior_dis
                )
                if is_swap:
                    rec_swap_cnt += 1
                if is_prior_dis:
                    prior_dis_cnt += 1
                if is_unclass:
                    unclass_cnt += 1

                idsw_flag_rows.append(
                    {
                        "arm": arm,
                        "sequence": seq,
                        "frame": fr,
                        "gt_id": gid,
                        "previous_frame": "" if idsw_evs[item["idx"]]["last_matched_frame"] is None else int(idsw_evs[item["idx"]]["last_matched_frame"]),
                        "previous_tid": pt,
                        "current_tid": ct,
                        "gap": gap,
                        "gap_bin": _gap_bin(gap),
                        "candidate_available": cand_avail,
                        "birth_rejected": b_rej,
                        "duplicate_birth": d_dup,
                        "raw_collision": is_raw_coll,
                        "reciprocal_swap": is_swap,
                        "prior_write_disagreement": is_prior_dis,
                        "unclassified": is_unclass,
                        "trace_key": f"{arm}:{seq}:f{fr}:g{gid}",
                    }
                )

            idsw_denom = len(idsw_mapped)
            ev_defs = [
                ("detector_miss", u["detector_miss_frames"], u["eligible_gt_frames"], "gt_frames", "CLEAR_MATCH_INDEPENDENT_DET"),
                ("rejected_true_birth", rej_true_birth_cnt, birth_cand_denom, "birth_candidates", "STAGE_C_OFFLINE_BIRTH_CHECK"),
                ("duplicate_birth", dup_birth_cnt, accepted_birth_cnt, "accepted_births", "STAGE_C_OFFLINE_BIRTH_CHECK"),
                ("long_gap_new_id", lg_new_id, lg_denom, "long_gap_reacquisitions", "TRACKEVAL_CLEAR_REPLAY"),
                ("raw_collision", raw_collision_edges_total, active_unordered_pairs, "unordered_active_pairs", "STAGE_B_LEDGER"),
                ("reciprocal_swap", rec_swap_cnt, idsw_denom, "idsw_switches", "TRACKEVAL_CLEAR_REPLAY"),
                ("prior_write_disagreement", prior_dis_cnt, idsw_denom, "idsw_switches", "STAGE_B_WRITES_VS_GT"),
                ("unclassified", unclass_cnt, idsw_denom, "idsw_switches", "TRACKEVAL_CLEAR_REPLAY"),
            ]
            for etype, num, den, unit, loc in ev_defs:
                rate = float(num / den) if den > 0 else ""
                mreason = "" if den > 0 else "ZERO_DENOMINATOR"
                residual_rows.append(
                    {
                        "arm": arm,
                        "sequence": seq,
                        "event_type": etype,
                        "numerator": int(num),
                        "denominator": int(den),
                        "rate": rate,
                        "unit": unit,
                        "gt_role": "EVALUATION_DIAGNOSTIC",
                        "source_locator": loc,
                        "missing_reason": mreason,
                    }
                )

    # Case sampling across profiled non-S0 arms + chronological first harmed case on worst-2 sequences with same-frame other-GT matches
    case_rows: list[dict] = []
    for arm in profile_arms:
        if arm == "S0":
            continue
        all_arm_evs = []
        for seq in dev8:
            all_arm_evs.extend(pair_events.get((arm, seq), []))
        by_stratum = {s: sorted([e for e in all_arm_evs if e["stratum"] == s], key=lambda x: x["sha_key"]) for s in ("corrected", "harmed", "both_correct", "both_wrong")}

        seq_deltas = arm_hota_deltas_vs_s0[arm]
        worst2_seqs = sorted(dev8, key=lambda s: (seq_deltas[s], s))[:2]
        selected_keys = set()

        def _same_frame_other_identities(seq_val: str, frame_val: int, target_gt: int, arm_fd: dict, s0_fd: dict, gt_to_det: dict, gt_by_f: dict) -> list[dict[str, Any]]:
            gids_f, _ = gt_by_f.get(frame_val, (np.zeros((0,), dtype=np.int32), np.zeros((0, 4), dtype=np.float64)))
            others = []
            for ogid in gids_f.tolist():
                ogid = int(ogid)
                if ogid == target_gt:
                    continue
                odid = gt_to_det.get((frame_val, ogid))
                others.append({
                    "gt_id": ogid,
                    "det_key": int(odid) if odid is not None else None,
                    "s0_tid": s0_fd.get((frame_val, int(odid))) if odid is not None else None,
                    "arm_tid": arm_fd.get((frame_val, int(odid))) if odid is not None else None,
                })
            return others

        # Cache lookups per seq for fast same-frame context extraction
        seq_cache_fd = {s: (_load_cache_det_map(arm, s)[2], _load_cache_det_map("S0", s)[2]) for s in dev8}

        def _make_case_record(ev_item: dict, sel_tag: str) -> dict:
            seq = ev_item["sequence"]
            f1, f2 = ev_item["frame1"], ev_item["frame2"]
            u = uniform_maps[seq]
            arm_fd, s0_fd = seq_cache_fd[seq]
            led_arm = _load_ledger(arm, seq)
            flog = {int(fr["t"]): fr for fr in led_arm["frames"]}
            return {
                "case_id": f"{arm}_{seq}_{ev_item['gt_id']}_{f1}_{f2}_{sel_tag}",
                "arm": arm,
                "sequence": seq,
                "frames": [f1, f2],
                "det_keys": [ev_item["det_key1"], ev_item["det_key2"]],
                "gt_ids": [ev_item["gt_id"]],
                "local_tids": {"s0": [ev_item["s0_tid1"], ev_item["s0_tid2"]], "arm": [ev_item["arm_tid1"], ev_item["arm_tid2"]]},
                "comparison": "MIX_vs_S0_MIX",
                "selection": sel_tag,
                "sha_key": ev_item["sha_key"],
                "before": {"s0_continuous": ev_item["s0_tid1"] == ev_item["s0_tid2"], "arm_continuous": ev_item["arm_tid1"] == ev_item["arm_tid2"]},
                "after": {
                    "f1_suppressed": flog[f1]["suppressed"],
                    "f2_suppressed": flog[f2]["suppressed"],
                    "f1_k": flog[f1]["read_k"].get(str(ev_item["arm_tid1"])),
                    "f2_k": flog[f2]["read_k"].get(str(ev_item["arm_tid2"])),
                    "f1_births": [b["reason"] for b in flog[f1]["births"]],
                    "f2_births": [b["reason"] for b in flog[f2]["births"]],
                    "f1_reprompted": [int(r["tid"]) for r in flog[f1].get("reprompt_events", [])],
                    "f2_reprompted": [int(r["tid"]) for r in flog[f2].get("reprompt_events", [])],
                },
                "other_identity_effect": {
                    "same_frame_other_gt_f1": _same_frame_other_identities(seq, f1, ev_item["gt_id"], arm_fd, s0_fd, u["gt_to_det_1to1"], u["gt_by_f"]),
                    "same_frame_other_gt_f2": _same_frame_other_identities(seq, f2, ev_item["gt_id"], arm_fd, s0_fd, u["gt_to_det_1to1"], u["gt_by_f"]),
                    "seq_hota_delta_vs_s0": seq_deltas[seq],
                    "stratum": ev_item["stratum"],
                },
                "trace_key": f"{arm}:{seq}:g{ev_item['gt_id']}:f{f1}-{f2}",
            }

        for st_name in ("corrected", "harmed", "both_correct", "both_wrong"):
            for item in by_stratum[st_name][:3]:
                selected_keys.add(item["sha_key"])
                case_rows.append(_make_case_record(item, f"stratum_{st_name}"))

        for ws in worst2_seqs:
            # Chronologically FIRST harmed pair (tie smaller frame2, tie smaller gt_id, tie det_key1)
            ws_harmed = sorted(
                [e for e in pair_events.get((arm, ws), []) if e["stratum"] == "harmed"],
                key=lambda x: (int(x["frame1"]), int(x["frame2"]), int(x["gt_id"]), int(x["det_key1"])),
            )
            if ws_harmed:
                top_h = ws_harmed[0]
                if top_h["sha_key"] not in selected_keys:
                    selected_keys.add(top_h["sha_key"])
                    case_rows.append(_make_case_record(top_h, f"worst_seq_chronological_first_harmed_{ws}"))

    return residual_rows, idsw_flag_rows, case_rows
