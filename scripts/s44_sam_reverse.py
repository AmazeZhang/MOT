#!/usr/bin/env python3
"""Isolated GPU worker for S44 full reverse S36 A0 SAM 2.1 Large (imports NEVER touch s42_* CPU blockers)."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s36_engine import (  # noqa: E402
    CleanSamModels,
    MotionState,
    S0Config,
    SeqDetections,
    TrackObj,
    _batched_propagate_tracks,
    _box_iou_np,
    _box_to_point_inputs,
    _build_step_output_dict_s0,
    _integral_mask_overlap,
    _mask_to_box_orig,
    _occ_box_fraction,
    _pack_mem_entry,
    _prune_fifo_s0,
    _single_iou,
    seq_paths,
)
from s44_common import SEED, now, sha256_bytes, write_json  # noqa: E402


def _seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_reverse_s0_sequence(
    models: CleanSamModels,
    seq: str,
    save_cache_path: Path,
    f_start: int | None = None,
    f_end: int | None = None,
    record_smoke_trace: bool = False,
) -> dict:
    """Run S36 A0 SAM 2.1 Large in reverse frame order with all internal counters/memories keyed by internal t=1..N."""
    _seed_all(SEED)
    img_dir, feat_dir = seq_paths("train", seq)
    det_reader = SeqDetections(feat_dir)
    img_files = sorted(img_dir.glob("*.jpg"))
    seq_total_frames = len(img_files)
    assert seq_total_frames == det_reader.frames and seq_total_frames > 0

    eff_start = 1 if f_start is None else int(f_start)
    eff_end = seq_total_frames if f_end is None else int(f_end)
    assert 1 <= eff_start <= eff_end <= seq_total_frames
    n_frames = eff_end - eff_start + 1

    cfg = S0Config()
    sam = models.sam
    device = models.device
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    tracks: dict[int, TrackObj] = {}
    next_tid = 1
    cache_lists = {
        "frames": [],
        "tids": [],
        "modal_boxes": [],
        "det_boxes": [],
        "has_det": [],
        "det_conf": [],
        "scores": [],
        "nu": [],
        "ell": [],
        "miou": [],
        "roll_wh": [],
        "nbr_boxes": [],
        "has_nbr": [],
        "obj_ptrs": [],
    }
    telemetry = {
        "persistent_sam2_recoveries": 0,
        "births": 0,
        "non_finite_events": 0,
    }
    smoke_rows = []
    img_wh_seq = None

    for t in range(1, n_frames + 1):
        phys_t = eff_end + 1 - t
        # Check exact double inversion
        assert (eff_end + 1 - phys_t) == t
        img_path = img_files[phys_t - 1]
        assert int(img_path.stem) == phys_t
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read {img_path}")
        H_orig, W_orig = bgr.shape[:2]
        img_wh = (W_orig, H_orig)
        img_wh_seq = img_wh
        dets_all = det_reader.get(phys_t, img_wh)

        if record_smoke_trace:
            off_s = int(det_reader.offsets[phys_t - 1])
            off_e = int(det_reader.offsets[phys_t])
            raw_slice = np.array(det_reader.boxes[off_s:off_e], dtype=np.float32, copy=True)
            smoke_rows.append(
                {
                    "internal_t": t,
                    "phys_frame": phys_t,
                    "img_name": img_path.name,
                    "det_offset_start": off_s,
                    "det_offset_end": off_e,
                    "raw_boxes_sha256": sha256_bytes(raw_slice.tobytes()),
                    "filtered_dets_count": int(len(dets_all)),
                }
            )

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            img_norm = models.preprocess_bgr(bgr)
            backbone_out = sam.forward_image(img_norm)
            _, vision_feats, vision_pos_embeds, feat_sizes = sam._prepare_backbone_features(backbone_out)
            del backbone_out

        if not torch.isfinite(vision_feats[-1]).all():
            telemetry["non_finite_events"] += 1
            raise RuntimeError(f"Non-finite backbone feature at {seq} internal t={t} phys={phys_t}")

        live_tids = sorted(tid for tid, tr in tracks.items() if tr.state != "TERMINATED")
        causal_num_frames = max(t + 1, sam.max_obj_ptrs_in_encoder)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            prop_outs = _batched_propagate_tracks(
                sam=sam,
                tracks=tracks,
                live_tids=live_tids,
                vision_feats=vision_feats,
                vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                cur_t=t,
                num_frames=causal_num_frames,
            )

        non_lost_tids = [tid for tid in live_tids if tracks[tid].state != "LOST"]
        lost_tids_prev = [tid for tid in live_tids if tracks[tid].state == "LOST"]
        raw_masks: dict[int, torch.Tensor] = {}
        prop_boxes: dict[int, np.ndarray] = {}

        if live_tids:
            lr_all = torch.cat([prop_outs[tid]["pred_masks"] for tid in live_tids], dim=0)[:, 0]
            raw_bool_all = lr_all > 0
            for i, tid in enumerate(live_tids):
                tr = tracks[tid]
                raw_masks[tid] = raw_bool_all[i]
                tr.cur_ell = float(prop_outs[tid]["object_score_logits"].item())
                tr.cur_obj_ptr = prop_outs[tid]["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                if tid in lost_tids_prev:
                    mbox_l = _mask_to_box_orig(raw_bool_all[i], img_wh)
                    if mbox_l is not None:
                        prop_boxes[tid] = mbox_l
                    tr.last_modal_box = None
                    tr.cur_nu = 0.0
                    tr.cur_miou = 0.0

        K_act = len(non_lost_tids)
        if K_act > 0:
            lr_act = torch.cat([prop_outs[tid]["pred_masks"] for tid in non_lost_tids], dim=0)[:, 0]
            winner = torch.argmax(lr_act, dim=0)
            raw_act = lr_act > 0
            raw_areas = raw_act.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)

            flat_r = raw_act.flatten(1).to(torch.float32)
            inter_mat = (flat_r @ flat_r.T).detach().cpu().numpy()
            min_areas = np.maximum(1.0, np.minimum(raw_areas[:, None], raw_areas[None, :]))
            miou_mat = inter_mat / min_areas
            np.fill_diagonal(miou_mat, 0.0)

            for i, tid in enumerate(non_lost_tids):
                tr = tracks[tid]
                ex_i = raw_act[i] & (winner == i)
                r_cnt = max(float(raw_areas[i]), 1.0)
                tr.cur_nu = float(ex_i.sum().item()) / r_cnt if raw_areas[i] > 0 else 0.0
                tr.cur_miou = float(miou_mat[i].max()) if K_act > 1 else 0.0
                mbox = _mask_to_box_orig(raw_act[i], img_wh)
                tr.last_modal_box = mbox
                if mbox is not None:
                    prop_boxes[tid] = mbox

        high_mask = dets_all[:, 4] >= cfg.tau_det
        low_mask = (dets_all[:, 4] >= cfg.tau_det_low) & (~high_mask)
        dets_hi = dets_all[high_mask]
        dets_lo = dets_all[low_mask]

        for tid in live_tids:
            tracks[tid].matched_det_box = None
            tracks[tid].matched_det_conf = 0.0

        matched_hi_dets: set[int] = set()
        matched_tids: set[int] = set()

        def match_stage(cand_tids: list[int], dets_sub: np.ndarray, used_det_set: set[int] | None = None, thresh: float = cfg.tau_match) -> None:
            if not cand_tids or len(dets_sub) == 0:
                return
            t_boxes = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in cand_tids], axis=0)
            b_iou = _box_iou_np(t_boxes, dets_sub[:, :4])
            m_tensors = torch.stack([raw_masks[tid] for tid in cand_tids], dim=0)
            mb_iou, _ = _integral_mask_overlap(m_tensors, dets_sub[:, :4], img_wh)
            sim = np.maximum(0.5 * mb_iou + 0.5 * b_iou, 0.85 * b_iou)
            ri, ci = linear_sum_assignment(1.0 - sim)
            for r, c in zip(ri, ci):
                if sim[r, c] >= thresh:
                    tid = cand_tids[r]
                    tracks[tid].matched_det_box = dets_sub[c, :4].copy()
                    tracks[tid].matched_det_conf = float(dets_sub[c, 4])
                    tracks[tid].last_score = float(dets_sub[c, 4])
                    matched_tids.add(tid)
                    if used_det_set is not None:
                        used_det_set.add(c)

        rel_tids = [tid for tid in non_lost_tids if tracks[tid].state == "RELIABLE" and tracks[tid].unmatched_det_frames == 0]
        con_tids = [tid for tid in non_lost_tids if tid not in set(rel_tids)]
        match_stage(rel_tids, dets_hi, matched_hi_dets)
        rem_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        if con_tids and rem_hi_idx:
            sub_used: set[int] = set()
            match_stage(con_tids, dets_hi[rem_hi_idx], sub_used)
            for sc in sub_used:
                matched_hi_dets.add(rem_hi_idx[sc])
        rem_active = [tid for tid in non_lost_tids if tid not in matched_tids]
        match_stage(rem_active, dets_lo, None)

        for tid in non_lost_tids:
            if tracks[tid].matched_det_box is not None:
                tracks[tid].unmatched_det_frames = 0
            else:
                tracks[tid].unmatched_det_frames += 1

        unmatched_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        unmatched_hi = dets_hi[unmatched_hi_idx] if unmatched_hi_idx else np.zeros((0, 5), dtype=np.float32)

        valid_occ = [
            raw_masks[tid] for tid in non_lost_tids
            if tracks[tid].last_modal_box is not None and tracks[tid].unmatched_det_frames <= 2
        ]
        union_occ = torch.any(torch.stack(valid_occ, dim=0), dim=0) if valid_occ else None

        recovered_lost_tids: set[int] = set()
        reid_recovered_dets: set[int] = set()
        if lost_tids_prev and len(unmatched_hi) > 0:
            t_boxes_l = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in lost_tids_prev], axis=0)
            b_iou_l = _box_iou_np(t_boxes_l, unmatched_hi[:, :4])
            m_tensors_l = torch.stack([raw_masks[tid] for tid in lost_tids_prev], dim=0)
            mb_iou_l, _ = _integral_mask_overlap(m_tensors_l, unmatched_hi[:, :4], img_wh)
            sam2_sim = np.maximum(0.5 * mb_iou_l + 0.5 * b_iou_l, 0.85 * b_iou_l)
            for li, tid in enumerate(lost_tids_prev):
                if tracks[tid].cur_ell <= 0.0 and tid not in prop_boxes:
                    sam2_sim[li, :] = 0.0
            ri1, ci1 = linear_sum_assignment(-sam2_sim)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for r, c in zip(ri1, ci1):
                    if sam2_sim[r, c] < 0.28:
                        continue
                    tid = lost_tids_prev[r]
                    tr = tracks[tid]
                    db = unmatched_hi[c, :4].copy()
                    telemetry["persistent_sam2_recoveries"] += 1
                    pt = _box_to_point_inputs(db, img_wh, device)
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict=_build_step_output_dict_s0(tr),
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    prop_outs[tid] = out
                    rmask = out["pred_masks"][0, 0] > 0
                    raw_masks[tid] = rmask
                    exmask = rmask & (~union_occ if union_occ is not None else torch.ones_like(rmask))
                    tmp_mb = _mask_to_box_orig(rmask, img_wh)
                    tr.last_modal_box = tmp_mb if tmp_mb is not None else db.copy()
                    tr.matched_det_box = db
                    tr.matched_det_conf = float(unmatched_hi[c, 4])
                    tr.last_score = float(unmatched_hi[c, 4])
                    tr.cur_ell = float(out["object_score_logits"].item())
                    tr.cur_nu = float(exmask.sum().item()) / max(float(rmask.sum().item()), 1.0)
                    tr.cur_miou = 0.0
                    tr.cur_obj_ptr = out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                    tr.lost_frames = 0
                    tr.unmatched_det_frames = 0
                    tr.state = "RELIABLE"
                    tr.motion.update(tr.last_modal_box, t)
                    recovered_lost_tids.add(tid)
                    reid_recovered_dets.add(c)
                    union_occ = rmask if union_occ is None else (union_occ | rmask)

        occ_fracs = _occ_box_fraction(union_occ, unmatched_hi[:, :4] if len(unmatched_hi) else np.zeros((0, 4)), img_wh)
        if len(unmatched_hi) > 0:
            active_boxes_all = (
                np.stack([tracks[tid].last_modal_box for tid in non_lost_tids + list(recovered_lost_tids) if tracks[tid].last_modal_box is not None], axis=0)
                if any(tracks[tid].last_modal_box is not None for tid in non_lost_tids + list(recovered_lost_tids))
                else np.zeros((0, 4), dtype=np.float32)
            )
            max_box_ious = _box_iou_np(unmatched_hi[:, :4], active_boxes_all).max(axis=1) if len(active_boxes_all) else np.zeros((len(unmatched_hi),))
            for di in range(len(unmatched_hi)):
                if di in reid_recovered_dets:
                    continue
                db = unmatched_hi[di, :4]
                if float((db[2] - db[0]) * (db[3] - db[1])) < cfg.min_box_area:
                    continue
                if occ_fracs[di] >= cfg.tau_new or max_box_ious[di] >= 0.45:
                    continue
                tid = next_tid
                next_tid += 1
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pt = _box_to_point_inputs(db, img_wh, device)
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    rmask = out["pred_masks"][0, 0] > 0
                    tmp_mb = _mask_to_box_orig(rmask, img_wh)
                    mbox = tmp_mb if tmp_mb is not None else db.copy()
                    tr = TrackObj(
                        tid=tid,
                        birth_t=t,
                        motion=MotionState(mbox, t),
                        roll_w=float(mbox[2] - mbox[0]),
                        roll_h=float(mbox[3] - mbox[1]),
                        roll_area=max(1.0, float(rmask.sum().item())),
                        last_modal_box=mbox,
                        last_score=float(unmatched_hi[di, 4]),
                        matched_det_box=db.copy(),
                        matched_det_conf=float(unmatched_hi[di, 4]),
                        cur_ell=float(out["object_score_logits"].item()),
                        cur_nu=1.0,
                        cur_miou=0.0,
                        cur_obj_ptr=out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy(),
                    )
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=out["pred_masks_high_res"],
                        object_score_logits=out["object_score_logits"],
                        is_mask_from_pts=True,
                    )
                    tr.cond_anchor = (t, _pack_mem_entry(out, mf, mp))
                tracks[tid] = tr
                prop_outs[tid] = out
                raw_masks[tid] = rmask
                telemetry["births"] += 1
                union_occ = rmask if union_occ is None else (union_occ | rmask)

        for tid in lost_tids_prev:
            if tid not in recovered_lost_tids:
                tr = tracks[tid]
                tr.lost_frames += 1
                if tr.lost_frames > cfg.t_lost:
                    tr.state = "TERMINATED"

        to_encode_s0 = []
        for tid in non_lost_tids + list(recovered_lost_tids):
            tr = tracks[tid]
            has_mask = tr.last_modal_box is not None and tr.cur_ell > 0.0

            if tid not in recovered_lost_tids and tr.matched_det_box is not None and tr.matched_det_conf >= cfg.tau_det and not has_mask:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pt = _box_to_point_inputs(tr.matched_det_box, img_wh, device)
                    qr_out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict=_build_step_output_dict_s0(tr),
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    prop_outs[tid] = qr_out
                    rm = qr_out["pred_masks"][0, 0] > 0
                    raw_masks[tid] = rm
                    tr.cur_ell = float(qr_out["object_score_logits"].item())
                    tr.cur_obj_ptr = qr_out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                    tmp_qb = _mask_to_box_orig(rm, img_wh)
                    tr.last_modal_box = tmp_qb if tmp_qb is not None else tr.matched_det_box.copy()
                    tr.cur_nu = 1.0
                    tr.cur_miou = 0.0
                    has_mask = tr.last_modal_box is not None

            if tr.unmatched_det_frames > 2:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                tr.last_modal_box = None
                continue

            if has_mask and tr.cur_ell >= cfg.tau_emit_s0:
                tr.lost_frames = 0
                tr.state = "RELIABLE" if tr.unmatched_det_frames == 0 else "CONTESTED_OCCLUDED"
                tr.motion.update(tr.last_modal_box, t)
                if tr.unmatched_det_frames == 0:
                    mw = float(tr.last_modal_box[2] - tr.last_modal_box[0])
                    mh = float(tr.last_modal_box[3] - tr.last_modal_box[1])
                    tr.roll_w = 0.85 * tr.roll_w + 0.15 * mw
                    tr.roll_h = 0.85 * tr.roll_h + 0.15 * mh
                if tr.unmatched_det_frames == 0 and tr.cur_ell >= cfg.tau_mem_s0:
                    to_encode_s0.append(tid)
            elif tr.matched_det_box is not None:
                tr.lost_frames = 0
                tr.state = "CONTESTED_OCCLUDED"
                tr.last_modal_box = tr.matched_det_box.copy()
                tr.motion.update(tr.last_modal_box, t)
            else:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                tr.last_modal_box = None

        if to_encode_s0:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                hr_all_e = torch.cat([prop_outs[tid]["pred_masks_high_res"] for tid in to_encode_s0], dim=0)
                if len(to_encode_s0) > 1:
                    hr_all_e = sam._apply_non_overlapping_constraints(hr_all_e)
                sc_all_e = torch.cat([prop_outs[tid]["object_score_logits"] for tid in to_encode_s0], dim=0)
                for s_i in range(0, len(to_encode_s0), 16):
                    sub_tids = to_encode_s0[s_i : s_i + 16]
                    B_e = len(sub_tids)
                    mf_b, mp_b = sam._encode_new_memory(
                        current_vision_feats=[vision_feats[-1].expand(-1, B_e, -1)],
                        feat_sizes=feat_sizes[-1:],
                        pred_masks_high_res=hr_all_e[s_i : s_i + 16],
                        object_score_logits=sc_all_e[s_i : s_i + 16],
                        is_mask_from_pts=False,
                    )
                    for idx_e, tid in enumerate(sub_tids):
                        tr = tracks[tid]
                        out = prop_outs[tid]
                        tr.fifo_slots[t] = _pack_mem_entry(out, mf_b[idx_e : idx_e + 1], [p[idx_e : idx_e + 1] for p in mp_b])
                        _prune_fifo_s0(tr, t)
                del hr_all_e, sc_all_e
        prop_outs.clear()

        for tid in [tid for tid, tr in tracks.items() if tr.state == "TERMINATED"]:
            tracks.pop(tid, None)

        alive_emit = sorted(
            tid for tid, tr in tracks.items()
            if tr.state in ("RELIABLE", "CONTESTED_OCCLUDED") and tr.last_modal_box is not None
        )
        emit_boxes = {tid: tracks[tid].last_modal_box for tid in alive_emit}
        for tid in alive_emit:
            tr = tracks[tid]
            mb = emit_boxes[tid]
            nbr_b = None
            best_niou = 0.0
            for oid in alive_emit:
                if oid == tid:
                    continue
                iou_o = _single_iou(mb, emit_boxes[oid])
                if iou_o > best_niou:
                    best_niou = iou_o
                    nbr_b = emit_boxes[oid]

            cache_lists["frames"].append(t)
            cache_lists["tids"].append(tid)
            cache_lists["modal_boxes"].append(mb.copy())
            cache_lists["det_boxes"].append(tr.matched_det_box.copy() if tr.matched_det_box is not None else np.zeros(4, dtype=np.float32))
            cache_lists["has_det"].append(1 if tr.matched_det_box is not None else 0)
            cache_lists["det_conf"].append(float(tr.matched_det_conf))
            cache_lists["scores"].append(float(tr.last_score))
            cache_lists["nu"].append(float(tr.cur_nu))
            cache_lists["ell"].append(float(tr.cur_ell))
            cache_lists["miou"].append(float(tr.cur_miou))
            cache_lists["roll_wh"].append([float(tr.roll_w), float(tr.roll_h)])
            cache_lists["nbr_boxes"].append(nbr_b.copy() if nbr_b is not None else np.zeros(4, dtype=np.float32))
            cache_lists["has_nbr"].append(1 if nbr_b is not None else 0)
            ptr = tr.cur_obj_ptr if tr.cur_obj_ptr is not None else np.zeros(256, dtype=np.float16)
            cache_lists["obj_ptrs"].append(ptr)

    elapsed = time.perf_counter() - t_wall0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    fps = float(n_frames / max(elapsed, 1e-6))

    save_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = save_cache_path.with_name(save_cache_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        frames=np.asarray(cache_lists["frames"], dtype=np.int32),
        tids=np.asarray(cache_lists["tids"], dtype=np.int32),
        modal_boxes=np.asarray(cache_lists["modal_boxes"], dtype=np.float32).reshape(-1, 4),
        det_boxes=np.asarray(cache_lists["det_boxes"], dtype=np.float32).reshape(-1, 4),
        has_det=np.asarray(cache_lists["has_det"], dtype=np.uint8),
        det_conf=np.asarray(cache_lists["det_conf"], dtype=np.float32),
        scores=np.asarray(cache_lists["scores"], dtype=np.float32),
        nu=np.asarray(cache_lists["nu"], dtype=np.float32),
        ell=np.asarray(cache_lists["ell"], dtype=np.float32),
        miou=np.asarray(cache_lists["miou"], dtype=np.float32),
        roll_wh=np.asarray(cache_lists["roll_wh"], dtype=np.float32).reshape(-1, 2),
        nbr_boxes=np.asarray(cache_lists["nbr_boxes"], dtype=np.float32).reshape(-1, 4),
        has_nbr=np.asarray(cache_lists["has_nbr"], dtype=np.uint8),
        obj_ptrs=np.asarray(cache_lists["obj_ptrs"], dtype=np.float16).reshape(-1, 256),
        img_wh=np.asarray(img_wh_seq, dtype=np.int32),
        reverse_range=np.asarray([eff_start, eff_end], dtype=np.int32),
    )
    tmp_npz.replace(save_cache_path)

    tracks.clear()
    torch.cuda.empty_cache()

    return {
        "sequence": seq,
        "f_start": eff_start,
        "f_end": eff_end,
        "frames": n_frames,
        "cached_rows": len(cache_lists["frames"]),
        "elapsed_seconds": elapsed,
        "fps": fps,
        "peak_vram_gib": peak_vram_gib,
        "telemetry": telemetry,
        "smoke_trace": smoke_rows if record_smoke_trace else None,
        "gt_read": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physical-gpu", type=int, required=True)
    ap.add_argument("--expected-uuid", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--f-start", type=int, default=0)
    ap.add_argument("--f-end", type=int, default=0)
    ap.add_argument("--smoke-trace-out", default="")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == args.expected_uuid
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device("cuda:0")

    models = CleanSamModels(device=device, amodal_ckpt="")
    cache_dir = Path(args.cache_dir)
    meta_dir = Path(args.meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]

    for seq in seqs:
        cpath = cache_dir / f"{seq}.npz"
        mpath = meta_dir / f"{seq}.json"
        if args.skip_existing and cpath.exists() and mpath.exists():
            continue
        rec_smoke = bool(args.smoke_trace_out)
        res = run_reverse_s0_sequence(
            models=models,
            seq=seq,
            save_cache_path=cpath,
            f_start=args.f_start if args.f_start > 0 else None,
            f_end=args.f_end if args.f_end > 0 else None,
            record_smoke_trace=rec_smoke,
        )
        if res["peak_vram_gib"] > 18.0:
            raise RuntimeError(f"VRAM exceeded 18 GiB limit on {seq}: {res['peak_vram_gib']:.3f} GiB")
        smoke_rows = res.pop("smoke_trace")
        if smoke_rows is not None and args.smoke_trace_out:
            write_json(Path(args.smoke_trace_out), {"seq": seq, "rows": smoke_rows})
        res["physical_gpu"] = args.physical_gpu
        res["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
        res["device_name"] = torch.cuda.get_device_name(0)
        res["at"] = now()
        write_json(mpath, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
