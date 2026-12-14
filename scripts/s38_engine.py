#!/usr/bin/env python3
"""S38 SAM 2.1-native TMS+CoI tracker engine (ZERO DINOv2, ZERO Meta gated weights, exact V2_C0_REF parity)."""

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import s36_engine as _s36
from s36_engine import (
    CleanSamModels,
    MotionState,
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
    emit_arm_from_cache as _s36_emit_arm_from_cache,
    write_mot_txt,
)
from s38_amodal import apply_amodal_delta, build_amodal_feature


@dataclass
class S0V2Config:
    tau_det: float = 0.50
    tau_det_low: float = 0.20
    tau_new: float = 0.30
    tau_match: float = 0.22
    tau_emit_s0: float = -1.0
    tau_mem_s0: float = 0.0
    min_box_area: float = 400.0
    t_lost: int = 25
    max_self_track: int = 2
    tau_self: float = 99.0
    coi_enable: bool = False
    tau_coi: float = 1.0
    tau_nu_mem: float = 0.0
    qr_enable: bool = False
    qr_mb_iou: float = 0.35
    qr_nu_min: float = 0.70
    qr_miou_max: float = 0.20
    lost_occ_protect: bool = False


def s0v2_from_dict(d: dict, tau_det: float = 0.50) -> S0V2Config:
    return S0V2Config(
        tau_det=float(tau_det),
        tau_det_low=float(d.get("tau_det_low", 0.20)),
        tau_new=float(d.get("tau_new", 0.30)),
        tau_match=float(d.get("tau_match", 0.22)),
        tau_emit_s0=float(d.get("tau_emit_s0", -1.0)),
        tau_mem_s0=float(d.get("tau_mem", d.get("tau_mem_s0", 0.0))),
        min_box_area=float(d.get("min_box_area", 400.0)),
        t_lost=int(d.get("t_lost", 25)),
        max_self_track=int(d.get("max_self_track", 2)),
        tau_self=float(d.get("tau_self", 99.0)),
        coi_enable=bool(d.get("coi_enable", False)),
        tau_coi=float(d.get("tau_coi", 1.0)),
        tau_nu_mem=float(d.get("tau_nu_mem", 0.0)),
        qr_enable=bool(d.get("qr_enable", False)),
        qr_mb_iou=float(d.get("qr_mb_iou", 0.35)),
        qr_nu_min=float(d.get("qr_nu_min", 0.70)),
        qr_miou_max=float(d.get("qr_miou_max", 0.20)),
        lost_occ_protect=bool(d.get("lost_occ_protect", False)),
    )


def emit_arm_from_cache(cache_npz_path: Path, arm: str, amodal_ckpt: str = "") -> list[tuple]:
    if arm.endswith("_RULE_CTRL") or arm == "A1_S0_RULE_CTRL":
        canonical = "A1_S0_RULE_CTRL"
    elif "_M3_" in arm or arm == "A2_S0_M3_ONLINE":
        canonical = "A2_S0_M3_ONLINE"
    else:
        canonical = "A0_S0_PERSISTENT_SAM2"
    return _s36_emit_arm_from_cache(cache_npz_path, canonical, amodal_ckpt=amodal_ckpt)


def run_s0_v2_sequence_paths(
    models: CleanSamModels,
    img_root: Path,
    det_root: Path,
    seq: str,
    cfg: S0V2Config,
    max_frames: int | None = None,
    use_rule_ctrl: bool = False,
    use_amodal_mlp: bool = False,
    save_cache_path: Path | None = None,
) -> dict:
    """Run SAM 2.1-native TMS+CoI persistent tracker on arbitrary img_root/det_root (exact V2_C0_REF parity)."""
    img_dir = Path(img_root) / seq / "img1"
    feat_dir = Path(det_root) / seq
    det_reader = SeqDetections(feat_dir)
    img_files = sorted(p for p in img_dir.glob("*.jpg") if not p.name.startswith("._"))
    total_frames = len(img_files) if max_frames is None else min(len(img_files), int(max_frames))
    if total_frames == 0:
        raise RuntimeError(f"Zero frames for {img_dir}")

    sam = models.sam
    device = models.device
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    tracks: dict[int, TrackObj] = {}
    next_tid = 1
    emitted_rows: list[tuple] = []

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
        "coi_mem_suppressed": 0,
        "self_track_frames": 0,
        "quality_reprompts": 0,
    }
    img_wh_seq = None

    def finalize_box(modal_box, det_box, det_conf, nu_i, ell_i, miou_i, roll_wh, nbr_box, img_wh):
        if use_amodal_mlp and models.amodal_mlp is not None:
            feat = build_amodal_feature(modal_box, det_box, det_conf, nu_i, ell_i, miou_i, roll_wh, nbr_box, img_wh)
            with torch.inference_mode():
                x_t = torch.from_numpy(feat).unsqueeze(0).to(device)
                delta = models.amodal_mlp(x_t).squeeze(0).detach().cpu().numpy()
            return apply_amodal_delta(modal_box, delta, nu_i, miou_i, img_wh)
        if use_rule_ctrl and det_box is not None and det_conf >= 0.30:
            mh = max(1.0, float(modal_box[3] - modal_box[1]))
            if nu_i < 0.75 or mh < 0.85 * roll_wh[1]:
                m_area = max(1.0, float((modal_box[2] - modal_box[0]) * mh))
                dh = max(1.0, float(det_box[3] - det_box[1]))
                d_area = float((det_box[2] - det_box[0]) * dh)
                ix1, iy1 = max(modal_box[0], det_box[0]), max(modal_box[1], det_box[1])
                ix2, iy2 = min(modal_box[2], det_box[2]), min(modal_box[3], det_box[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if d_area > 1.05 * m_area and dh <= 1.35 * max(roll_wh[1], mh) and (inter / m_area >= 0.50 or _single_iou(modal_box, det_box) >= 0.35):
                    return det_box.copy()
        return modal_box

    for idx_0 in range(total_frames):
        t = idx_0 + 1
        bgr = cv2.imread(str(img_files[idx_0]))
        if bgr is None:
            raise RuntimeError(f"Failed to read {img_files[idx_0]}")
        H_orig, W_orig = bgr.shape[:2]
        img_wh = (W_orig, H_orig)
        img_wh_seq = img_wh
        dets_all = det_reader.get(t, img_wh)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            img_norm = models.preprocess_bgr(bgr)
            backbone_out = sam.forward_image(img_norm)
            _, vision_feats, vision_pos_embeds, feat_sizes = sam._prepare_backbone_features(backbone_out)
            del backbone_out

        if not torch.isfinite(vision_feats[-1]).all():
            telemetry["non_finite_events"] += 1
            raise RuntimeError(f"Non-finite backbone feature at {seq} frame {t}")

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
        miou_mat = np.zeros((0, 0), dtype=np.float32)
        non_lost_pos = {tid: i for i, tid in enumerate(non_lost_tids)}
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
            if tracks[tid].last_modal_box is not None and tracks[tid].unmatched_det_frames <= max(2, cfg.max_self_track)
        ]
        if cfg.lost_occ_protect:
            for tid in lost_tids_prev:
                if tracks[tid].cur_ell >= 2.0 and tid in prop_boxes:
                    valid_occ.append(raw_masks[tid])
        union_occ = torch.any(torch.stack(valid_occ, dim=0), dim=0) if valid_occ else None

        recovered_lost_tids: set[int] = set()
        reid_recovered_dets: set[int] = set()

        def _recover_lost_pass(cand_lost: list[int], min_sim: float) -> None:
            nonlocal union_occ
            rem_dets = [di for di in range(len(unmatched_hi)) if di not in reid_recovered_dets]
            if not cand_lost or not rem_dets:
                return
            sub_hi = unmatched_hi[rem_dets]
            t_boxes_l = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in cand_lost], axis=0)
            b_iou_l = _box_iou_np(t_boxes_l, sub_hi[:, :4])
            m_tensors_l = torch.stack([raw_masks[tid] for tid in cand_lost], dim=0)
            mb_iou_l, _ = _integral_mask_overlap(m_tensors_l, sub_hi[:, :4], img_wh)
            sam2_sim = np.maximum(0.5 * mb_iou_l + 0.5 * b_iou_l, 0.85 * b_iou_l)
            for li, tid in enumerate(cand_lost):
                if tracks[tid].cur_ell <= 0.0 and tid not in prop_boxes:
                    sam2_sim[li, :] = 0.0
            ri1, ci1 = linear_sum_assignment(-sam2_sim)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for r, c_loc in zip(ri1, ci1):
                    if sam2_sim[r, c_loc] < min_sim:
                        continue
                    c = rem_dets[c_loc]
                    tid = cand_lost[r]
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

        if lost_tids_prev and len(unmatched_hi) > 0:
            if cfg.lost_occ_protect:
                hi_lost = [tid for tid in lost_tids_prev if tracks[tid].cur_ell >= 2.0]
                lo_lost = [tid for tid in lost_tids_prev if tracks[tid].cur_ell < 2.0]
                _recover_lost_pass(hi_lost, 0.25)
                _recover_lost_pass(lo_lost, 0.28)
            else:
                _recover_lost_pass(lost_tids_prev, 0.28)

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

            need_reprompt = (
                tid not in recovered_lost_tids
                and tr.matched_det_box is not None
                and tr.matched_det_conf >= cfg.tau_det
                and not has_mask
            )
            if (
                not need_reprompt
                and cfg.qr_enable
                and has_mask
                and tid not in recovered_lost_tids
                and tr.matched_det_box is not None
                and tr.matched_det_conf >= cfg.tau_det
                and tr.cur_nu >= cfg.qr_nu_min
                and tr.cur_miou < cfg.qr_miou_max
            ):
                mb_iou_qr = float(_integral_mask_overlap(raw_masks[tid].unsqueeze(0), tr.matched_det_box[None, :], img_wh)[0][0, 0])
                if mb_iou_qr < cfg.qr_mb_iou:
                    need_reprompt = True
                    telemetry["quality_reprompts"] += 1

            if need_reprompt:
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

            self_ok = False
            if tr.unmatched_det_frames > 2:
                mb_area = (
                    float((tr.last_modal_box[2] - tr.last_modal_box[0]) * (tr.last_modal_box[3] - tr.last_modal_box[1]))
                    if tr.last_modal_box is not None
                    else 0.0
                )
                if (
                    tr.unmatched_det_frames <= cfg.max_self_track
                    and has_mask
                    and tr.cur_ell >= cfg.tau_self
                    and tr.cur_nu >= 0.35
                    and mb_area >= cfg.min_box_area
                ):
                    self_ok = True
                    telemetry["self_track_frames"] += 1
                else:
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

                mem_cand = (
                    (tr.unmatched_det_frames == 0 or (self_ok and tr.cur_ell >= cfg.tau_self))
                    and tr.cur_ell >= cfg.tau_mem_s0
                    and tr.cur_nu >= cfg.tau_nu_mem
                )
                if mem_cand:
                    coi_blocked = False
                    if cfg.coi_enable and tid in non_lost_pos and K_act > 1:
                        pos_i = non_lost_pos[tid]
                        for pos_j, oid in enumerate(non_lost_tids):
                            if oid == tid or tracks[oid].last_modal_box is None:
                                continue
                            if miou_mat[pos_i, pos_j] >= cfg.tau_coi and tracks[oid].cur_ell > tr.cur_ell:
                                coi_blocked = True
                                telemetry["coi_mem_suppressed"] += 1
                                break
                    if not coi_blocked:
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

            if save_cache_path is not None:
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

            out_box = finalize_box(
                mb,
                tr.matched_det_box,
                float(tr.matched_det_conf),
                float(tr.cur_nu),
                float(tr.cur_ell),
                float(tr.cur_miou),
                (float(tr.roll_w), float(tr.roll_h)),
                nbr_b,
                img_wh,
            )
            x1, y1, x2, y2 = map(float, out_box)
            emitted_rows.append((t, tid, x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), float(tr.last_score)))

    elapsed = time.perf_counter() - t_wall0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    fps = float(total_frames / max(elapsed, 1e-6))

    if save_cache_path is not None and img_wh_seq is not None:
        save_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_cache_path,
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
        )

    tracks.clear()
    torch.cuda.empty_cache()

    return {
        "sequence": seq,
        "frames": total_frames,
        "elapsed_seconds": elapsed,
        "fps": fps,
        "peak_vram_gib": peak_vram_gib,
        "rows": emitted_rows,
        "telemetry": telemetry,
    }


__all__ = [
    "CleanSamModels",
    "S0V2Config",
    "emit_arm_from_cache",
    "run_s0_v2_sequence_paths",
    "s0v2_from_dict",
    "write_mot_txt",
]
