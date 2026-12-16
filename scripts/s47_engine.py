#!/usr/bin/env python3
"""S47 persistent SAM 2.1 Large engine with multi-anchor ACM reading, causal birth C, and motion arbitration M."""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import label as cc_label
from scipy.optimize import linear_sum_assignment
import torch

from s36_engine import (
    MASK_RES,
    CleanSamModels,
    MotionState,
    S0Config,
    SeqDetections,
    _box_iou_np,
    _box_to_point_inputs,
    _integral_mask_overlap,
    _mask_to_box_orig,
    _occ_box_fraction,
    _pack_mem_entry,
    _single_iou,
    seq_paths,
)
from s47_common import (
    BIRTH_MODES,
    BIRTH_SPEC,
    FACTORIAL_BITS,
    SAM2_CFG,
    SAM2_WEIGHTS,
)
from s47_fixtures import arbitrate_motion_pair


@dataclass
class TrackObj47:
    tid: int
    birth_t: int
    motion: MotionState
    roll_w: float
    roll_h: float
    roll_area: float
    state: str = "RELIABLE"
    lost_frames: int = 0
    unmatched_det_frames: int = 0
    cond_anchor: tuple[int, dict] | None = None
    acm_promotions: list[tuple[int, dict]] = field(default_factory=list)
    fifo_slots: dict[int, dict] = field(default_factory=dict)
    last_modal_box: np.ndarray | None = None
    last_score: float = 0.5
    matched_det_box: np.ndarray | None = None
    matched_det_conf: float = 0.0
    matched_det_id: int = -1
    cur_ell: float = 0.0
    cur_nu: float = 1.0
    cur_miou: float = 0.0
    cur_obj_ptr: np.ndarray | None = None
    # Pre-update motion & raw score history for M arbitration ([t-8, t-1])
    motion_hist: dict[int, np.ndarray] = field(default_factory=dict)
    score_hist: dict[int, float] = field(default_factory=dict)
    # Consecutive same-winner suppression tracking
    suppress_winner: int | None = None
    suppress_streak: int = 0
    # Audit history of frames where this tid actually wrote memory (birth or regular FIFO)
    write_det_hist: list[tuple[int, int]] = field(default_factory=list)

    def active_cond_entries(self, cur_t: int, acm_enabled: bool) -> list[tuple[int, dict]]:
        if self.cond_anchor is None:
            return []
        entries = [self.cond_anchor]
        if acm_enabled and self.acm_promotions:
            eligible = [item for item in self.acm_promotions if item[0] <= cur_t - 16 and item[0] != self.cond_anchor[0]]
            eligible.sort(key=lambda x: x[0])
            entries.extend(eligible[-5:])
        return entries

    def prune_fifo(self, cur_t: int) -> None:
        keep_min = cur_t - 15
        cond_t = self.cond_anchor[0] if self.cond_anchor is not None else -1
        for f in [k for k in self.fifo_slots if k < keep_min or k == cond_t]:
            self.fifo_slots.pop(f, None)


def _batched_propagate_tracks_s47(
    sam: Any,
    tracks: dict[int, TrackObj47],
    live_tids: list[int],
    vision_feats: list[torch.Tensor],
    vision_pos_embeds: list[torch.Tensor],
    feat_sizes: list[tuple[int, int]],
    cur_t: int,
    num_frames: int | None = None,
    acm_enabled: bool = False,
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Multi-anchor batched propagation matching official sam.track_step semantics (preserving K=1 S0 path)."""
    from sam2.modeling.sam2_utils import get_1d_sine_pe

    if not live_tids:
        return {}, {}
    device = vision_feats[-1].device
    C = sam.hidden_dim
    H, W = feat_sizes[-1]
    eff_num_frames = num_frames if num_frames is not None else max(cur_t + 1, sam.max_obj_ptrs_in_encoder)
    max_ptrs = min(eff_num_frames, sam.max_obj_ptrs_in_encoder)
    t_diff_max = float(max(1, max_ptrs - 1))
    tpos_dim = C if sam.proj_tpos_enc_in_obj_ptrs else sam.mem_dim
    multimask_output = sam._use_multimask(is_init_cond_frame=False, point_inputs=None)

    cond_cache: dict[int, list[tuple[int, dict]]] = {}
    groups: dict[tuple, list[int]] = {}
    read_meta: dict[int, dict] = {}

    for tid in live_tids:
        tr = tracks[tid]
        conds = tr.active_cond_entries(cur_t, acm_enabled=acm_enabled)
        cond_cache[tid] = conds
        cond_frames = {cf for cf, _ in conds}
        # Omit stale FIFO entries older than cur_t - 15 from read view without deleting pending promotions
        m_trels = tuple(
            sam.num_maskmem - tp
            for tp in range(1, sam.num_maskmem)
            if (cur_t - (sam.num_maskmem - tp)) not in cond_frames
            and 1 <= (sam.num_maskmem - tp) <= max_ptrs - 1
            and (cur_t - (sam.num_maskmem - tp)) in tr.fifo_slots
            and "maskmem_features" in tr.fifo_slots[cur_t - (sam.num_maskmem - tp)]
        )
        p_tdiffs = tuple(
            td
            for td in range(1, max_ptrs)
            if (cur_t - td) not in cond_frames and (cur_t - td) in tr.fifo_slots
        )
        sig = ("s47", len(conds), m_trels, p_tdiffs)
        groups.setdefault(sig, []).append(tid)
        read_meta[tid] = {
            "k": len(conds),
            "cond_frames": [int(cf) for cf, _ in conds],
            "cond_ages": [int(cur_t - cf) for cf, _ in conds],
            "recent_spatial_count": len(m_trels),
            "recent_ptr_count": len(p_tdiffs),
        }

    results: dict[int, dict] = {}
    high_res_base = [
        x.permute(1, 2, 0).view(1, x.size(2), *s) for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
    ]
    curr_last = vision_feats[-1]
    pos_last = vision_pos_embeds[-1]

    for sig, full_tids in groups.items():
        k_cond, m_trels, p_tdiffs = sig[1], sig[2], sig[3]
        if k_cond == 0:
            for tid in full_tids:
                results[tid] = sam.track_step(
                    frame_idx=cur_t,
                    is_init_cond_frame=False,
                    current_vision_feats=vision_feats,
                    current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": dict(tracks[tid].fifo_slots)},
                    num_frames=eff_num_frames,
                    track_in_reverse=False,
                    run_mem_encoder=False,
                    prev_sam_mask_logits=None,
                )
            continue

        for s_idx in range(0, len(full_tids), 16):
            tids = full_tids[s_idx : s_idx + 16]
            B = len(tids)
            batch_conds = [cond_cache[tid] for tid in tids]
            batch_tr = [tracks[tid] for tid in tids]
            to_cat_mem, to_cat_pos = [], []
            ptrs_list, pos_list = [], []

            # 1. Conditioning frames (birth + mature ACM promotions in ascending frame order)
            for ki in range(k_cond):
                c_feats = torch.cat([cs[ki][1]["maskmem_features"] for cs in batch_conds], dim=0).to(device, non_blocking=True)
                c_pos = torch.cat([cs[ki][1]["maskmem_pos_enc"][-1] for cs in batch_conds], dim=0).to(device)
                to_cat_mem.append(c_feats.flatten(2).permute(2, 0, 1))
                to_cat_pos.append(c_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[sam.num_maskmem - 1])
                ptrs_list.append(torch.cat([cs[ki][1]["obj_ptr"] for cs in batch_conds], dim=0).unsqueeze(0))
                pos_list.append(
                    torch.tensor(
                        [float(abs(cur_t - cs[ki][0])) for cs in batch_conds],
                        device=device,
                        dtype=torch.float32,
                    ).unsqueeze(0)
                )

            # 2. Recent spatial FIFO slots (lags 6..1 -> pos idx lag-1)
            for t_rel in m_trels:
                prev_f = cur_t - t_rel
                m_feats = torch.cat([tr.fifo_slots[prev_f]["maskmem_features"] for tr in batch_tr], dim=0).to(device, non_blocking=True)
                m_pos = torch.cat([tr.fifo_slots[prev_f]["maskmem_pos_enc"][-1] for tr in batch_tr], dim=0).to(device)
                to_cat_mem.append(m_feats.flatten(2).permute(2, 0, 1))
                to_cat_pos.append(m_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[t_rel - 1])

            # 3. Recent object pointers (lags 1..15)
            for td in p_tdiffs:
                prev_f = cur_t - td
                p_vec = torch.cat([tr.fifo_slots[prev_f]["obj_ptr"] for tr in batch_tr], dim=0).unsqueeze(0)
                ptrs_list.append(p_vec)
                pos_list.append(torch.full((1, B), float(td), device=device, dtype=torch.float32))

            ptrs = torch.cat(ptrs_list, dim=0)
            pos_tensor = torch.cat(pos_list, dim=0)
            if sam.add_tpos_enc_to_obj_ptrs:
                obj_pos = sam.obj_ptr_tpos_proj(get_1d_sine_pe(pos_tensor / t_diff_max, dim=tpos_dim))
            else:
                obj_pos = ptrs.new_zeros(ptrs.size(0), B, sam.mem_dim)
            if sam.mem_dim < C:
                splits = C // sam.mem_dim
                obj_ptrs = ptrs.reshape(ptrs.size(0), B, splits, sam.mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
                obj_pos = obj_pos.repeat_interleave(splits, dim=0)
            else:
                obj_ptrs = ptrs
            to_cat_mem.append(obj_ptrs)
            to_cat_pos.append(obj_pos)

            memory = torch.cat(to_cat_mem, dim=0)
            memory_pos_embed = torch.cat(to_cat_pos, dim=0)
            pix_feat_with_mem = sam.memory_attention(
                curr=[curr_last.expand(-1, B, -1)],
                curr_pos=[pos_last.expand(-1, B, -1)],
                memory=memory,
                memory_pos=memory_pos_embed,
                num_obj_ptr_tokens=obj_ptrs.shape[0],
            )
            pix_feat = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
            high_res = [h.expand(B, -1, -1, -1) for h in high_res_base]
            (_, _, _, low_res_masks, high_res_masks, obj_ptr_out, object_score_logits) = sam._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=None,
                mask_inputs=None,
                high_res_features=high_res,
                multimask_output=multimask_output,
            )
            for bi, tid in enumerate(tids):
                results[tid] = {
                    "pred_masks": low_res_masks[bi : bi + 1].detach().contiguous().clone(),
                    "pred_masks_high_res": high_res_masks[bi : bi + 1].detach().contiguous().clone(),
                    "obj_ptr": obj_ptr_out[bi : bi + 1].detach().contiguous().clone(),
                    "object_score_logits": object_score_logits[bi : bi + 1].detach().contiguous().clone(),
                }
    return results, read_meta


def _extract_negative_points_1024(
    contrib_masks: dict[int, torch.Tensor],
    cand_box: np.ndarray,
    img_wh: tuple[int, int],
) -> list[tuple[int, float, float]]:
    """Intersect each contributing track mask (asc tid) with candidate 256-grid box raster; pick largest 8-CC centroid pixel."""
    W, H = float(img_wh[0]), float(img_wh[1])
    bx1 = int(np.clip(np.floor(float(cand_box[0]) / W * MASK_RES), 0, MASK_RES - 1))
    by1 = int(np.clip(np.floor(float(cand_box[1]) / H * MASK_RES), 0, MASK_RES - 1))
    bx2 = int(np.clip(np.ceil(float(cand_box[2]) / W * MASK_RES), bx1 + 1, MASK_RES))
    by2 = int(np.clip(np.ceil(float(cand_box[3]) / H * MASK_RES), by1 + 1, MASK_RES))

    neg_pts: list[tuple[int, float, float]] = []
    struct8 = np.ones((3, 3), dtype=np.int32)
    for ctid in sorted(contrib_masks.keys()):
        m_np = contrib_masks[ctid][by1:by2, bx1:bx2].detach().cpu().numpy()
        if not np.any(m_np):
            continue
        lbls, n_comp = cc_label(m_np, structure=struct8)
        if n_comp == 0:
            continue
        best_comp = None
        best_key = None
        for cid in range(1, n_comp + 1):
            ry, rx = np.where(lbls == cid)
            gy = ry + by1
            gx = rx + bx1
            flat_first = int(np.min(gy * MASK_RES + gx))
            key = (-int(len(gy)), flat_first)
            if best_key is None or key < best_key:
                best_key = key
                best_comp = (gx, gy)
        assert best_comp is not None
        gx, gy = best_comp
        mx = float(np.mean(gx))
        my = float(np.mean(gy))
        d2 = (gx.astype(np.float64) - mx) ** 2 + (gy.astype(np.float64) - my) ** 2
        flat = gy * MASK_RES + gx
        ord_p = np.lexsort((flat, d2))
        px = int(gx[ord_p[0]])
        py = int(gy[ord_p[0]])
        neg_pts.append((ctid, (px + 0.5) * 4.0, (py + 0.5) * 4.0))
    return neg_pts


def _clone_mem_entry(entry: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "pred_masks": entry["pred_masks"].detach().clone(),
        "pred_masks_high_res": entry["pred_masks_high_res"].detach().clone(),
        "object_score_logits": entry["object_score_logits"].detach().clone(),
        "obj_ptr": entry["obj_ptr"].detach().clone(),
        "maskmem_features": entry["maskmem_features"].detach().clone(),
        "maskmem_pos_enc": [p.detach().clone() for p in entry["maskmem_pos_enc"]],
    }


def run_s47_sequence(
    models: CleanSamModels,
    seq: str,
    arm: str,
    max_frame: int | None = None,
    save_cache_path: Path | None = None,
    save_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run one deterministic online S47 forward rollout (11 arms: S0..S7, CTI_RELAX_ONLY/DYNAMIC_ONLY/NO_NEGATIVE)."""
    t_wall0 = time.perf_counter()
    sam = models.sam
    device = models.device
    cfg = S0Config()

    if arm in FACTORIAL_BITS:
        c_bit, a_bit, m_bit = FACTORIAL_BITS[arm]
        acm_enabled = bool(a_bit)
        mgg_enabled = bool(m_bit)
    else:
        acm_enabled = False
        mgg_enabled = False
    birth_mode = BIRTH_MODES[arm]
    cov_rule, dynamic_birth, add_negatives, postcheck_dup = BIRTH_SPEC[birth_mode]

    img_dir, feat_dir = seq_paths("train", seq)
    img_files = sorted(img_dir.glob("*.jpg"))
    det_reader = SeqDetections(feat_dir)
    total_frames = len(img_files) if max_frame is None else min(len(img_files), int(max_frame))

    tracks: dict[int, TrackObj47] = {}
    next_tid = 1

    # S36-format emission cache arrays + det_ids
    cache_lists = {
        "frames": [],
        "tids": [],
        "modal_boxes": [],
        "det_boxes": [],
        "has_det": [],
        "det_conf": [],
        "det_ids": [],
        "scores": [],
        "nu": [],
        "ell": [],
        "miou": [],
        "roll_wh": [],
        "nbr_boxes": [],
        "has_nbr": [],
        "obj_ptrs": [],
    }
    counters = {
        "frames": total_frames,
        "det_hi": 0,
        "det_lo": 0,
        "matched_hi": 0,
        "matched_lo": 0,
        "recoveries": 0,
        "birth_candidates": 0,
        "birth_accepted": 0,
        "birth_reject_area": 0,
        "birth_reject_box": 0,
        "birth_reject_occ": 0,
        "birth_reject_empty": 0,
        "birth_reject_dup": 0,
        "negative_boxes": 0,
        "negative_points": 0,
        "same_frame_rechecks": 0,
        "emitted_rows": 0,
        "emitted_without_det": 0,
        "acm_promotions": 0,
        "acm_extra_reads": 0,
        "no_recent_spatial_reads": 0,
        "no_recent_ptr_reads": 0,
        "motion_edges": 0,
        "motion_suppressions": 0,
        "motion_retirements": 0,
        "active_object_steps": 0,
        "k_counts": {str(k): 0 for k in range(1, 7)},
        "acm_extra_with_recovery": 0,
        "acm_no_recent_spatial_with_recovery": 0,
    }
    frame_logs: list[dict[str, Any]] = []
    write_events: list[list[int]] = []  # [t, tid, det_id, is_birth]
    img_wh_seq: tuple[int, int] | None = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for idx_0 in range(total_frames):
        t = idx_0 + 1
        bgr = cv2.imread(str(img_files[idx_0]))
        if bgr is None:
            raise RuntimeError(f"Failed to read {img_files[idx_0]}")
        H_orig, W_orig = bgr.shape[:2]
        img_wh = (W_orig, H_orig)
        img_wh_seq = img_wh

        dets_all = det_reader.get(t, img_wh)
        high_mask = dets_all[:, 4] >= cfg.tau_det
        low_mask = (dets_all[:, 4] >= cfg.tau_det_low) & (~high_mask)
        hi_det_ids = np.where(high_mask)[0].astype(np.int32)
        lo_det_ids = np.where(low_mask)[0].astype(np.int32)
        dets_hi = dets_all[high_mask]
        dets_lo = dets_all[low_mask]
        counters["det_hi"] += int(len(dets_hi))
        counters["det_lo"] += int(len(dets_lo))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            img_norm = models.preprocess_bgr(bgr)
            backbone_out = sam.forward_image(img_norm)
            _, vision_feats, vision_pos_embeds, feat_sizes = sam._prepare_backbone_features(backbone_out)
            del backbone_out, img_norm
        assert torch.isfinite(vision_feats[-1]).all(), f"Non-finite backbone feature at {seq} f={t}"

        # Snapshot pre-update motion predictions BEFORE any update at frame t (no prediction at birth)
        pre_update_pred: dict[int, np.ndarray] = {}
        for tid, tr in tracks.items():
            if tr.state != "TERMINATED" and t > tr.birth_t:
                pre_update_pred[tid] = tr.motion.predict_at(t, img_wh).astype(np.float64)

        live_tids = sorted(tid for tid, tr in tracks.items() if tr.state != "TERMINATED")
        causal_num_frames = max(t + 1, sam.max_obj_ptrs_in_encoder)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            prop_outs, read_meta = _batched_propagate_tracks_s47(
                sam=sam,
                tracks=tracks,
                live_tids=live_tids,
                vision_feats=vision_feats,
                vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                cur_t=t,
                num_frames=causal_num_frames,
                acm_enabled=acm_enabled,
            )

        non_lost_tids = [tid for tid in live_tids if tracks[tid].state != "LOST"]
        lost_tids_prev = [tid for tid in live_tids if tracks[tid].state == "LOST"]
        counters["active_object_steps"] += len(non_lost_tids)

        # Record ACM/FIFO read counters on active tracks
        for tid in non_lost_tids:
            rm = read_meta[tid]
            k_val = min(6, max(1, int(rm["k"])))
            counters["k_counts"][str(k_val)] += 1
            if rm["k"] >= 2:
                counters["acm_extra_reads"] += 1
            if rm["recent_spatial_count"] == 0 and t > tracks[tid].birth_t:
                counters["no_recent_spatial_reads"] += 1
            if rm["recent_ptr_count"] == 0 and t > tracks[tid].birth_t:
                counters["no_recent_ptr_reads"] += 1

        # Compute incoming active masks & scores BEFORE M arbitration and exclusivity
        incoming_raw_masks: dict[int, torch.Tensor] = {}
        incoming_raw_ell: dict[int, float] = {}
        for tid in non_lost_tids:
            incoming_raw_masks[tid] = prop_outs[tid]["pred_masks"][0, 0] > 0
            incoming_raw_ell[tid] = float(prop_outs[tid]["object_score_logits"].item())

        # Compute raw collision edges (>0.80 mask IoU, int counts, float64 ratio) across ALL arms BEFORE M
        trig_edges = []
        raw_edge_records = []
        if len(non_lost_tids) >= 2:
            m_act = torch.stack([incoming_raw_masks[tid].flatten() for tid in non_lost_tids], dim=0).to(torch.float32)
            areas = m_act.sum(dim=1).detach().cpu().numpy().astype(np.int64)
            inter_mat = (m_act @ m_act.T).detach().cpu().numpy().astype(np.int64)
            for idx_i in range(len(non_lost_tids)):
                for idx_j in range(idx_i + 1, len(non_lost_tids)):
                    tid_i, tid_j = non_lost_tids[idx_i], non_lost_tids[idx_j]
                    inter = int(inter_mat[idx_i, idx_j])
                    union = int(areas[idx_i] + areas[idx_j] - inter)
                    iou = float(inter / union) if union > 0 else 0.0
                    if iou > 0.80:
                        counters["motion_edges"] += 1
                        trig_edges.append((-iou, min(tid_i, tid_j), max(tid_i, tid_j), iou))
        trig_edges.sort()

        suppressed_by_winner: dict[int, int] = {}
        if mgg_enabled and trig_edges:
            for _neg_iou, ti, tj, iou_val in trig_edges:
                if ti in suppressed_by_winner or tj in suppressed_by_winner:
                    raw_edge_records.append({"i": ti, "j": tj, "iou": iou_val, "action": "skipped_already_suppressed"})
                    continue
                tri, trj = tracks[ti], tracks[tj]
                si, sj = incoming_raw_ell[ti], incoming_raw_ell[tj]

                # Frozen histories in [t-8, t-1]
                prev_scores_i = [v for fr, v in tri.score_hist.items() if t - 8 <= fr <= t - 1]
                prev_scores_j = [v for fr, v in trj.score_hist.items() if t - 8 <= fr <= t - 1]
                pm_i = float(np.mean(prev_scores_i)) if prev_scores_i else None
                pm_j = float(np.mean(prev_scores_j)) if prev_scores_j else None

                shared_t = [fr for fr in sorted(tri.motion_hist.keys() & trj.motion_hist.keys()) if t - 8 <= fr <= t - 1]
                dist_sq = None
                if len(shared_t) >= 2:
                    d2s = []
                    for fr in shared_t:
                        bi, bj = tri.motion_hist[fr], trj.motion_hist[fr]
                        cxi, cyi = 0.5 * (bi[0] + bi[2]), 0.5 * (bi[1] + bi[3])
                        cxj, cyj = 0.5 * (bj[0] + bj[2]), 0.5 * (bj[1] + bj[3])
                        mw = 0.5 * ((bi[2] - bi[0]) + (bj[2] - bj[0]))
                        mh = 0.5 * ((bi[3] - bi[1]) + (bj[3] - bj[1]))
                        dx = (cxi - cxj) / (0.20 * max(mw, 1e-6))
                        dy = (cyi - cyj) / (0.20 * max(mh, 1e-6))
                        d2s.append(dx * dx + dy * dy)
                    dist_sq = float(np.mean(d2s))

                loser, reason = arbitrate_motion_pair(
                    i_tid=ti,
                    j_tid=tj,
                    i_birth=tri.birth_t,
                    j_birth=trj.birth_t,
                    i_score=si,
                    j_score=sj,
                    i_prev_mean=pm_i,
                    j_prev_mean=pm_j,
                    distance_sq=dist_sq,
                    n_shared_motion=len(shared_t),
                )
                winner = tj if loser == ti else ti
                suppressed_by_winner[loser] = winner
                counters["motion_suppressions"] += 1
                raw_edge_records.append(
                    {"i": ti, "j": tj, "iou": iou_val, "winner": winner, "loser": loser, "reason": reason, "dist_sq": dist_sq}
                )
        elif trig_edges:
            for _neg_iou, ti, tj, iou_val in trig_edges:
                raw_edge_records.append({"i": ti, "j": tj, "iou": iou_val, "action": "counted_only_m_off"})

        suppressed_set = set(suppressed_by_winner.keys())
        non_lost_surv = [tid for tid in non_lost_tids if tid not in suppressed_set]

        # Record unsuppressed active score histories for future frames
        for tid in non_lost_surv:
            tracks[tid].score_hist[t] = incoming_raw_ell[tid]
            for old_f in [k for k in tracks[tid].score_hist if k < t - 8]:
                tracks[tid].score_hist.pop(old_f, None)

        raw_masks: dict[int, torch.Tensor] = {}
        prop_boxes: dict[int, np.ndarray] = {}
        if lost_tids_prev:
            lr_lost = torch.cat([prop_outs[tid]["pred_masks"] for tid in lost_tids_prev], dim=0)[:, 0] > 0
            for i, tid in enumerate(lost_tids_prev):
                tr = tracks[tid]
                raw_masks[tid] = lr_lost[i]
                tr.cur_ell = float(prop_outs[tid]["object_score_logits"].item())
                tr.cur_obj_ptr = prop_outs[tid]["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                mbox_l = _mask_to_box_orig(lr_lost[i], img_wh)
                if mbox_l is not None:
                    prop_boxes[tid] = mbox_l
                tr.last_modal_box = None
                tr.cur_nu = 0.0
                tr.cur_miou = 0.0

        K_act = len(non_lost_surv)
        if K_act > 0:
            lr_act = torch.cat([prop_outs[tid]["pred_masks"] for tid in non_lost_surv], dim=0)[:, 0]
            winner_pix = torch.argmax(lr_act, dim=0)
            raw_act = lr_act > 0
            raw_areas = raw_act.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)

            flat_r = raw_act.flatten(1).to(torch.float32)
            inter_mat_s = (flat_r @ flat_r.T).detach().cpu().numpy()
            min_areas = np.maximum(1.0, np.minimum(raw_areas[:, None], raw_areas[None, :]))
            miou_mat = inter_mat_s / min_areas
            np.fill_diagonal(miou_mat, 0.0)

            for i, tid in enumerate(non_lost_surv):
                tr = tracks[tid]
                raw_masks[tid] = raw_act[i]
                tr.cur_ell = incoming_raw_ell[tid]
                tr.cur_obj_ptr = prop_outs[tid]["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                ex_i = raw_act[i] & (winner_pix == i)
                r_cnt = max(float(raw_areas[i]), 1.0)
                tr.cur_nu = float(ex_i.sum().item()) / r_cnt if raw_areas[i] > 0 else 0.0
                tr.cur_miou = float(miou_mat[i].max()) if K_act > 1 else 0.0
                mbox = _mask_to_box_orig(raw_act[i], img_wh)
                tr.last_modal_box = mbox
                if mbox is not None:
                    prop_boxes[tid] = mbox

        for tid in non_lost_surv + lost_tids_prev:
            tracks[tid].matched_det_box = None
            tracks[tid].matched_det_conf = 0.0
            tracks[tid].matched_det_id = -1

        matched_hi_dets: set[int] = set()
        matched_tids: set[int] = set()

        def match_stage(
            cand_tids: list[int],
            dets_sub: np.ndarray,
            det_id_sub: np.ndarray,
            used_det_set: set[int] | None = None,
            is_hi: bool = True,
        ) -> None:
            if not cand_tids or len(dets_sub) == 0:
                return
            t_boxes = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in cand_tids], axis=0)
            b_iou = _box_iou_np(t_boxes, dets_sub[:, :4])
            m_tensors = torch.stack([raw_masks[tid] for tid in cand_tids], dim=0)
            mb_iou, _ = _integral_mask_overlap(m_tensors, dets_sub[:, :4], img_wh)
            sim = np.maximum(0.5 * mb_iou + 0.5 * b_iou, 0.85 * b_iou)
            ri, ci = linear_sum_assignment(1.0 - sim)
            for r, c in zip(ri, ci):
                if sim[r, c] >= cfg.tau_match:
                    tid = cand_tids[r]
                    tracks[tid].matched_det_box = dets_sub[c, :4].copy()
                    tracks[tid].matched_det_conf = float(dets_sub[c, 4])
                    tracks[tid].matched_det_id = int(det_id_sub[c])
                    tracks[tid].last_score = float(dets_sub[c, 4])
                    matched_tids.add(tid)
                    if is_hi:
                        counters["matched_hi"] += 1
                    else:
                        counters["matched_lo"] += 1
                    if used_det_set is not None:
                        used_det_set.add(c)

        rel_tids = [tid for tid in non_lost_surv if tracks[tid].state == "RELIABLE" and tracks[tid].unmatched_det_frames == 0]
        con_tids = [tid for tid in non_lost_surv if tid not in set(rel_tids)]
        match_stage(rel_tids, dets_hi, hi_det_ids, matched_hi_dets, is_hi=True)
        rem_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        if con_tids and rem_hi_idx:
            sub_used: set[int] = set()
            match_stage(con_tids, dets_hi[rem_hi_idx], hi_det_ids[rem_hi_idx], sub_used, is_hi=True)
            for sc in sub_used:
                matched_hi_dets.add(rem_hi_idx[sc])
        rem_active = [tid for tid in non_lost_surv if tid not in matched_tids]
        match_stage(rem_active, dets_lo, lo_det_ids, None, is_hi=False)

        for tid in non_lost_surv:
            if tracks[tid].matched_det_box is not None:
                tracks[tid].unmatched_det_frames = 0
            else:
                tracks[tid].unmatched_det_frames += 1

        unmatched_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        unmatched_hi = dets_hi[unmatched_hi_idx] if unmatched_hi_idx else np.zeros((0, 5), dtype=np.float32)
        unmatched_hi_det_ids = hi_det_ids[unmatched_hi_idx] if unmatched_hi_idx else np.zeros((0,), dtype=np.int32)

        contrib_masks: dict[int, torch.Tensor] = {
            tid: raw_masks[tid]
            for tid in non_lost_surv
            if tracks[tid].last_modal_box is not None and tracks[tid].unmatched_det_frames <= 2
        }
        union_occ = torch.any(torch.stack(list(contrib_masks.values()), dim=0), dim=0) if contrib_masks else None

        # Persistent SAM 2.1 LOST recovery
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
                    pt = _box_to_point_inputs(db, img_wh, device)
                    conds_rec = tr.active_cond_entries(t, acm_enabled=acm_enabled)
                    rec_cond_dict = {cf: entry for cf, entry in conds_rec}
                    rec_fifo = {f: entry for f, entry in tr.fifo_slots.items() if f not in rec_cond_dict and 1 <= t - f <= 15}
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict={"cond_frame_outputs": rec_cond_dict, "non_cond_frame_outputs": rec_fifo},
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
                    tr.matched_det_id = int(unmatched_hi_det_ids[c])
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
                    counters["recoveries"] += 1
                    if len(conds_rec) >= 2:
                        counters["acm_extra_with_recovery"] += 1
                    if read_meta[tid]["recent_spatial_count"] == 0:
                        counters["acm_no_recent_spatial_with_recovery"] += 1
                    contrib_masks[tid] = rmask
                    union_occ = rmask if union_occ is None else (union_occ | rmask)

        # Target birth C across unmatched_hi in original ascending order
        birth_records = []
        newborn_tids: set[int] = set()
        if len(unmatched_hi) > 0:
            active_boxes_list = [
                tracks[tid].last_modal_box
                for tid in non_lost_surv + list(recovered_lost_tids)
                if tracks[tid].last_modal_box is not None
            ]
            # Precompute static arrays for static birth arms (matches S36 exact evaluation)
            static_union = union_occ
            static_occ_fracs = _occ_box_fraction(static_union, unmatched_hi[:, :4], img_wh)
            static_active_boxes = np.stack(active_boxes_list, axis=0) if active_boxes_list else np.zeros((0, 4), dtype=np.float32)
            static_max_box_ious = _box_iou_np(unmatched_hi[:, :4], static_active_boxes).max(axis=1) if len(static_active_boxes) else np.zeros((len(unmatched_hi),), dtype=np.float32)

            cur_union = static_union
            accepted_this_frame = 0
            for di in range(len(unmatched_hi)):
                if di in reid_recovered_dets:
                    continue
                counters["birth_candidates"] += 1
                db = unmatched_hi[di, :4]
                det_id_cand = int(unmatched_hi_det_ids[di])
                area_cand = float((db[2] - db[0]) * (db[3] - db[1]))
                pred_area_fail = area_cand < cfg.min_box_area

                if dynamic_birth and accepted_this_frame > 0:
                    cur_active_arr = np.stack(active_boxes_list, axis=0) if active_boxes_list else np.zeros((0, 4), dtype=np.float32)
                    max_biou = float(_box_iou_np(db[None, :], cur_active_arr)[0].max()) if len(cur_active_arr) else 0.0
                    occ_f = float(_occ_box_fraction(cur_union, db[None, :], img_wh)[0])
                    counters["same_frame_rechecks"] += 1
                else:
                    max_biou = float(static_max_box_ious[di])
                    occ_f = float(static_occ_fracs[di])

                pred_box_fail = max_biou >= 0.45
                if cov_rule == "strict":
                    pred_occ_fail = occ_f >= cfg.tau_new
                else:
                    pred_occ_fail = np.float32(occ_f) > np.float32(0.55)

                if pred_area_fail:
                    counters["birth_reject_area"] += 1
                    birth_records.append({"det_id": det_id_cand, "box": db.tolist(), "conf": float(unmatched_hi[di, 4]), "reason": "area", "occ": occ_f, "max_biou": max_biou})
                    continue
                if pred_box_fail:
                    counters["birth_reject_box"] += 1
                    birth_records.append({"det_id": det_id_cand, "box": db.tolist(), "conf": float(unmatched_hi[di, 4]), "reason": "box", "occ": occ_f, "max_biou": max_biou})
                    continue
                if pred_occ_fail:
                    counters["birth_reject_occ"] += 1
                    birth_records.append({"det_id": det_id_cand, "box": db.tolist(), "conf": float(unmatched_hi[di, 4]), "reason": "occ", "occ": occ_f, "max_biou": max_biou})
                    continue

                pt = _box_to_point_inputs(db, img_wh, device)
                neg_pts = []
                if add_negatives and (np.float32(occ_f) > np.float32(0.35)) and (np.float32(occ_f) <= np.float32(0.55)):
                    neg_pts = _extract_negative_points_1024(contrib_masks, db, img_wh)
                    if neg_pts:
                        counters["negative_boxes"] += 1
                        counters["negative_points"] += len(neg_pts)
                        extra_coords = torch.tensor([[[nx, ny] for _ctid, nx, ny in neg_pts]], dtype=torch.float32, device=device)
                        extra_lbls = torch.zeros((1, len(neg_pts)), dtype=torch.int32, device=device)
                        pt["point_coords"] = torch.cat([pt["point_coords"], extra_coords], dim=1)
                        pt["point_labels"] = torch.cat([pt["point_labels"], extra_lbls], dim=1)

                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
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
                prop_area = int(rmask.sum().item())
                dup_frac = 0.0
                if cur_union is not None and prop_area > 0:
                    dup_frac = float(int((rmask & cur_union).sum().item())) / float(prop_area)

                if postcheck_dup:
                    if prop_area == 0:
                        counters["birth_reject_empty"] += 1
                        birth_records.append({"det_id": det_id_cand, "box": db.tolist(), "conf": float(unmatched_hi[di, 4]), "reason": "empty", "occ": occ_f, "max_biou": max_biou, "neg_pts": neg_pts})
                        continue
                    if dup_frac > 0.03:
                        counters["birth_reject_dup"] += 1
                        birth_records.append({"det_id": det_id_cand, "box": db.tolist(), "conf": float(unmatched_hi[di, 4]), "reason": "dup", "occ": occ_f, "max_biou": max_biou, "dup_frac": dup_frac, "neg_pts": neg_pts})
                        continue

                tid = next_tid
                next_tid += 1
                tmp_mb = _mask_to_box_orig(rmask, img_wh)
                mbox = tmp_mb if tmp_mb is not None else db.copy()
                tr = TrackObj47(
                    tid=tid,
                    birth_t=t,
                    motion=MotionState(mbox, t),
                    roll_w=float(mbox[2] - mbox[0]),
                    roll_h=float(mbox[3] - mbox[1]),
                    roll_area=max(1.0, float(prop_area)),
                    last_modal_box=mbox,
                    last_score=float(unmatched_hi[di, 4]),
                    matched_det_box=db.copy(),
                    matched_det_conf=float(unmatched_hi[di, 4]),
                    matched_det_id=det_id_cand,
                    cur_ell=float(out["object_score_logits"].item()),
                    cur_nu=1.0,
                    cur_miou=0.0,
                    cur_obj_ptr=out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy(),
                )
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=out["pred_masks_high_res"],
                        object_score_logits=out["object_score_logits"],
                        is_mask_from_pts=True,
                    )
                tr.cond_anchor = (t, _pack_mem_entry(out, mf, mp))
                tr.write_det_hist.append((t, det_id_cand))
                write_events.append([int(t), int(tid), int(det_id_cand), 1])
                tracks[tid] = tr
                prop_outs[tid] = out
                raw_masks[tid] = rmask
                newborn_tids.add(tid)
                accepted_this_frame += 1
                counters["birth_accepted"] += 1
                birth_records.append({"det_id": det_id_cand, "tid": tid, "box": db.tolist(), "conf": float(unmatched_hi[di, 4]), "reason": "accepted", "occ": occ_f, "max_biou": max_biou, "dup_frac": dup_frac, "neg_pts": neg_pts})
                if dynamic_birth:
                    cur_union = rmask if cur_union is None else (cur_union | rmask)
                    contrib_masks[tid] = rmask
                    active_boxes_list.append(mbox)
                else:
                    union_occ = rmask if union_occ is None else (union_occ | rmask)

        # Lost timeout (non-suppressed lost tracks only)
        for tid in lost_tids_prev:
            if tid not in recovered_lost_tids:
                tr = tracks[tid]
                tr.lost_frames += 1
                if tr.lost_frames > cfg.t_lost:
                    tr.state = "TERMINATED"

        # State update and FIFO write gate for surviving non-lost + recovered tracks
        to_encode_s0 = []
        for tid in non_lost_surv + list(recovered_lost_tids):
            tr = tracks[tid]
            has_mask = tr.last_modal_box is not None and tr.cur_ell > 0.0
            if tid in recovered_lost_tids and has_mask:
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
                    # Record pre-update motion prediction for matched emission when t > birth_t
                    if t in pre_update_pred:
                        tr.motion_hist[t] = pre_update_pred[t]
                        for old_f in [k for k in tr.motion_hist if k < t - 8]:
                            tr.motion_hist.pop(old_f, None)
                if tr.unmatched_det_frames == 0 and tr.cur_ell >= cfg.tau_mem_s0:
                    to_encode_s0.append(tid)
            elif tr.matched_det_box is not None:
                tr.lost_frames = 0
                tr.state = "CONTESTED_OCCLUDED"
                tr.last_modal_box = tr.matched_det_box.copy()
                tr.motion.update(tr.last_modal_box, t)
                if t in pre_update_pred:
                    tr.motion_hist[t] = pre_update_pred[t]
                    for old_f in [k for k in tr.motion_hist if k < t - 8]:
                        tr.motion_hist.pop(old_f, None)
            else:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                tr.last_modal_box = None

        encoded_s0_tids: set[int] = set()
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
                        tr.prune_fifo(t)
                        encoded_s0_tids.add(tid)
                        if tr.matched_det_id >= 0:
                            tr.write_det_hist.append((t, tr.matched_det_id))
                            write_events.append([int(t), int(tid), int(tr.matched_det_id), 0])
                            # Trim beyond 25 frames? Keep lightweight last 25 writes + birth
                del hr_all_e, sc_all_e
        prop_outs.clear()

        # Track surviving emitted detections on frame t (EXCLUDING suppressed tids!)
        alive_emit = sorted(
            tid for tid in (non_lost_surv + list(recovered_lost_tids) + list(newborn_tids))
            if tid in tracks and tracks[tid].state in ("RELIABLE", "CONTESTED_OCCLUDED") and tracks[tid].last_modal_box is not None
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

            counters["emitted_rows"] += 1
            if tr.matched_det_box is None:
                counters["emitted_without_det"] += 1
            cache_lists["frames"].append(t)
            cache_lists["tids"].append(tid)
            cache_lists["modal_boxes"].append(mb.copy())
            cache_lists["det_boxes"].append(tr.matched_det_box.copy() if tr.matched_det_box is not None else np.zeros(4, dtype=np.float32))
            cache_lists["has_det"].append(1 if tr.matched_det_box is not None else 0)
            cache_lists["det_conf"].append(float(tr.matched_det_conf))
            cache_lists["det_ids"].append(int(tr.matched_det_id))
            cache_lists["scores"].append(float(tr.last_score))
            cache_lists["nu"].append(float(tr.cur_nu))
            cache_lists["ell"].append(float(tr.cur_ell))
            cache_lists["miou"].append(float(tr.cur_miou))
            cache_lists["roll_wh"].append([float(tr.roll_w), float(tr.roll_h)])
            cache_lists["nbr_boxes"].append(nbr_b.copy() if nbr_b is not None else np.zeros(4, dtype=np.float32))
            cache_lists["has_nbr"].append(1 if nbr_b is not None else 0)
            ptr = tr.cur_obj_ptr if tr.cur_obj_ptr is not None else np.zeros(256, dtype=np.float16)
            cache_lists["obj_ptrs"].append(ptr)

        # ACM promotion AFTER emission and regular FIFO writes (cadence 10)
        promoted_tids = []
        if acm_enabled and (t % 10 == 0) and alive_emit:
            for tid in alive_emit:
                if tid not in encoded_s0_tids:
                    continue
                if tid in newborn_tids or tid in recovered_lost_tids or tid in suppressed_set:
                    continue
                tr = tracks[tid]
                if tr.state != "RELIABLE" or tr.matched_det_conf < 0.50:
                    continue
                if not bool(raw_masks[tid].any().item()):
                    continue
                mb_tid = emit_boxes[tid]
                max_other_iou = 0.0
                for oid in alive_emit:
                    if oid != tid:
                        max_other_iou = max(max_other_iou, _single_iou(mb_tid, emit_boxes[oid]))
                if max_other_iou >= 0.50:
                    continue
                tr.acm_promotions.append((t, _clone_mem_entry(tr.fifo_slots[t])))
                counters["acm_promotions"] += 1
                promoted_tids.append(tid)

        # Commit M consecutive suppression streaks & retirements EXACTLY ONCE at end of frame t
        retired_tids_m = []
        if mgg_enabled:
            for tid, tr in list(tracks.items()):
                if tr.state == "TERMINATED":
                    continue
                if tid in suppressed_by_winner:
                    w_tid = suppressed_by_winner[tid]
                    if tr.suppress_winner == w_tid:
                        tr.suppress_streak += 1
                    else:
                        tr.suppress_winner = w_tid
                        tr.suppress_streak = 1
                    if tr.suppress_streak >= 2:
                        tr.state = "TERMINATED"
                        counters["motion_retirements"] += 1
                        retired_tids_m.append(tid)
                elif tid in non_lost_surv or tid in recovered_lost_tids:
                    tr.suppress_winner = None
                    tr.suppress_streak = 0

        for tid in [k for k, tr in tracks.items() if tr.state == "TERMINATED"]:
            tracks.pop(tid, None)

        if save_ledger_path is not None:
            frame_logs.append(
                {
                    "t": t,
                    "raw_collision_edges": raw_edge_records,
                    "suppressed": suppressed_by_winner,
                    "retired_m": retired_tids_m,
                    "births": birth_records,
                    "acm_promoted": promoted_tids,
                    "read_k": {str(tid): read_meta[tid]["k"] for tid in non_lost_tids},
                    "emitted_tids": alive_emit,
                    "emitted_det_ids": [int(cache_lists["det_ids"][-len(alive_emit) + idx]) for idx in range(len(alive_emit))],
                    "emitted_writes": {str(tid): tracks[tid].write_det_hist[-6:] for tid in alive_emit if tid in tracks},
                }
            )

    elapsed = time.perf_counter() - t_wall0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    peak_reserved_gib = float(torch.cuda.max_memory_reserved(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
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
            det_ids=np.asarray(cache_lists["det_ids"], dtype=np.int32),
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

    if save_ledger_path is not None:
        save_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_l = save_ledger_path.with_suffix(".gz.tmp")
        with gzip.open(tmp_l, "wt", encoding="utf-8") as gf:
            json.dump({"seq": seq, "arm": arm, "counters": counters, "write_events": write_events, "frames": frame_logs}, gf, allow_nan=False)
        tmp_l.replace(save_ledger_path)

    tracks.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm,
        "sequence": seq,
        "frames": total_frames,
        "elapsed_seconds": round(elapsed, 4),
        "fps": round(fps, 3),
        "peak_vram_gib": round(peak_vram_gib, 4),
        "peak_reserved_gib": round(peak_reserved_gib, 4),
        "counters": counters,
    }
