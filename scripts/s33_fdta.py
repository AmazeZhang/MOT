"""S33 Part B1: Official FDTA zero-leakage split audit, failure diagnostics, and causal plugins."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from s33_arbitrator import Sam2Client, Sam2LocalWindowArbitrator, boxes_iou
from s33_common import (
    FDTA_DANCE_CKPT,
    FDTA_REPO,
    FDTA_SPORTS_CKPT,
    ROOT,
    RUN,
    S26,
    UUID,
    dancetrack_test_inventory,
    now,
    read,
    sha,
    write,
)


def _ensure_fdta_imports():
    if str(FDTA_REPO) not in sys.path:
        sys.path.insert(0, str(FDTA_REPO))


def inspect_ckpt_metadata(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = {k: ckpt[k] for k in ckpt.keys() if k != "model"}
    # Summarize nested non-tensor dicts safely.
    safe = {}
    for k, v in meta.items():
        try:
            json.dumps(v)
            safe[k] = v
        except TypeError:
            safe[k] = str(v)
    return dict(
        path=str(ckpt_path),
        bytes=ckpt_path.stat().st_size,
        sha256=sha(ckpt_path),
        top_keys=list(ckpt.keys()),
        model_param_count=len(ckpt.get("model", {})),
        metadata=safe,
    )


def build_fdta_model(dataset_name: str, ckpt_path: Path, device: torch.device):
    _ensure_fdta_imports()
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(FDTA_REPO))
        from configs.util import load_super_config
        from models.fdta import build as build_fdta
        from utils.misc import yaml_to_dict

        cfg_file = FDTA_REPO / "configs" / ("dancetrack.yaml" if dataset_name == "DanceTrack" else "sportsmot.yaml")
        config = yaml_to_dict(str(cfg_file))
        config = load_super_config(config, config.get("SUPER_CONFIG_PATH"))
        config["DEVICE"] = str(device)
        model, _ = build_fdta(config)
    finally:
        os.chdir(prev_cwd)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["model"]
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in raw_sd.items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model, config


def _cxcywh_norm_to_xyxy_px(boxes: torch.Tensor, unnorm: torch.Tensor) -> np.ndarray:
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    xyxy = torch.stack([x1, y1, x2, y2], dim=-1) * unnorm
    return xyxy.detach().cpu().numpy().astype(np.float32)


def build_plugin_tracker(model, config, seq_hw, mode: str, plugin_cfg: dict, arbitrator: Sam2LocalWindowArbitrator | None):
    _ensure_fdta_imports()
    from models.runtime_tracker import RuntimeTracker
    from utils.box_ops import box_cxcywh_to_xywh
    from utils.misc import distributed_device

    protocol = "object-max" if mode == "B0_ORIG" else "hungarian"
    dtype = torch.float16 if str(config.get("INFERENCE_DTYPE", "FP32")) == "FP16" else torch.float32

    class PluginRuntimeTracker(RuntimeTracker):
        def __init__(self):
            super().__init__(
                model=model,
                sequence_hw=seq_hw,
                use_sigmoid=bool(config.get("USE_SIGMOID", False)),
                assignment_protocol=protocol,
                miss_tolerance=int(config["MISS_TOLERANCE"]),
                det_thresh=float(config["DET_THRESH"]),
                newborn_thresh=float(config["NEWBORN_THRESH"]),
                id_thresh=float(config["ID_THRESH"]),
                area_thresh=int(config.get("AREA_THRESH", 0)),
                only_detr=bool(config.get("ONLY_DETR", False)),
                dtype=dtype,
            )
            self.mode = mode
            self.cfg = dict(plugin_cfg or {})
            self.arbitrator = arbitrator
            self.frame_idx = 0
            self.diag = Counter()

            # Track hygiene and clean prototype archive for B2 / B3 modes.
            self.track_hits = Counter()
            self.clean_protos = {}      # tid -> normalized 256-d CPU numpy/torch tensor
            self.last_clean_box = {}    # tid -> np.ndarray(4,) xyxy_px
            self.last_seen_frame = {}   # tid -> int
            self.dormant_archive = {}   # tid -> dict(proto, box, frame)
            self._pending_polluted_slots = set()
            self._pending_reentries = {}  # newborn_det_idx_marker or word_slot override

        def _compute_id_scores(self, boxes: torch.Tensor, output_embeds: torch.Tensor):
            if self.trajectory_features.shape[0] == 0 or len(boxes) == 0:
                return None
            dev = distributed_device()
            current_features = output_embeds[None, ...]
            current_boxes = boxes[None, ...]
            current_masks = torch.zeros((1, output_embeds.shape[0]), dtype=torch.bool, device=dev)
            current_times = self.trajectory_times.shape[0] * torch.ones(
                (1, output_embeds.shape[0]), dtype=torch.int64, device=dev
            )
            seq_info = {
                "trajectory_features": self.trajectory_features[None, None, ...],
                "trajectory_boxes": self.trajectory_boxes[None, None, ...],
                "trajectory_id_labels": self.trajectory_id_labels[None, None, ...],
                "trajectory_times": self.trajectory_times[None, None, ...],
                "trajectory_masks": self.trajectory_masks[None, None, ...],
                "unknown_features": current_features[None, None, ...],
                "unknown_boxes": current_boxes[None, None, ...],
                "unknown_masks": current_masks[None, None, ...],
                "unknown_times": current_times[None, None, ...],
            }
            seq_info = self.model(seq_info=seq_info, part="trajectory_embedding")
            seq_info = self.model(seq_info=seq_info, part="trajectory_modeling")
            id_logits, _, _ = self.model(seq_info=seq_info, part="id_decoder")
            id_logits = id_logits[0, 0, 0]
            if not self.use_sigmoid:
                return id_logits.softmax(dim=-1)
            return id_logits.sigmoid()

        def _score_margins(self, id_scores: torch.Tensor, active_slots: list[int]):
            if id_scores is None or len(active_slots) < 2 or len(id_scores) == 0:
                return 1.0, ([], [], None)
            sub = id_scores[:, active_slots].detach().cpu().numpy()
            row_m = []
            for i in range(len(sub)):
                s = np.sort(sub[i])[::-1]
                row_m.append((float(s[0] - s[1]), i))
            col_m = []
            if len(sub) >= 2:
                for j in range(len(active_slots)):
                    s = np.sort(sub[:, j])[::-1]
                    col_m.append((float(s[0] - s[1]), j))
            min_m = min([x[0] for x in row_m] + [x[0] for x in col_m], default=1.0)
            return min_m, (row_m, col_m, sub)

        def _detect_pollution(self, boxes_px: np.ndarray, det_scores: torch.Tensor):
            n = len(boxes_px)
            if n <= 1:
                return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float32)
            iou_m = boxes_iou(boxes_px, boxes_px)
            np.fill_diagonal(iou_m, 0.0)
            max_ov = iou_m.max(axis=1)
            tau_ov = float(self.cfg.get("tau_ov", 0.45))
            tau_det_clean = float(self.cfg.get("tau_det_clean", 0.65))
            sc_np = det_scores.detach().cpu().numpy()
            polluted = (max_ov >= tau_ov) | ((max_ov >= 0.55 * tau_ov) & (sc_np < tau_det_clean))
            return polluted, max_ov

        def _archive_retired_slots(self, retired_slots: set[int]):
            for slot in retired_slots:
                tid = self.id_label_to_id.get(slot)
                if tid is None:
                    continue
                if self.track_hits[tid] >= 3 and tid in self.clean_protos:
                    self.dormant_archive[tid] = dict(
                        proto=self.clean_protos[tid],
                        box=self.last_clean_box.get(tid),
                        last_seen=self.last_seen_frame.get(tid, self.frame_idx - self.miss_tolerance),
                    )
            # Prune stale entries beyond max archive gap (90 frames).
            stale = [tid for tid, item in self.dormant_archive.items() if (self.frame_idx - item["last_seen"]) > 90]
            for tid in stale:
                self.dormant_archive.pop(tid, None)

        def _match_dormant_reentry(self, newborn_indices: list[int], boxes_px: np.ndarray, output_embeds: torch.Tensor, max_ov: np.ndarray):
            if not newborn_indices or not self.dormant_archive:
                return {}
            # Consider tracks retired beyond miss_tolerance (or in [31, 90]) within 90 frames.
            dormant_tids = [
                tid
                for tid, item in sorted(self.dormant_archive.items())
                if 1 <= (self.frame_idx - item["last_seen"]) <= 90
            ]
            if not dormant_tids:
                return {}
            tau_re = float(self.cfg.get("tau_re", 0.78))
            emb_norm = F.normalize(output_embeds.float(), dim=-1).detach().cpu()
            sim_mat = np.full((len(newborn_indices), len(dormant_tids)), -1.0, dtype=np.float32)
            for r, d_idx in enumerate(newborn_indices):
                if max_ov[d_idx] >= 0.70:
                    continue
                bx = boxes_px[d_idx]
                cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                diag = float(np.hypot(max(1.0, bx[2] - bx[0]), max(1.0, bx[3] - bx[1])))
                for c, tid in enumerate(dormant_tids):
                    item = self.dormant_archive[tid]
                    gap = max(1, self.frame_idx - item["last_seen"])
                    prev_b = item["box"]
                    if prev_b is not None:
                        pcx, pcy = 0.5 * (prev_b[0] + prev_b[2]), 0.5 * (prev_b[1] + prev_b[3])
                        pdiag = float(np.hypot(max(1.0, prev_b[2] - prev_b[0]), max(1.0, prev_b[3] - prev_b[1])))
                        dist = float(np.hypot(cx - pcx, cy - pcy)) / max(40.0, 0.5 * (diag + pdiag))
                        if dist > max(2.5, 0.16 * gap + 1.5):
                            continue
                    sim = float(torch.dot(emb_norm[d_idx], item["proto"]).item())
                    if sim >= tau_re:
                        sim_mat[r, c] = sim
            cost = np.where(sim_mat >= tau_re, -sim_mat, 100.0)
            ri, ci = linear_sum_assignment(cost)
            matches = {}
            for r, c in zip(ri, ci):
                if sim_mat[r, c] >= tau_re:
                    matches[newborn_indices[int(r)]] = dormant_tids[int(c)]
            return matches

        @torch.no_grad()
        def update(self, image, count_only: bool = False):
            self.frame_idx += 1
            detr_out = self.model(frames=image, part="detr")
            scores, categories, boxes, output_embeds = self._get_activate_detections(detr_out=detr_out)
            dev = boxes.device
            boxes_px = _cxcywh_norm_to_xyxy_px(boxes, self.bbox_unnorm) if len(boxes) else np.empty((0, 4), dtype=np.float32)

            if self.mode in ("B0_ORIG", "B1_HUNGARIAN"):
                id_scores = self._compute_id_scores(boxes=boxes, output_embeds=output_embeds)
                if id_scores is None:
                    id_pred_labels = self.num_id_vocabulary * torch.ones(len(boxes), dtype=torch.int64, device=dev)
                else:
                    if protocol == "object-max":
                        id_labels = self._object_max_assignment(id_scores=id_scores)
                    else:
                        id_labels = self._hungarian_assignment(id_scores=id_scores)
                    id_pred_labels = torch.tensor(id_labels, dtype=torch.int64, device=distributed_device())

                    # Record FDTA_ORIG failure mechanism diagnostics on clean run.
                    if self.mode == "B0_ORIG" and self.trajectory_id_labels.shape[0] > 0:
                        active_slots = self.trajectory_id_labels[0].tolist()
                        max_valid_id = id_scores[:, active_slots].max(dim=-1).values if active_slots else torch.zeros(len(boxes), device=dev)
                        if protocol == "object-max":
                            top_slot = id_scores.argmax(dim=-1)
                            for i in range(len(boxes)):
                                if id_pred_labels[i].item() == self.num_id_vocabulary and top_slot[i].item() != self.num_id_vocabulary and max_valid_id[i].item() >= self.id_thresh:
                                    self.diag["object_max_runnerup_competing_drops"] += 1
                                    if scores[i].item() > self.newborn_thresh:
                                        self.diag["object_max_runnerup_forced_newborn"] += 1
                        min_m, _ = self._score_margins(id_scores, active_slots)
                        iou_d = boxes_iou(boxes_px, boxes_px) if len(boxes_px) > 1 else np.zeros((0, 0), dtype=np.float32)
                        if len(iou_d):
                            np.fill_diagonal(iou_d, 0.0)
                        if len(iou_d) and float(iou_d.max()) >= 0.30 and min_m < 0.15:
                            self.diag["high_overlap_low_margin_frames"] += 1

                # Match upstream post-assignment filtering & updates identically.
                keep_idxs = (id_pred_labels != self.num_id_vocabulary) | (scores > self.newborn_thresh)
                scores, categories, boxes, output_embeds, id_pred_labels = (
                    scores[keep_idxs], categories[keep_idxs], boxes[keep_idxs], output_embeds[keep_idxs], id_pred_labels[keep_idxs]
                )
                n_act, n_new = 0, 0
                for x in id_pred_labels.tolist():
                    if x != self.num_id_vocabulary:
                        n_act += 1
                        self.id_queue.add(x)
                    else:
                        n_new += 1
                n_rem = len(self.id_queue) - n_act
                if n_new > n_rem:
                    keep2 = torch.ones(len(id_pred_labels), dtype=torch.bool, device=dev)
                    nb = id_pred_labels == self.num_id_vocabulary
                    nb_keep = torch.ones(int(nb.sum().item()), dtype=torch.bool, device=dev)
                    nb_keep[n_rem:] = False
                    keep2[nb] = nb_keep
                    scores, categories, boxes, output_embeds, id_pred_labels = (
                        scores[keep2], categories[keep2], boxes[keep2], output_embeds[keep2], id_pred_labels[keep2]
                    )
                if self.mode == "B0_ORIG" and self.frame_idx > 10:
                    self.diag["late_newborn_births"] += int((id_pred_labels == self.num_id_vocabulary).sum().item())
                id_labels = self._assign_newborn_id_labels(pred_id_labels=id_pred_labels)
                self.current_track_results = {
                    "score": scores,
                    "category": categories,
                    "bbox": box_cxcywh_to_xywh(boxes) * self.bbox_unnorm,
                    "id": torch.tensor([self.id_label_to_id[x] for x in id_labels.tolist()], dtype=torch.int64),
                }
                for x in id_labels.tolist():
                    self.id_queue.add(x)
                before_slots = set(self.trajectory_id_labels[0].tolist()) if self.trajectory_id_labels.shape[0] > 0 else set()
                self._update_trajectory_infos(boxes=boxes, output_embeds=output_embeds, id_labels=id_labels)
                self._filter_out_inactive_tracks()
                after_slots = set(self.trajectory_id_labels[0].tolist()) if self.trajectory_id_labels.shape[0] > 0 else set()
                if self.mode == "B0_ORIG":
                    self.diag["post_gap_miss_tolerance_deletions"] += len(before_slots - after_slots)
                return

            # -------- B2_VG_HYGIENE / B3_VG / B3_CTRL --------
            id_scores = self._compute_id_scores(boxes=boxes, output_embeds=output_embeds)
            if id_scores is None:
                id_pred_labels = self.num_id_vocabulary * torch.ones(len(boxes), dtype=torch.int64, device=dev)
                active_slots = []
            else:
                active_slots = self.trajectory_id_labels[0].tolist()
                id_labels = self._hungarian_assignment(id_scores=id_scores)
                id_pred_labels = torch.tensor(id_labels, dtype=torch.int64, device=distributed_device())

            # Optional shared SAM 2.1 Large local-window conflict arbitration (B3 modes).
            if self.arbitrator is not None and id_scores is not None and len(active_slots) >= 2 and len(boxes_px) >= 1:
                slot_to_tid = {s: self.id_label_to_id[s] for s in active_slots if s in self.id_label_to_id}
                tid_to_slot = {tid: s for s, tid in slot_to_tid.items()}
                min_m, details = self._score_margins(id_scores, active_slots)
                row_m, col_m, _ = details
                det_iou = boxes_iou(boxes_px, boxes_px) if len(boxes_px) > 1 else np.zeros((len(boxes_px), len(boxes_px)), dtype=np.float32)
                if len(boxes_px) > 1:
                    np.fill_diagonal(det_iou, 0.0)
                max_pair_iou = float(det_iou.max()) if len(boxes_px) > 1 else 0.0

                triggered = False
                conflict_tids = set()
                if self.mode == "B3_VG":
                    tau_iov_sam = float(self.cfg.get("tau_iov_sam", 0.25))
                    tau_m_fdta = float(self.cfg.get("tau_m_fdta", 0.20))
                    if max_pair_iou >= tau_iov_sam and min_m < tau_m_fdta:
                        triggered = True
                        sub = id_scores[:, active_slots].detach().cpu().numpy()
                        for m_val, r_idx in row_m:
                            if m_val < tau_m_fdta and (len(boxes_px) == 1 or det_iou[r_idx].max() >= 0.15):
                                for col_k in np.argsort(-sub[r_idx])[:3]:
                                    s_id = active_slots[int(col_k)]
                                    if s_id in slot_to_tid and sub[r_idx, col_k] >= 0.05:
                                        conflict_tids.add(slot_to_tid[s_id])
                        for m_val, c_idx in col_m:
                            if m_val < tau_m_fdta:
                                s_id = active_slots[int(c_idx)]
                                if s_id in slot_to_tid:
                                    conflict_tids.add(slot_to_tid[s_id])
                elif self.mode == "B3_CTRL":
                    tau_m_ctrl = float(self.cfg.get("tau_m_ctrl", 0.12))
                    if min_m < tau_m_ctrl:
                        triggered = True
                        sub = id_scores[:, active_slots].detach().cpu().numpy()
                        for m_val, r_idx in row_m:
                            if m_val < tau_m_ctrl:
                                for col_k in np.argsort(-sub[r_idx])[:3]:
                                    s_id = active_slots[int(col_k)]
                                    if s_id in slot_to_tid:
                                        conflict_tids.add(slot_to_tid[s_id])
                        for m_val, c_idx in col_m:
                            if m_val < tau_m_ctrl:
                                s_id = active_slots[int(c_idx)]
                                if s_id in slot_to_tid:
                                    conflict_tids.add(slot_to_tid[s_id])

                fast_det_to_tid = {}
                for det_i, s_val in enumerate(id_pred_labels.tolist()):
                    if s_val != self.num_id_vocabulary and s_val in slot_to_tid:
                        fast_det_to_tid[det_i] = slot_to_tid[s_val]

                # Ensure every track involved in an existing open SAM2 window or fast conflict is evaluated cleanly.
                conflict_list = sorted(conflict_tids)[:6]
                if len(conflict_list) < 2 and triggered:
                    # Fallback: include top competing active tracks.
                    for det_i, tid in sorted(fast_det_to_tid.items()):
                        conflict_list.append(tid)
                    conflict_list = sorted(set(conflict_list))[:6]

                new_det_to_tid, arb_info = self.arbitrator.maybe_arbitrate(
                    frame=self.frame_idx,
                    triggered=triggered and len(conflict_list) >= 2,
                    conflict_track_ids=conflict_list,
                    det_boxes=boxes_px,
                    fast_det_to_tid=fast_det_to_tid,
                    count_only=count_only,
                )
                if arb_info.get("override"):
                    new_labels = [self.num_id_vocabulary] * len(boxes_px)
                    for det_i, tid in new_det_to_tid.items():
                        s_id = tid_to_slot.get(tid)
                        if s_id is not None:
                            new_labels[int(det_i)] = s_id
                    id_pred_labels = torch.tensor(new_labels, dtype=torch.int64, device=distributed_device())

            # Filter out illegal newborn detections (below newborn_thresh) BEFORE dormant re-entry.
            keep_idxs = (id_pred_labels != self.num_id_vocabulary) | (scores > self.newborn_thresh)
            scores = scores[keep_idxs]
            categories = categories[keep_idxs]
            boxes = boxes[keep_idxs]
            output_embeds = output_embeds[keep_idxs]
            id_pred_labels = id_pred_labels[keep_idxs]
            boxes_px = boxes_px[keep_idxs.detach().cpu().numpy()]

            polluted, max_ov = self._detect_pollution(boxes_px, scores)

            # Update id_queue + enforce queue length bound cleanly.
            n_act = 0
            n_new = 0
            for x in id_pred_labels.tolist():
                if x != self.num_id_vocabulary:
                    n_act += 1
                    self.id_queue.add(x)
                else:
                    n_new += 1
            n_rem = len(self.id_queue) - n_act
            if n_new > n_rem:
                keep2 = torch.ones(len(id_pred_labels), dtype=torch.bool, device=dev)
                nb = id_pred_labels == self.num_id_vocabulary
                nb_keep = torch.ones(int(nb.sum().item()), dtype=torch.bool, device=dev)
                nb_keep[n_rem:] = False
                keep2[nb] = nb_keep
                scores, categories, boxes, output_embeds, id_pred_labels = (
                    scores[keep2], categories[keep2], boxes[keep2], output_embeds[keep2], id_pred_labels[keep2]
                )
                k2_np = keep2.detach().cpu().numpy()
                boxes_px = boxes_px[k2_np]
                polluted = polluted[k2_np]
                max_ov = max_ov[k2_np]

            # Match remaining newborn detections against dormant clean prototype archive (gap <= 90).
            newborn_det_idxs = [i for i, x in enumerate(id_pred_labels.tolist()) if x == self.num_id_vocabulary]
            reentry_matches = self._match_dormant_reentry(newborn_det_idxs, boxes_px, output_embeds, max_ov)
            reentry_slot_to_tid = {}

            # Manually allocate newborn word slots cleanly so re-entries preserve old_tid without bumping next_id.
            n_newborns = len(newborn_det_idxs)
            if n_newborns > 0:
                alloc_slots = list(self.id_queue)[:n_newborns]
                alloc_t = torch.tensor(alloc_slots, dtype=torch.int64, device=distributed_device())
                rem_mask = torch.zeros(self.trajectory_id_labels.shape[1], dtype=torch.bool, device=distributed_device())
                for s_t in alloc_t:
                    if self.trajectory_id_labels.shape[0] > 0:
                        rem_mask |= (self.trajectory_id_labels[0] == s_t)
                    if s_t.item() in self.id_label_to_id:
                        self.id_label_to_id.pop(s_t.item())
                self.trajectory_features = self.trajectory_features[:, ~rem_mask]
                self.trajectory_boxes = self.trajectory_boxes[:, ~rem_mask]
                self.trajectory_id_labels = self.trajectory_id_labels[:, ~rem_mask]
                self.trajectory_times = self.trajectory_times[:, ~rem_mask]
                self.trajectory_masks = self.trajectory_masks[:, ~rem_mask]

                for slot_i, d_idx in zip(alloc_slots, newborn_det_idxs):
                    id_pred_labels[d_idx] = slot_i
                    if d_idx in reentry_matches:
                        old_tid = reentry_matches[d_idx]
                        self.id_label_to_id[slot_i] = old_tid
                        self.dormant_archive.pop(old_tid, None)
                        reentry_slot_to_tid[slot_i] = old_tid
                        self.diag["dormant_reentry_rescues"] += 1
                    else:
                        self.id_label_to_id[slot_i] = self.next_id
                        self.next_id += 1
            id_labels = id_pred_labels

            out_tids = [self.id_label_to_id[x] for x in id_labels.tolist()]
            self.current_track_results = {
                "score": scores,
                "category": categories,
                "bbox": box_cxcywh_to_xywh(boxes) * self.bbox_unnorm,
                "id": torch.tensor(out_tids, dtype=torch.int64),
            }
            for x in id_labels.tolist():
                self.id_queue.add(x)

            # Update clean prototypes & causal arbitrator history BEFORE memory write.
            emb_norm_cpu = F.normalize(output_embeds.float(), dim=-1).detach().cpu() if len(boxes) else None
            self._pending_polluted_slots = set()
            tid_to_px = {}
            tid_to_qual = {}
            for det_i, (slot_i, tid) in enumerate(zip(id_labels.tolist(), out_tids)):
                self.track_hits[tid] += 1
                self.last_seen_frame[tid] = self.frame_idx
                tid_to_px[tid] = boxes_px[det_i].copy()
                tid_to_qual[tid] = float(max(0.0, 1.0 - max_ov[det_i]))
                if not polluted[det_i]:
                    self.last_clean_box[tid] = boxes_px[det_i].copy()
                    e_vec = emb_norm_cpu[det_i]
                    if tid in self.clean_protos:
                        self.clean_protos[tid] = F.normalize(0.75 * self.clean_protos[tid] + 0.25 * e_vec, dim=0)
                    else:
                        self.clean_protos[tid] = e_vec
                else:
                    self._pending_polluted_slots.add(slot_i)
                    self.diag["polluted_writes_gated"] += 1

            before_slots = set(self.trajectory_id_labels[0].tolist()) if self.trajectory_id_labels.shape[0] > 0 else set()
            self._update_trajectory_infos(boxes=boxes, output_embeds=output_embeds, id_labels=id_labels)

            # Enforce visibility-gated memory hygiene on newly appended row [-1].
            if self._pending_polluted_slots and self.trajectory_masks.shape[0] >= 2:
                slots_row = self.trajectory_id_labels[0].tolist()
                for col, slot_i in enumerate(slots_row):
                    if slot_i in self._pending_polluted_slots:
                        clean_prev = int((~self.trajectory_masks[:-1, col]).sum().item())
                        if clean_prev >= 1:
                            self.trajectory_masks[-1, col] = True
                            self.trajectory_features[-1, col].zero_()

            self._filter_out_inactive_tracks()
            after_slots = set(self.trajectory_id_labels[0].tolist()) if self.trajectory_id_labels.shape[0] > 0 else set()
            retired = before_slots - after_slots
            if retired:
                self.diag["post_gap_miss_tolerance_deletions"] += len(retired)
                self._archive_retired_slots(retired)

            if self.arbitrator is not None:
                self.arbitrator.record_frame(self.frame_idx, tid_to_px, tid_to_qual)

    return PluginRuntimeTracker()


def rollout_fdta_sequence(
    model,
    config,
    dataset_name: str,
    seq_name: str,
    seq_meta: dict,
    mode: str,
    plugin_cfg: dict,
    arbitrator: Sam2LocalWindowArbitrator | None = None,
    stop_frame: int | None = None,
    count_only: bool = False,
):
    _ensure_fdta_imports()
    from data.seq_dataset import SeqDataset

    frames = stop_frame if stop_frame is not None else int(seq_meta["frames"])
    img_dir = Path(seq_meta["image_dir"])
    digits = int(seq_meta["digits"])
    image_paths = [str(img_dir / f"{f:0{digits}d}.jpg") for f in range(1, frames + 1)]
    dataset = SeqDataset(
        seq_info={"height": int(seq_meta["height"]), "width": int(seq_meta["width"])},
        image_paths=image_paths,
        max_shorter=800,
        max_longer=int(config["INFERENCE_MAX_LONGER"]),
        dtype=torch.float16 if str(config.get("INFERENCE_DTYPE", "FP32")) == "FP16" else torch.float32,
    )
    if arbitrator is not None:
        arbitrator.open_seq(seq_name, str(img_dir), digits, int(seq_meta["width"]), int(seq_meta["height"]))

    tracker = build_plugin_tracker(
        model, config, (int(seq_meta["height"]), int(seq_meta["width"])), mode, plugin_cfg, arbitrator
    )
    lines = []
    dev = next(model.parameters()).device
    for f in range(frames):
        nested_img, _ = dataset[f]
        nested_img = nested_img.to(dev)
        tracker.update(nested_img, count_only=count_only)
        res = tracker.get_track_results()
        ids = res["id"].tolist()
        boxes = res["bbox"].detach().cpu().numpy()
        scores = res["score"].detach().cpu().numpy()
        for tid, box, sc in zip(ids, boxes, scores):
            x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if w > 0 and h > 0:
                lines.append(f"{f + 1},{int(tid) + 1},{x:.4f},{y:.4f},{w:.4f},{h:.4f},1,-1,-1,-1\n")
    arb_sum = arbitrator.summary(frames) if arbitrator is not None else None
    return lines, dict(tracker.diag), arb_sum


def _sequence_inventory(dataset_name: str, split: str):
    if dataset_name == "DanceTrack":
        if split == "test":
            return dancetrack_test_inventory()
        return read(S26 / "input_inventory.json")["sequences"][split]
    return read(RUN / "sportsmot_inventory.json")[split]


def _digits_for(dataset_name: str, meta: dict):
    if dataset_name == "DanceTrack":
        return 8
    return int(meta["digits"])


def run_eval_shard(dataset_name: str, split: str, arm: str, physical: int, seqs: list[str], out_subdir: str, check_prefix: bool = False, cal_path: str | None = None):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")

    ckpt_path = FDTA_DANCE_CKPT if dataset_name == "DanceTrack" else FDTA_SPORTS_CKPT
    model, config = build_fdta_model(dataset_name, ckpt_path, dev)
    inv = _sequence_inventory(dataset_name, split)

    mode_map = {
        "B0_FDTA_ORIG": "B0_ORIG",
        "B1_FDTA_HUNGARIAN_CTRL": "B1_HUNGARIAN",
        "B2_FDTA_VG_HYGIENE": "B2_VG_HYGIENE",
        "B3_FDTA_VG_FSCA_SAM2L": "B3_VG",
        "B3_CTRL_FDTA_MARGIN_SAM2L": "B3_CTRL",
    }
    mode = mode_map[arm]
    plugin_cfg = {}
    delta_arb = 0.15
    if cal_path and Path(cal_path).is_file():
        cal = read(cal_path)
        plugin_cfg = dict(cal.get("plugin_cfg", {}))
        delta_arb = float(cal.get("delta_arb", 0.15))

    need_sam = mode in ("B3_VG", "B3_CTRL")
    sam_client = Sam2Client(physical) if need_sam else None
    arb = Sam2LocalWindowArbitrator(sam_client, delta_arb=delta_arb) if need_sam else None

    out_dir = RUN / out_subdir / "trackers" / arm
    ev_dir = RUN / out_subdir / "events" / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    try:
        for seq in sorted(seqs):
            t0 = time.perf_counter()
            meta = dict(inv[seq])
            meta["digits"] = _digits_for(dataset_name, meta)
            lines, diag, arb_sum = rollout_fdta_sequence(
                model, config, dataset_name, seq, meta, mode, plugin_cfg, arbitrator=arb
            )
            full_overrides = list(arb.override_events) if arb is not None else []
            full_windows = list(arb.windows) if arb is not None else []

            prefix = None
            if check_prefix and seq == min(inv):
                short_lines, _, _ = rollout_fdta_sequence(
                    model, config, dataset_name, seq, meta, mode, plugin_cfg, arbitrator=arb, stop_frame=200
                )
                expected = [r for r in lines if int(r.split(",", 1)[0]) <= 200]
                if short_lines != expected:
                    raise RuntimeError(f"200-frame FDTA causal prefix mismatch on {arm}/{seq}")
                prefix = dict(frames=200, rows=len(short_lines), sha256=hashlib.sha256("".join(short_lines).encode()).hexdigest())

            txt = out_dir / f"{seq}.txt"
            txt.write_text("".join(lines))
            elapsed = time.perf_counter() - t0
            write(
                out_dir / f"{seq}.json",
                dict(
                    arm=arm,
                    dataset=dataset_name,
                    split=split,
                    sequence=seq,
                    frames=int(meta["frames"]),
                    rows=len(lines),
                    sha256=sha(txt),
                    prefix=prefix,
                    diagnostics=diag,
                    arbitrator=arb_sum,
                    physical_gpu=physical,
                    elapsed_seconds=elapsed,
                    gt_read=False,
                ),
            )
            if arb is not None:
                write(ev_dir / f"{seq}.json", dict(summary=arb_sum, overrides=full_overrides[:50], windows=full_windows[:50]))
            print(f"FDTA {dataset_name}/{split} {arm}/{seq}: rows={len(lines)} t={elapsed:.2f}s diag={diag} arb={arb_sum}", flush=True)
    finally:
        if sam_client is not None:
            sam_client.close()


def calibrate_fdta(dataset_name: str, physical: int, out_subdir: str):
    """Strictly train-only calibration on 5 train sequences (ZERO val tuning)."""
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")
    _ensure_fdta_imports()
    from data.seq_dataset import SeqDataset

    ckpt_path = FDTA_DANCE_CKPT if dataset_name == "DanceTrack" else FDTA_SPORTS_CKPT
    model, config = build_fdta_model(dataset_name, ckpt_path, dev)
    train_inv = _sequence_inventory(dataset_name, "train")
    train_names = sorted(train_inv)
    step = max(1, len(train_names) // 5)
    cal_seqs = train_names[::step][:5]
    if len(cal_seqs) != 5:
        raise RuntimeError(f"Expected 5 train calibration seqs, got {cal_seqs}")

    # Load GT & cache DETR frame detections once per sequence for fast deterministic sweeps!
    import csv
    from s22_model import numpy_iou
    from s22b_track import identity_proxy

    def read_gt(path: Path):
        by_f = {}
        with path.open() as f:
            for r in csv.reader(f):
                if len(r) < 8 or int(float(r[6])) != 1 or int(float(r[7])) != 1:
                    continue
                fr = int(r[0])
                x, y, w, h = map(float, r[2:6])
                by_f.setdefault(fr, []).append((int(r[1]), x, y, x + w, y + h))
        return {k: np.array(v, dtype=np.float32) for k, v in by_f.items()}

    # Pre-cache DETR outputs on each calibration sequence (strictly DETR inference only, identical across arms!).
    cached_seqs = {}
    total_frames = 0
    for seq in cal_seqs:
        meta = dict(train_inv[seq])
        meta["digits"] = _digits_for(dataset_name, meta)
        gt_path = Path(meta["path"]) / "gt/gt.txt"
        if sha(gt_path) != meta["gt_sha256"]:
            raise RuntimeError(f"Train calibration GT hash changed: {seq}")
        frames = min(int(meta["frames"]), 400)  # Cap up to first 400 frames per train seq (<= 2000 frames) for bounded cal!
        img_dir = Path(meta["image_dir"])
        image_paths = [str(img_dir / f"{f:0{meta['digits']}d}.jpg") for f in range(1, frames + 1)]
        ds = SeqDataset(
            seq_info={"height": int(meta["height"]), "width": int(meta["width"])},
            image_paths=image_paths,
            max_shorter=800,
            max_longer=int(config["INFERENCE_MAX_LONGER"]),
            dtype=torch.float32,
        )
        detr_outs = []
        with torch.no_grad():
            for idx in range(frames):
                img, _ = ds[idx]
                out = model(frames=img.to(dev), part="detr")
                detr_outs.append({
                    "pred_logits": out["pred_logits"].detach().cpu(),
                    "pred_boxes": out["pred_boxes"].detach().cpu(),
                    "outputs": out["outputs"].detach().cpu(),
                })
        cached_seqs[seq] = dict(meta=meta, frames=frames, labels=read_gt(gt_path), detr=detr_outs)
        total_frames += frames

    def run_cached(mode: str, plugin_cfg: dict, sam_client=None, delta_arb=0.15, count_only=True):
        arb = Sam2LocalWindowArbitrator(sam_client, delta_arb=delta_arb) if mode in ("B3_VG", "B3_CTRL") else None
        tally = Counter()
        inv_frames = 0
        overrides = 0
        for seq in cal_seqs:
            cs = cached_seqs[seq]
            meta = cs["meta"]
            frames = cs["frames"]
            if arb is not None:
                arb.open_seq(seq, meta["image_dir"], meta["digits"], int(meta["width"]), int(meta["height"]))

            # Inject pre-cached DETR outputs transparently via tiny shim model wrapper.
            frame_ptr = [-1]

            class CachedDetrModel(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner
                    self.num_id_vocabulary = inner.num_id_vocabulary

                def forward(self, **kwargs):
                    if kwargs.get("part") == "detr":
                        frame_ptr[0] += 1
                        d = cs["detr"][frame_ptr[0]]
                        return {k: v.to(dev) for k, v in d.items()}
                    return self.inner(**kwargs)

            shim = CachedDetrModel(model).eval()
            tracker = build_plugin_tracker(shim, config, (int(meta["height"]), int(meta["width"])), mode, plugin_cfg, arb)
            pairs, prev = Counter(), {}
            for f in range(1, frames + 1):
                tracker.update(None, count_only=count_only)
                res = tracker.get_track_results()
                tids = res["id"].tolist()
                b = res["bbox"].detach().cpu().numpy()
                pred_xyxy = np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]) if len(b) else np.empty((0, 4), dtype=np.float32)
                truth = cs["labels"].get(f, np.empty((0, 5), dtype=np.float32))
                tally.update(frames=1, gt=len(truth), pred=len(pred_xyxy))
                if len(truth) and len(pred_xyxy):
                    iou_m = numpy_iou(truth[:, 1:], pred_xyxy)
                    ri, ci = linear_sum_assignment(np.where(iou_m >= 0.50, -iou_m, 100.0))
                    for x, y in zip(ri, ci):
                        if iou_m[x, y] >= 0.50:
                            ident, tid = int(truth[x, 0]), int(tids[y])
                            pairs[(ident, tid)] += 1
                            tally["switches"] += int(ident in prev and prev[ident] != tid)
                            prev[ident] = tid
            tally["idtp"] += identity_proxy(pairs)
            if arb is not None:
                sm = arb.summary(frames)
                inv_frames += sm["invoked_frames"]
                overrides += sm["override_count"]
        idf1 = 200.0 * tally["idtp"] / max(1, tally["gt"] + tally["pred"])
        return dict(
            idf1_proxy=idf1,
            switches=int(tally["switches"]),
            objective=idf1 - 0.15 * tally["switches"],
            invoked_frames=inv_frames,
            invoked_fraction=inv_frames / max(1, total_frames),
            override_count=overrides,
        )

    b0_cal = run_cached("B0_ORIG", {}, count_only=True)
    b1_cal = run_cached("B1_HUNGARIAN", {}, count_only=True)

    # Grid search B2 hygiene + dormant re-entry parameters strictly on train seqs.
    b2_trials = []
    for tau_ov in (0.35, 0.45, 0.55):
        for tau_det_clean in (0.55, 0.65, 0.75):
            for tau_re in (0.72, 0.78, 0.84):
                cfg = dict(tau_ov=tau_ov, tau_det_clean=tau_det_clean, tau_re=tau_re)
                r = run_cached("B2_VG_HYGIENE", cfg, count_only=True)
                r.update(cfg)
                b2_trials.append(r)
    best_b2 = max(b2_trials, key=lambda x: (x["objective"], -x["switches"], x["tau_re"]))

    # Dry-run B3 trigger threshold sweep to stay <= 0.14 (within 0.10-0.15 budget).
    b3_trig_trials = []
    base_b2 = dict(tau_ov=best_b2["tau_ov"], tau_det_clean=best_b2["tau_det_clean"], tau_re=best_b2["tau_re"])
    for tau_iov_sam in (0.20, 0.30, 0.40):
        for tau_m_fdta in (0.02, 0.05, 0.08, 0.14, 0.22, 0.35):
            cfg = dict(base_b2, tau_iov_sam=tau_iov_sam, tau_m_fdta=tau_m_fdta)
            r = run_cached("B3_VG", cfg, count_only=True)
            r.update(tau_iov_sam=tau_iov_sam, tau_m_fdta=tau_m_fdta)
            b3_trig_trials.append(r)
    cands_15 = [t for t in b3_trig_trials if 0 < t["invoked_fraction"] <= 0.140]
    best_trig = min(cands_15, key=lambda x: (abs(x["invoked_fraction"] - 0.115), -x["invoked_fraction"])) if cands_15 else min(b3_trig_trials, key=lambda x: x["invoked_fraction"])

    # Match B3_CTRL_FDTA_MARGIN_SAM2L to best_trig["invoked_fraction"]!
    ctrl_trials = []
    for tm_ctrl in (0.01, 0.02, 0.04, 0.06, 0.09, 0.14, 0.22, 0.32):
        cfg = dict(base_b2, tau_m_ctrl=tm_ctrl)
        r = run_cached("B3_CTRL", cfg, count_only=True)
        r["tau_m_ctrl"] = tm_ctrl
        ctrl_trials.append(r)
    ctrl_cands = [t for t in ctrl_trials if t["invoked_fraction"] <= 0.145 and t["invoked_frames"] > 0]
    best_ctrl = min(ctrl_cands, key=lambda x: abs(x["invoked_fraction"] - best_trig["invoked_fraction"])) if ctrl_cands else min(ctrl_trials, key=lambda x: x["invoked_fraction"])

    # Calibrate delta_arb in {0.10, 0.15, 0.20} with live SAM 2.1 Large.
    sam_client = Sam2Client(physical)
    try:
        delta_trials = []
        b3_cfg_base = dict(base_b2, tau_iov_sam=best_trig["tau_iov_sam"], tau_m_fdta=best_trig["tau_m_fdta"])
        for d_arb in (0.10, 0.15, 0.20):
            r = run_cached("B3_VG", b3_cfg_base, sam_client=sam_client, delta_arb=d_arb, count_only=False)
            r["delta_arb"] = d_arb
            delta_trials.append(r)
        best_delta = max(delta_trials, key=lambda x: (x["objective"], -x["switches"], x["delta_arb"]))
    finally:
        sam_client.close()

    plugin_cfg = dict(
        tau_ov=best_b2["tau_ov"],
        tau_det_clean=best_b2["tau_det_clean"],
        tau_re=best_b2["tau_re"],
        tau_iov_sam=best_trig["tau_iov_sam"],
        tau_m_fdta=best_trig["tau_m_fdta"],
        tau_m_ctrl=best_ctrl["tau_m_ctrl"],
    )
    out = dict(
        at=now(),
        dataset=dataset_name,
        calibration_sequences=cal_seqs,
        total_train_frames=total_frames,
        b0_train=b0_cal,
        b1_train=b1_cal,
        b2_best=best_b2,
        b3_trig_selected=best_trig,
        b3_ctrl_selected=best_ctrl,
        delta_arb=float(best_delta["delta_arb"]),
        plugin_cfg=plugin_cfg,
        delta_trials=delta_trials,
        val_read=False,
    )
    write(RUN / out_subdir / "calibration.json", out)
    print(f"FDTA {dataset_name} train cal done: cfg={plugin_cfg}, delta_arb={out['delta_arb']}", flush=True)


def profile_fdta_gpu1(dataset_name: str, split: str, arm: str, seq: str, physical: int = 1, out_subdir: str = "part_b1", cal_path: str | None = None):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _ensure_fdta_imports()
    from data.seq_dataset import SeqDataset

    dev = torch.device("cuda:0")
    ckpt_path = FDTA_DANCE_CKPT if dataset_name == "DanceTrack" else FDTA_SPORTS_CKPT
    model, config = build_fdta_model(dataset_name, ckpt_path, dev)
    inv = _sequence_inventory(dataset_name, split)
    meta = dict(inv[seq])
    meta["digits"] = _digits_for(dataset_name, meta)
    frames = int(meta["frames"])
    img_dir = Path(meta["image_dir"])
    image_paths = [str(img_dir / f"{f:0{meta['digits']}d}.jpg") for f in range(1, frames + 1)]
    dataset = SeqDataset(
        seq_info={"height": int(meta["height"]), "width": int(meta["width"])},
        image_paths=image_paths,
        max_shorter=800,
        max_longer=int(config["INFERENCE_MAX_LONGER"]),
        dtype=torch.float16 if str(config.get("INFERENCE_DTYPE", "FP32")) == "FP16" else torch.float32,
    )

    mode_map = {
        "B0_FDTA_ORIG": "B0_ORIG",
        "B1_FDTA_HUNGARIAN_CTRL": "B1_HUNGARIAN",
        "B2_FDTA_VG_HYGIENE": "B2_VG_HYGIENE",
        "B3_FDTA_VG_FSCA_SAM2L": "B3_VG",
        "B3_CTRL_FDTA_MARGIN_SAM2L": "B3_CTRL",
    }
    mode = mode_map[arm]
    plugin_cfg = {}
    delta_arb = 0.15
    if cal_path and Path(cal_path).is_file():
        cal = read(cal_path)
        plugin_cfg = dict(cal.get("plugin_cfg", {}))
        delta_arb = float(cal.get("delta_arb", 0.15))

    need_sam = mode in ("B3_VG", "B3_CTRL")
    sam_client = Sam2Client(physical) if need_sam else None
    arb = Sam2LocalWindowArbitrator(sam_client, delta_arb=delta_arb) if need_sam else None
    if arb is not None:
        arb.open_seq(seq, str(img_dir), meta["digits"], int(meta["width"]), int(meta["height"]))

    tracker = build_plugin_tracker(model, config, (int(meta["height"]), int(meta["width"])), mode, plugin_cfg, arb)
    torch.cuda.reset_peak_memory_stats(dev)
    times = []
    try:
        for f in range(frames):
            nested_img, _ = dataset[f]
            nested_img = nested_img.to(dev)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            tracker.update(nested_img)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            if f >= 20:
                times.append(dt)
    finally:
        sam_vram = arb.peak_vram_gib if arb is not None else 0.0
        arb_sum = arb.summary(frames) if arb is not None else None
        if sam_client is not None:
            sam_client.close()

    ms = 1000.0 * sum(times) / max(1, len(times))
    fps = 1000.0 / ms
    vram_gib = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    out = dict(
        arm=arm,
        dataset=dataset_name,
        split=split,
        sequence=seq,
        physical_gpu=physical,
        measured_frames=len(times),
        warmup_frames=20,
        ms_per_frame=ms,
        fps=fps,
        fdta_peak_vram_gib=vram_gib,
        sam2_peak_vram_gib=sam_vram,
        combined_peak_vram_gib=vram_gib + sam_vram,
        arbitrator=arb_sum,
        at=now(),
    )
    write(RUN / out_subdir / "profiles" / f"{arm}.json", out)
    print(f"FDTA profile {arm} ({seq}): {fps:.2f} FPS ({ms:.2f} ms/f) VRAM={out['combined_peak_vram_gib']:.3f} GiB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("inspect", "calibrate", "eval_shard", "profile"))
    p.add_argument("physical", type=int)
    p.add_argument("--dataset", choices=("DanceTrack", "SportsMOT"), default="DanceTrack")
    p.add_argument("--split", default="val")
    p.add_argument("--arm", default="B0_FDTA_ORIG")
    p.add_argument("--out-subdir", default="part_b1")
    p.add_argument("--seqs", nargs="*", default=[])
    p.add_argument("--check-prefix", action="store_true")
    p.add_argument("--cal", default="")
    p.add_argument("--profile-seq", default="")
    args = p.parse_args()

    if args.action == "inspect":
        dev = torch.device("cuda:0")
        d_m, _ = build_fdta_model("DanceTrack", FDTA_DANCE_CKPT, dev)
        del d_m
        s_m, _ = build_fdta_model("SportsMOT", FDTA_SPORTS_CKPT, dev)
        del s_m
        torch.cuda.empty_cache()
        out = dict(
            dancetrack=inspect_ckpt_metadata(FDTA_DANCE_CKPT),
            sportsmot=inspect_ckpt_metadata(FDTA_SPORTS_CKPT),
            strict_reload_verified=True,
            at=now(),
        )
        write(RUN / "fdta_ckpt_inspection.json", out)
        print("Inspected FDTA checkpoints and verified strict reload cleanly.", flush=True)
    elif args.action == "calibrate":
        calibrate_fdta(args.dataset, args.physical, args.out_subdir)
    elif args.action == "eval_shard":
        run_eval_shard(args.dataset, args.split, args.arm, args.physical, args.seqs, args.out_subdir, args.check_prefix, args.cal or None)
    elif args.action == "profile":
        inv = _sequence_inventory(args.dataset, args.split)
        seq = args.profile_seq or sorted(inv)[0]
        profile_fdta_gpu1(args.dataset, args.split, args.arm, seq, args.physical, args.out_subdir, args.cal or None)
