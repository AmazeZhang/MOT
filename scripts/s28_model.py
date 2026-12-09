#!/usr/bin/env python3
"""Track-aligned MOTIP v2 + VDA model and OnlineV2 tracker for S28."""

from collections import deque
from importlib.util import module_from_spec, spec_from_file_location
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

sys.modules.setdefault("av", None)
from torchvision.ops import box_iou  # noqa: E402

from s28_common import BASE_V2, MOTIP_CHECKOUT, OUR_V2, SEED  # noqa: E402

DIM = 256
SLOTS = 50
NUM_LAYERS = 6
REL_PE_LENGTH = 30
# Window = 29 past frames + 1 current frame = 30-frame context within rel_pe_length=30.
WINDOW = 29
LOSS_WEIGHTS = dict(identity=1.0, visibility=0.35, separation=0.10)


def _load_upstream(module_name, rel_path):
    if module_name not in sys.modules:
        if str(MOTIP_CHECKOUT) not in sys.path:
            sys.path.insert(0, str(MOTIP_CHECKOUT))
        spec = spec_from_file_location(module_name, MOTIP_CHECKOUT / rel_path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[module_name] = mod
    return sys.modules[module_name]


def build_id_decoder():
    mod = _load_upstream("s28_upstream_id_decoder", "models/motip/id_decoder.py")
    return mod.IDDecoder(
        feature_dim=DIM,
        id_dim=DIM,
        ffn_dim_ratio=2,
        num_layers=NUM_LAYERS,
        head_dim=32,
        num_id_vocabulary=SLOTS,
        rel_pe_length=REL_PE_LENGTH,
        use_aux_loss=True,
        use_shared_aux_head=True,
    )


def build_trajectory_modeling():
    mod = _load_upstream("s28_upstream_trajectory_modeling", "models/motip/trajectory_modeling.py")
    return mod.TrajectoryModeling(detr_dim=DIM, ffn_dim_ratio=2, feature_dim=DIM)


def normalized_boxes(boxes, size):
    w, h = size
    center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    extent = boxes[:, 2:] - boxes[:, :2]
    scale = boxes.new_tensor([w, h, w, h])
    return (torch.cat((center, extent), dim=-1) / scale).clamp(0.0, 1.0)


def cut_paste_patches(patches, boxes, vis_mask, labels, rng):
    """Synthesize partial RoI occlusion between distinct tracks on the same frame."""
    pasted = patches.clone()
    updated_boxes = boxes.clone()
    updated_vis = vis_mask.clone()
    chosen = []
    valid = [i for i, t in enumerate(labels.tolist()) if t >= 0]
    if len(valid) < 2:
        return pasted, updated_boxes, updated_vis, chosen
    grid_n = int(round(patches.shape[1] ** 0.5))
    for i in valid:
        others = [j for j in valid if int(labels[j]) != int(labels[i])]
        if not others or rng.random() >= 0.5:
            continue
        donor = rng.choice(others)
        keep_left = rng.random() < 0.5
        cut = rng.randint(2, grid_n - 2)
        col = torch.arange(grid_n, device=patches.device)[None, :].expand(grid_n, grid_n).reshape(-1)
        patch_mask = (col >= cut) if keep_left else (col < cut)
        pasted[i, patch_mask] = patches[donor, patch_mask]
        updated_vis[i, patch_mask] = 0.0
        # Reflect occluded side slightly so partial box coordinates stay consistent with patch layout.
        if keep_left:
            updated_boxes[i, 2] = updated_boxes[i, 0] + (updated_boxes[i, 2] - updated_boxes[i, 0]) * (cut / grid_n)
        else:
            updated_boxes[i, 0] = updated_boxes[i, 0] + (updated_boxes[i, 2] - updated_boxes[i, 0]) * (cut / grid_n)
        chosen.append(i)
    return pasted, updated_boxes, updated_vis, chosen


class MOTIPv2Aligned(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in (BASE_V2, OUR_V2):
            raise ValueError(f"Unsupported S28 arm: {arm}")
        self.arm = arm
        self.is_vda = arm == OUR_V2
        self.num_id_vocabulary = SLOTS

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.roi_projection = nn.Linear(DIM, DIM)
            self.fusion = nn.LayerNorm(DIM)
            self.id_decoder = build_id_decoder()

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED * 1000 + 27)
            self.box_encoder = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, DIM))
            self.trajectory_modeling = build_trajectory_modeling()

        if self.is_vda:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED * 1000 + 28)
                self.context = nn.MultiheadAttention(DIM, 8, batch_first=True)
                self.geometry = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, DIM))
                self.spatial_norm = nn.LayerNorm(DIM)
                self.visible = nn.Linear(DIM, 1)

    def encode(self, roi, query, boxes, size):
        if not len(roi):
            empty_feat = query.new_empty((0, DIM))
            empty_q = query.new_ones((0,))
            empty_logits = None if not self.is_vda else query.new_empty((0, 49))
            empty_spatial = roi.flatten(2).transpose(1, 2)
            empty_coords = boxes.new_empty((0, 4))
            return empty_feat, empty_q, empty_logits, empty_spatial, empty_coords

        patches = roi.flatten(2).transpose(1, 2)
        if not self.is_vda:
            pool = patches.mean(dim=1)
            quality = pool.new_ones(len(roi))
            logits = None
            spatial = patches
            fused = self.fusion(query + self.roi_projection(pool))
        else:
            own = F.adaptive_avg_pool2d(roi, 2).flatten(2).transpose(1, 2)
            compat = box_iou(boxes, boxes)
            compat.fill_diagonal_(0.0)
            overlaps, indices = compat.topk(min(3, len(boxes)), dim=1)
            bsize = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1.0)
            centers = (boxes[:, 2:] + boxes[:, :2]) * 0.5
            relative = (centers[indices] - centers[:, None]) / bsize[:, None]
            ratio = (bsize[indices] / bsize[:, None]).log()
            pos = self.geometry(torch.cat((relative, ratio), dim=-1).clamp(-4.0, 4.0))
            other = (own[indices] + pos[:, :, None, :]).flatten(1, 2)
            keys = torch.cat((own, other), dim=1)
            masked = (overlaps <= 0.0)[:, :, None].expand(-1, -1, 4).flatten(1)
            padding = F.pad(masked, (4, 0), value=False)
            value, _ = self.context(patches, keys, keys, key_padding_mask=padding, need_weights=False)
            spatial = self.spatial_norm(patches + value)
            logits = self.visible(spatial).squeeze(-1)
            vis = logits.sigmoid()
            pooled = (vis[:, :, None] * spatial).sum(1) / vis.sum(1, keepdim=True).clamp_min(1e-5)
            quality = vis.mean(1)
            fused = self.fusion(query + self.roi_projection(pooled))

        coords = normalized_boxes(boxes, size)
        freqs = torch.exp(-torch.arange(32, device=boxes.device, dtype=torch.float32) / 32.0 * np.log(10000.0))
        phase = coords[:, :, None] * (2.0 * np.pi) * freqs[None, None]
        pos_emb = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        return fused + self.box_encoder(pos_emb), quality, logits, spatial, coords

    def decode_online(self, history, current, ids, times, unknown_times, padding, unknown_padding, boxes, unknown_boxes, quality):
        if self.is_vda:
            history = history * quality.clamp_min(0.1)[..., None]
        source = dict(
            trajectory_features=history[None, None],
            unknown_features=current[None, None],
            trajectory_id_labels=ids[None, None],
            trajectory_times=times[None, None],
            unknown_times=unknown_times[None, None],
            trajectory_masks=padding[None, None],
            unknown_masks=unknown_padding[None, None],
            trajectory_boxes=boxes[None, None],
            unknown_boxes=unknown_boxes[None, None],
        )
        source = self.trajectory_modeling(source)
        logits, _, _ = self.id_decoder(source, use_decoder_checkpoint=False)
        return logits[0, 0]

    def forward(self, clip, device, rng_vda=None):
        return self.forward_clip_loss(clip, device, rng_vda=rng_vda)

    def forward_clip_loss(self, clip, device, rng_vda=None):
        """Encode all frames once, assemble track-aligned (1, G, T, N) tensors, compute aux CE + VDA losses."""
        size = tuple(clip["size"])
        frames = clip["frames"]
        g_size, t_len, m_tracks = clip["hist_drop"].shape
        n_unk = clip["unk_det_idx"].shape[1]

        frame_feats, frame_quals, frame_coords = [], [], []
        vis_losses, sep_losses = [], []
        cut_candidates = []

        for t_idx, fdata in enumerate(frames):
            boxes = fdata["boxes"].to(device, dtype=torch.float32)
            roi = fdata["roi"].to(device, dtype=torch.float32)
            query = fdata["query"].to(device, dtype=torch.float32)
            feat, qual, vis_logits, _, coords = self.encode(roi, query, boxes, size)
            frame_feats.append(feat)
            frame_quals.append(qual)
            frame_coords.append(coords)

            if self.is_vda and len(boxes):
                gt_lbls = fdata["gt_labels"].to(device)
                vis_gt = fdata["vis_mask"].to(device, dtype=torch.float32)
                valid = gt_lbls >= 0
                if valid.any():
                    vis_losses.append(F.binary_cross_entropy_with_logits(vis_logits[valid], vis_gt[valid]))
                    ov = box_iou(boxes, boxes)
                    hard = (ov >= 0.30) & (gt_lbls[:, None] != gt_lbls[None, :]) & valid[:, None] & valid[None, :]
                    if hard.any():
                        norm = F.normalize(feat, dim=-1)
                        sep_losses.append(F.relu((norm @ norm.T)[hard] - 0.30).mean())
                    if int(valid.sum()) >= 2:
                        cut_candidates.append((roi, query, boxes, vis_gt, gt_lbls))

        # Assemble track-aligned history features [t=0..L-2, j=0..M-1] across columns j.
        hist_det_idx = clip["hist_det_idx"].to(device)  # (T_hist, M)
        hist_drop = clip["hist_drop"].to(device)  # (G, T_hist, M)
        slot_maps = clip["slot_maps"].to(device)  # (G, M)

        traj_feats = frame_feats[0].new_zeros((g_size, t_len, m_tracks, DIM))
        traj_boxes = frame_coords[0].new_zeros((g_size, t_len, m_tracks, 4))
        for t in range(t_len):
            det_i = hist_det_idx[t]
            present = det_i >= 0
            if present.any():
                idx_p = det_i[present]
                ft = frame_feats[t][idx_p]
                bx = frame_coords[t][idx_p]
                if self.is_vda:
                    ft = ft * frame_quals[t][idx_p].clamp_min(0.1)[:, None]
                traj_feats[:, t, present] = ft[None]
                traj_boxes[:, t, present] = bx[None]

        traj_masks = (hist_det_idx[None, :, :] < 0) | hist_drop  # (G, T_hist, M), True = masked
        traj_ids = slot_maps[:, None, :].expand(g_size, t_len, m_tracks).clone()
        traj_times = torch.arange(t_len, device=device, dtype=torch.long)[None, :, None].expand(g_size, t_len, m_tracks)

        # Already born BEFORE unknown frame t (t = u + 1, checking history 0..u).
        already_born = torch.cumsum((~traj_masks).int(), dim=1) > 0  # (G, T_hist, M)

        # Assemble randomly permuted unknown detections [t=1..L-1, k=0..N_unk-1].
        unk_det_idx = clip["unk_det_idx"].to(device)  # (T_unk, N_unk)
        unk_col = clip["unk_col"].to(device)  # (T_unk, N_unk), column j in [0, M-1] or -1

        unk_feats = frame_feats[0].new_zeros((g_size, t_len, n_unk, DIM))
        unk_boxes = frame_coords[0].new_zeros((g_size, t_len, n_unk, 4))
        unk_masks = unk_det_idx[None, :, :] < 0  # (1, T_unk, N_unk)
        unk_masks = unk_masks.expand(g_size, t_len, n_unk).clone()
        unk_ids = torch.full((g_size, t_len, n_unk), SLOTS, device=device, dtype=torch.long)

        for u in range(t_len):
            det_u = unk_det_idx[u]
            valid_u = det_u >= 0
            if valid_u.any():
                idx_u = det_u[valid_u]
                unk_feats[:, u, valid_u] = frame_feats[u + 1][idx_u][None]
                unk_boxes[:, u, valid_u] = frame_coords[u + 1][idx_u][None]
                cols_u = unk_col[u, valid_u]
                in_track = cols_u >= 0
                if in_track.any():
                    cols_pos = cols_u[in_track]
                    born_g = already_born[:, u, cols_pos]  # (G, n_in_track)
                    slots_g = slot_maps[:, cols_pos]  # (G, n_in_track)
                    assigned = torch.where(born_g, slots_g, torch.full_like(slots_g, SLOTS))
                    valid_positions = torch.nonzero(valid_u, as_tuple=False).squeeze(-1)[in_track]
                    unk_ids[:, u, valid_positions] = assigned

        unk_times = torch.arange(1, t_len + 1, device=device, dtype=torch.long)[None, :, None].expand(g_size, t_len, n_unk)

        seq_info = dict(
            trajectory_features=traj_feats[None],
            unknown_features=unk_feats[None],
            trajectory_id_labels=traj_ids[None],
            unknown_id_labels=unk_ids[None],
            trajectory_times=traj_times[None],
            unknown_times=unk_times[None],
            trajectory_masks=traj_masks[None],
            unknown_masks=unk_masks[None],
            trajectory_boxes=traj_boxes[None],
            unknown_boxes=unk_boxes[None],
        )
        seq_info = self.trajectory_modeling(seq_info)
        all_logits, all_labels, all_masks = self.id_decoder(seq_info, use_decoder_checkpoint=False)

        valid_mask = ~all_masks
        if not valid_mask.any():
            zero = self.fusion.weight.sum() * 0.0
            return zero, dict(
                total=zero.detach(),
                identity_all=zero.detach(),
                final_identity_ce=zero.detach(),
                final_top1_acc=zero.detach(),
                visibility=zero.detach(),
                separation=zero.detach(),
                valid_tokens=0,
            )

        logits_valid = all_logits[valid_mask]
        labels_valid = all_labels[valid_mask]
        id_loss = F.cross_entropy(logits_valid, labels_valid)

        # Final decoder layer is slice [-1] along layer*B dim (since B=1 -> index NUM_LAYERS - 1).
        final_mask = ~all_masks[-1]
        final_logits = all_logits[-1][final_mask]
        final_labels = all_labels[-1][final_mask]
        with torch.no_grad():
            final_ce = F.cross_entropy(final_logits, final_labels)
            final_acc = (final_logits.argmax(dim=-1) == final_labels).float().mean()

        zero = self.fusion.weight.sum() * 0.0
        vis_loss = zero
        sep_loss = zero
        if self.is_vda:
            if vis_losses:
                vis_loss = torch.stack(vis_losses).mean()
            if sep_losses:
                sep_loss = torch.stack(sep_losses).mean()
            if cut_candidates and rng_vda is not None:
                chosen_frames = rng_vda.sample(cut_candidates, min(4, len(cut_candidates)))
                cp_losses = []
                for roi, query, boxes, vis_gt, gt_lbls in chosen_frames:
                    pasted, partial, vis_alt, chosen = cut_paste_patches(
                        roi.flatten(2).transpose(1, 2), boxes, vis_gt, gt_lbls, rng_vda
                    )
                    if chosen:
                        p_roi = pasted.transpose(1, 2).reshape(-1, DIM, 7, 7)
                        _, _, alt_logits, _, _ = self.encode(p_roi, query, partial, size)
                        cp_losses.append(F.binary_cross_entropy_with_logits(alt_logits[chosen], vis_alt[chosen]))
                if cp_losses:
                    vis_loss = 0.5 * (vis_loss + torch.stack(cp_losses).mean())

        total = (
            LOSS_WEIGHTS["identity"] * id_loss
            + (LOSS_WEIGHTS["visibility"] * vis_loss + LOSS_WEIGHTS["separation"] * sep_loss if self.is_vda else 0.0)
        )
        return total, dict(
            total=total.detach(),
            identity_all=id_loss.detach(),
            final_identity_ce=final_ce,
            final_top1_acc=final_acc,
            visibility=vis_loss.detach(),
            separation=sep_loss.detach(),
            valid_tokens=int(final_mask.sum().item()),
        )


class OnlineV2Aligned:
    """Strictly causal frame-by-frame MOTIP v2 tracker with calibrated (id_thresh, newborn_thresh)."""

    def __init__(self, model, id_thresh, newborn_thresh, size):
        self.model = model
        self.id_thresh = float(id_thresh)
        self.newborn_thresh = float(newborn_thresh)
        self.size = tuple(size)
        self.frames = deque(maxlen=WINDOW)
        self.active = {}
        self.identity = 0

    @torch.inference_mode()
    def step(self, frame, raw, roi, query):
        self.active = {slot: item for slot, item in self.active.items() if frame - item["last"] <= WINDOW}
        device = query.device
        count = len(raw)
        if not count:
            self.frames.append({})
            return {}

        boxes = torch.as_tensor(raw[:, :4], device=device, dtype=torch.float32)
        feature, quality, _, _, coords = self.model.encode(roi, query, boxes, self.size)

        assigned = {}
        if self.frames and self.active:
            slots = sorted(self.active)
            n = len(slots)
            t = len(self.frames)
            assert t < REL_PE_LENGTH, f"Online window {t} must remain < rel_pe_length {REL_PE_LENGTH}"
            history = feature.new_zeros((t, n, DIM))
            history_boxes = coords.new_zeros((t, n, 4))
            q = quality.new_ones((t, n))
            ids = torch.tensor(slots, device=device, dtype=torch.long).expand(t, n)
            pad = torch.ones((t, n), device=device, dtype=torch.bool)
            for when, records in enumerate(self.frames):
                for j, slot in enumerate(slots):
                    if slot in records and records[slot][0] == self.active[slot]["identity"]:
                        _, history[when, j], history_boxes[when, j], q[when, j] = records[slot]
                        pad[when, j] = False
            times = torch.arange(t, device=device, dtype=torch.long)[:, None].expand(t, n)
            unknown_times = torch.full((1, count), t, device=device, dtype=torch.long)
            unknown_pad = torch.zeros((1, count), device=device, dtype=torch.bool)
            logits = self.model.decode_online(
                history, feature[None], ids, times, unknown_times, pad, unknown_pad, history_boxes, coords[None], q
            )[0]
            probabilities = logits.softmax(-1)
            scores = probabilities[:, slots]
            allowed = (scores >= self.id_thresh) & (scores >= probabilities[:, SLOTS, None])
            cost = torch.where(allowed, -scores, 2.0).cpu().numpy()
            det_i, slot_k = linear_sum_assignment(cost)
            assigned = {int(d): slots[int(k)] for d, k in zip(det_i, slot_k) if bool(allowed[d, k])}

        used = set(assigned.values())
        free = deque(s for s in range(SLOTS) if s not in self.active)
        retired = deque(sorted((s for s in self.active if s not in used), key=lambda s: (self.active[s]["last"], s)))

        rows, snapshot = {}, {}
        for i in range(count):
            slot = assigned.get(i)
            if slot is None:
                if float(raw[i, 4]) < self.newborn_thresh:
                    continue
                if free:
                    slot = free.popleft()
                elif retired:
                    slot = retired.popleft()
                else:
                    self.identity += 1
                    rows[i] = self.identity
                    continue
                self.identity += 1
                self.active[slot] = dict(identity=self.identity, last=frame)
            item = self.active[slot]
            item["last"] = frame
            rows[i] = item["identity"]
            snapshot[slot] = (item["identity"], feature[i], coords[i], quality[i])
        self.frames.append(snapshot)
        return rows
