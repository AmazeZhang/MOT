#!/usr/bin/env python3
"""S34 Part 1A PAFPN_RT 2x2 ablation and K-neighbor sensitivity model definitions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from s22_model import GRID, box_centers, box_iou, box_sizes
from s26_trackers import HISTORY, MAX_AGE, MAX_GAP, WIDTH


ABLATION_ARMS = {
    "PAFPN_MASK_ONLY_K3": dict(spatial_mask=True, quality_memory=False, neighbors=3),
    "PAFPN_QMEM_ONLY_K0": dict(spatial_mask=False, quality_memory=True, neighbors=0),
    "PAFPN_B2_K1": dict(spatial_mask=True, quality_memory=True, neighbors=1),
    "PAFPN_B2_K5": dict(spatial_mask=True, quality_memory=True, neighbors=5),
}


class AblationTemporalAssociation(nn.Module):
    """Exact S26/S27 PAFPN TemporalAssociation with decoupled spatial_mask, quality_memory, and K."""

    def __init__(self, dim: int, spatial_mask: bool, quality_memory: bool, neighbors: int):
        super().__init__()
        self.dim = dim
        self.width = WIDTH
        self.history_size = HISTORY
        self.max_gap = MAX_GAP
        self.max_age = MAX_AGE
        self.spatial_mask = bool(spatial_mask)
        self.quality_memory = bool(quality_memory)
        self.neighbors = int(neighbors)
        self.learn_visibility = self.spatial_mask or self.quality_memory
        self.has_mask = self.learn_visibility
        self.has_shift = False

        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, WIDTH))
        self.position = nn.Parameter(torch.empty(GRID * GRID, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        self.context_geometry = nn.Sequential(nn.Linear(4, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.spatial_attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.spatial_norm = nn.LayerNorm(WIDTH)
        self.spatial_mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.output_norm = nn.LayerNorm(WIDTH)
        self.time_embedding = nn.Sequential(nn.Linear(2, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.temporal = nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, dropout=0.0, batch_first=True, norm_first=True)
        self.pair = nn.Sequential(nn.Linear(WIDTH + 8, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        if self.learn_visibility:
            self.visibility = nn.Linear(WIDTH, 1)

    def encode(self, tokens, boxes, group):
        count = len(tokens)
        if count == 0:
            return tokens.new_empty((0, WIDTH)), tokens.new_empty((0, GRID * GRID)), tokens.new_empty((0, 2))
        projected = self.project(tokens.float()) + self.position
        image = projected.reshape(count, GRID, GRID, WIDTH).permute(0, 3, 1, 2)
        quadrants = F.adaptive_avg_pool2d(image, (2, 2)).flatten(2).transpose(1, 2)
        local = boxes.new_tensor([[-0.25, -0.25, 0.5, 0.5], [-0.25, 0.25, 0.5, 0.5], [0.25, -0.25, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]])
        own = quadrants + self.context_geometry(local)[None]
        keys, pad = own, None
        if self.spatial_mask and self.neighbors > 0:
            centers, sizes = box_centers(boxes), box_sizes(boxes)
            scores = box_iou(boxes, boxes)
            compatible = group[:, None] == group[None, :]
            compatible.fill_diagonal_(False)
            scores = scores.masked_fill(~compatible, -1)
            values, index = scores.topk(min(count, self.neighbors), dim=1, sorted=True)
            relative = (centers[index] - centers[:, None]) / sizes[:, None]
            ratios = (sizes[index] / sizes[:, None]).log()
            geometry = torch.cat((relative, ratios), dim=-1).clamp(-4, 4)
            neighbors = own[index] + self.context_geometry(geometry)[:, :, None]
            keys = torch.cat((own, neighbors.flatten(1, 2)), dim=1)
            pad = torch.cat(
                (
                    torch.zeros((count, 4), device=tokens.device, dtype=torch.bool),
                    (values <= 0)[:, :, None].expand(-1, -1, 4).flatten(1, 2),
                ),
                dim=1,
            )
        context, _ = self.spatial_attention(projected, keys, keys, key_padding_mask=pad, need_weights=False)
        spatial = self.spatial_norm(projected + context)
        spatial = self.output_norm(spatial + self.spatial_mlp(spatial))
        logits = self.visibility(spatial).squeeze(-1) if self.learn_visibility else spatial.new_zeros((count, GRID * GRID))
        if self.spatial_mask:
            mask = logits.sigmoid()
            pooled = (spatial * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1e-5)
        else:
            pooled = spatial.mean(1)
        return F.normalize(pooled, dim=-1), logits, pooled.new_zeros((count, 2))

    def combine(self, history, valid, ages, quality):
        if len(history) == 0:
            return history.new_empty((0, WIDTH))
        stamp = torch.stack((ages.float() / MAX_AGE, quality), dim=-1)
        values = self.temporal(history + self.time_embedding(stamp), src_key_padding_mask=~valid)
        weights = valid.float() * quality.clamp_min(0.1) / (1.0 + ages.float() * 0.1)
        return F.normalize((values * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(0.1), dim=-1)

    def logits(self, current, history, boxes, predicted, confidence, det_quality, age):
        diff = (current[:, None] - history[None]).abs()
        cosine = current @ history.T
        scale = box_sizes(predicted)
        delta = (box_centers(boxes)[:, None] - box_centers(predicted)[None]) / scale[None]
        ratio = (box_sizes(boxes)[:, None] / scale[None]).log()
        iou = box_iou(boxes, predicted)
        evidence = torch.cat(
            (
                delta.clamp(-4, 4),
                ratio.clamp(-4, 4),
                cosine[..., None],
                iou[..., None],
                (confidence * det_quality)[:, None, None].expand_as(iou[..., None]),
                age[None, :, None].expand_as(iou[..., None]) / MAX_AGE,
            ),
            dim=-1,
        )
        return self.pair(torch.cat((diff, evidence), dim=-1)).squeeze(-1)

    def quality(self, logits):
        return logits.sigmoid().mean(1) if self.quality_memory else torch.ones_like(logits[:, 0])


def build_ablation_model(arm: str) -> AblationTemporalAssociation:
    if arm not in ABLATION_ARMS:
        raise ValueError(f"Unknown S34 ablation arm: {arm}")
    cfg = ABLATION_ARMS[arm]
    return AblationTemporalAssociation(256, cfg["spatial_mask"], cfg["quality_memory"], cfg["neighbors"])
