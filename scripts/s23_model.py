"""S23 association arms with independent spatial and memory switches."""

import torch
from torch import nn
from torch.nn import functional as F

from s22_model import NEIGHBORS, box_centers, box_iou, box_sizes, pooled_quadrants
from s22b_model import VisibilityAssociation, score_parts, combine_scores, DEFAULT_CALIBRATION
from s23_assets import B1, B2, DIM, GRID, POLICY


class Association(VisibilityAssociation):
    def __init__(self, condition):
        config = POLICY[condition]
        self.width = config["width"]
        self.history_size = config["history"]
        self.max_gap = config["max_gap"]
        self.max_age = config["max_age"]
        self.spatial_mask = config["spatial_mask"]
        self.quality_memory = config["quality_memory"]
        self.learn_visibility = self.spatial_mask or self.quality_memory
        width = self.width
        self.exact_base = condition in (B1, B2)
        if width == 128:
            super().__init__(B2 if self.learn_visibility else B1)
            return

        nn.Module.__init__(self)
        self.project = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, width))
        self.position = nn.Parameter(torch.empty(GRID * GRID, width))
        nn.init.normal_(self.position, std=.02)
        self.context_geometry = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.spatial_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.spatial_norm = nn.LayerNorm(width)
        self.spatial_mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.output_norm = nn.LayerNorm(width)
        self.time_embedding = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))
        self.temporal = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0, batch_first=True, norm_first=True)
        self.pair = nn.Sequential(nn.Linear(width + 8, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        if self.learn_visibility:
            self.visibility = nn.Linear(width, 1)

    def encode(self, tokens, boxes, group):
        if self.exact_base:
            feature, logits, _ = super().encode(tokens, boxes, group)
            return feature, logits
        count = len(tokens)
        if count == 0:
            return tokens.new_empty((0, self.width)), tokens.new_empty((0, GRID * GRID))
        projected = self.project(tokens.float()) + self.position
        local = boxes.new_tensor([[-.25, -.25, .5, .5], [-.25, .25, .5, .5],
                                  [.25, -.25, .5, .5], [.25, .25, .5, .5]])
        own = pooled_quadrants(projected) + self.context_geometry(local)[None]
        keys, padding = own, None
        if self.spatial_mask:
            center, size = box_centers(boxes), box_sizes(boxes)
            compatible = group[:, None] == group[None, :]
            compatible.fill_diagonal_(False)
            overlap = box_iou(boxes, boxes).masked_fill(~compatible, -1)
            values, index = overlap.topk(min(count, NEIGHBORS), dim=1, sorted=True)
            relative = (center[index] - center[:, None]) / size[:, None]
            ratio = (size[index] / size[:, None]).log()
            geometry = torch.cat((relative, ratio), dim=-1).clamp(-4, 4)
            neighbors = own[index] + self.context_geometry(geometry)[:, :, None]
            keys = torch.cat((own, neighbors.flatten(1, 2)), dim=1)
            padding = torch.cat((torch.zeros((count, 4), device=boxes.device, dtype=torch.bool),
                                 (values <= 0)[:, :, None].expand(-1, -1, 4).flatten(1, 2)), dim=1)
        context, _ = self.spatial_attention(projected, keys, keys, key_padding_mask=padding, need_weights=False)
        spatial = self.spatial_norm(projected + context)
        spatial = self.output_norm(spatial + self.spatial_mlp(spatial))
        logits = self.visibility(spatial).squeeze(-1) if self.learn_visibility else spatial.new_zeros((count, GRID * GRID))
        if self.spatial_mask:
            mask = logits.sigmoid()
            pooled = (spatial * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1e-5)
        else:
            pooled = spatial.mean(1)
        return F.normalize(pooled, dim=-1), logits

    def combine(self, history, valid, ages, quality):
        if self.max_age == 30:
            return super().combine(history, valid, ages, quality)
        if len(history) == 0:
            return history.new_empty((0, self.width))
        ages = ages.float()
        stamp = torch.stack((ages / self.max_age, quality), dim=-1)
        values = self.temporal(history + self.time_embedding(stamp), src_key_padding_mask=~valid)
        weights = valid.float() * quality.clamp_min(.1) / (1 + ages * .1)
        return F.normalize((values * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(.1), dim=-1)

    def logits(self, current, history, boxes, predicted, confidence, det_quality, age):
        if self.max_age == 30:
            return super().logits(current, history, boxes, predicted, confidence, det_quality, age)
        diff = (current[:, None] - history[None]).abs()
        cosine = current @ history.T
        scale = box_sizes(predicted)
        delta = (box_centers(boxes)[:, None] - box_centers(predicted)[None]) / scale[None]
        ratio = (box_sizes(boxes)[:, None] / scale[None]).log()
        iou = box_iou(boxes, predicted)
        evidence = torch.cat((delta.clamp(-4, 4), ratio.clamp(-4, 4), cosine[..., None], iou[..., None],
                              (confidence * det_quality)[:, None, None].expand_as(iou[..., None]),
                              age[None, :, None].expand_as(iou[..., None]) / self.max_age), dim=-1)
        return self.pair(torch.cat((diff, evidence), dim=-1)).squeeze(-1)

    def quality(self, logits):
        return logits.sigmoid().mean(1) if self.quality_memory else torch.ones_like(logits[:, 0])


def parameters(condition):
    return sum(p.numel() for p in Association(condition).parameters())
