"""S22b's common embedding, bounded pair score and optional visibility shift."""

import torch
from torch import nn

from s22_model import VisibilityAssociation as S22Association, box_iou, correction
from s22_model import WIDTH
from s22b_assets import CONDITIONS, DIM

ALPHA = 0.15
SHIFT_SEVERITY = 0.15
SHIFT_OVERLAP = 0.10
DEFAULT_CALIBRATION = (0.40, 0.43, 0.36)


class VisibilityAssociation(S22Association):
    def __init__(self, condition):
        # Build common modules before adding either optional head so seeds align.
        super().__init__(CONDITIONS[1])
        self.project = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, WIDTH))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        del self.row_null
        del self.col_null
        self.has_mask = condition in CONDITIONS[2:]
        self.has_shift = condition == CONDITIONS[3]
        if self.has_mask:
            self.visibility = nn.Linear(WIDTH, 1)
        if self.has_shift:
            self.shift_head = nn.Sequential(nn.Linear(WIDTH, 32), nn.GELU(), nn.Linear(32, 2))
            nn.init.zeros_(self.shift_head[-1].weight)
            nn.init.zeros_(self.shift_head[-1].bias)


def similarity(current, memory, boxes, predicted):
    cosine = ((current @ memory.T + 1) * 0.5).clamp(0, 1)
    return box_iou(boxes, predicted), cosine


def score_parts(model, feature, memory, boxes, predicted, confidence, quality, age):
    geometry, cosine = similarity(feature, memory, boxes, predicted)
    residual = ALPHA * model.logits(feature, memory, boxes, predicted, confidence, quality, age).tanh()
    return geometry, cosine, residual


def combine_scores(geometry, cosine, residual, appearance_weight):
    return (1 - appearance_weight) * geometry + appearance_weight * cosine + residual


def occlusion_gate(boxes, quality):
    if not len(boxes):
        return quality.new_zeros(0, dtype=torch.bool)
    overlap = box_iou(boxes, boxes)
    overlap.fill_diagonal_(0)
    return ((1 - quality >= SHIFT_SEVERITY) & (overlap.amax(1) >= SHIFT_OVERLAP))


def gated_boxes(boxes, shifts, quality):
    gate = occlusion_gate(boxes, quality)
    return correction(boxes, shifts * gate[:, None]), gate


def parameter_counts(conditions):
    return {name: sum(p.numel() for p in VisibilityAssociation(name).parameters()) for name in conditions}
