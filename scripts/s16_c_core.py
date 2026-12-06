"""Prediction-only memory features and training-only supervision for S16 C."""

import torch
from torch import nn
from torch.nn import functional as F


def overlaps(first, second):
    first_lo, first_hi = first[..., :2] - first[..., 2:] / 2, first[..., :2] + first[..., 2:] / 2
    second_lo, second_hi = second[..., :2] - second[..., 2:] / 2, second[..., :2] + second[..., 2:] / 2
    intersection = (
        torch.minimum(first_hi.unsqueeze(-2), second_hi.unsqueeze(-3))
        - torch.maximum(first_lo.unsqueeze(-2), second_lo.unsqueeze(-3))
    ).clamp_min(0).prod(-1)
    union = first[..., 2:].prod(-1).unsqueeze(-1) + second[..., 2:].prod(-1).unsqueeze(-2) - intersection
    return intersection / union.clamp_min(1e-8)


def detector_attributes(boxes, scores, active):
    """Compute same-frame max IoU with another active detector query."""
    if boxes.shape[-2] == 0:
        return boxes.new_zeros((*boxes.shape[:-1], 2))
    with torch.no_grad():
        pair_iou = overlaps(boxes, boxes)
        diagonal = torch.eye(boxes.shape[-2], dtype=torch.bool, device=boxes.device)
        conflict = pair_iou.masked_fill(diagonal | ~active.unsqueeze(-2), 0).amax(-1)
        return torch.stack((conflict, scores), -1)


def take_history(values, indices):
    """Gather the time axis for batched per-track indices."""
    batch, groups, queries, tracks = indices.shape
    if not values.shape[2]:
        return values.new_zeros((batch, groups, queries, tracks, values.shape[-1]))
    return values.gather(2, indices.clamp_min(0)[..., None].expand(-1, -1, -1, -1, values.shape[-1]))


class DualScaleContext(nn.Module):
    def __init__(self, native, dimension=256, enabled=True):
        super().__init__()
        self.native = native
        self.enabled = enabled
        self.projection = nn.Linear(dimension, dimension, bias=False)
        self.conflict_gate = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        self.fuse = nn.Linear(2 * dimension + 2, dimension)
        self.auxiliary = None

    def project(self, features):
        return features + self.projection(features)

    def history(self, values, boxes, attrs, valid, query_steps):
        steps = torch.arange(values.shape[2], device=values.device)
        age = query_steps[:, None] - steps
        available = (age[None, None, :, :, None] > 0) & valid[:, :, None, :, :]
        shape = (*available.shape, 1)
        expanded_attrs = attrs[:, :, None, :, :, :].expand(*shape[:-1], 2)
        age_feature = age[None, None, :, :, None, None].expand(shape).to(values.dtype) / 30
        evidence = torch.cat((expanded_attrs, age_feature), dim=-1)
        weights = torch.sigmoid(self.conflict_gate(evidence).squeeze(-1)) * available
        recent = available & (age[None, None, :, :, None] <= 5)
        history_values = torch.einsum("bgqhn,bghnd->bgqnd", weights, values) / weights.sum(3).clamp_min(1e-6)[..., None]
        recent_values = torch.einsum("bgqhn,bghnd->bgqnd", recent.to(values.dtype), values) / recent.sum(3).clamp_min(1)[..., None]
        history_indices = steps.view(1, 1, 1, -1, 1)
        last = torch.where(available, history_indices, -1).amax(3)
        previous = torch.where(available & (history_indices < last.unsqueeze(3)), history_indices, -1).amax(3)
        last_box, prev_box = take_history(boxes, last), take_history(boxes, previous)
        velocity = (last_box[..., :2] - prev_box[..., :2]) / (last - previous).clamp_min(1)[..., None]
        gap = (query_steps[None, None, :, None] - last).clamp_min(0)[..., None]
        offset = torch.where((previous >= 0)[..., None], velocity * gap, 0)
        present = last >= 0
        fused = self.fuse(torch.cat((history_values, recent_values, offset), dim=-1)) * present[..., None]
        return fused, last_box[..., :2] + offset, present

    def forward(self, info):
        self.auxiliary = None
        if not self.enabled:
            return self.native(info)
        info = dict(info)
        track = self.project(info["trajectory_features"])
        query = self.project(info["unknown_features"])
        training_clip = track.shape[2] == query.shape[2] and self.training
        # Training time uses sample steps. Inference time uses the native rolling frame clock.
        query_steps = (torch.arange(query.shape[2], device=query.device) if training_clip else
                       torch.arange(track.shape[2], track.shape[2] + query.shape[2], device=query.device))
        if track.shape[2] == 0 or track.shape[3] == 0:
            # Retain the parameter graph on empty training clips.
            zero = sum(parameter.reshape(-1)[0] * 0 for name, parameter in self.named_parameters()
                       if not name.startswith("native."))
            info["trajectory_features"] = track + zero
            info["unknown_features"] = query
            if self.training:
                self.auxiliary = (zero, zero.detach())
            return self.native(info)
        attrs = info["trajectory_detector_attrs"]
        boxes, valid = info["trajectory_boxes"], ~info["trajectory_masks"]
        history_steps = torch.arange(track.shape[2], device=track.device)
        own, _, _ = self.history(track, boxes, attrs, valid, history_steps)
        memory, predicted, present = self.history(track, boxes, attrs, valid, query_steps)
        distance = (info["unknown_boxes"][..., :2].unsqueeze(-2) - predicted.unsqueeze(-3)).square().sum(-1)
        mixture = (-distance / 0.02).masked_fill(~present.unsqueeze(-2), -1e4).softmax(-1)
        info["trajectory_features"] = track + own
        info["unknown_features"] = query + mixture @ memory
        if self.training and "s16_supervision" in info:
            self.auxiliary = instance_nce(
                query, info["unknown_boxes"], ~info["unknown_masks"], info["s16_supervision"]["true_ids"],
            )
        return self.native(info)


def instance_nce(projected, boxes, valid, true_ids, *, count_skips=False):
    steps = torch.arange(projected.shape[2], device=projected.device)
    # Native unknown columns are aligned by GT instance across a clip.
    candidate = ((steps[None, None, :, None, None] > steps[None, None, None, :, None])
                 & valid[:, :, None, :, :] & valid[:, :, :, None, :]
                 & (true_ids[:, :, :, None, :] == true_ids[:, :, None, :, :]))
    index = torch.where(candidate, steps[None, None, None, :, None], -1).amax(3)
    normalized = F.normalize(projected.float(), dim=-1)
    positive = (normalized * take_history(normalized, index)).sum(-1) / 0.07
    different = (true_ids.unsqueeze(-1) != true_ids.unsqueeze(-2)) & valid.unsqueeze(-1) & valid.unsqueeze(-2)
    centers = boxes[..., :2].detach()
    distance = (centers.unsqueeze(-2) - centers.unsqueeze(-3)).square().sum(-1).masked_fill(~different, float("inf"))
    nearest = distance.topk(min(4, distance.shape[-1]), largest=False).indices
    top_four = torch.zeros_like(different).scatter_(-1, nearest, True)
    negatives = different & (top_four | (overlaps(boxes.detach(), boxes.detach()) >= 0.15))
    use = (index >= 0) & negatives.any(-1)
    logits = (normalized @ normalized.transpose(-1, -2)) / 0.07
    combined = torch.cat((positive.unsqueeze(-1), logits.masked_fill(~negatives, -1e4)), dim=-1)
    terms = (combined.logsumexp(-1) - positive) * use
    count = use.sum()
    result = terms.sum() / count.clamp_min(1), count.detach()
    if count_skips:
        return (*result, (valid & ~use).sum().detach())
    return result


def occlusion_choices(boxes, unknown_mask, unknown_indices, trajectory_mask, trajectory_indices, words, rng):
    """Select drops in native column order, using a private CPU RNG and preserving competitors."""
    active = ~unknown_mask.detach().cpu()
    close = (overlaps(boxes.detach(), boxes.detach()) >= 0.25).cpu()
    close.diagonal(dim1=-2, dim2=-1).fill_(False)
    indices = unknown_indices.detach().cpu()
    trail = trajectory_indices.detach().cpu()
    valid_trail = ~trajectory_mask.detach().cpu()
    words_cpu = words.detach().cpu()
    draws = torch.rand(active.shape, generator=rng)
    dropped = torch.zeros_like(active)
    suppressed = torch.zeros_like(close)
    for b, group in torch.cartesian_prod(torch.arange(active.shape[0]), torch.arange(active.shape[1])).reshape(-1, 2).tolist():
        seen_words = torch.zeros(active.shape[-1], dtype=torch.bool)
        seen_targets = torch.zeros_like(seen_words)
        for t in range(active.shape[2]):
            kept = active[b, group, t].clone()
            neighbors = close[b, group, t] & kept[:, None] & kept[None, :]
            protected = torch.zeros_like(kept)
            eligible = kept & seen_words & seen_targets & (draws[b, group, t] < 0.20) & neighbors.any(-1)
            for i in eligible.nonzero().flatten().tolist():
                survivors = neighbors[i] & kept
                if protected[i] or not survivors.any() or not 0 <= words_cpu[b, group, t, i] < 50:
                    continue
                dropped[b, group, t, i] = True
                kept[i] = False
                protected[survivors.nonzero()[0].item()] = True
            suppressed[b, group, t] = neighbors & dropped[b, group, t, :, None] & kept[None, :]
            omitted = indices[b, group, t, dropped[b, group, t]]
            valid_trail[b, group, t] &= ~torch.isin(trail[b, group, t], omitted)
            seen_words |= valid_trail[b, group, t]
            seen_targets |= kept
    missing = active.to(unknown_mask.device) & dropped.to(unknown_mask.device)
    return missing, ~valid_trail.to(trajectory_mask.device), suppressed.to(boxes.device)


def occlusion_loss(logits, labels, valid, candidate_edges, words):
    repeat = logits.shape[0] // valid.shape[0]
    candidate_edges = candidate_edges.repeat(repeat, 1, 1, 1, 1)
    words = words.repeat(repeat, 1, 1, 1)
    probability = logits.softmax(-1).gather(-1, words.clamp(0, logits.shape[-1] - 1).unsqueeze(-2).expand_as(candidate_edges))
    hinge = (probability[candidate_edges] - 0.20).relu().sum() / candidate_edges.count_nonzero().clamp_min(1)
    affected = candidate_edges.any(dim=-1) & valid
    ce = F.cross_entropy(logits[affected], labels[affected], reduction="sum") / affected.sum().clamp_min(1)
    return ce + hinge
