"""S50 source attribution head and training-only paired feature intervention.

Online inputs are from one frame and its past. GT-backed positive edges are
only read by make_twins, before training. No assignment or tracker state here.
"""
import random
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("POOL", "HEAD", "BAG", "LOCAL", "FULL")


class Twins(NamedTuple):
    indices: torch.Tensor  # H x 3, current host, donor A, donor B
    targets: torch.Tensor  # H x 3, indices of corresponding history columns
    mask: torch.Tensor     # H x 49, copied positions

    def mixed(self, tokens):
        """Return [host0/A, host0/B, ...] at the input to B2's encoder."""
        host, a, b = self.indices.unbind(1)
        donors = torch.stack((tokens[a], tokens[b]), 1)
        return torch.where(self.mask[:, None, :, None], donors, tokens[host, None]).flatten(0, 1)


def make_twins(positives, seed, epoch, video_number, frame):
    """Use the CPU sample's query x history positives. Omit ambiguous labels."""
    positives = torch.as_tensor(positives, device="cpu", dtype=torch.bool)
    if positives.ndim != 2:
        raise ValueError("expected a query x history matrix")
    rows = torch.where(positives.sum(1) == 1)[0]
    pairs = [(i, j) for i, j in zip(rows.tolist(), torch.where(positives[rows])[1].tolist())
             if int(positives[:, j].sum()) == 1]
    if len(pairs) < 3:
        return None
    rng = random.Random(f"s50:{seed}:{epoch}:{video_number}:{frame}")
    indices, targets, masks = [], [], []
    for host in rng.sample(pairs, min(4, len(pairs))):
        others = rng.sample([p for p in pairs if p != host], 2)
        idx, target = zip(host, *others)
        indices.append(idx)
        targets.append(target)
        h, w = rng.randint(2, 4), rng.randint(2, 4)
        y, x = rng.randrange(8-h), rng.randrange(8-w)
        masks.append([y <= p//7 < y+h and x <= p%7 < x+w for p in range(49)])
    return Twins(torch.tensor(indices), torch.tensor(targets), torch.tensor(masks))


def intervention_loss(prob, targets, mask):
    """Difference of donor preferences, balanced inside and outside the patch."""
    # prob [hosts, views=2, 49, tracks]. Both views use the same memory.
    ids = targets[:, None, None, 1:].expand(-1, 2, 49, -1)
    a, b = prob.gather(-1, ids).unbind(-1)
    response = ((a[:, 0]-b[:, 0]) - (a[:, 1]-b[:, 1])) * 0.5
    inside = ((1-response).square() * mask).sum(1) / mask.sum(1)
    outside = (response.square() * ~mask).sum(1) / (~mask).sum(1)
    return 0.5 * (inside+outside).mean()


class SourceHead(nn.Module):
    """Construct AFTER the ordinary B2 modules. Inputs are float32."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.query = nn.Linear(128, 64, bias=False)
        self.key = nn.Linear(128, 64, bias=False)

    def logits(self, spatial, pooled, memory):
        # spatial is B2 output_norm, before visibility pooling.
        x = pooled[:, None] if self.arm == "POOL" else spatial
        q = F.normalize(self.query(x), dim=-1)
        k = F.normalize(self.key(memory), dim=-1)
        return 8.0 * (q @ k.T)

    def forward(self, spatial, pooled, visibility_logits, memory):
        """Return additive [detection, history] scores before match_passes."""
        n = len(memory)
        if n < 2 or len(pooled) == 0:
            return pooled.new_zeros((len(pooled), n))
        p = self.logits(spatial, pooled, memory).softmax(-1)
        if self.arm == "POOL":
            mass = p[:, 0]
        else:
            w = F.normalize(visibility_logits.sigmoid(), p=1, dim=1, eps=1e-12)
            mass = (w[..., None]*p).sum(1)
        return 0.15 * (mass - 1.0/n)

    def auxiliary(self, spatial, pooled, memory, twins):
        """Weighted loss from a separate mixed-view encoding. Skip if no twins."""
        if twins is None or self.arm == "HEAD":
            return memory.new_zeros(())
        mask, targets = twins.mask, twins.targets
        logp = self.logits(spatial, pooled, memory).log_softmax(-1)
        logp = logp.reshape(len(mask), 2, -1, len(memory))
        truth = torch.where(mask[:, None, :], targets[:, 1:, None], targets[:, :1, None])
        if self.arm in ("POOL", "BAG"):
            # CE against the source area fractions, applied after spatial averaging.
            logmass = torch.logsumexp(logp, dim=2) - logp.new_tensor(logp.size(2)).log()
            return -0.25 * logmass.gather(-1, truth).mean()
        ce = -logp.gather(-1, truth[..., None]).mean()
        if self.arm == "LOCAL":
            return 0.25 * ce
        return 0.25 * ce + 0.10 * intervention_loss(logp.exp(), targets, mask)


def encode_spatial(b2, tokens, boxes, groups):
    """Keep B2.encode unchanged. Single-worker eager mode, no concurrent calls."""
    captured = []
    handle = b2.output_norm.register_forward_hook(lambda _, inputs, output: captured.append(output))
    try:
        pooled, logits, _ = b2.encode(tokens, boxes, groups)
    finally:
        handle.remove()
    if not len(tokens):
        return pooled.new_empty((0, 49, 128)), pooled, logits
    spatial, = captured
    return spatial, pooled, logits


def paired_training_loss(head, b2, query_tokens, query_boxes, memory, twins):
    """Extra loss only. Mixed features never enter real detections or history."""
    if twins is None or head.arm == "HEAD":
        return memory.new_zeros(())
    t = Twins(*(v.to(query_tokens.device) for v in twins))
    mixed = t.mixed(query_tokens)
    hosts = query_boxes[t.indices[:, 0]].repeat_interleave(2, dim=0)
    # Different group for each view: no leakage from the other view or donor.
    groups = torch.arange(len(mixed), device=mixed.device)
    spatial, pooled, _ = encode_spatial(b2, mixed, hosts, groups)
    return head.auxiliary(spatial, pooled, memory, t)
