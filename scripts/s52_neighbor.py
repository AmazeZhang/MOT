"""S52. Pair-specific neighbor pooling for the S26 B2 encoder, without new weights."""
import torch
from torch.nn import functional as F

ARMS = ("BASE", "K_OUT", "V_OUT", "KV_OUT", "V_ROT", "V_HALF")


def outside_weights(boxes, index, valid, grid, bins, rotate=False):
    """Weights of the change to each 4x4 bin. Geometry is in original image pixels."""
    neighbor = boxes[index]
    xy = neighbor[..., None, :2] + grid * (neighbor[..., None, 2:] - neighbor[..., None, :2])
    inside = ((xy >= boxes[:, None, None, :2]) & (xy < boxes[:, None, None, 2:])).all(-1)
    # Row-major gather. Each of the four bins includes the shared central row/column.
    keep = (~inside)[..., bins]
    if rotate:
        keep = keep.flip(-1)
    n = keep.sum(-1, keepdim=True)
    active = valid[..., None, None] & (n > 0) & (n < 16)
    diff = keep.float() / n.clamp_min(1) - (1.0 / 16)
    return diff * active, n.squeeze(-1)


def pool_delta(content, index, weights, bins):
    # A 4x49 matrix per oriented pair avoids copying C channels for every bin.
    coeff = weights.new_zeros((*weights.shape[:-1], 49))
    coeff.scatter_(-1, bins.expand_as(weights), weights)
    return coeff @ content[index]


def build_model(native, arm):
    """Pass the imported s26_trackers module. Save a state_dict, rebuild with arm."""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "BASE":
        return native.TemporalAssociation(256, True)

    class NeighborB2(native.TemporalAssociation):
        def __init__(self):
            super().__init__(256, True)
            self.arm = arm
            grid = [[(x + .5) / 7, (y + .5) / 7] for y in range(7) for x in range(7)]
            bins = [[7 * (y + dy) + x + dx for dy in range(4) for dx in range(4)]
                    for y in (0, 3) for x in (0, 3)]
            self.register_buffer("grid_xy", torch.tensor(grid, dtype=torch.float32), persistent=False)
            self.register_buffer("bin_ids", torch.tensor(bins, dtype=torch.long), persistent=False)
            self.audit = None  # optional callback, never receives appearance or GT

        def encode(self, tokens, boxes, group):
            count = len(tokens)
            if not count:
                return super().encode(tokens, boxes, group)
            content = self.project(tokens.float())
            projected = content + self.position
            image = projected.reshape(count, 7, 7, 128).permute(0, 3, 1, 2)
            quadrants = F.adaptive_avg_pool2d(image, (2, 2)).flatten(2).transpose(1, 2)
            # Preserve S26's original local geometry convention and order for parity.
            local = boxes.new_tensor([[-.25, -.25, .5, .5], [-.25, .25, .5, .5],
                                      [.25, -.25, .5, .5], [.25, .25, .5, .5]])
            own = quadrants + self.context_geometry(local)[None]
            centers, sizes = native.box_centers(boxes), native.box_sizes(boxes)
            scores = native.box_iou(boxes, boxes)
            compatible = group[:, None] == group[None, :]
            compatible.fill_diagonal_(False)
            iou, index = scores.masked_fill(~compatible, -1).topk(min(count, 3), dim=1, sorted=True)
            relative = (centers[index] - centers[:, None]) / sizes[:, None]
            ratios = (sizes[index] / sizes[:, None]).log()
            geometry = torch.cat((relative, ratios), dim=-1).clamp(-4, 4)
            neighbors = own[index] + self.context_geometry(geometry)[:, :, None]
            valid = iou > 0
            weights, n = outside_weights(boxes, index, valid, self.grid_xy, self.bin_ids,
                                         rotate=self.arm == "V_ROT")
            if self.audit is not None:
                self.audit(valid.detach(), n.detach())
            delta = pool_delta(content, index, weights, self.bin_ids)
            adjusted = neighbors + (.5 if self.arm == "V_HALF" else 1.) * delta
            original = torch.cat((own, neighbors.flatten(1, 2)), dim=1)
            changed = torch.cat((own, adjusted.flatten(1, 2)), dim=1)
            key = changed if self.arm in ("K_OUT", "KV_OUT") else original
            value = original if self.arm == "K_OUT" else changed
            pad = torch.cat((torch.zeros((count, 4), device=tokens.device, dtype=torch.bool),
                             (~valid)[..., None].expand(-1, -1, 4).flatten(1, 2)), dim=1)
            ctx, _ = self.spatial_attention(projected, key, value, key_padding_mask=pad, need_weights=False)
            spatial = self.spatial_norm(projected + ctx)
            spatial = self.output_norm(spatial + self.spatial_mlp(spatial))
            logits = self.visibility(spatial).squeeze(-1)
            mask = logits.sigmoid()
            pooled = (spatial * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1e-5)
            return F.normalize(pooled, dim=-1), logits, pooled.new_zeros((count, 2))

    return NeighborB2()
