"""Causal MOTIP v2 with normalized box features and full temporal slot tensors."""

from collections import deque
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment

from s25_association import Association as Core
from s27_common import PART2, SPEC

DIM = 256
SLOTS = 50
WINDOW = 29


def trajectory_module():
    name = 's27_upstream_trajectory_modeling'
    if name not in sys.modules:
        path = Path(SPEC['upstream']['motip_local_checkout']) / 'models/motip/trajectory_modeling.py'
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name].TrajectoryModeling(DIM, 2, DIM)


def normalized_boxes(boxes, size):
    w, h = size
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    extent = boxes[:, 2:] - boxes[:, :2]
    return (torch.cat((center, extent), dim=-1) / boxes.new_tensor([w, h, w, h])).clamp(0, 1)


class MOTIPv2(Core):
    def __init__(self, arm):
        super().__init__('E2E_BASE' if arm == PART2[0] else 'E2E_OUR')
        # Common new tensors use an independent initialization stream for both arms.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13027)
            self.box_encoder = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, DIM))
            self.trajectory_modeling = trajectory_module()
        self.arm = arm

    def encode(self, roi, query, boxes, size):
        feature, quality, logits, spatial = super().encode(roi, query, boxes)
        coords = normalized_boxes(boxes, size)
        frequencies = torch.exp(-torch.arange(32, device=boxes.device).float()/32 * np.log(10000.))
        phase = coords[:, :, None] * (2*np.pi) * frequencies[None, None]
        position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        return feature + self.box_encoder(position), quality, logits, spatial, coords

    def decode_sequence(self, history, current, ids, times, unknown_times, padding, unknown_padding,
                        boxes, unknown_boxes, quality):
        if self.condition == 'E2E_OUR':
            history = history * quality.clamp_min(.1)[..., None]
        source = dict(trajectory_features=history[None, None], unknown_features=current[None, None],
                      trajectory_id_labels=ids[None, None], trajectory_times=times[None, None],
                      unknown_times=unknown_times[None, None], trajectory_masks=padding[None, None],
                      unknown_masks=unknown_padding[None, None], trajectory_boxes=boxes[None, None],
                      unknown_boxes=unknown_boxes[None, None])
        source = self.trajectory_modeling(source)
        result, _, _ = self.id_decoder(source, use_decoder_checkpoint=False)
        return result[0, 0]


class OnlineV2:
    def __init__(self, model, threshold, size):
        self.model, self.threshold, self.size = model, threshold, size
        self.frames = deque(maxlen=WINDOW)
        self.active = {}
        self.identity = 0

    def step(self, frame, raw, roi, query):
        self.active = {slot: item for slot, item in self.active.items() if frame-item['last'] <= WINDOW}
        device = query.device
        boxes = torch.as_tensor(raw[:, :4], device=device)
        feature, quality, _, _, coords = self.model.encode(roi, query, boxes, self.size)
        assigned = {}
        count = len(raw)
        if count and self.frames and self.active:
            slots = sorted(self.active)
            n, t = len(slots), len(self.frames)
            history = feature.new_zeros((t, n, DIM))
            history_boxes = coords.new_zeros((t, n, 4))
            q = quality.new_ones((t, n))
            ids = torch.tensor(slots, device=device).expand(t, n)
            pad = torch.ones((t, n), device=device, dtype=torch.bool)
            for when, records in enumerate(self.frames):
                for j, slot in enumerate(slots):
                    if slot in records and records[slot][0] == self.active[slot]['identity']:
                        _, history[when, j], history_boxes[when, j], q[when, j] = records[slot]
                        pad[when, j] = False
            times = torch.arange(t, device=device)[:, None].expand(t, n)
            logits = self.model.decode_sequence(history, feature[None], ids, times,
                torch.full((1, count), t, device=device, dtype=torch.long), pad,
                torch.zeros((1, count), device=device, dtype=torch.bool), history_boxes, coords[None], q)[0]
            probabilities = logits.softmax(-1)
            scores = probabilities[:, slots]
            allowed = (scores >= self.threshold) & (scores >= probabilities[:, SLOTS, None])
            cost = torch.where(allowed, -scores, 2.).cpu().numpy()
            det, j = linear_sum_assignment(cost)
            assigned = {int(d): slots[int(k)] for d, k in zip(det, j) if bool(allowed[d, k])}
        used = set(assigned.values())
        free = deque(s for s in range(SLOTS) if s not in self.active)
        retired = deque(sorted((s for s in self.active if s not in used), key=lambda s:(self.active[s]['last'], s)))
        rows, snapshot = {}, {}
        for i in range(count):
            slot = assigned.get(i)
            if slot is None:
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
            item['last'] = frame
            rows[i] = item['identity']
            snapshot[slot] = (item['identity'], feature[i], coords[i], quality[i])
        self.frames.append(snapshot)
        return rows
