"""S53 student definition. Server owns the data and training loop."""
import torch
from torch import nn


class Student(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("FULL", "SHORT", "ADD"):
            raise ValueError(arm)
        self.arm = arm
        self.net = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 64),
                                 nn.ReLU(), nn.Linear(64, 3))

    def forward(self, standardized_features):
        raw = self.net(standardized_features)
        if self.arm != "ADD":
            return raw
        # Orthogonal projection onto z00 = z10 + z01; retain the same raw head.
        n = raw.new_tensor([1., 1., -1.])
        return raw - (raw * n).sum(-1, keepdim=True) * n / 3.
