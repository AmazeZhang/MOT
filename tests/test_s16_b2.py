from pathlib import Path
import importlib.util

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_s16_b2", ROOT / "scripts/run_s16_b2.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_model_is_finite_and_has_expected_shape():
    model = MODULE.InteractionModel()
    context = torch.zeros(2, MODULE.MAX_AGENTS, MODULE.TIME_TOKENS, MODULE.FEATURE_DIM)
    mask = torch.zeros(2, MODULE.MAX_AGENTS, MODULE.TIME_TOKENS, dtype=torch.bool)
    mask[:, 0, :MODULE.HISTORY] = True
    output = model(context, mask, torch.tensor([2, 15]), torch.zeros(2, 4), torch.zeros(2))
    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()
    assert 1_000_000 <= sum(parameter.numel() for parameter in model.parameters()) <= 3_000_000


def test_candidate_score_rewards_closer_samples_without_gt_selection():
    samples = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]]])
    close = torch.zeros(1, 4)
    far = torch.ones(1, 4)
    assert MODULE.candidate_scores(samples, close).item() > MODULE.candidate_scores(samples, far).item()


def test_relative_box_roundtrip_and_iou():
    last = np.array([0.5, 0.4, 0.2, 0.1], dtype=np.float32)
    endpoint = np.array([0.6, 0.45, 0.3, 0.2], dtype=np.float32)
    relative = MODULE.relative_target(endpoint, last)
    recovered = MODULE.boxes_from_relative(relative, last)
    assert np.allclose(endpoint, recovered, atol=1e-6)
    assert MODULE.box_iou_cxcywh(endpoint, recovered) > 0.99999


def test_flow_integrator_constant_velocity():
    class Constant(torch.nn.Module):
        def forward(self, context, mask, gap, state, flow_time):
            return torch.ones_like(state)

    context = torch.zeros(2, MODULE.MAX_AGENTS, MODULE.TIME_TOKENS, MODULE.FEATURE_DIM)
    mask = torch.zeros(2, MODULE.MAX_AGENTS, MODULE.TIME_TOKENS, dtype=torch.bool)
    mask[:, 0, :MODULE.HISTORY] = True
    noise = torch.zeros(2, 3, 4)
    result = MODULE.integrate_flow(Constant(), context, mask, torch.tensor([2, 3]), noise, steps=4)
    assert torch.allclose(result, torch.ones_like(result))


def test_materialized_context_withholds_target_gap_and_all_endpoint_boxes():
    first = np.array([0.4, 0.5, 0.1, 0.2], dtype=np.float32)
    second = np.array([0.5, 0.5, 0.1, 0.2], dtype=np.float32)
    frames = {frame: {1: first, 2: second} for frame in range(1, 14)}
    tracks = {1: {t: first for t in frames}, 2: {t: second for t in frames}}
    metadata = {"target_id": 1, "last_frame": 10, "gap": 3, "neighbor_ids": [2], "distractor_id": 2}
    context, mask, target, _ = MODULE.materialize_sample(metadata, frames, tracks)
    assert mask[0].sum() == 10
    assert mask[1].sum() == 12
    assert not mask[:, 12:].any()
    assert not context[:, 12:].any()
    assert np.array_equal(target, np.zeros(4))
