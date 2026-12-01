from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from s15_motip_core import (  # noqa: E402
    choose_b_mapping,
    choose_positive,
    mask_disputed_suffix,
    mean_log,
    mapping_score,
    rule_choices,
    stable_event_key,
)


class Queue:
    def __init__(self):
        self.values = []

    def add(self, value):
        if value in self.values:
            self.values.remove(value)
        self.values.append(value)

    def __iter__(self):
        return iter(self.values)


class Tracker:
    pass


def fake_tracker():
    tracker = Tracker()
    tracker.model = object()
    tracker.trajectory_features = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    tracker.trajectory_boxes = torch.arange(4 * 2 * 4, dtype=torch.float32).reshape(4, 2, 4)
    tracker.trajectory_id_labels = torch.tensor([[3, 7]] * 4)
    tracker.trajectory_times = torch.tensor([[0, 0], [1, 1], [2, 2], [3, 3]])
    tracker.trajectory_masks = torch.tensor([[False, False], [False, False], [False, False], [False, False]])
    tracker.id_label_to_id = {3: 10, 7: 11}
    tracker.id_queue = Queue()
    tracker.id_queue.add(3)
    tracker.id_queue.add(7)
    tracker.current_track_results = {"id": torch.tensor([10, 11])}
    return tracker


def test_mean_log_and_strict_positive_tie_rule():
    assert mean_log([0.5, 0.5]) == pytest.approx(math.log(0.5))
    assert choose_positive(0.0, 2) == "A"
    assert choose_positive(1e-12, 0) == "A"
    assert choose_positive(1e-12, 1) == "B"


def test_rule_choices_use_prior_once_and_equal_mix():
    choices = rule_choices(prior_delta=-0.1, self_delta=0.3, prefix_delta=-0.2, valid_frames=2)
    assert choices == {"SELF": "B", "PREFIX": "A", "MIX": "A"}


def test_b_mapping_requires_two_legal_edges_and_ties_to_keep():
    scores = torch.zeros((2, 10), dtype=torch.float64)
    scores[0, 3], scores[1, 7] = 0.6, 0.6
    scores[0, 7], scores[1, 3] = 0.6, 0.6
    selected, meta = choose_b_mapping(scores, 0, 1, 3, 7, id_thresh=0.2)
    assert selected == [(0, 3), (1, 7)]
    assert meta["keep_valid"] and meta["swap_valid"]

    scores[1, 7] = 0.1
    scores[0, 7], scores[1, 3] = 0.8, 0.7
    selected, _ = choose_b_mapping(scores, 0, 1, 3, 7, id_thresh=0.2)
    assert selected == [(0, 7), (1, 3)]

    scores[1, 3] = 0.1
    selected, _ = choose_b_mapping(scores, 0, 1, 3, 7, id_thresh=0.2)
    assert selected is None


def test_common_prefix_scores_the_mapping_b_actually_selected():
    scores = torch.zeros((2, 10), dtype=torch.float64)
    scores[0, 3], scores[1, 7] = 0.7, 0.6
    scores[0, 7], scores[1, 3] = 0.4, 0.5
    selected, _ = choose_b_mapping(scores, 0, 1, 3, 7, id_thresh=0.2)
    a_mapping = [(0, 3), (1, 7)]
    assert selected == a_mapping
    assert mapping_score(scores, selected) == mapping_score(scores, a_mapping)


def test_prefix_mask_only_changes_disputed_suffix_and_does_not_alias():
    tracker = fake_tracker()
    masked, valid = mask_disputed_suffix(tracker, (3, 7), suffix_rows=2)
    assert valid
    assert masked.trajectory_masks.tolist() == [
        [False, False],
        [False, False],
        [True, True],
        [True, True],
    ]
    assert not tracker.trajectory_masks.any()
    masked.trajectory_features[-1, 0, 0] = -999
    assert tracker.trajectory_features[-1, 0, 0] != -999


def test_prefix_without_pretrigger_anchor_is_invalid():
    tracker = fake_tracker()
    masked, valid = mask_disputed_suffix(tracker, (3, 7), suffix_rows=4)
    assert not valid
    assert masked.trajectory_masks.all()


def test_event_sampling_key_is_order_invariant_and_stable():
    a = stable_event_key(13, "dancetrack0027", 123, (11, 4))
    b = stable_event_key(13, "dancetrack0027", 123, (4, 11))
    assert a == b
    assert len(a) == 64

