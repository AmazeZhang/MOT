#!/usr/bin/env python3
"""Core causal branching logic for the frozen MOTIP S15 experiment.

This module deliberately does not modify the upstream MOTIP checkout.  It
operates on RuntimeTracker instances and cached, detector-aligned tensors.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch


EPS = 1.0e-8
TENSOR_STATE_FIELDS = (
    "trajectory_features",
    "trajectory_boxes",
    "trajectory_id_labels",
    "trajectory_times",
    "trajectory_masks",
)


def mean_log(values: Iterable[float], epsilon: float = EPS) -> float:
    values = list(values)
    if not values:
        raise ValueError("mean_log requires at least one value")
    return sum(math.log(max(float(v), epsilon)) for v in values) / len(values)


def stable_event_key(seed: int, sequence: str, frame: int, permanent_ids: Iterable[int]) -> str:
    ids = ",".join(str(x) for x in sorted(permanent_ids))
    raw = f"{seed}:{sequence}:{frame}:{ids}".encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def choose_positive(delta: float, valid_frames: int) -> str:
    """The protocol tie rule: B only for strict positive evidence."""
    return "B" if valid_frames >= 1 and delta > 0.0 else "A"


def rule_choices(prior_delta: float, self_delta: float, prefix_delta: float, valid_frames: int) -> dict[str, str]:
    self_total = prior_delta + self_delta
    prefix_total = prior_delta + prefix_delta
    mix_total = 0.5 * (self_total + prefix_total)
    return {
        "SELF": choose_positive(self_total, valid_frames),
        "PREFIX": choose_positive(prefix_total, valid_frames),
        "MIX": choose_positive(mix_total, valid_frames),
    }


def clone_tracker(tracker: Any) -> Any:
    """Clone mutable runtime state while sharing the frozen model."""
    cloned = copy.copy(tracker)
    for name in TENSOR_STATE_FIELDS:
        setattr(cloned, name, getattr(tracker, name).clone())
    cloned.id_label_to_id = dict(tracker.id_label_to_id)
    queue_type = type(tracker.id_queue)
    cloned.id_queue = queue_type()
    for item in tracker.id_queue:
        cloned.id_queue.add(item)
    cloned.current_track_results = {
        key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for key, value in tracker.current_track_results.items()
    }
    return cloned


def tracker_word_column(tracker: Any, word: int) -> int | None:
    if tracker.trajectory_id_labels.numel() == 0:
        return None
    positions = (tracker.trajectory_id_labels[0] == int(word)).nonzero(as_tuple=False)
    return int(positions[0, 0]) if len(positions) == 1 else None


def valid_observation_count(tracker: Any, word: int) -> int:
    column = tracker_word_column(tracker, word)
    if column is None:
        return 0
    return int((~tracker.trajectory_masks[:, column]).sum().item())


def recent_observations(tracker: Any, word: int, count: int = 2) -> list[dict[str, Any]]:
    column = tracker_word_column(tracker, word)
    if column is None:
        return []
    valid = (~tracker.trajectory_masks[:, column]).nonzero(as_tuple=False).flatten().tolist()
    base = int(getattr(tracker, "s15_global_frame", 0)) - int(tracker.trajectory_masks.shape[0])
    rows = []
    for idx in valid[-count:]:
        rows.append({
            "frame": base + idx + 1,
            "box_cxcywh_normalized": tracker.trajectory_boxes[idx, column].detach().cpu().tolist(),
        })
    return rows


def mask_disputed_suffix(tracker: Any, words: tuple[int, int], suffix_rows: int) -> tuple[Any, bool]:
    """Return A-history copy with disputed observations masked.

    ``suffix_rows`` is the number of already-written frames from trigger t to
    the frame before the current decode.  Other identities and same-frame
    context are untouched.
    """
    masked = clone_tracker(tracker)
    if suffix_rows <= 0:
        return masked, True
    start = max(0, masked.trajectory_masks.shape[0] - suffix_rows)
    has_anchor = True
    for word in words:
        col = tracker_word_column(masked, word)
        if col is None:
            return masked, False
        masked.trajectory_masks[start:, col] = True
        if int((~masked.trajectory_masks[:, col]).sum().item()) == 0:
            has_anchor = False
    return masked, has_anchor


@torch.no_grad()
def decode_scores(
    tracker: Any, boxes: torch.Tensor, output_embeds: torch.Tensor,
    *, trajectory_detector_attrs: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run the exact upstream trajectory_modeling + id_decoder score path."""
    if tracker.trajectory_features.shape[0] == 0:
        return None
    device = boxes.device
    current_features = output_embeds[None, ...]
    current_boxes = boxes[None, ...]
    current_masks = torch.zeros((1, output_embeds.shape[0]), dtype=torch.bool, device=device)
    current_times = tracker.trajectory_times.shape[0] * torch.ones(
        (1, output_embeds.shape[0]), dtype=torch.int64, device=device
    )
    seq_info = {
        "trajectory_features": tracker.trajectory_features[None, None, ...],
        "trajectory_boxes": tracker.trajectory_boxes[None, None, ...],
        "trajectory_id_labels": tracker.trajectory_id_labels[None, None, ...],
        "trajectory_times": tracker.trajectory_times[None, None, ...],
        "trajectory_masks": tracker.trajectory_masks[None, None, ...],
        "unknown_features": current_features[None, None, ...],
        "unknown_boxes": current_boxes[None, None, ...],
        "unknown_masks": current_masks[None, None, ...],
        "unknown_times": current_times[None, None, ...],
    }
    if trajectory_detector_attrs is not None:
        seq_info["trajectory_detector_attrs"] = trajectory_detector_attrs
    seq_info = tracker.model(seq_info=seq_info, part="trajectory_modeling")
    id_logits, _, _ = tracker.model(seq_info=seq_info, part="id_decoder")
    id_logits = id_logits[0, 0, 0]
    return id_logits.sigmoid() if tracker.use_sigmoid else id_logits.softmax(dim=-1)


def native_pred_labels(tracker: Any, id_scores: torch.Tensor | None, num_detections: int) -> torch.Tensor:
    device = tracker.trajectory_features.device
    if id_scores is None:
        return torch.full((num_detections,), tracker.num_id_vocabulary, dtype=torch.int64, device=device)
    if tracker.assignment_protocol == "hungarian":
        labels = tracker._hungarian_assignment(id_scores=id_scores)
    elif tracker.assignment_protocol == "object-max":
        labels = tracker._object_max_assignment(id_scores=id_scores)
    elif tracker.assignment_protocol == "id-max":
        labels = tracker._id_max_assignment(id_scores=id_scores)
    else:
        raise NotImplementedError(tracker.assignment_protocol)
    return torch.tensor(labels, dtype=torch.int64, device=device)


@dataclass
class PreparedStep:
    tracker: Any
    scores: torch.Tensor
    categories: torch.Tensor
    boxes: torch.Tensor
    output_embeds: torch.Tensor
    pred_labels: torch.Tensor
    kept_detection_indices: torch.Tensor
    final_labels: torch.Tensor


def advance_with_predictions(
    tracker: Any,
    scores: torch.Tensor,
    categories: torch.Tensor,
    boxes: torch.Tensor,
    output_embeds: torch.Tensor,
    pred_labels: torch.Tensor,
) -> PreparedStep:
    """Apply the untouched upstream post-decoder lifecycle policy."""
    pred_labels = pred_labels.clone()
    all_indices = torch.arange(len(pred_labels), dtype=torch.int64, device=pred_labels.device)

    keep = (pred_labels != tracker.num_id_vocabulary) | (scores > tracker.newborn_thresh)
    scores = scores[keep]
    categories = categories[keep]
    boxes = boxes[keep]
    output_embeds = output_embeds[keep]
    pred_labels = pred_labels[keep]
    all_indices = all_indices[keep]

    active_count = 0
    newborn_count = 0
    for label in pred_labels.tolist():
        if label != tracker.num_id_vocabulary:
            active_count += 1
            tracker.id_queue.add(label)
        else:
            newborn_count += 1
    remaining = len(tracker.id_queue) - active_count
    if newborn_count > remaining:
        keep = torch.ones(len(pred_labels), dtype=torch.bool, device=pred_labels.device)
        newborn = pred_labels == tracker.num_id_vocabulary
        newborn_keep = torch.ones(int(newborn.sum().item()), dtype=torch.bool, device=pred_labels.device)
        newborn_keep[remaining:] = False
        keep[newborn] = newborn_keep
        scores = scores[keep]
        categories = categories[keep]
        boxes = boxes[keep]
        output_embeds = output_embeds[keep]
        pred_labels = pred_labels[keep]
        all_indices = all_indices[keep]

    final_labels = tracker._assign_newborn_id_labels(pred_id_labels=pred_labels.clone())
    if len(torch.unique(final_labels)) != len(final_labels):
        raise RuntimeError("non-unique ID labels after assignment")

    tracker.current_track_results = {
        "score": scores,
        "category": categories,
        "bbox": __import__("utils.box_ops", fromlist=["box_cxcywh_to_xywh"]).box_cxcywh_to_xywh(boxes)
        * tracker.bbox_unnorm,
        "id": torch.tensor([tracker.id_label_to_id[x] for x in final_labels.tolist()], dtype=torch.int64),
        "det_index": all_indices.detach().cpu(),
        "word": final_labels.detach().cpu(),
    }
    for label in final_labels.tolist():
        tracker.id_queue.add(label)
    tracker._update_trajectory_infos(boxes=boxes, output_embeds=output_embeds, id_labels=final_labels)
    tracker._filter_out_inactive_tracks()
    tracker.s15_global_frame = int(getattr(tracker, "s15_global_frame", 0)) + 1
    return PreparedStep(
        tracker=tracker,
        scores=scores,
        categories=categories,
        boxes=boxes,
        output_embeds=output_embeds,
        pred_labels=pred_labels,
        kept_detection_indices=all_indices,
        final_labels=final_labels,
    )


@dataclass
class Trigger:
    det_i: int
    det_j: int
    word_a: int
    word_b: int
    permanent_a: int
    permanent_b: int
    native_log: float
    swapped_log: float
    gap: float
    prior_delta: float
    anchors: dict[str, list[dict[str, Any]]]


def select_trigger(
    tracker: Any,
    pred_labels: torch.Tensor,
    id_scores: torch.Tensor | None,
    max_gap: float = 0.5,
    min_history: int = 2,
) -> tuple[Trigger | None, dict[str, int]]:
    counts = {"native_active_pairs": 0, "low_history": 0, "low_cross_score": 0, "gap_too_large": 0, "eligible": 0}
    if id_scores is None:
        return None, counts
    active = [
        (idx, int(label))
        for idx, label in enumerate(pred_labels.tolist())
        if label != tracker.num_id_vocabulary and label in tracker.id_label_to_id
    ]
    candidates: list[Trigger] = []
    for p in range(len(active)):
        for q in range(p + 1, len(active)):
            i, a = active[p]
            j, b = active[q]
            if a == b:
                continue
            counts["native_active_pairs"] += 1
            if valid_observation_count(tracker, a) < min_history or valid_observation_count(tracker, b) < min_history:
                counts["low_history"] += 1
                continue
            cross = (float(id_scores[i, b]), float(id_scores[j, a]))
            if min(cross) < tracker.id_thresh:
                counts["low_cross_score"] += 1
                continue
            native_log = mean_log((float(id_scores[i, a]), float(id_scores[j, b])))
            swapped_log = mean_log(cross)
            gap = abs(native_log - swapped_log)
            if gap > max_gap:
                counts["gap_too_large"] += 1
                continue
            counts["eligible"] += 1
            candidates.append(Trigger(
                det_i=i,
                det_j=j,
                word_a=a,
                word_b=b,
                permanent_a=int(tracker.id_label_to_id[a]),
                permanent_b=int(tracker.id_label_to_id[b]),
                native_log=native_log,
                swapped_log=swapped_log,
                gap=gap,
                prior_delta=swapped_log - native_log,
                anchors={str(a): recent_observations(tracker, a), str(b): recent_observations(tracker, b)},
            ))
    if not candidates:
        return None, counts
    candidates.sort(key=lambda x: (x.gap, min(x.det_i, x.det_j), max(x.det_i, x.det_j)))
    return candidates[0], counts


def mapping_score(id_scores: torch.Tensor, pairs: list[tuple[int, int]]) -> float:
    return mean_log(float(id_scores[det, word]) for det, word in pairs)


def choose_b_mapping(
    id_scores: torch.Tensor,
    det_i: int,
    det_j: int,
    word_a: int,
    word_b: int,
    id_thresh: float,
) -> tuple[list[tuple[int, int]] | None, dict[str, Any]]:
    keep = [(det_i, word_a), (det_j, word_b)]
    swap = [(det_i, word_b), (det_j, word_a)]
    keep_valid = all(float(id_scores[d, w]) >= id_thresh for d, w in keep)
    swap_valid = all(float(id_scores[d, w]) >= id_thresh for d, w in swap)
    keep_score = mapping_score(id_scores, keep)
    swap_score = mapping_score(id_scores, swap)
    if not keep_valid and not swap_valid:
        selected = None
    elif swap_valid and (not keep_valid or swap_score > keep_score):
        selected = swap
    else:
        selected = keep
    return selected, {
        "keep_valid": keep_valid,
        "swap_valid": swap_valid,
        "keep_mean_log": keep_score,
        "swap_mean_log": swap_score,
    }


@dataclass
class ActiveEvent:
    sequence: str
    trigger_frame: int
    trigger: Trigger
    a_tracker: Any
    b_tracker: Any
    event_key: str
    age: int = 0
    valid_frames: int = 0
    self_delta: float = 0.0
    prefix_delta: float = 0.0
    per_frame: list[dict[str, Any]] = field(default_factory=list)


class S15BranchTracker:
    """One closed-loop NATIVE/SELF/PREFIX/MIX tracker."""

    def __init__(self, tracker: Any, sequence: str, condition: str, seed: int = 13, horizon: int = 6):
        if condition not in {"NATIVE", "SELF", "PREFIX", "MIX", "ENUMERATE"}:
            raise ValueError(condition)
        self.main = tracker
        self.sequence = sequence
        self.condition = condition
        self.seed = seed
        self.horizon = horizon
        self.frame = 0
        self.event: ActiveEvent | None = None
        self.events: list[dict[str, Any]] = []
        self.counters: dict[str, int] = {
            "frames": 0,
            "triggers": 0,
            "decisions": 0,
            "b_commits": 0,
            "fallback_no_legal_b": 0,
            "fallback_prefix_no_anchor": 0,
            "ended_before_horizon": 0,
            "active_pair_limit_frames": 0,
            "eligible_pairs_discarded_by_limit": 0,
        }
        self.trigger_rejections = {"native_active_pairs": 0, "low_history": 0, "low_cross_score": 0, "gap_too_large": 0, "eligible": 0}

    def _native_step(self, tracker: Any, frame_data: dict[str, torch.Tensor]) -> tuple[Any, torch.Tensor | None, torch.Tensor, PreparedStep]:
        scores = frame_data["scores"]
        categories = frame_data["categories"]
        boxes = frame_data["boxes"]
        embeds = frame_data["output_embeds"]
        id_scores = decode_scores(tracker, boxes, embeds)
        pred = native_pred_labels(tracker, id_scores, len(boxes))
        prepared = advance_with_predictions(tracker, scores, categories, boxes, embeds, pred)
        return tracker, id_scores, pred, prepared

    @staticmethod
    def _result(tracker: Any) -> dict[str, torch.Tensor]:
        return tracker.current_track_results

    def step(self, frame_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.frame += 1
        self.counters["frames"] += 1
        if self.condition == "NATIVE":
            self.main, _, _, _ = self._native_step(self.main, frame_data)
            return self._result(self.main)
        if self.event is None:
            return self._try_trigger(frame_data)
        return self._advance_event(frame_data)

    def _try_trigger(self, frame_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pre = clone_tracker(self.main)
        boxes = frame_data["boxes"]
        embeds = frame_data["output_embeds"]
        id_scores = decode_scores(pre, boxes, embeds)
        pred = native_pred_labels(pre, id_scores, len(boxes))
        trigger, rejected = select_trigger(pre, pred, id_scores)
        for key, value in rejected.items():
            self.trigger_rejections[key] += value
        if trigger is None:
            self.main, _, _, _ = self._native_step(self.main, frame_data)
            return self._result(self.main)

        self.counters["triggers"] += 1
        if rejected["eligible"] > 1:
            self.counters["eligible_pairs_discarded_by_limit"] += rejected["eligible"] - 1
        a_tracker = clone_tracker(pre)
        b_tracker = clone_tracker(pre)
        _, _, a_pred, _ = self._native_step(a_tracker, frame_data)
        b_pred = a_pred.clone()
        b_pred[trigger.det_i] = trigger.word_b
        b_pred[trigger.det_j] = trigger.word_a
        advance_with_predictions(
            b_tracker,
            frame_data["scores"], frame_data["categories"], boxes, embeds, b_pred,
        )
        key = stable_event_key(self.seed, self.sequence, self.frame, (trigger.permanent_a, trigger.permanent_b))
        self.event = ActiveEvent(
            sequence=self.sequence,
            trigger_frame=self.frame,
            trigger=trigger,
            a_tracker=a_tracker,
            b_tracker=b_tracker,
            event_key=key,
        )
        self.main = a_tracker
        return self._result(a_tracker)

    def _finish_event(self, winner: str, reason: str, choices: dict[str, str] | None = None) -> dict[str, torch.Tensor]:
        assert self.event is not None
        event = self.event
        if choices is None:
            choices = rule_choices(event.trigger.prior_delta, event.self_delta, event.prefix_delta, event.valid_frames)
        if self.condition == "ENUMERATE":
            winner = "A"
        elif self.condition in choices:
            winner = choices[self.condition]
        selected = event.b_tracker if winner == "B" else event.a_tracker
        if winner == "B":
            self.counters["b_commits"] += 1
        record = {
            "event_key": event.event_key,
            "sequence": event.sequence,
            "trigger_frame": event.trigger_frame,
            "decision_frame": self.frame,
            "reason": reason,
            "trigger": {
                "det_i": event.trigger.det_i,
                "det_j": event.trigger.det_j,
                "word_a": event.trigger.word_a,
                "word_b": event.trigger.word_b,
                "permanent_a": event.trigger.permanent_a,
                "permanent_b": event.trigger.permanent_b,
                "native_mean_log": event.trigger.native_log,
                "swapped_mean_log": event.trigger.swapped_log,
                "prior_delta_b_minus_a": event.trigger.prior_delta,
                "gap": event.trigger.gap,
                "anchors": event.trigger.anchors,
            },
            "valid_followup_frames": event.valid_frames,
            "self_delta_b_minus_a": event.self_delta,
            "prefix_delta_b_minus_a": event.prefix_delta,
            "totals": {
                "SELF": event.trigger.prior_delta + event.self_delta,
                "PREFIX": event.trigger.prior_delta + event.prefix_delta,
                "MIX": 0.5 * (
                    event.trigger.prior_delta + event.self_delta
                    + event.trigger.prior_delta + event.prefix_delta
                ),
            },
            "choices": choices,
            "condition": self.condition,
            "committed": winner,
            "per_frame": event.per_frame,
        }
        self.events.append(record)
        self.counters["decisions"] += 1
        self.main = selected
        result = self._result(selected)
        self.event = None
        return result

    def _advance_event(self, frame_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        assert self.event is not None
        event = self.event
        event.age += 1
        boxes = frame_data["boxes"]
        embeds = frame_data["output_embeds"]

        a_pre = clone_tracker(event.a_tracker)
        b_pre = clone_tracker(event.b_tracker)
        a_scores = decode_scores(a_pre, boxes, embeds)
        a_pred = native_pred_labels(a_pre, a_scores, len(boxes))
        if a_scores is None:
            event.a_tracker, _, _, _ = self._native_step(event.a_tracker, frame_data)
            event.b_tracker = clone_tracker(event.a_tracker)
            self.counters["fallback_no_legal_b"] += 1
            return self._finish_event("A", "a_has_no_identity_scores")

        loc_a = (a_pred == event.trigger.word_a).nonzero(as_tuple=False).flatten().tolist()
        loc_b = (a_pred == event.trigger.word_b).nonzero(as_tuple=False).flatten().tolist()
        if len(loc_a) != 1 or len(loc_b) != 1:
            event.a_tracker, _, _, _ = self._native_step(event.a_tracker, frame_data)
            # Time still advances in B with A's mapping when one/both are absent.
            advance_with_predictions(
                event.b_tracker, frame_data["scores"], frame_data["categories"], boxes, embeds, a_pred,
            )
            event.per_frame.append({
                "frame": self.frame,
                "both_visible": False,
                "a_word_locations": {str(event.trigger.word_a): loc_a, str(event.trigger.word_b): loc_b},
                "contribution": 0.0,
            })
            participants_alive = all(
                tracker_word_column(event.a_tracker, word) is not None
                and tracker_word_column(event.b_tracker, word) is not None
                and event.a_tracker.id_label_to_id.get(word) == permanent
                and event.b_tracker.id_label_to_id.get(word) == permanent
                for word, permanent in (
                    (event.trigger.word_a, event.trigger.permanent_a),
                    (event.trigger.word_b, event.trigger.permanent_b),
                )
            )
            if not participants_alive:
                return self._finish_event("A", "participant_inactive_or_word_recycled")
            if event.age >= self.horizon:
                return self._finish_event("A", "horizon_with_missing_frames")
            self.main = event.a_tracker
            return self._result(event.a_tracker)

        det_i, det_j = int(loc_a[0]), int(loc_b[0])
        b_scores = decode_scores(b_pre, boxes, embeds)
        if b_scores is None:
            event.a_tracker, _, _, _ = self._native_step(event.a_tracker, frame_data)
            event.b_tracker = clone_tracker(event.a_tracker)
            self.counters["fallback_no_legal_b"] += 1
            return self._finish_event("A", "b_has_no_identity_scores")
        b_mapping, b_meta = choose_b_mapping(
            b_scores, det_i, det_j, event.trigger.word_a, event.trigger.word_b, event.b_tracker.id_thresh,
        )
        event.a_tracker, _, _, _ = self._native_step(event.a_tracker, frame_data)
        if b_mapping is None:
            event.b_tracker = clone_tracker(event.a_tracker)
            self.counters["fallback_no_legal_b"] += 1
            return self._finish_event("A", "no_legal_b_mapping")

        b_pred = a_pred.clone()
        for det, word in b_mapping:
            b_pred[det] = word
        advance_with_predictions(
            event.b_tracker, frame_data["scores"], frame_data["categories"], boxes, embeds, b_pred,
        )
        a_mapping = [(det_i, event.trigger.word_a), (det_j, event.trigger.word_b)]
        self_a = mapping_score(a_scores, a_mapping)
        self_b = mapping_score(b_scores, b_mapping)

        prefix_tracker, has_anchor = mask_disputed_suffix(a_pre, (event.trigger.word_a, event.trigger.word_b), event.age)
        if not has_anchor:
            self.counters["fallback_prefix_no_anchor"] += 1
            event.per_frame.append({"frame": self.frame, "both_visible": True, "prefix_anchor": False})
            return self._finish_event("A", "prefix_has_no_anchor")
        prefix_scores = decode_scores(prefix_tracker, boxes, embeds)
        if prefix_scores is None:
            self.counters["fallback_prefix_no_anchor"] += 1
            return self._finish_event("A", "prefix_has_no_scores")
        prefix_a = mapping_score(prefix_scores, a_mapping)
        # PREFIX compares the two branches' *actual* current mappings under a
        # common masked history.  When B has causally returned to A's keep
        # mapping, its prefix contribution must therefore equal A's rather
        # than scoring an unchosen swap.
        prefix_b = mapping_score(prefix_scores, b_mapping)
        event.valid_frames += 1
        event.self_delta += self_b - self_a
        event.prefix_delta += prefix_b - prefix_a
        event.per_frame.append({
            "frame": self.frame,
            "both_visible": True,
            "det_i": det_i,
            "det_j": det_j,
            "boxes_cxcywh_normalized": [boxes[det_i].detach().cpu().tolist(), boxes[det_j].detach().cpu().tolist()],
            "a_mapping": a_mapping,
            "b_mapping": b_mapping,
            "b_mapping_meta": b_meta,
            "self": {"A": self_a, "B": self_b, "delta": self_b - self_a},
            "prefix": {"A": prefix_a, "B": prefix_b, "delta": prefix_b - prefix_a},
        })
        if event.age >= self.horizon:
            choices = rule_choices(event.trigger.prior_delta, event.self_delta, event.prefix_delta, event.valid_frames)
            return self._finish_event("A", "horizon_reached", choices)
        self.main = event.a_tracker
        return self._result(event.a_tracker)

    def finish_sequence(self) -> None:
        if self.event is not None:
            self.counters["ended_before_horizon"] += 1
            self._finish_event("A", "sequence_ended_before_horizon")


def tensors_to_device(frame_data: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in frame_data.items()}

