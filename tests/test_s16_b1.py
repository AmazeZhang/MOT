from pathlib import Path
import importlib.util

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_s16_b1", ROOT / "scripts/run_s16_b1.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_b1_gpu_selection_uses_allowed_uuid_and_excludes_gpu5():
    assert MODULE.PHYSICAL_GPU == 1
    assert MODULE.GPU_UUID == "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e"
    assert "b3f1c540" not in MODULE.GPU_UUID


def test_bbox_iou_xywh():
    assert MODULE.bbox_iou_xywh(np.array([0, 0, 10, 10]), np.array([0, 0, 10, 10])) == 1.0
    assert MODULE.bbox_iou_xywh(np.array([0, 0, 10, 10]), np.array([20, 20, 10, 10])) == 0.0


def test_clear_trace_distinguishes_consecutive_and_gap_switches():
    data = {
        "num_gt_ids": 1,
        "gt_ids": [np.array([0]), np.array([0]), np.array([0]), np.array([0])],
        "tracker_ids": [np.array([0]), np.array([1]), np.array([], dtype=int), np.array([2])],
        "similarity_scores": [np.array([[0.9]]), np.array([[0.9]]), np.empty((1, 0)), np.array([[0.9]])],
        "gt_dets": [np.array([[0, 0, 10, 10]]) for _ in range(4)],
    }
    value = MODULE.clear_event_trace(data)
    assert [event["switch_type"] for event in value["idsw_events"]] == [
        "consecutive_visible_switch", "after_unmatched_gap",
    ]
    assert len(value["reacquisition_events"]) == 1
    assert value["reacquisition_events"][0]["gap_unmatched_frames"] == 1
