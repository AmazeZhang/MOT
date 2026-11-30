from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_s14_recovery as s14  # noqa: E402


def _row(frame: int, track_id: int, x: float, vec: list[float]) -> dict:
    app = np.asarray(vec, dtype=float)
    app /= np.linalg.norm(app)
    return {
        "frame": frame,
        "base_id": track_id,
        "bbox": np.asarray([x, 0.0, 10.0, 10.0]),
        "appearance": app,
        "tokens": [str(frame), str(track_id), str(x), "0", "10", "10", "1", "-1", "-1", "-1"],
        "line_no": frame * 10 + track_id,
    }


def _crossing_rows(noisy_last: bool = False) -> list[dict]:
    rows = []
    # Four clean consecutive pre-cross observations.
    for f in range(1, 5):
        rows += [_row(f, 1, 0.0, [1, 0]), _row(f, 2, 30.0, [0, 1])]
    # New two-member component.
    rows += [_row(5, 1, 5.0, [1, 0]), _row(5, 2, 8.0, [0, 1])]
    # Four separated observations: physical track appearances are exchanged.
    for f in range(6, 10):
        va, vb = [0, 1], [1, 0]
        if noisy_last and f == 9:
            va, vb = [1, 0], [0, 1]
        rows += [_row(f, 1, 0.0, va), _row(f, 2, 30.0, vb)]
    return rows


def test_unit_appearance_clips_negative_visibility() -> None:
    emb = np.asarray([[1.0, 0.0], [0.0, 2.0]])
    got = s14.unit_appearance(emb, np.asarray([-3.0, 2.0]))
    np.testing.assert_allclose(got, [0.0, 1.0])
    assert s14.unit_appearance(emb, np.asarray([-1.0, 0.0])) is None


def test_disabled_is_identity_and_accum_swaps_at_decision_only() -> None:
    rows = _crossing_rows()
    disabled, _ = s14.recover_sequence(rows, "DISABLED", 0.0)
    assert disabled == [r["base_id"] for r in rows]
    accum, diag = s14.recover_sequence(rows, "ACCUM4", 0.0)
    # Frames before the common fourth separated observation are immutable.
    for row, out_id in zip(rows, accum):
        assert out_id == (3 - row["base_id"] if row["frame"] >= 9 else row["base_id"])
    assert diag["stats"]["candidate_events"] == 1
    assert diag["stats"]["swap_decisions"] == 1


def test_single_and_accum_use_same_delay_but_can_disagree() -> None:
    rows = _crossing_rows(noisy_last=True)
    single, single_diag = s14.recover_sequence(rows, "SINGLE", 0.0)
    accum, accum_diag = s14.recover_sequence(rows, "ACCUM4", 0.0)
    assert single_diag["stats"]["keep_decisions"] == 1
    assert accum_diag["stats"]["swap_decisions"] == 1
    assert single[-2:] == [1, 2]
    assert accum[-2:] == [2, 1]


def test_interrupted_separation_resets_four_frame_counter() -> None:
    rows = _crossing_rows()
    # Make frame 8 overlap again; the first decision cannot occur at frame 9.
    for row in rows:
        if row["frame"] == 8 and row["base_id"] == 2:
            row["bbox"] = np.asarray([3.0, 0.0, 10.0, 10.0])
    _, diag = s14.recover_sequence(rows, "ACCUM4", 0.0)
    assert diag["stats"].get("decided_events", 0) == 0
    assert diag["stats"]["separation_resets"] >= 1


def test_prefix_consistency_and_per_frame_id_uniqueness() -> None:
    rows = _crossing_rows() + [_row(10, 1, 0.0, [0, 1]), _row(10, 2, 30.0, [1, 0])]
    full, _ = s14.recover_sequence(rows, "ACCUM4", 0.0)
    prefix_rows = [r for r in rows if r["frame"] <= 8]
    prefix, _ = s14.recover_sequence(prefix_rows, "ACCUM4", 0.0)
    assert full[: len(prefix)] == prefix
    for frame in sorted({r["frame"] for r in rows}):
        ids = [out for r, out in zip(rows, full) if r["frame"] == frame]
        assert len(ids) == len(set(ids))
