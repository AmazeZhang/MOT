"""CPU-only tests using Git scores and synthetic events, no tracking."""
import json
from pathlib import Path
import unittest

from scripts.s48_identity_contract import (
    FRAMES, PROFILE_IDSW, check_switches, conflict, decision, outcomes, sequence_scores,
)

REPORT = Path(__file__).resolve().parents[1] / "reports/feasibility/s47_online_lifecycle_v2_20261217"


def scores():
    return json.loads((REPORT / "evidence/scores_all_34_compact.json").read_text())["scores"]


class IdentityContract(unittest.TestCase):
    def test_frozen_scores(self):
        original = scores()
        by_seq = sequence_scores(original)
        self.assertEqual(sum(map(len, by_seq.values())), 272)
        for cond, values in by_seq.items():
            self.assertNotIn("dancetrack0012", original[cond])
            for seq in FRAMES:
                self.assertEqual(values[seq]["IDSW"], original[cond]["per_sequence"][seq]["IDSW"])
        original["S0_MIX"]["per_sequence"].pop("dancetrack0012")
        with self.assertRaises(ValueError):
            sequence_scores(original)

    def test_synthetic_switches(self):
        by_seq = sequence_scores(scores())
        rows = [dict(arm=arm, sequence=s, frame=2, gt_id=i, previous_frame=1,
                     previous_tid=1, current_tid=2, gap=0)
                for arm in PROFILE_IDSW for s in FRAMES
                for i in range(by_seq[arm + "_MIX"][s]["IDSW"])]
        self.assertEqual(check_switches(rows, by_seq), 2585)
        for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], gap=1)] + rows[1:]):
            with self.assertRaises(ValueError):
                check_switches(invalid, by_seq)

    def test_frame_selection_and_collateral(self):
        # Track 2 is unlabelled, but its reassignment must still affect the flag.
        flag, c = outcomes({1: 0, 2: -1}, {1: 1, 2: 0}, {1: 1})
        self.assertTrue(flag)
        self.assertEqual((c["switch"], c["off_only"]), (1, 1))
        flag, c = outcomes({1: 0, 2: 1}, {1: -1, 2: 1}, {1: 0, 2: 1})
        self.assertFalse(flag)
        self.assertEqual((c["switch"], c["on_only"], c["both"]), (2, 1, 1))
        self.assertFalse(conflict({}, {}))
        for a, b in [({1: 0}, {}), ({1: 2, 2: 2}, {1: 0, 2: 1}), ({1: -2}, {1: -1})]:
            with self.assertRaises(ValueError):
                conflict(a, b)

    def test_both_constants_and_coverage(self):
        def rows(helps, hurts):
            return [dict(sequence=s, conflict=f, eligible=n, on=0 if f else n,
                         off=n if f else 0, switch=n, both=0, neither=0,
                         on_only=0 if f else n, off_only=n if f else 0)
                    for s in FRAMES for f, n in [(False, helps), (True, hurts)]]
        self.assertEqual(decision(rows(2, 2)), "REVIEW_ONLY")
        self.assertEqual(decision(rows(1, 1)), "INSUFFICIENT")
        self.assertEqual(decision(rows(4, 1)), "STOP")
        self.assertEqual(decision(rows(1, 4)), "STOP")
        with self.assertRaises(ValueError):
            decision(rows(2, 2)[:-1])


if __name__ == "__main__":
    unittest.main()
