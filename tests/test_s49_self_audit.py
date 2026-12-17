"""CPU checks for post-hoc bounds on S49 summaries."""
import unittest
from itertools import product

from scripts.s49_ownership import deletions
from scripts.s49_self_audit import fallback_limits, overlap_bounds


def summary(on, off):
    sets = deletions(on, off)
    r, j, s, m = (sets[k] for k in ("ROBUST", "JOINT", "SELF", "MATCH"))
    return (len(r), len(j), len(s), len(m), len(r ^ m), sum(max(row) > 0 for row in on)), len(s & m)


class SelfAuditTests(unittest.TestCase):
    def test_two_writers_two_pixels(self):
        for a, b, c, d in product(product((-1, 0, 1), repeat=2), repeat=4):
            inputs, intersection = summary([a, b], [c, d])
            low, high = overlap_bounds(*inputs)
            self.assertLessEqual(low, intersection)
            self.assertLessEqual(intersection, high)

    def test_same_summary_different_overlap(self):
        on = [(2, 1), (3, 1), (4, 1)]
        weak, strong = (0.5, 0), (6, 5)
        a, x = summary(on, [on[0], weak, strong])
        b, y = summary(on, [on[0], strong, weak])
        self.assertEqual(a, b)
        self.assertEqual((x, y), (1, 0))
        self.assertEqual(overlap_bounds(*a), (0, 1))

    def test_impossible_counts(self):
        for args in [(3, 1, 1, 2, 0, 5), (3, 1, 2, 3, 1, 5),
                     (3, 3, 2, 3, 2, 5), (3, 0, 2, 3, 2, 3)]:
            with self.assertRaises(ValueError):
                overlap_bounds(*args)

    def test_fallback_strict_wins(self):
        rows = [dict(delta_IDSW=1, delta_HOTA=1.0)] * 5
        rows += [dict(delta_IDSW=-4, delta_HOTA=0.0)]
        self.assertEqual(fallback_limits(rows), (64, 1, 4))
