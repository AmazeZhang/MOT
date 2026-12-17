"""Exact checks on tiny identity graphs, independent of SAM and GT files."""
from fractions import Fraction
from itertools import permutations, product
import unittest

from scripts.s49_temporal import decomposition, gap_bounds, temporal_counts


def brute(edges):
    # Tiny graphs include at most two identities per side. Zero-weight
    # pairs extend any partial matching to a permutation on these two IDs.
    return max(sum(edges[i, j] for i, j in enumerate(p)) for p in permutations(range(2)))


def single(text):
    return temporal_counts([{(0, int(x))} for x in text], brute, (1, 2, 4))


class TemporalTests(unittest.TestCase):
    def test_same_global_and_switches_different_scales(self):
        x, y = '00011110', '00111100'
        for t in x, y:
            self.assertEqual(sum(a != b for a, b in zip(t, t[1:])), 2)
        self.assertEqual(single(x), {'full': 4, 1: 8, 2: 7, 4: Fraction(25, 4)})
        self.assertEqual(single(y), {'full': 4, 1: 8, 2: 7, 4: 6})

    def test_nested_and_identity(self):
        ref = single('00001111')
        for word in product('01', repeat=8):
            arm = single(word)
            self.assertTrue(arm[1] >= arm[2] >= arm[4] >= arm['full'])
            self.assertEqual(sum(decomposition(ref, arm, 4)), arm['full'] - ref['full'])
            self.assertEqual(single(word[::-1]), arm)
            self.assertEqual(single(['01'[1-int(x)] for x in word]), arm)

    def test_empty_frames_one_to_one_and_clipping(self):
        frames = [{(0, 0), (1, 0)}, set(), {(0, 1), (1, 1)}]
        self.assertEqual(temporal_counts(frames, brute), {'full': 2, 1: 2, 8: 2, 32: 2, 128: 2})
        result = temporal_counts([{(0, 0)}, set(), {(0, 1)}], brute, (1, 2, 4))
        self.assertEqual(result, {'full': 1, 1: 2, 2: 2, 4: Fraction(3, 2)})
        self.assertEqual(temporal_counts([set()], brute)[32], 0)

    def test_bounds_and_idtp_above_clear(self):
        self.assertEqual(gap_bounds(4512, 4535, 4491, 4493), (0, 19))
        self.assertEqual(gap_bounds(5954, 5973, 5913, 4753), (1160, 1201))
        with self.assertRaises(ValueError):
            gap_bounds(1, 3, 2, 1)
