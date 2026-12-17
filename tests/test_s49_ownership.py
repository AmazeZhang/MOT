"""Standard library tests of the S49 logit decision, not SAM predictions."""
from collections import Counter
from itertools import product
import random
import unittest

from scripts.s49_ownership import deletions, owner, pixel


class OwnershipTests(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(5):
            for values in product([-1, 0, 1], repeat=2*n):
                on, off = values[:n], values[n:]
                i, joint, own, robust, _ = pixel(on, off)
                expected = i is not None and any(
                    owner(v) != i for v in product(*zip(on, off)))
                self.assertEqual(robust, expected)
                self.assertFalse((own or joint) and not robust)

    def test_only_mixed_choices_fail(self):
        # A wins 5:4 and 9:8. Changing B alone makes A lose 5:8.
        self.assertEqual(pixel([5, 4], [9, 8]), (0, False, False, True, 1))
        out = deletions([[5, 4], [4, 3.5]], [[9, 8], [4, 3.5]])
        self.assertEqual(out["ROBUST"], {(0, 0)})
        self.assertEqual(out["MATCH"], {(1, 0)})

    def test_budget_and_nesting(self):
        rng = random.Random(73)
        for n in (1, 2, 3, 6, 17, 40):
            a, b = ([[rng.randrange(-5, 6) for _ in range(n)]
                     for _ in range(97)] for _ in range(2))
            out = deletions(a, b)
            self.assertLessEqual(out["JOINT"], out["MATCH"])
            self.assertLessEqual(out["JOINT"] | out["SELF"], out["ROBUST"])
            self.assertEqual(Counter(i for _, i in out["ROBUST"]),
                             Counter(i for _, i in out["MATCH"]))
            self.assertFalse(any(deletions(a, a).values()))

    def test_ties_and_background(self):
        self.assertEqual(owner([0, -2]), None)
        self.assertEqual(owner([1, 1]), 0)
        self.assertFalse(pixel([2, 1], [1, 1])[3])
        self.assertTrue(pixel([1, 2], [1, 1])[3])
        self.assertTrue(pixel([1], [0])[3])
        self.assertFalse(pixel([], [])[3])

    def test_bad_inputs(self):
        for a, b in (([1], []), ([float("inf")], [2]), ([0], [float("nan")])):
            with self.assertRaises(ValueError):
                pixel(a, b)
        with self.assertRaises(ValueError):
            deletions([[1]], [])
        with self.assertRaises(ValueError):
            deletions([[1], [2, 3]], [[1], [2, 3]])


if __name__ == "__main__":
    unittest.main()
