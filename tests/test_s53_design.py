import math
import random
import unittest
from itertools import product

import torch
from scripts import s53_design as d
from scripts.s53_student import Student


class TestS53(unittest.TestCase):
    def test_f1_against_pair_enumeration(self):
        rng = random.Random(73)
        for _ in range(200):
            past = [(rng.choice([None, 0, 1]), rng.randrange(3)) for _ in range(rng.randrange(12))]
            future = [(rng.choice([None, 0, 1]), rng.choice([None, 0, 1, 2]))
                      for _ in range(rng.randrange(12))]
            tp = fp = fn = 0
            for (g, p), (h, q) in product(past, future):
                truth = g is not None and g == h
                pred = p == q
                tp += truth and pred
                fp += pred and not truth
                fn += truth and not pred
            self.assertEqual(d.pair_f1(past, future), dict(tp=tp, fp=fp, fn=fn,
                             u=2*tp/max(1, 2*tp+fp+fn)))

    def test_missing_and_bystanders(self):
        self.assertEqual(d.pair_f1([(1, 4), (None, 7)], [(1, None), (None, 7)]),
                         dict(tp=0, fp=1, fn=1, u=0.))
        self.assertRaises(ValueError, d.pair_f1, [(2, None)], [])
        self.assertEqual(d.pair_f1([], [])["u"], 0.)

    def test_sampling(self):
        events = [(i, 0) for i in range(1, 300)]
        kept = d.select_events("dancetrack0001", 299, events)
        self.assertEqual(len(kept), 128)
        self.assertEqual(kept, d.select_events("dancetrack0001", 299, reversed(events)))
        self.assertEqual(d.select_events("s", 66, events[:66]), [(33, 0), (34, 0)])
        self.assertRaises(ValueError, d.select_events, "s", 66, [(33, 2)]*2)

    def test_action(self):
        for delta, expected in [([0, 0, 0], "11"), ([1, 1, 1], "10"),
                                ([-1, 2, 2], "01"), ([0, -2, 3], "00")]:
            self.assertEqual(d.action(delta), expected)
        self.assertRaises(ValueError, d.action, [math.nan, 0, 0])

    def test_student(self):
        x = torch.eye(12)
        raw = None
        for arm in ("FULL", "SHORT", "ADD"):
            torch.manual_seed(73)
            student = Student(arm)
            self.assertEqual(sum(p.numel() for p in student.parameters()), 5187)
            if raw is None:
                raw = student.net(x).detach()
            self.assertTrue(torch.equal(student.net(x), raw))
            y = student(x)
            if arm == "ADD":
                torch.testing.assert_close(y[:, 0]+y[:, 1], y[:, 2], atol=1e-6, rtol=0)
            else:
                self.assertTrue(torch.equal(y, raw))
            opt = torch.optim.AdamW(student.parameters(), lr=.001)
            torch.nn.functional.smooth_l1_loss(y, torch.ones_like(y)).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in student.parameters()))
            opt.step()
            self.assertFalse(torch.equal(y, student(x)))

    def scores(self):
        scores = {k:dict.fromkeys(d.METRICS, 50) for k in d.matrix()}
        for mode in ("AUTO", "FIXED"):
            scores["FULL", "HYBRID", mode].update(HOTA=d.FLOOR+.75, AssA=51)
        return scores

    def test_gates(self):
        a = self.scores()
        self.assertEqual(len(a), 30)
        self.assertTrue(d.evaluate(a)["passed"])
        a["BASE11", "PLAIN", "AUTO"]["HOTA"] = 60.
        self.assertFalse(d.evaluate(a)["passed"])
        a = self.scores()
        a["ADD", "HYBRID", "AUTO"]["HOTA"] = 60.
        self.assertFalse(d.evaluate(a)["passed"])
        a = self.scores()
        a["FULL", "HYBRID", "FIXED"]["AssA"] = 50.
        self.assertFalse(d.evaluate(a)["passed"])

    def test_invalid(self):
        a = self.scores()
        a["FULL", "HYBRID", "AUTO"]["AssPr"] = float("nan")
        self.assertRaises(ValueError, d.evaluate, a)
        a.pop(("FULL", "HYBRID", "AUTO"))
        self.assertRaises(ValueError, d.evaluate, a)
