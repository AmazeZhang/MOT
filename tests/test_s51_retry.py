"""Regression checks for the S51 engineering retry. No detector, GPU or data disk."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from scripts import s51_v12_check_handoff as retry
from scripts.s51_preflight_inputs import count_fit_items, separated_smoke_boxes


class RetryTests(unittest.TestCase):
    def test_json_count_and_calibration_cutoff(self):
        offsets = np.zeros(21, dtype=np.int64)
        offsets[13:] += 1
        offsets[17:] += 2
        offsets[19:] += 1
        count = count_fit_items(offsets, 17)
        self.assertIs(type(count), int)
        self.assertEqual(json.dumps(count), "2")
        self.assertEqual(count_fit_items(offsets, 12), 0)

    def test_smoke_boxes(self):
        import torch

        boxes = torch.tensor([[0, 0, 10, 10], [2, 2, 12, 12], [3, 4, 10, 12],
                              [30, 30, 45, 45], [32, 32, 44, 44]], dtype=torch.float32, device="cpu")
        out = separated_smoke_boxes(boxes)
        self.assertEqual(out.device, boxes.device)
        self.assertEqual(out.shape, boxes.shape)
        self.assertTrue(torch.equal(out[:, 2:] - out[:, :2], boxes[:, 2:] - boxes[:, :2]))
        self.assertTrue(torch.all(out[1:, :2] > out[:-1, 2:]))

    def test_no_scientific_changes(self):
        old = yaml.safe_load(retry.parent.PROTOCOL.read_bytes())
        new = retry.resolve()
        for key in ("data", "models_and_matrix", "gpu_safety", "questions", "expected_counts",
                    "decision_and_claim_boundaries", "a1_parity_and_smoke_checks", "prior_evidence"):
            self.assertEqual(old[key], new[key], key)
        self.assertEqual(new["budgets"], dict(old["budgets"], immutable_attempts=["r3", "r4", "r5"]))
        for key in ("run", "report"):
            self.assertNotEqual(new["paths"][key], old["paths"][key])
            self.assertTrue(new["paths"][key].endswith("/" + retry.ID))
        self.assertEqual(retry.check()["status"], "PASS_REPO_ONLY")

    def test_bad_protocol_hash_stops(self):
        with patch.object(retry, "PROTOCOL_SHA", "0" * 64):
            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                retry.resolve()
