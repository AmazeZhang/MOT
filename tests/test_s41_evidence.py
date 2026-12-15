"""Offline fixtures only. No server inputs or tracking experiments."""
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import tempfile
import unittest

from scripts import s41_extract_s40 as tool


def prefix_scores(b):
    # One GT, two predictions, both IDs present at both times. First frame fixed.
    first = (F(3, 4), F(7, 10))
    second = (F(7, 10), b)
    potential = [x / sum(first) + y / sum(second) for x, y in zip(first, second)]
    return [x * p / (4 - p) for x, p in zip(first, potential)]


class EvidenceTests(unittest.TestCase):
    def test_paper_witness_exact(self):
        before, after = prefix_scores(F(55, 100)), prefix_scores(F(9, 10))
        self.assertEqual(before, [F(2343, 8476), F(4683, 22310)])
        self.assertEqual(after, [F(443, 1884), F(679, 2742)])
        self.assertGreater(before[0], before[1])
        self.assertLess(after[0], after[1])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.records = {x["artifact_id"]: x.copy() for x in
                        json.loads((tool.BUNDLE / "artifacts.json").read_text())["files"]}
        scores, clear, hashes = {}, {}, {}
        for a in tool.ARMS:
            scores[a] = {"per_sequence": {}}
            clear[a], hashes[a] = {}, {}
        for name in ("aggregate_metrics", "per_sequence_metrics"):
            with (tool.BUNDLE / (name + ".csv")).open() as f:
                for row in csv.DictReader(f):
                    a, q = row["condition"], row["sequence"]
                    m = {k: float(row[k]) for k in tool.METRICS}
                    if q == "COMBINED_SEQ":
                        scores[a][q] = m
                        continue
                    scores[a]["per_sequence"][q] = m
                    clear[a][q] = dict(idsw=int(m["IDSW"]), after_gap=0, high_overlap_iou030=0)
                    path = self.root / "predictions" / a / (q + ".txt")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"fixture")
                    hashes[a][q] = tool.digest(path.read_bytes())
        self.score = dict(strongest_simple_control="MIX", scores=scores, clear_overlap=clear)
        self.put("score_summary", self.score)
        self.put("fit_summary", dict(prediction_key_score_order_parity=True,
                                     locked_prediction_sha256=hashes))
        for key in ("lock_summary", "reconciliation_id_maps"):
            self.put(key, {})

    def put(self, key, obj):
        p = self.root / Path(self.records[key]["path"]).name
        content = json.dumps(obj).encode()
        p.write_bytes(content)
        self.records[key].update(bytes=len(content), sha256=tool.digest(content))

    def test_coverage_and_missing_prediction(self):
        result = tool.extract(self.root, self.records)
        self.assertTrue(result["all_predictions_verified"])
        self.assertEqual(result["totals"]["MIX"]["idsw"], 925)
        (self.root / "predictions/MIX/dancetrack0012.txt").unlink()
        result = tool.extract(self.root, self.records)
        self.assertFalse(result["all_predictions_verified"])
        self.assertEqual(result["predictions"]["MIX"]["dancetrack0012"]["status"], "MISSING")

    def test_malformed_counts(self):
        self.score["clear_overlap"]["MIX"]["dancetrack0012"]["after_gap"] = 9999
        self.put("score_summary", self.score)
        with self.assertRaises(ValueError):
            tool.extract(self.root, self.records)

    def test_bad_source_hash(self):
        self.records["score_summary"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            tool.extract(self.root, self.records)


if __name__ == "__main__":
    unittest.main()
