"""CPU unit tests for S52 calibration objective, partition counters, GT boundary, and report schema."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.s52_common import PartitionCounter, build_s52_model, load_inventory_doc, load_split_doc, readonly_base_partition_stats, write_json
import scripts.s52_design as design
from scripts.s52_online import audit_live_vs_cache, choose_trial, trial_objective
from scripts.s52_report import export_report
from scripts.s52_worker import _verify_a1_model_parity


class S52PipelineTests(unittest.TestCase):
    def test_audit_live_vs_cache_nonblocking(self):
        exp = np.array([[861.2398, 621.7820, 978.3414, 869.2690, 0.92954]], dtype=np.float32)
        raw_drift = np.array([[861.1127, 621.7645, 978.4792, 869.5318, 0.92954]], dtype=np.float32)
        a = audit_live_vs_cache(raw_drift, exp)
        self.assertTrue(a["shape_match"])
        self.assertTrue(a["exceeds_1e4"])
        self.assertGreater(a["max_coord_diff_px"], 0.25)

        b = audit_live_vs_cache(np.empty((0, 5), dtype=np.float32), exp)
        self.assertFalse(b["shape_match"])
        self.assertTrue(b["exceeds_1e4"])

        c = audit_live_vs_cache(np.empty((0, 5), dtype=np.float32), np.empty((0, 5), dtype=np.float32))
        self.assertTrue(c["shape_match"])
        self.assertFalse(c["exceeds_1e4"])

    def test_stage_d_and_v_decision_and_report_wiring(self):
        inv = load_inventory_doc()
        split = load_split_doc()
        dev8_seqs = sorted(split["motion_dev"]["sequences"])
        val25_seqs = sorted(inv["val"])

        def mk_score(hota, assa, seqs):
            base = {"HOTA": hota, "AssA": assa, "IDF1": 60.0, "DetA": 80.0, "IDSW": 10, "MOTA": 90.0, "FP": 20, "FN": 30, "Frag": 1}
            return {"COMBINED_SEQ": dict(base), "per_sequence": {s: dict(base) for s in seqs}}

        def mk_clear(seqs):
            row = {"idsw": 10, "high_overlap": 2, "after_gap": 3, "high_overlap_after_gap": 1}
            return {"combined": dict(row), "per_sequence": {s: dict(row) for s in seqs}}

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            att = td_path / "r4"
            # Pre-create stage_v dir (like s52_run.stage_v does before calling s52_score) and verify stage_v/eval works cleanly
            (att / "stage_v/rollouts").mkdir(parents=True)
            (att / "stage_d/eval").mkdir(parents=True)
            (att / "stage_v/eval").mkdir(parents=True)
            (att / "stage_a0").mkdir(parents=True)
            (att / "stage_a1").mkdir(parents=True)
            (att / "processes").mkdir(parents=True)
            (att / "gt_logs").mkdir(parents=True)

            d_scores, d_clear, d_keyed = {}, {}, {}
            for seed, arm, policy, cal in design.matrix("dev8"):
                lbl = f"D_{arm}_s{seed}_{policy}_{cal}"
                x = 1.5 if arm == "V_OUT" else 0.0
                d_scores[lbl] = mk_score(60.0 + x, 45.0 + x, dev8_seqs)
                d_clear[lbl] = mk_clear(dev8_seqs)
                d_keyed[(seed, arm, policy, cal)] = d_scores[lbl]["COMBINED_SEQ"]
            d_verdict, d_gates = design.evaluate("dev8", d_keyed)
            write_json(att / "stage_d/decision.json", {"mode": "D", "verdict": d_verdict, "authorize_F": d_verdict["passed"], "gates": d_gates})
            write_json(att / "stage_d/eval/scores.json", d_scores)
            write_json(att / "stage_d/eval/clear_summary.json", d_clear)
            write_json(att / "stage_d/eval/score_acceptance.json", {"status": "PASS"})
            write_json(att / "stage_d/eval/diagnostics.json", {"aggregate": {}})
            (att / "stage_d/eval/cases.jsonl").write_text("", encoding="utf-8")

            v_scores, v_clear, v_keyed = {}, {}, {}
            for stg in ("bridge", "confirm"):
                for seed, arm, policy, cal in design.matrix(stg):
                    lbl = f"PF_{arm}_s{seed}_{policy}_{cal}"
                    x = 1.5 if arm == "V_OUT" else (-1.0 if arm == "K0" else 0.0)
                    v_scores[lbl] = mk_score(60.0 + x, 45.0 + x, val25_seqs)
                    v_clear[lbl] = mk_clear(val25_seqs)
                    v_keyed[(seed, arm, policy, cal)] = v_scores[lbl]["COMBINED_SEQ"]
            p_verdict, p_gates = design.evaluate("bridge", {k: v_keyed[k] for k in design.matrix("bridge")})
            f_verdict, f_gates = design.evaluate("confirm", v_keyed)
            write_json(att / "stage_v/decision.json", {"mode": "V", "P_verdict": p_verdict, "P_gates": p_gates, "F_verdict": f_verdict, "F_gates": f_gates})
            write_json(att / "stage_v/eval/scores.json", v_scores)
            write_json(att / "stage_v/eval/clear_summary.json", v_clear)
            write_json(att / "stage_v/eval/score_acceptance.json", {"status": "PASS"})
            write_json(att / "stage_v/eval/diagnostics.json", {"aggregate": {}})
            (att / "stage_v/eval/cases.jsonl").write_text("", encoding="utf-8")
            write_json(att / "stage_d/blind_lock_d.json", {"gt_read": False})
            write_json(att / "stage_v/blind_lock_v.json", {"gt_read": False})
            write_json(att / "stage_d/reused_from_r3.json", {"parent_attempt": "r3"})

            rep = td_path / "report"
            manifest = export_report(att, rep)
            self.assertEqual(manifest["coverage"]["completed_aggregate"], 70)
            self.assertEqual(manifest["coverage"]["completed_per_sequence"], 1376)
            paired_text = (rep / "evidence/paired_summary.csv").read_text(encoding="utf-8")
            # Confirm K_OUT HYBRID/AUTO is NOT skipped when PLAIN/FIXED is absent
            self.assertIn("F,K_OUT_minus_BASE,HYBRID,AUTO", paired_text)
            self.assertTrue((rep / "evidence/reused_from_r3.json").is_file())
            self.assertTrue((rep / "evidence/gates.csv").is_file())
    def test_a1_parity_suite_on_cpu(self):
        res = _verify_a1_model_parity(torch.device("cpu"))
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["k0_key_len"], 4)
        self.assertTrue(res["v_rot_same_kept_counts"])
        self.assertTrue(res["group_isolation"])
    def test_split_and_empty_report_export(self):
        import tempfile

        split_doc = load_split_doc()
        inv_doc = load_inventory_doc()
        self.assertEqual(len(split_doc["motion_train"]["sequences"]), 32)
        self.assertEqual(len(split_doc["motion_dev"]["sequences"]), 8)
        self.assertEqual(len(inv_doc["val"]), 25)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            att = td_path / "r0"
            att.mkdir()
            rep = td_path / "report"
            manifest = export_report(att, rep)
            self.assertEqual(manifest["coverage"]["planned_aggregate"], 70)
            self.assertEqual(manifest["coverage"]["completed_aggregate"], 0)
            self.assertTrue((rep / "artifacts.json").is_file())
    def test_calibration_objective_and_tiebreak(self):
        t1 = {"idtp_proxy": 90, "gt": 100, "pred": 100, "switches_proxy": 2}
        proxy, penalty, obj = trial_objective(t1)
        self.assertAlmostEqual(proxy, 90.0)
        self.assertAlmostEqual(penalty, 0.0)
        self.assertAlmostEqual(obj, 90.0 - 0.30)

        # Tiebreak: fewer switches, higher high, higher low, smaller appearance
        c1 = {"objective": 80.0, "switches_proxy": 2, "high": 0.43, "low": 0.30, "appearance": 0.40}
        c2 = {"objective": 80.0, "switches_proxy": 2, "high": 0.51, "low": 0.30, "appearance": 0.40}
        c3 = {"objective": 80.0, "switches_proxy": 2, "high": 0.51, "low": 0.38, "appearance": 0.55}
        c4 = {"objective": 80.0, "switches_proxy": 2, "high": 0.51, "low": 0.38, "appearance": 0.25}
        self.assertIs(choose_trial([c1, c2, c3, c4]), c4)

    def test_partition_counter_excludes_padding(self):
        import scripts.s26_trackers as native

        torch.manual_seed(73)
        base = build_s52_model("BASE")
        vout = build_s52_model("V_OUT")
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [3.0, 3.0, 13.0, 13.0]], dtype=torch.float32)
        tokens = torch.randn(2, 49, 256)
        group = torch.tensor([0, 0], dtype=torch.long)

        c_vout = PartitionCounter()
        vout.audit = c_vout.record
        with torch.no_grad():
            vout.encode(tokens, boxes, group)
        vout.audit = None

        c_base = PartitionCounter()
        readonly_base_partition_stats(boxes, c_base)

        s_v = c_vout.summary()["real"]
        s_b = c_base.summary()["real"]
        # 2 detections each have 1 valid neighbor (padding slots excluded -> valid_directed_neighbors == 2, total_valid_bins == 8)
        self.assertEqual(s_v["valid_directed_neighbors"], 2)
        self.assertEqual(s_v["total_valid_bins"], 8)
        self.assertEqual(s_v, s_b)
        self.assertEqual(sum(s_v["kept_cell_histogram"]), 8)


if __name__ == "__main__":
    unittest.main()
