#!/usr/bin/env python3
"""Read-only S47 v1.1 Git report verifier & full independent recompute of W, 18 gates, 23 factorial effects, and table integrity."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47r_common import (
    EXECUTION_ORDER,
    INT_METRICS,
    METRICS_9,
    REPORT,
    VIEWS,
    enforce_cpu_only,
    factorial_effects_from_s0_s7,
    load_motion_dev8,
    read_csv_dicts,
    read_json,
    select_winner_and_evaluate_gates,
    sha256_file,
)


def verify_report_bundle(report_dir: Path = REPORT) -> dict[str, Any]:
    """Independently verify artifacts.json, CSV completeness, winner W, 18 gates, and 3x9x23 factorial effects from Git files alone."""
    art = read_json(report_dir / "artifacts.json")
    for e in art["files"]:
        fp = report_dir / e["path"]
        assert fp.is_file() and fp.stat().st_size == e["bytes"] and sha256_file(fp) == e["sha256"], f"Artifact check failed: {e['path']}"
    on_disk = {str(p.relative_to(report_dir)) for p in report_dir.rglob("*") if p.is_file() and p.name != "artifacts.json"}
    assert on_disk == {e["path"] for e in art["files"]}, "Unlisted or missing artifact files on disk"

    manifest = read_json(report_dir / "run_manifest.json")
    dev8 = load_motion_dev8()
    all_34_conds = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]

    agg_rows = read_csv_dicts(report_dir / "aggregate_metrics.csv")
    seq_rows = read_csv_dicts(report_dir / "per_sequence_metrics.csv")
    assert len(agg_rows) == 34 and len(seq_rows) == 272
    assert [r["condition"] for r in agg_rows] == all_34_conds
    assert len({(r["condition"], r["sequence"]) for r in seq_rows}) == 272

    if manifest["status"] == "STOPPED":
        has_any_missing_row = any(r["status"] != "COMPLETED" for r in agg_rows) or any(r["status"] != "COMPLETED" for r in seq_rows)
        assert has_any_missing_row and manifest["decision"] == "INCONCLUSIVE"
        if manifest["final_stage"] in ("A0", "A1", "B"):
            for r in agg_rows + seq_rows:
                assert r["status"] == "NOT_RUN" and r["missing_reason"]
                assert all(r[m] == "" for m in METRICS_9)
        return {
            "status": "PASS",
            "mode": f"INCONCLUSIVE_STOP_AT_{manifest['final_stage']}",
            "decision": manifest["decision"],
            "artifacts_verified": len(art["files"]),
            "agg_rows": len(agg_rows),
            "seq_rows": len(seq_rows),
        }

    # Completed Stage C full independent verification
    agg_by_cond: dict[str, dict[str, float | int]] = {}
    for r in agg_rows:
        assert r["status"] == "COMPLETED"
        agg_by_cond[r["condition"]] = {m: (int(r[m]) if m in INT_METRICS else float(r[m])) for m in METRICS_9}

    seq_by_cond: dict[str, dict[str, dict[str, float | int]]] = {c: {} for c in all_34_conds}
    for r in seq_rows:
        assert r["status"] == "COMPLETED"
        seq_by_cond[r["condition"]][r["sequence"]] = {m: (int(r[m]) if m in INT_METRICS else float(r[m])) for m in METRICS_9}

    w_arm, gate_rows, all_18_pass = select_winner_and_evaluate_gates(agg_by_cond, seq_by_cond, dev8)
    exp_decision = "ELIGIBLE_FOR_SEPARATE_CONFIRMATION" if all_18_pass else "STOP_LIFECYCLE_V1"
    assert manifest["decision"] == exp_decision, f"Decision mismatch: {manifest['decision']} vs {exp_decision}"
    assert manifest["winner_arm"] == w_arm, f"Winner mismatch: {manifest['winner_arm']} vs {w_arm}"

    ev = report_dir / "evidence"
    if (ev / "gates.csv").is_file():
        g_csv = read_csv_dicts(ev / "gates.csv")
        assert len(g_csv) == 18
        for gr, gexp in zip(g_csv, gate_rows):
            assert gr["winner"] == gexp["winner"] and gr["comparator"] == gexp["comparator"] and gr["gate"] == gexp["gate"]
            assert str(gr["passed"]) == str(gexp["passed"])
            assert abs(float(gr["value"]) - float(gexp["value"])) <= 1e-12

    if (ev / "effects.csv").is_file():
        eff_csv = read_csv_dicts(ev / "effects.csv")
        by_key = {(r["view"], r["metric"], r["contrast"]): r for r in eff_csv}
        assert len(by_key) == 3 * 9 * 23
        for view in VIEWS:
            for metric in METRICS_9:
                agg_vals = {arm: float(agg_by_cond[f"{arm}_{view}"][metric]) for arm in EXECUTION_ORDER}
                rec_eff = factorial_effects_from_s0_s7(agg_vals)
                for cname, exp_d in rec_eff.items():
                    row = by_key[(view, metric, cname)]
                    assert abs(float(row["official_combined_delta"]) - float(exp_d)) <= 1e-12

    if (ev / "view_row_parity.csv").is_file():
        vp_rows = read_csv_dicts(ev / "view_row_parity.csv")
        assert len(vp_rows) == 88
        assert all(r["passed"] == "True" for r in vp_rows)

    return {
        "status": "PASS",
        "mode": "COMPLETED_FULL_RECOMPUTE",
        "winner_arm": w_arm,
        "gates_passed_count": sum(1 for g in gate_rows if g["passed"]),
        "decision": exp_decision,
        "artifacts_verified": len(art["files"]),
        "agg_rows": len(agg_rows),
        "seq_rows": len(seq_rows),
    }


def main() -> int:
    enforce_cpu_only()
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", default=str(REPORT))
    args = ap.parse_args()
    res = verify_report_bundle(Path(args.report_dir))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
