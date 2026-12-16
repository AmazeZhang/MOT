#!/usr/bin/env python3
"""Read-only S47 report verifier: handles Stage C completed bundles and Stage A1 stopped INCONCLUSIVE bundles."""

from __future__ import annotations

from s47_common import enforce_cpu_only

enforce_cpu_only()

import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47_common import (
    EXECUTION_ORDER,
    METRICS_9,
    REPORT,
    VIEWS,
    load_motion_dev8,
    read_json,
    sha256_file,
)


def main() -> int:
    art = read_json(REPORT / "artifacts.json")
    for e in art["files"]:
        fp = REPORT / e["path"]
        assert fp.is_file() and fp.stat().st_size == e["bytes"] and sha256_file(fp) == e["sha256"], f"Artifact check failed: {e['path']}"
    on_disk = {str(p.relative_to(REPORT)) for p in REPORT.rglob("*") if p.is_file() and p.name != "artifacts.json"}
    assert on_disk == {e["path"] for e in art["files"]}

    manifest = read_json(REPORT / "run_manifest.json")
    dev8 = load_motion_dev8()
    all_34_conds = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]

    with (REPORT / "aggregate_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        agg_rows = list(csv.DictReader(f))
    with (REPORT / "per_sequence_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        seq_rows = list(csv.DictReader(f))
    assert len(agg_rows) == 34 and len(seq_rows) == 272
    assert [r["condition"] for r in agg_rows] == all_34_conds

    if manifest["status"] == "STOPPED":
        for r in agg_rows:
            assert r["status"] == "NOT_RUN" and r["missing_reason"]
            assert all(r[m] == "" for m in METRICS_9)
        for r in seq_rows:
            assert r["status"] == "NOT_RUN" and r["missing_reason"]
            assert all(r[m] == "" for m in METRICS_9)
        checks = read_json(REPORT / "checks.json")
        assert checks["dev8_gt_read"] is False and checks["stage_b_executed"] is False and checks["stage_c_executed"] is False
        print(json.dumps({
            "status": "PASS",
            "mode": "INCONCLUSIVE_STOP_AT_A1",
            "decision": manifest["decision"],
            "artifacts_verified": len(art["files"]),
            "agg_not_run_rows": len(agg_rows),
            "seq_not_run_rows": len(seq_rows),
        }, indent=2))
        return 0

    raise RuntimeError("Unexpected status in INCONCLUSIVE stop verifier")


if __name__ == "__main__":
    raise SystemExit(main())
