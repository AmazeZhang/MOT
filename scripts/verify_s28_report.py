#!/usr/bin/env python3
"""Verify S28 exported metrics, coverage, GPU safety receipts, and artifact hashes."""

import csv
from pathlib import Path

from s28_common import ARMS, REPORT, ROOT, RUN, read, sha
from s28_report import METRICS


def verify():
    stage_a = read(RUN / "stage_a_gate.json")
    passed_a = stage_a["status"] == "PASS"

    with (REPORT / "aggregate_metrics.csv").open() as stream:
        agg = list(csv.DictReader(stream))
    with (REPORT / "per_sequence_metrics.csv").open() as stream:
        seq_rows = list(csv.DictReader(stream))

    for rows in (agg, seq_rows):
        keys = [(r["run_id"], r["condition"], r["seed"], r["scope_id"], r["sequence"]) for r in rows]
        if len(set(keys)) != len(keys):
            raise RuntimeError("Duplicate exported metric key found")

    if not passed_a:
        if len(agg) != 2 or len(seq_rows) != 50 or any(r["status"] != "NOT_RUN" for r in agg + seq_rows):
            raise RuntimeError("Stage A failed export must contain 2 agg + 50 seq NOT_RUN rows")
    else:
        bundle = read(RUN / "official/stage_c/bundle.json")
        if len(agg) != 2 or len(seq_rows) != 50:
            raise RuntimeError(f"Expected 2 agg and 50 per-seq rows, got {len(agg)} and {len(seq_rows)}")
        for row in agg + seq_rows:
            arm = row["condition"]
            if arm not in ARMS or row["status"] != "COMPLETED":
                raise RuntimeError(f"Unexpected condition or status: {row}")
            src = bundle["scores"][arm]["COMBINED_SEQ"] if row["sequence"] == "COMBINED_SEQ" else bundle["scores"][arm]["per_sequence"][row["sequence"]]
            for metric in METRICS:
                if float(row[metric]) != float(src[metric]):
                    raise RuntimeError(f"Metric mismatch {arm}/{row['sequence']}/{metric}: {row[metric]} != {src[metric]}")
        for arm in ARMS:
            ef = read(RUN / "efficiency" / f"{arm}.json")
            if int(ef["physical_gpu"]) != 1 or ef["gt_read"]:
                raise RuntimeError(f"Invalid GPU 1 efficiency receipt for {arm}")

    manifest = read(REPORT / "run_manifest.json")
    for att in manifest["attempts"]:
        if any(c in (0, 5) or c not in (1, 2, 3, 4, 6, 7) for c in att["physical"]):
            raise RuntimeError(f"Forbidden GPU in attempt {att['run_id']}: {att['physical']}")

    records = read(REPORT / "artifacts.json")["files"]
    for item in records:
        p = ROOT / item["path"] if item["location"] == "git" else Path(item["path"])
        if not p.is_file() or p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]:
            raise RuntimeError(f"Artifact verification failed for {p}")

    print(
        f"PASS: stage_a={stage_a['status']}, agg={len(agg)}, seq={len(seq_rows)}, "
        f"attempts={len(manifest['attempts'])}, artifacts={len(records)} verified. No independent rerun.",
        flush=True,
    )


if __name__ == "__main__":
    verify()
