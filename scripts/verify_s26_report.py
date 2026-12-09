#!/usr/bin/env python3
"""Read-only reconciliation verifier for the exported S26 report archive."""

import csv
import hashlib
import json
from pathlib import Path
import sys

from s26_assets import REPORT, ROOT, RUN, SPEC, read, sha
from s26_trackers import ALL_ARMS


def verify_artifacts():
    manifest = read(REPORT / "artifacts.json")
    files = manifest["files"]
    if not files:
        raise RuntimeError("empty artifacts.json")
    for item in files:
        p = (ROOT / item["path"]) if item["location"] == "git" else Path(item["path"])
        if not p.is_file() or p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]:
            raise RuntimeError(f"artifact checksum/size mismatch: {p}")
    return len(files)


def verify_metrics():
    terminal = read(RUN / "terminal.json")
    gate = read(RUN / "stage_b_detector_gate.json")
    stage_c_done = (RUN / "official/stage_c/bundle.json").is_file()
    bundle = read(RUN / ("official/stage_c/bundle.json" if stage_c_done else "official/stage_b_motion/bundle.json"))
    expected_arms = ALL_ARMS if stage_c_done else ("B0_OCSORT_USEBYTE",)

    with (REPORT / "aggregate_metrics.csv").open() as h:
        agg = {(r["category"], r["condition"]): r for r in csv.DictReader(h)}
    for arm in expected_arms:
        row = agg[("tracking_val25", arm)]
        src = bundle["scores"][arm]["COMBINED_SEQ"]
        for metric in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
            if abs(float(row[metric]) - float(src[metric])) > 1e-9:
                raise RuntimeError(f"aggregate {arm}.{metric} mismatch")

    with (REPORT / "per_sequence_metrics.csv").open() as h:
        per = list(csv.DictReader(h))
    if len(per) != 25 * len(expected_arms):
        raise RuntimeError(f"per_sequence row count {len(per)} != {25 * len(expected_arms)}")

    return dict(
        outcome=terminal["outcome"],
        detector_deta=gate["deta"],
        tracking_arms=len(expected_arms),
        per_sequence_rows=len(per),
    )


def verify():
    n_hashes = verify_artifacts()
    metrics = verify_metrics()
    print("S26 archive verified", dict(artifact_hashes=n_hashes, **metrics))


if __name__ == "__main__":
    verify()
