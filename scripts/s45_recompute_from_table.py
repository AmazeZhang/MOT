#!/usr/bin/env python3
"""Recompute VIDEO, GROUP, SPLIT, FLAT, CUT, GT_SPLIT, GT_CUT bits directly from exported S45 Git CSV tables."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s45_cut import decode_all_policies_from_pred_r  # noqa: E402


def verify_recompute_from_tables(report_dir: Path) -> dict:
    ev = report_dir / "evidence"
    units_gz = ev / "train32_unit_decisions.csv.gz"
    terms_gz = ev / "train32_terms_compressed.csv.gz"
    if not units_gz.exists() or not terms_gz.exists():
        return {"status": "SKIPPED_MISSING_TABLES"}

    # Read exported unit rows
    units_by_seq: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(units_gz, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            units_by_seq[r["seq"]].append(r)

    # Read exported term weights (sparse/compact)
    terms_by_seq: dict[str, list[dict]] = defaultdict(list)
    pred_r_by_seq: dict[str, list[float]] = defaultdict(list)
    gt_r_by_seq: dict[str, list[float]] = defaultdict(list)
    with gzip.open(terms_gz, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seq = r["seq"]
            ci = int(r["cell_i"])
            cj = int(r["cell_j"])
            cells = (ci,) if ci == cj else (min(ci, cj), max(ci, cj))
            terms_by_seq[seq].append(
                {
                    "side": r["side"],
                    "parent_id": int(r["parent_id"]),
                    "cells": cells,
                    "mass": float(r["mass_M"]),
                }
            )
            pred_r_by_seq[seq].append(float(r["pred_r"]))
            gt_r_by_seq[seq].append(float(r["gt_r"]))

    checked_seqs = 0
    checked_cells = 0
    for seq, urows in sorted(units_by_seq.items()):
        urows.sort(key=lambda x: int(x["cell_idx"]))
        n_cells = len(urows)
        # Reconstruct transitive parent-sharing cell groups directly from term parent tracks
        by_parent: dict[tuple[str, int], set[int]] = defaultdict(set)
        for t in terms_by_seq[seq]:
            for c in t["cells"]:
                by_parent[(t["side"], t["parent_id"])].add(c)
        adj: dict[int, set[int]] = {i: set() for i in range(n_cells)}
        for cset in by_parent.values():
            cl = sorted(cset)
            for c1 in cl[1:]:
                adj[cl[0]].add(c1)
                adj[c1].add(cl[0])
        vis = [False] * n_cells
        groups = []
        for c0 in range(n_cells):
            if vis[c0]:
                continue
            grp = []
            st = [c0]
            vis[c0] = True
            while st:
                cur = st.pop()
                grp.append(cur)
                for nb in adj[cur]:
                    if not vis[nb]:
                        vis[nb] = True
                        st.append(nb)
            groups.append(sorted(grp))

        fake_part = {"seq": seq, "n_cells": n_cells, "cell_groups": groups}
        decs_pred = decode_all_policies_from_pred_r(
            fake_part, terms_by_seq[seq], np.asarray(pred_r_by_seq[seq], dtype=np.float64)
        )
        decs_gt = decode_all_policies_from_pred_r(
            fake_part, terms_by_seq[seq], np.asarray(gt_r_by_seq[seq], dtype=np.float64)
        )
        for name in ("VIDEO", "GROUP", "SPLIT", "FLAT", "CUT"):
            got = decs_pred[name]["bits"]
            exp = [int(r[name]) for r in urows]
            assert got == exp, f"{seq} {name} recompute mismatch!"
        assert decs_gt["SPLIT"]["bits"] == [int(r["GT_SPLIT"]) for r in urows]
        assert decs_gt["CUT"]["bits"] == [int(r["GT_CUT"]) for r in urows]
        checked_seqs += 1
        checked_cells += n_cells

    return {"status": "PASS", "checked_sequences": checked_seqs, "checked_cells": checked_cells}


if __name__ == "__main__":
    import json
    from s45_common import REPORT

    print(json.dumps(verify_recompute_from_tables(REPORT), indent=2))
