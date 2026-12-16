#!/usr/bin/env python3
"""S45 Stage A (CPU-only): provenance locks, fixture+300+edge unit tests, and blind train32 partition+features lock."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONNOUSERSITE"] = "1"

import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s44_graph import parse_mot_txt  # noqa: E402
from s45_common import (  # noqa: E402
    ROOT,
    RUN,
    S44_F_DIR,
    S44_R_DIR,
    dir_bytes,
    enforce_cpu_only,
    load_splits,
    max_rss_mib,
    now,
    sha256_file,
    verify_all_s45_locks,
    write_json,
)
from s45_cut import run_cut_and_fixture_unit_tests, solve_cut_exact  # noqa: E402
from s45_features import extract_pair_features_and_terms  # noqa: E402
from s45_fit import fit_s45_quadratic_ridge  # noqa: E402
from s45_partition import build_s45_partition, render_anchor_only_output, render_partition_output  # noqa: E402


def _run_extra_s45_unit_tests() -> dict:
    """Verify empty side, unanchored tracks, same-frame conflict, equidistant tie, duplicate terms, GT & fold isolation."""
    # 1. Empty side + unanchored track + equidistant tie + duplicate-subset rewards from two parents
    # F track 1 at frames [1, 3, 5] anchored at fr=1->R10 and fr=5->R20 (eq tie fr=3 -> earlier cell (1,10)!),
    # F track 2 at frame [2] unanchored (goes to extra cell!), zero unanchored R tracks (empty R side in extra cell!).
    f_syn = {
        "raw_lines": [
            "1,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "2,2,100.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "3,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "5,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
        ],
        "frames": np.array([1, 2, 3, 5], dtype=np.int32),
        "pids": np.array([1, 2, 1, 1], dtype=np.int32),
        "boxes_xywh": np.array([[10, 10, 20, 40], [100, 10, 20, 40], [10, 10, 20, 40], [10, 10, 20, 40]], dtype=np.float64),
        "scores": np.array([0.9, 0.9, 0.9, 0.9], dtype=np.float64),
        "text": "",
        "sha256": "syn_f",
    }
    f_syn["text"] = "".join(f_syn["raw_lines"])
    r_syn = {
        "raw_lines": [
            "1,10,10.00,10.00,20.00,40.00,0.8000,-1,-1,-1\n",
            "5,20,10.00,10.00,20.00,40.00,0.8000,-1,-1,-1\n",
        ],
        "frames": np.array([1, 5], dtype=np.int32),
        "pids": np.array([10, 20], dtype=np.int32),
        "boxes_xywh": np.array([[10, 10, 20, 40], [10, 10, 20, 40]], dtype=np.float64),
        "scores": np.array([0.8, 0.8], dtype=np.float64),
        "text": "",
        "sha256": "syn_r",
    }
    r_syn["text"] = "".join(r_syn["raw_lines"])

    pt = build_s45_partition("SYN_PART", f_syn, r_syn, seq_len=5)
    assert pt["n_anchored_cells"] == 2 and pt["has_extra_cell"] is True and pt["n_cells"] == 3
    # Cell 0=(1,10), Cell 1=(1,20), Cell 2=extra; row at fr=3 (idx 2) tied dt=2 -> earlier anchor fr=1 (cell 0)
    assert pt["cells"][0]["f_blocks"][0]["row_indices"] == [0, 2]
    assert len(pt["cells"][2]["f_blocks"]) == 1 and len(pt["cells"][2]["r_blocks"]) == 0  # empty R in extra!

    # Uniform rendering byte parity
    out_f = render_partition_output(pt, f_syn, r_syn, [0, 0, 0])
    out_r = render_partition_output(pt, f_syn, r_syn, [1, 1, 1])
    assert out_f["text"] == f_syn["text"] and out_r["text"] == r_syn["text"]
    # Anchor-only uniform R still uses r_offset even when uniform!
    anch_r = render_anchor_only_output(pt, f_syn, r_syn, [1, 1, 1])
    assert anch_r["rows"] == 2 and ",13," in anch_r["text"] and ",23," in anch_r["text"]

    # Features finite even on empty R in extra cell
    ft = extract_pair_features_and_terms(pt, f_syn, r_syn)
    assert ft["features_23"].shape[1] == 23 and np.isfinite(ft["features_23"]).all()

    # Duplicate subset reward terms from distinct parent tracks accumulate strictly additively in CUT
    dup_cut = solve_cut_exact(2, [("R", (0,), 4), ("R", (0,), 4), ("F", (0,), 7)])
    assert dup_cut["bits"] == [1, 0] and dup_cut["activated_ticks"] == 8

    # GT isolation & fold standardization isolation check in fit_s45_quadratic_ridge
    rng = np.random.default_rng(73)
    seqs = [f"s{i}" for i in range(8)]
    feats = {s: rng.normal(size=(6, 23)) for s in seqs}
    terms = {
        s: [
            {"side": "F" if k < 3 else "R", "mass": 1.0} for k in range(6)
        ]
        for s in seqs
    }
    ya = {s: rng.uniform(0, 1, size=(6,)) for s in seqs}
    yb = {s: (ya[s].copy() if s != "s0" else np.ones(6)) for s in seqs}
    fit_seqs = [s for i, s in enumerate(seqs) if i % 4 != 0]
    ma = fit_s45_quadratic_ridge(feats, terms, ya, fit_seqs)
    mb = fit_s45_quadratic_ridge(feats, terms, yb, fit_seqs)
    assert np.allclose(ma["beta"], mb["beta"], atol=0.0, rtol=0.0)
    assert ma["scaler_sha256"] == mb["scaler_sha256"]

    # Verify empty-side error check raises INCONCLUSIVE
    bad_terms = dict(terms)
    bad_terms["s1"] = [{"side": "F", "mass": 1.0} for _ in range(6)]
    try:
        fit_s45_quadratic_ridge(feats, bad_terms, ya, fit_seqs)
        raise AssertionError("Expected empty side RuntimeError")
    except RuntimeError as e:
        assert "INCONCLUSIVE" in str(e)

    return {
        "empty_side_fail_guard": True,
        "extra_cell_empty_r": True,
        "equidistant_earlier_tie": True,
        "duplicate_term_additivity": True,
        "uniform_byte_and_anchor_offset": True,
        "fold_gt_and_scaler_isolation": True,
        "passed": True,
    }


def run_stage_a() -> int:
    enforce_cpu_only()
    t0 = time.perf_counter()
    st_a = RUN / "stage_a"
    st_a.mkdir(parents=True, exist_ok=True)

    train32, _dev8, _all40 = load_splits()
    lock_doc = verify_all_s45_locks(st_a / "stage_a_lock.json")
    seq_lens = lock_doc["seq_lens"]

    # Unit tests (no GT read)
    u_cut = run_cut_and_fixture_unit_tests()
    u_extra = _run_extra_s45_unit_tests()

    # Build train32 blind partitions, pair features & verify F/R byte parity BEFORE ANY GT read!
    parts_by_seq: dict[str, dict] = {}
    terms_by_seq: dict[str, list[dict]] = {}
    feats_by_seq: dict[str, np.ndarray] = {}
    seq_stats: list[dict] = []

    for seq in train32:
        fd = parse_mot_txt(S44_F_DIR / f"{seq}.txt")
        rd = parse_mot_txt(S44_R_DIR / f"{seq}.txt")
        pt = build_s45_partition(seq, fd, rd, seq_lens[seq])
        ft = extract_pair_features_and_terms(pt, fd, rd)

        # Verify exact all-zero == F bytes and all-one == R bytes & anchor F/R non-ID identical
        r_zero = render_partition_output(pt, fd, rd, [0] * pt["n_cells"])
        r_one = render_partition_output(pt, fd, rd, [1] * pt["n_cells"])
        assert r_zero["sha256"] == fd["sha256"], f"{seq} zero render != F bytes"
        assert r_one["sha256"] == rd["sha256"], f"{seq} one render != R bytes"
        af = render_anchor_only_output(pt, fd, rd, [0] * pt["n_cells"])
        ar = render_anchor_only_output(pt, fd, rd, [1] * pt["n_cells"])
        assert af["rows"] == ar["rows"] == pt["n_anchors"]

        f_terms = sum(1 for t in ft["terms"] if t["side"] == "F")
        r_terms = sum(1 for t in ft["terms"] if t["side"] == "R")
        assert f_terms > 0 and r_terms > 0, f"{seq}: empty side terms ({f_terms}, {r_terms})"

        parts_by_seq[seq] = pt
        terms_by_seq[seq] = ft["terms"]
        feats_by_seq[seq] = ft["features_23"]

        seq_stats.append(
            {
                "seq": seq,
                "frames": pt["seq_len"],
                "n_f_rows": pt["n_f_rows"],
                "n_r_rows": pt["n_r_rows"],
                "n_anchors": pt["n_anchors"],
                "n_unmatched_f": len(pt["unmatched_f_rows"]),
                "n_unmatched_r": len(pt["unmatched_r_rows"]),
                "n_anchored_cells": pt["n_anchored_cells"],
                "has_extra_cell": pt["has_extra_cell"],
                "n_cells": pt["n_cells"],
                "n_groups": len(pt["cell_groups"]),
                "f_terms": f_terms,
                "r_terms": r_terms,
                "total_terms": len(ft["terms"]),
            }
        )

    bundle_path = st_a / "train32_blind_bundle.pkl"
    tmp_p = bundle_path.with_suffix(".tmp.pkl")
    with tmp_p.open("wb") as f:
        pickle.dump(
            {
                "parts_by_seq": parts_by_seq,
                "terms_by_seq": terms_by_seq,
                "feats_by_seq": feats_by_seq,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp_p.replace(bundle_path)

    wall_sec = time.perf_counter() - t0
    run_gib = float(dir_bytes(RUN)) / (1024 ** 3)
    budget_ok = wall_sec <= 2.0 * 3600.0 and run_gib <= 2.0
    passed = bool(u_cut["passed"] and u_extra["passed"] and budget_ok)

    summary = {
        "at": now(),
        "stage": "A",
        "decision": "PASS_TO_B" if passed else "FAIL_STOP_A",
        "passed": passed,
        "gt_read": False,
        "gpu_probed": False,
        "gpu_hours": 0.0,
        "wall_seconds": wall_sec,
        "run_disk_gib": run_gib,
        "max_rss_mib": max_rss_mib(),
        "unit_tests": {"cut_and_fixtures": u_cut, "extra_edge_cases": u_extra},
        "train32_totals": {
            "f_rows": sum(r["n_f_rows"] for r in seq_stats),
            "r_rows": sum(r["n_r_rows"] for r in seq_stats),
            "anchors": sum(r["n_anchors"] for r in seq_stats),
            "cells": sum(r["n_cells"] for r in seq_stats),
            "anchored_cells": sum(r["n_anchored_cells"] for r in seq_stats),
            "total_terms": sum(r["total_terms"] for r in seq_stats),
        },
        "blind_bundle_sha256": sha256_file(bundle_path),
        "per_sequence_stats": seq_stats,
    }
    write_json(st_a / "stage_a_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_sequence_stats"}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(run_stage_a())
