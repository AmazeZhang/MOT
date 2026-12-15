#!/usr/bin/env python3
"""S44 Stage B: GPU full reverse train32, CPU MK3 decode, blind F/B graph + 74-dim features lock, and Stage B gate."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s44_common import (  # noqa: E402
    ROOT,
    RUN,
    SAM_PY,
    dir_bytes,
    enforce_cpu_only,
    load_splits,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    sha256_file,
    targeted_gpu_preflight,
    write_json,
)
from s44_graph import build_sequence_exchange_graph, extract_switch_features_and_smooth, parse_mot_txt, trace_output_ids  # noqa: E402
from s44_mk3 import replay_mk3_from_npz, write_text_file  # noqa: E402


def run_stage_b() -> int:
    enforce_cpu_only()
    t0 = time.perf_counter()
    st_a = read_json(RUN / "stage_a/stage_a_summary.json")
    assert st_a["passed"], "Cannot run Stage B: Stage A did not pass"
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    alpha = float(lock_a["alpha"])
    seq_lens = {k: int(v["seq_len"]) for k, v in lock_a["sequences_40"].items()}

    st_b = RUN / "stage_b"
    st_b.mkdir(parents=True, exist_ok=True)
    disk_before = dir_bytes(RUN)

    train32, _dev8, _all40 = load_splits()
    preflight = targeted_gpu_preflight(st_b / "gpu_preflight_stage_b.json")
    sel = preflight["selected"]
    phys_idx = int(sel["physical_index"])
    uuid = sel["uuid"]

    rev_cache_dir = st_b / "reverse_cache"
    rev_meta_dir = st_b / "reverse_meta"
    att_rev = run_subproc(
        "stage_b_reverse_train32",
        [
            str(SAM_PY),
            str(ROOT / "scripts/s44_sam_reverse.py"),
            "--physical-gpu",
            str(phys_idx),
            "--expected-uuid",
            uuid,
            "--seqs",
            ",".join(train32),
            "--cache-dir",
            str(rev_cache_dir),
            "--meta-dir",
            str(rev_meta_dir),
            "--skip-existing",
        ],
        RUN / "attempts",
        env_override={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid},
        cpu_only=False,
    )
    assert att_rev["returncode"] == 0, f"Stage B reverse SAM failed: {att_rev}"

    # Decode R (MK3 in internal time -> physical frame) and lock blind graphs + 74-dim features + F/R/B/JOIN/SMOOTH
    r_dir = RUN / "predictions/R"
    f_dir = RUN / "predictions/F"
    graphs_by_seq: dict[str, dict] = {}
    feats_by_seq: dict[str, np.ndarray] = {}
    smooth_by_seq: dict[str, np.ndarray] = {}
    per_seq_stats: list[dict] = []
    max_weak_m = 0
    total_switches = 0
    total_gap_candidates = 0

    for seq in train32:
        slen = seq_lens[seq]
        t_dec0 = time.perf_counter()
        rep_r = replay_mk3_from_npz(seq, rev_cache_dir / f"{seq}.npz", alpha=alpha, reverse_f_end=slen)
        r_sha = write_text_file(rep_r["text"], r_dir / f"{seq}.txt")
        f_data = parse_mot_txt(f_dir / f"{seq}.txt")
        r_data = parse_mot_txt(r_dir / f"{seq}.txt")

        gr = build_sequence_exchange_graph(seq, f_data, r_data)
        fs = extract_switch_features_and_smooth(gr, f_data, r_data)

        # Verify bit=0 equals F bytes & bit=1 succeeds cleanly
        tr_zero = trace_output_ids(gr, [0] * len(gr["switches"]), f_data["raw_lines"])
        assert tr_zero["text"] == f_data["text"], f"{seq}: all-zero output != F bytes"
        tr_one = trace_output_ids(gr, [1] * len(gr["switches"]), f_data["raw_lines"])

        meta_seq = read_json(rev_meta_dir / f"{seq}.json")
        n_sw = len(gr["switches"])
        total_switches += n_sw
        max_m_seq = max((int(w["m"]) for w in gr["weak_components"]), default=0)
        max_weak_m = max(max_weak_m, max_m_seq)
        gap_cands = sum(1 for sw in gr["switches"] if sw["has_true_gap_b_candidate"])
        total_gap_candidates += gap_cands

        graphs_by_seq[seq] = gr
        feats_by_seq[seq] = fs["features_74"]
        smooth_by_seq[seq] = fs["smooth_margins"]

        per_seq_stats.append(
            {
                "seq": seq,
                "frames": slen,
                "f_rows": gr["n_f_rows"],
                "r_rows": gr["n_r_rows"],
                "anchors": gr["anchors"],
                "unmatched_f": gr["unmatched_f"],
                "unmatched_r": gr["unmatched_r"],
                "packets": len(gr["packets"]),
                "private_packets": gr["private_packets"],
                "anchored_packets": gr["anchored_packets"],
                "f_edges": len(gr["f_edges"]),
                "b_edges": len(gr["b_edges"]),
                "dropped_overlap_b_edges": gr["dropped_overlap_b_edges"],
                "common_edges": len(gr["common_edges"]),
                "switches": n_sw,
                "open_port_components": gr["open_port_components"],
                "cycle_port_components": gr["cycle_port_components"],
                "weak_components_gt0": len(gr["weak_components"]),
                "max_weak_m": max_m_seq,
                "true_gap_b_candidates": gap_cands,
                "f_sha256": f_data["sha256"],
                "r_sha256": r_sha,
                "b_sha256": tr_one["sha256"],
                "gpu_elapsed_seconds": meta_seq["elapsed_seconds"],
                "gpu_fps": meta_seq["fps"],
                "peak_vram_gib": meta_seq["peak_vram_gib"],
                "cpu_graph_feat_seconds": time.perf_counter() - t_dec0,
            }
        )

    bundle_path = st_b / "train32_blind_bundle.pkl"
    tmp_pkl = bundle_path.with_suffix(".tmp.pkl")
    with tmp_pkl.open("wb") as f:
        pickle.dump(
            {
                "graphs_by_seq": graphs_by_seq,
                "features_by_seq": feats_by_seq,
                "smooth_by_seq": smooth_by_seq,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp_pkl.replace(bundle_path)

    # Verify 4-fold nonempty training data check + Stage B gate
    fold_train_counts = []
    for fold in range(4):
        fit_seqs = [s for i, s in enumerate(train32) if i % 4 != fold]
        n_fit_sw = sum(len(graphs_by_seq[s]["switches"]) for s in fit_seqs)
        n_fit_vid = sum(1 for s in fit_seqs if len(graphs_by_seq[s]["switches"]) > 0)
        fold_train_counts.append({"fold": fold, "fit_switches": n_fit_sw, "nonempty_fit_videos": n_fit_vid})

    all_32_complete = len(per_seq_stats) == 32
    every_fold_has_data = all(fc["fit_switches"] > 0 and fc["nonempty_fit_videos"] > 0 for fc in fold_train_counts)
    has_weak_ge3 = max_weak_m >= 3

    wall_sec = time.perf_counter() - t0
    gpu_h = float(att_rev["elapsed_seconds"]) / 3600.0
    new_gib = float(dir_bytes(RUN) - disk_before) / (1024 ** 3)
    budget_ok = wall_sec <= 2.75 * 3600.0 and gpu_h <= 2.50 and new_gib <= 5.0
    gate_pass = bool(all_32_complete and every_fold_has_data and has_weak_ge3 and budget_ok)

    summary = {
        "at": now(),
        "stage": "B",
        "decision": "PASS_TO_C" if gate_pass else "STOP_NO_SUPPORT",
        "passed": gate_pass,
        "gt_read": False,
        "wall_seconds": wall_sec,
        "gpu_seconds": float(att_rev["elapsed_seconds"]),
        "gpu_hours": gpu_h,
        "new_disk_gib": new_gib,
        "max_rss_mib": max_rss_mib(),
        "total_switches_train32": total_switches,
        "total_gap_candidates_train32": total_gap_candidates,
        "max_weak_m_train32": max_weak_m,
        "fold_train_counts": fold_train_counts,
        "blind_bundle_sha256": sha256_file(bundle_path),
        "gate_checks": {
            "all_32_complete": all_32_complete,
            "every_fold_has_data": every_fold_has_data,
            "has_weak_ge3": has_weak_ge3,
            "budget_ok": budget_ok,
        },
        "per_sequence": per_seq_stats,
        "gpu_attempt": att_rev,
    }
    write_json(st_b / "stage_b_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_sequence", "gpu_attempt")}, indent=2))
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(run_stage_b())
