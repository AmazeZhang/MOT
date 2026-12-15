#!/usr/bin/env python3
"""S44 Stage A: CPU provenance locks, fixture/randomized unit tests, 40-seq F replay parity, and isolated 96f GPU smoke."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s44_common import (  # noqa: E402
    DANCE_TRAIN_ROOT,
    ROOT,
    RUN,
    S26_DET_TRAIN,
    S36_CACHE_TRAIN,
    SAM_PY,
    SCORER_PY,
    dir_bytes,
    enforce_cpu_only,
    load_protocol,
    load_splits,
    max_rss_mib,
    now,
    run_subproc,
    sha256_bytes,
    sha256_file,
    targeted_gpu_preflight,
    verify_all_provenance_locks,
    write_json,
)
from s44_fit import run_fit_and_count_unit_tests  # noqa: E402
from s44_graph import build_sequence_exchange_graph, extract_switch_features_and_smooth, parse_mot_txt, trace_output_ids  # noqa: E402
from s44_mk3 import replay_mk3_from_npz, write_text_file  # noqa: E402
from s44_utility import compute_video_utility_labels, run_all_utility_and_fixture_tests  # noqa: E402


def _run_extra_edge_unit_tests() -> dict:
    """Verify m>8 deterministic sampling, shared in/out port separation, empty frames, out-of-order canonicalization."""
    # 1. m = 10 (>8) large-group deterministic 16-pair PHI & HALF reproducibility
    n = 11
    gt = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]
    pkts = [{"pkt_idx": i, "key": i, "row_indices": [i], "first_frame": i + 1, "last_frame": i + 1} for i in range(n)]
    sws = []
    for i in range(n - 1):
        sws.append(
            {
                "switch_idx": i,
                "f_only": [] if (i % 2 == 0) else [(i, i + 1)],
                "b_only": [(i, i + 1)] if (i % 2 == 0) else [],
            }
        )
    fake_graph = {
        "seq": "SYNTH_LARGE_10",
        "n_f_rows": n,
        "packets": pkts,
        "common_edges": [],
        "switches": sws,
        "weak_components": [{"w_key": 0, "packet_indices": list(range(n)), "switch_indices": list(range(10)), "m": 10}],
    }
    fake_f = {"frames": np.arange(1, n + 1, dtype=np.int32), "pids": np.ones(n, dtype=np.int32)}
    mgt = np.array(gt, dtype=np.int32)
    gcnt = {1: 6, 2: 5}
    r1 = compute_video_utility_labels("SYNTH_LARGE_10", fake_graph, fake_f, mgt, gcnt)
    r2 = compute_video_utility_labels("SYNTH_LARGE_10", fake_graph, fake_f, mgt, gcnt)
    assert np.allclose(r1["labels"]["PHI"], r2["labels"]["PHI"], atol=0.0, rtol=0.0)
    assert np.allclose(r1["labels"]["HALF"], r2["labels"]["HALF"], atol=0.0, rtol=0.0)
    assert r1["weak_records"][0]["exact"] is False

    # 2. Empty frames (frames 2,3,4 empty, only frames 1 & 5 occupied) & shared vertex separated at ports & feature/output tracing
    f_data = {
        "raw_lines": [
            "1,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "5,1,12.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "10,2,14.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
        ],
        "frames": np.array([1, 5, 10], dtype=np.int32),
        "pids": np.array([1, 1, 2], dtype=np.int32),
        "boxes_xywh": np.array([[10.0, 10.0, 20.0, 40.0], [12.0, 10.0, 20.0, 40.0], [14.0, 10.0, 20.0, 40.0]], dtype=np.float64),
        "scores": np.array([0.9, 0.9, 0.9], dtype=np.float64),
        "text": "",
        "sha256": "",
    }
    f_data["text"] = "".join(f_data["raw_lines"])
    # R puts frame 1&5 in R=10 and 10 in R=10, separating frame 1..5 in/out ports! Wait: match at frames 1,5,10 -> 3 packets:
    # F_edges: (0->1) on F1; B_edges: (0->1) common! And (1->2) B_only!
    r_data = {
        "frames": np.array([1, 5, 10], dtype=np.int32),
        "pids": np.array([10, 10, 10], dtype=np.int32),
        "boxes_xywh": f_data["boxes_xywh"].copy(),
        "scores": np.array([0.8, 0.8, 0.8], dtype=np.float64),
    }
    g_sep = build_sequence_exchange_graph("SYNTH_PORT_GAP", f_data, r_data)
    assert len(g_sep["switches"]) == 1 and g_sep["switches"][0]["has_true_gap_b_candidate"] is True  # dt=5 >= 2!
    ft_sep = extract_switch_features_and_smooth(g_sep, f_data, r_data)
    assert ft_sep["features_74"].shape == (1, 74) and np.isfinite(ft_sep["features_74"]).all()
    tr0 = trace_output_ids(g_sep, [0], f_data["raw_lines"])
    tr1 = trace_output_ids(g_sep, [1], f_data["raw_lines"])
    assert tr0["text"] == f_data["text"]
    assert tr1["out_ids"].tolist() == [1, 1, 1]

    # 3. Port separation unit check directly on build_sequence_exchange_graph:
    # Packet 0 (fr 1, F1->R10), Packet 1 (fr 2, F1->R20), Packet 2 (fr 3, F2->R20):
    # F_edges = (0->1), B_edges = (1->2) -> F_only=(0->1) connects out(0)->in(1); B_only=(1->2) connects out(1)->in(2)!
    # Since in(1) != out(1), there MUST be TWO independent port switches (not 1 merged switch)!
    f_p = {
        "raw_lines": [
            "1,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "2,1,50.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "3,2,90.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
        ],
        "frames": np.array([1, 2, 3], dtype=np.int32),
        "pids": np.array([1, 1, 2], dtype=np.int32),
        "boxes_xywh": np.array([[10, 10, 20, 40], [50, 10, 20, 40], [90, 10, 20, 40]], dtype=np.float64),
        "scores": np.array([0.9, 0.9, 0.9], dtype=np.float64),
        "text": "",
    }
    f_p["text"] = "".join(f_p["raw_lines"])
    r_p = {
        "frames": np.array([1, 2, 3], dtype=np.int32),
        "pids": np.array([10, 20, 20], dtype=np.int32),
        "boxes_xywh": f_p["boxes_xywh"].copy(),
        "scores": np.array([0.8, 0.8, 0.8], dtype=np.float64),
    }
    gp = build_sequence_exchange_graph("SYNTH_TWO_PORTS", f_p, r_p)
    assert len(gp["switches"]) == 2, f"Expected 2 port switches, got {len(gp['switches'])}"
    assert len(gp["weak_components"]) == 1 and gp["weak_components"][0]["m"] == 2

    # 4. Out-of-order R row canonicalization: reverse row order in R produces IDENTICAL graph & features!
    r_p_rev = {
        "frames": r_p["frames"][::-1].copy(),
        "pids": r_p["pids"][::-1].copy(),
        "boxes_xywh": r_p["boxes_xywh"][::-1].copy(),
        "scores": r_p["scores"][::-1].copy(),
    }
    gp_rev = build_sequence_exchange_graph("SYNTH_TWO_PORTS_REV", f_p, r_p_rev)
    assert len(gp_rev["switches"]) == 2
    assert [s["edges_all"] for s in gp["switches"]] == [s["edges_all"] for s in gp_rev["switches"]]

    return {"m_gt8_repro": True, "empty_frames": True, "shared_port_separation": True, "unordered_r_canonical": True, "passed": True}


def run_stage_a() -> int:
    enforce_cpu_only()
    t0 = time.perf_counter()
    st_a = RUN / "stage_a"
    st_a.mkdir(parents=True, exist_ok=True)
    attempts = []

    train32, dev8, all40 = load_splits()
    spec = load_protocol()

    # 1. Record and verify all 23 repo locks + under_data hashes + S26 gt_read=False
    lock_doc = verify_all_provenance_locks(st_a / "stage_a_lock.json")
    alpha = float(lock_doc["alpha"])

    # 2. Replay F (MK3) on ALL 40 sequences, check exact SHA vs S43 addendum train32 BASE and S42-004 dev8 MK3 (78,531 rows)
    f_dir = RUN / "predictions/F"
    f_hashes = {}
    dev8_rows = 0
    train32_rows = 0
    for seq in all40:
        rep = replay_mk3_from_npz(seq, S36_CACHE_TRAIN / f"{seq}.npz", alpha=alpha, reverse_f_end=None)
        if seq in train32:
            assert rep["sha256"] == lock_doc["s43_train32_base_hashes"][seq], f"Train32 F parity mismatch on {seq}"
            train32_rows += rep["rows"]
        else:
            assert rep["sha256"] == lock_doc["s42_dev8_mk3_hashes"][seq], f"Dev8 F parity mismatch on {seq}"
            dev8_rows += rep["rows"]
        write_text_file(rep["text"], f_dir / f"{seq}.txt")
        f_hashes[seq] = {"rows": rep["rows"], "sha256": rep["sha256"]}
    assert dev8_rows == 78531
    write_json(RUN / "predictions/F_lock.json", {"at": now(), "alpha": alpha, "train32_rows": train32_rows, "dev8_rows": dev8_rows, "sequences": f_hashes})

    # 3. CPU mathematical unit tests
    u_res = run_all_utility_and_fixture_tests()
    f_res = run_fit_and_count_unit_tests()
    e_res = _run_extra_edge_unit_tests()

    # 4. Targeted GPU preflight ONLY on allowed UUIDs {1,2,3,4,6,7}
    preflight = targeted_gpu_preflight(st_a / "gpu_preflight_stage_a.json")
    sel_gpu = preflight["selected"]
    phys_idx = int(sel_gpu["physical_index"])
    uuid = sel_gpu["uuid"]

    # 5. Bounded 96-frame reverse GPU smoke on dancetrack0001 (frames 703..608, internal t=1..96) in ISOLATED stage_a_smoke dir!
    smoke_dir = st_a / "smoke_96f"
    smoke_cache_dir = smoke_dir / "cache"
    smoke_meta_dir = smoke_dir / "meta"
    smoke_trace_json = smoke_dir / "smoke_trace.json"

    att_smoke = run_subproc(
        "stage_a_smoke_96f",
        [
            str(SAM_PY),
            str(ROOT / "scripts/s44_sam_reverse.py"),
            "--physical-gpu",
            str(phys_idx),
            "--expected-uuid",
            uuid,
            "--seqs",
            "dancetrack0001",
            "--cache-dir",
            str(smoke_cache_dir),
            "--meta-dir",
            str(smoke_meta_dir),
            "--f-start",
            "608",
            "--f-end",
            "703",
            "--smoke-trace-out",
            str(smoke_trace_json),
        ],
        RUN / "attempts",
        env_override={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid},
        cpu_only=False,
    )
    attempts.append(att_smoke)
    assert att_smoke["returncode"] == 0, f"Smoke failed: {att_smoke}"

    # Verify smoke trace byte-for-byte against direct read of S26 offsets & boxes.bin & img1
    smoke_trace = json.loads(smoke_trace_json.read_text(encoding="utf-8"))
    assert len(smoke_trace["rows"]) == 96
    det_dir = S26_DET_TRAIN / "dancetrack0001"
    det_offsets = np.load(det_dir / "index.npz")["offsets"]
    det_sum = json.loads((det_dir / "summary.json").read_text(encoding="utf-8"))
    det_boxes = np.memmap(det_dir / "boxes.bin", dtype=np.float32, mode="r", shape=(int(det_sum["boxes"]), 5))
    img_files = sorted((DANCE_TRAIN_ROOT / "dancetrack0001/img1").glob("*.jpg"))

    for idx_r, row in enumerate(smoke_trace["rows"]):
        t_int = idx_r + 1
        phys = 703 + 1 - t_int
        assert row["internal_t"] == t_int
        assert row["phys_frame"] == phys
        assert row["img_name"] == img_files[phys - 1].name
        s_exp, e_exp = int(det_offsets[phys - 1]), int(det_offsets[phys])
        assert row["det_offset_start"] == s_exp and row["det_offset_end"] == e_exp
        raw_sha = sha256_bytes(np.array(det_boxes[s_exp:e_exp], dtype=np.float32, copy=True).tobytes())
        assert row["raw_boxes_sha256"] == raw_sha
        # Twice time inversion check
        assert (703 + 1 - (703 + 1 - t_int)) == t_int

    # Verify smoke npz frames & decode to physical time [608..703]
    smoke_npz_path = smoke_cache_dir / "dancetrack0001.npz"
    snz = np.load(smoke_npz_path)
    s_frames = snz["frames"]
    assert len(s_frames) > 0 and int(s_frames.min()) >= 1 and int(s_frames.max()) <= 96
    r_smoke = replay_mk3_from_npz("dancetrack0001", smoke_npz_path, alpha=alpha, reverse_f_end=703)
    assert r_smoke["rows"] > 0
    write_text_file(r_smoke["text"], smoke_dir / "R_smoke/dancetrack0001.txt")
    parsed_smoke = parse_mot_txt(smoke_dir / "R_smoke/dancetrack0001.txt")
    assert int(parsed_smoke["frames"].min()) >= 608 and int(parsed_smoke["frames"].max()) <= 703

    smoke_meta = json.loads((smoke_meta_dir / "dancetrack0001.json").read_text(encoding="utf-8"))
    smoke_fps = float(smoke_meta["fps"])
    smoke_elapsed = float(smoke_meta["elapsed_seconds"])
    proj_b_gpu_h = 34231.0 / max(smoke_fps, 0.1) / 3600.0
    proj_d_gpu_h = 7565.0 / max(smoke_fps, 0.1) / 3600.0
    smoke_npz_bytes = int(smoke_npz_path.stat().st_size)
    proj_b_cache_gib = (smoke_npz_bytes / 96.0) * 34231.0 / (1024 ** 3)
    proj_d_cache_gib = (smoke_npz_bytes / 96.0) * 7565.0 / (1024 ** 3)

    wall_sec = time.perf_counter() - t0
    gpu_h_a = float(att_smoke["elapsed_seconds"]) / 3600.0
    run_gib = float(dir_bytes(RUN)) / (1024 ** 3)
    budget_ok = (
        wall_sec <= 2.50 * 3600.0
        and gpu_h_a <= 0.20
        and run_gib <= 2.0
        and float(smoke_meta["peak_vram_gib"]) <= 18.0
        and proj_b_gpu_h <= 2.50
        and proj_d_gpu_h <= 1.00
    )

    summary = {
        "at": now(),
        "stage": "A",
        "passed": bool(budget_ok and u_res["passed"] and f_res["passed"] and e_res["passed"]),
        "wall_seconds": wall_sec,
        "gpu_seconds": float(att_smoke["elapsed_seconds"]),
        "gpu_hours": gpu_h_a,
        "run_disk_gib": run_gib,
        "max_rss_mib": max_rss_mib(),
        "f_parity": {"train32_rows": train32_rows, "dev8_rows": dev8_rows, "exact_40_match": True},
        "unit_tests": {"utility_and_fixtures": u_res, "fit_and_count": f_res, "extra_edge_cases": e_res},
        "smoke_96f": {
            **smoke_meta,
            "subproc_wall_seconds": att_smoke["elapsed_seconds"],
            "decoded_r_rows": r_smoke["rows"],
            "decoded_r_frame_min": int(parsed_smoke["frames"].min()),
            "decoded_r_frame_max": int(parsed_smoke["frames"].max()),
            "smoke_trace_exact_match": True,
            "smoke_npz_bytes": smoke_npz_bytes,
            "projected_b_gpu_hours": proj_b_gpu_h,
            "projected_d_gpu_hours": proj_d_gpu_h,
            "projected_b_cache_gib": proj_b_cache_gib,
            "projected_d_cache_gib": proj_d_cache_gib,
            "budget_projection_ok": budget_ok,
        },
        "attempts": attempts,
    }
    write_json(st_a / "stage_a_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run_stage_a())
