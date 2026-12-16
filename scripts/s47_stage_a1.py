#!/usr/bin/env python3
"""S47 Stage A1 (verified physical GPU 1 ONLY): S0/multi-anchor FP32+BF16 parity, edge checks, 0020 smoke & projection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47_common import (
    ROOT,
    RUN,
    SAM_PY,
    dir_size_bytes,
    enforce_cpu_only,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    sha256_file,
    targeted_gpu_preflight,
    write_json,
)


def _worker_main(expected_uuid: str, expected_phys: int) -> int:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = expected_uuid
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    import torch

    from s47_parity import (
        run_a1_edge_tests,
        run_a1_smoke_and_projection,
        run_multi_anchor_parity,
        run_s0_parity_suite,
    )

    t0 = time.perf_counter()
    started_at = now()
    assert expected_phys == 1, f"A1 requires physical GPU 1 ONLY, got {expected_phys}"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    obs_raw = str(props.uuid)
    obs_uuid = f"GPU-{obs_raw}" if not obs_raw.startswith("GPU-") else obs_raw
    assert obs_uuid.lower() == expected_uuid.lower(), f"UUID mismatch: {obs_uuid} vs {expected_uuid}"

    device = torch.device("cuda:0")
    st_a0 = RUN / "stage_a0"
    st_a1 = RUN / "stage_a1"
    st_a1.mkdir(parents=True, exist_ok=True)

    hist_doc = read_json(st_a0 / "historical_24_hashes.json")
    hist_0020 = [r for r in hist_doc["sequences"] if r["seq"] == "dancetrack0020"][0]
    hist_0020_map = {
        "RAW": hist_0020["raw_sha256"],
        "MIX": hist_0020["mix_sha256"],
        "DET": hist_0020["det_sha256"],
    }

    s0_parity = run_s0_parity_suite(device)
    assert s0_parity["passed"], f"S0 parity failed: {s0_parity}"

    fp32_parity = run_multi_anchor_parity(device, precision="fp32")
    assert fp32_parity["passed"], f"FP32 multi-anchor parity failed: {fp32_parity['max_diffs']}"

    bf16_parity = run_multi_anchor_parity(device, precision="bf16")
    edge_tests = run_a1_edge_tests()
    assert edge_tests["passed"]

    smoke_proj = run_a1_smoke_and_projection(device, hist_0020_map)
    proj = smoke_proj["projection"]
    passed_all = (
        s0_parity["passed"]
        and fp32_parity["passed"]
        and edge_tests["passed"]
        and proj["within_b_gpu_cap_5_40"]
        and proj["within_b_disk_cap_18_0"]
        and proj["within_vram_cap_18_0"]
    )

    wall_s = time.perf_counter() - t0
    gpu_h = wall_s / 3600.0
    disk_gib = dir_size_bytes(st_a1) / (1024 ** 3)
    if gpu_h > 0.60 or disk_gib > 2.0:
        passed_all = False

    write_json(st_a1 / "parity_fp32_bf16.json", {"s0_parity": s0_parity, "fp32": fp32_parity, "bf16": bf16_parity, "edge_tests": edge_tests})
    write_json(st_a1 / "smoke_and_projection.json", smoke_proj)

    summary = {
        "at": now(),
        "started_at": started_at,
        "stage": "A1",
        "decision": "PASS_TO_B" if passed_all else "STOP_STAGE_A1",
        "passed": passed_all,
        "gt_read": False,
        "physical_gpu": 1,
        "gpu_name": str(props.name),
        "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "logical_cuda0_uuid": obs_uuid,
        "wall_seconds": round(wall_s, 4),
        "gpu_hours": round(gpu_h, 6),
        "new_disk_gib": round(disk_gib, 6),
        "max_rss_mib": round(max_rss_mib(), 2),
        "s0_parity_passed": s0_parity["passed"],
        "fp32_max_diffs": fp32_parity["max_diffs"],
        "bf16_max_diffs": bf16_parity["max_diffs"],
        "smoke": {
            arm: {
                "wall_seconds": smoke_proj["smoke"][arm]["full_wall_seconds"],
                "fps": smoke_proj["smoke"][arm]["full_res"]["fps"],
                "peak_vram_gib": smoke_proj["smoke"][arm]["full_res"]["peak_vram_gib"],
                "full_bytes": smoke_proj["smoke"][arm]["full_bytes"],
                "prefix_exact_match": smoke_proj["smoke"][arm]["prefix_exact_match"],
                "acm_extra_reads": smoke_proj["smoke"][arm]["full_res"]["counters"]["acm_extra_reads"],
            }
            for arm in ("S0", "S7")
        },
        "projection": proj,
    }
    write_json(st_a1 / "stage_a1_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stage", "decision", "wall_seconds", "gpu_hours", "fp32_max_diffs", "smoke", "projection")}, indent=2))
    return 0 if passed_all else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--expected-uuid", default="")
    ap.add_argument("--expected-phys", type=int, default=-1)
    args = ap.parse_args()

    if args.worker:
        return _worker_main(args.expected_uuid, args.expected_phys)

    enforce_cpu_only()
    st_a0 = RUN / "stage_a0"
    st_a1 = RUN / "stage_a1"
    st_a1.mkdir(parents=True, exist_ok=True)
    sum_a0 = read_json(st_a0 / "stage_a0_summary.json")
    assert sum_a0["decision"] == "PASS_TO_A1"

    hw = targeted_gpu_preflight(st_a1 / "hardware_preflight.json")
    g1 = hw["probed_by_uuid"]["1"]
    if not g1["idle_eligible"]:
        raise RuntimeError(f"A1 requires physical GPU 1 idle (no substitution): {g1}")

    env_gpu = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": g1["uuid"],
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONNOUSERSITE": "1",
    }
    att_id = "stage_a1_parity_smoke"
    supersedes_id = ""
    if (RUN / "attempts" / f"{att_id}.log").exists():
        supersedes_id = att_id
        idx_r = 1
        while (RUN / "attempts" / f"stage_a1_parity_smoke_r{idx_r}.log").exists():
            idx_r += 1
        att_id = f"stage_a1_parity_smoke_r{idx_r}"
    att = run_subproc(
        att_id,
        [
            str(SAM_PY),
            str(ROOT / "scripts/s47_stage_a1.py"),
            "--worker",
            "--expected-uuid",
            g1["uuid"],
            "--expected-phys",
            "1",
        ],
        RUN / "attempts",
        extra_env=env_gpu,
    )
    att["supersedes"] = supersedes_id
    write_json(st_a1 / "attempt_stage_a1.json", att)
    if att["exit_code"] != 0:
        raise RuntimeError(f"Stage A1 failed (exit={att['exit_code']}): see {att['log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
