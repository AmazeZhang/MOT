#!/usr/bin/env python3
"""S47 v1.1 Stage A1 (verified physical GPU 1 ONLY): immediate atomic substep parity, edge checks, 0020 smokes & unrounded projection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47r_common import (
    ROOT,
    RUN,
    SAM_PY,
    dir_size_bytes,
    enforce_cpu_only,
    max_rss_mib,
    now,
    read_json,
    run_subproc,
    targeted_gpu_preflight,
    write_csv,
    write_json,
)


def _worker_main(expected_uuid: str, expected_phys: int) -> int:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = expected_uuid
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    import torch

    from s47r_parity import (
        run_a1_edge_tests,
        run_a1_smoke_and_projection,
        run_multi_anchor_parity,
        run_s0_parity_suite,
    )

    t0 = time.perf_counter()
    started_at = now()
    st_a0 = RUN / "stage_a0"
    st_a1 = RUN / "stage_a1"
    st_a1.mkdir(parents=True, exist_ok=True)

    completed_substeps: list[str] = []
    props = None
    obs_uuid = ""
    try:
        assert expected_phys == 1, f"A1 requires physical GPU 1 ONLY, got {expected_phys}"
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        props = torch.cuda.get_device_properties(0)
        obs_raw = str(props.uuid)
        obs_uuid = f"GPU-{obs_raw}" if not obs_raw.startswith("GPU-") else obs_raw
        assert obs_uuid.lower() == expected_uuid.lower(), f"UUID mismatch: {obs_uuid} vs {expected_uuid}"

        device = torch.device("cuda:0")
        hist_doc = read_json(st_a0 / "historical_24_hashes.json")
        hist_0020 = [r for r in hist_doc["sequences"] if r["seq"] == "dancetrack0020"][0]
        hist_0020_map = {
            "RAW": hist_0020["raw_sha256"],
            "MIX": hist_0020["mix_sha256"],
            "DET": hist_0020["det_sha256"],
        }

        # 1. S36 297-step parity
        t_s1 = time.perf_counter()
        s0_parity = run_s0_parity_suite(device)
        s0_parity["elapsed_seconds"] = time.perf_counter() - t_s1
        write_json(st_a1 / "substep_01_s36_297.json", s0_parity)
        completed_substeps.append("s36_297")
        assert s0_parity["passed"], f"S0 297-step parity failed: {s0_parity}"

        # 2. FP32 24 paired comparisons (< 1e-4 mandatory)
        t_s2 = time.perf_counter()
        fp32_parity = run_multi_anchor_parity(device, precision="fp32")
        fp32_parity["elapsed_seconds"] = time.perf_counter() - t_s2
        write_json(st_a1 / "substep_02_fp32_24.json", fp32_parity)
        completed_substeps.append("fp32_24")

        # 3. BF16 24 paired comparisons (production check + delta telemetry)
        t_s3 = time.perf_counter()
        bf16_parity = run_multi_anchor_parity(device, precision="bf16")
        bf16_parity["elapsed_seconds"] = time.perf_counter() - t_s3
        write_json(st_a1 / "substep_03_bf16_24.json", bf16_parity)
        completed_substeps.append("bf16_24")

        # Export combined 48-row parity.csv BEFORE gating
        par_rows = []
        for prec_lbl, par_obj in (("fp32", fp32_parity), ("bf16", bf16_parity)):
            for c in par_obj["cases"]:
                par_rows.append({
                    "precision": prec_lbl,
                    "K": c["K"],
                    "fifo_regime": c["fifo_regime"],
                    "tid": c["tid"],
                    "cur_t": c["cur_t"],
                    "cond_frames": ";".join(map(str, c["cond_frames"])),
                    "cond_ages": ";".join(map(str, c["cond_ages"])),
                    "fifo_frames_passed": ";".join(map(str, c["fifo_frames_passed"])),
                    "recent_spatial_count": c["recent_spatial_count"],
                    "recent_ptr_count": c["recent_ptr_count"],
                    "num_obj_ptr_tokens": c["num_obj_ptr_tokens"],
                    "memory_tokens_total": c["memory_tokens_total"],
                    "all_finite": c["all_finite"],
                    **{f"diff_{k}": v for k, v in c["max_diffs"].items()},
                })
        write_csv(st_a1 / "parity.csv", list(par_rows[0].keys()), par_rows)
        assert fp32_parity["passed"], f"FP32 24-pair parity gate failed: {fp32_parity['max_diffs']}"
        assert bf16_parity["passed"], f"BF16 24-pair shape/finiteness check failed"

        # 4. A1 runtime edge tests
        edge_tests = run_a1_edge_tests()
        write_json(st_a1 / "substep_04_edge_tests.json", edge_tests)
        completed_substeps.append("edge_tests")
        assert edge_tests["passed"]

        # 5-7. S0 smoke -> verify S0 -> S7 smoke -> verify S7 -> unrounded projection
        smoke_proj = run_a1_smoke_and_projection(device, hist_0020_map, st_a1=st_a1)
        completed_substeps.extend(["S0_smoke", "S7_smoke", "projection"])
        proj = smoke_proj["projection"]

        sum_a0 = read_json(st_a0 / "stage_a0_summary.json")
        wall_s = time.perf_counter() - t0
        gpu_h = wall_s / 3600.0
        disk_gib = dir_size_bytes(st_a1) / (1024 ** 3)
        proj_best6_wall_s = 1.5 * float(proj.get("u_sec_per_frame", 1e9)) * (83215.0 / 6.0) + float(proj.get("model_init_seconds", 0.0))

        caps_ok = (
            wall_s <= 3180.0
            and wall_s <= 1793.0
            and disk_gib <= 1.98
            and proj["within_b_gpu_cap_19440s"]
            and proj["within_b_disk_cap_18_0"]
            and proj["within_vram_cap_18_0"]
            and proj_best6_wall_s <= 10800.0
            and (float(sum_a0["new_disk_gib"]) + disk_gib + float(proj["proj_b_disk_gib"]) <= 24.97)
        )
        passed_all = bool(s0_parity["passed"] and fp32_parity["passed"] and bf16_parity["passed"] and edge_tests["passed"] and caps_ok)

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
            "raw_wall_seconds": wall_s,
            "gpu_hours": round(gpu_h, 6),
            "new_disk_gib": round(disk_gib, 6),
            "max_rss_mib": round(max_rss_mib(), 2),
            "completed_substeps": completed_substeps,
            "s0_parity_passed": s0_parity["passed"],
            "fp32_max_diffs": fp32_parity["max_diffs"],
            "bf16_max_diffs": bf16_parity["max_diffs"],
            "smoke": {
                arm: {
                    "full_worker_seconds": smoke_proj["smoke"][arm]["full_worker_seconds"],
                    "fps": smoke_proj["smoke"][arm]["full_res"]["fps"],
                    "peak_vram_gib": smoke_proj["smoke"][arm]["full_res"]["peak_vram_gib"],
                    "peak_reserved_gib": smoke_proj["smoke"][arm]["full_res"]["peak_reserved_gib"],
                    "full_bytes": smoke_proj["smoke"][arm]["full_bytes"],
                    "rows_full": smoke_proj["smoke"][arm]["rows_full"],
                    "prefix_exact_match": smoke_proj["smoke"][arm]["prefix_exact_match"],
                    "acm_extra_reads": smoke_proj["smoke"][arm]["full_res"]["counters"]["acm_extra_reads"],
                    "reprompted": smoke_proj["smoke"][arm]["full_res"]["counters"]["reprompted"],
                }
                for arm in ("S0", "S7")
            },
            "projection": proj,
        }
        write_json(st_a1 / "stage_a1_summary.json", summary)
        print(json.dumps({k: summary[k] for k in ("stage", "decision", "wall_seconds", "gpu_hours", "fp32_max_diffs", "smoke", "projection")}, indent=2))
        return 0 if passed_all else 2

    except Exception as exc:
        wall_s = time.perf_counter() - t0
        err_doc = {
            "at": now(),
            "started_at": started_at,
            "stage": "A1",
            "decision": "INCONCLUSIVE",
            "passed": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "completed_substeps": completed_substeps,
            "wall_seconds": round(wall_s, 4),
            "raw_wall_seconds": wall_s,
            "max_rss_mib": round(max_rss_mib(), 2),
            "peak_vram_gib": round(float(torch.cuda.max_memory_allocated(0) / (1024 ** 3)), 4) if torch.cuda.is_available() else 0.0,
            "peak_reserved_gib": round(float(torch.cuda.max_memory_reserved(0) / (1024 ** 3)), 4) if torch.cuda.is_available() else 0.0,
        }
        write_json(st_a1 / "failure_record.json", err_doc)
        raise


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
    if st_a1.exists():
        raise FileExistsError(f"Stage A1 directory already exists (no silent overwrite / zero retries): {st_a1}")
    st_a1.mkdir(parents=True, exist_ok=False)
    sum_a0 = read_json(st_a0 / "stage_a0_summary.json")
    assert sum_a0["decision"] == "PASS_TO_A1"

    att_id = "stage_a1_parity_smoke"
    hw = targeted_gpu_preflight(st_a1 / f"preflight_{att_id}.json", attempt_id=att_id)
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
    att = run_subproc(
        att_id,
        [
            str(SAM_PY),
            str(ROOT / "scripts/s47r_stage_a1.py"),
            "--worker",
            "--expected-uuid",
            g1["uuid"],
            "--expected-phys",
            "1",
        ],
        RUN / "attempts",
        extra_env=env_gpu,
    )
    att["preflight_file"] = str(st_a1 / f"preflight_{att_id}.json")
    write_json(st_a1 / "attempt_stage_a1.json", att)
    if att["exit_code"] != 0:
        raise RuntimeError(f"Stage A1 failed (exit={att['exit_code']}): see {att['log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
