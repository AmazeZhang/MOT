#!/usr/bin/env python3
"""S47 Stage B: parallel 88 rollouts across verified idle allowed GPUs {1,2,3,4,6,7} + 33x8 render + REF_MK3 + lock."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47_common import (
    ALPHA_MIX,
    EXECUTION_ORDER,
    ROOT,
    RUN,
    S36_CACHE_TRAIN,
    SAM_PY,
    VIEWS,
    dir_size_bytes,
    enforce_cpu_only,
    load_motion_dev8,
    load_protocol,
    max_rss_mib,
    now,
    read_json,
    render_three_views_from_cache,
    run_subproc,
    seq_info,
    sha256_file,
    sha256_text,
    targeted_gpu_preflight,
    write_json,
)


def _worker_queue(phys: int, uuid: str, jobs_json: str) -> int:
    """Single-GPU worker sequentially processing its assigned whole-(arm,seq) jobs cleanly."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    import torch
    from s36_engine import CleanSamModels
    from s47_engine import run_s47_sequence

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    obs_raw = str(props.uuid)
    obs_uuid = f"GPU-{obs_raw}" if not obs_raw.startswith("GPU-") else obs_raw
    assert obs_uuid.lower() == uuid.lower(), f"UUID drift in B worker phys={phys}: {obs_uuid} vs {uuid}"

    jobs = json.loads(jobs_json)
    st_b = RUN / "stage_b"
    cache_dir = st_b / "caches"
    ledger_dir = st_b / "ledgers"
    meta_dir = st_b / "job_stats"
    meta_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    models = CleanSamModels(device=device, amodal_ckpt="")
    for jb in jobs:
        arm = jb["arm"]
        seq = jb["seq"]
        c_path = cache_dir / arm / f"{seq}.npz"
        l_path = ledger_dir / arm / f"{seq}_ledger.json.gz"
        res = run_s47_sequence(models, seq, arm=arm, max_frame=None, save_cache_path=c_path, save_ledger_path=l_path)
        res["physical_gpu"] = int(phys)
        res["gpu_uuid"] = uuid
        res["gpu_name"] = str(props.name)
        write_json(meta_dir / f"{arm}__{seq}.json", res)
        print(f"[GPU {phys}] {arm}/{seq}: f={res['frames']} fps={res['fps']} vram={res['peak_vram_gib']} GiB dt={res['elapsed_seconds']}s", flush=True)
    del models
    torch.cuda.empty_cache()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--phys", type=int, default=-1)
    ap.add_argument("--uuid", default="")
    ap.add_argument("--jobs-json", default="[]")
    args = ap.parse_args()

    if args.worker:
        return _worker_queue(args.phys, args.uuid, args.jobs_json)

    enforce_cpu_only()
    t0 = time.perf_counter()
    started_at = now()
    st_a0 = RUN / "stage_a0"
    st_a1 = RUN / "stage_a1"
    st_b = RUN / "stage_b"
    st_b.mkdir(parents=True, exist_ok=True)

    sum_a0 = read_json(st_a0 / "stage_a0_summary.json")
    sum_a1 = read_json(st_a1 / "stage_a1_summary.json")
    assert sum_a0["decision"] == "PASS_TO_A1"
    assert sum_a1["decision"] == "PASS_TO_B"

    # Preflight 1: identify verified idle GPUs in allowed list {1,2,3,4,6,7}
    hw1 = targeted_gpu_preflight(st_b / "hardware_preflight_schedule.json")
    idle_phys = hw1["idle_eligible_gpus"]
    assert len(idle_phys) >= 1, "No idle GPUs in allowed set"

    # Build 88 jobs in execution order x manifest order and greedily assign to least-loaded GPU
    spec = load_protocol()
    dev8 = load_motion_dev8()
    fc = spec["data"]["frame_counts"]
    loads = {p: 0 for p in idle_phys}
    queues: dict[int, list[dict]] = {p: [] for p in idle_phys}

    for arm in EXECUTION_ORDER:
        for seq in dev8:
            nf = int(fc[seq])
            # Tie-break: physical order (already sorted in idle_phys)
            target_p = min(idle_phys, key=lambda p: (loads[p], p))
            queues[target_p].append({"arm": arm, "seq": seq, "frames": nf})
            loads[target_p] += nf

    # Verify projected worst-worker wall time & remaining total wall/disk
    u_sec = float(sum_a1["projection"]["u_sec_per_frame"])
    max_load = max(loads.values())
    proj_b_wall_h = (1.5 * u_sec * max_load + 15.0) / 3600.0 + 0.05
    prev_wall_h = (float(sum_a0["wall_seconds"]) + float(sum_a1["wall_seconds"])) / 3600.0
    assert proj_b_wall_h <= 3.0, f"Projected Stage B wall {proj_b_wall_h:.3f}h exceeds 3.0h"
    assert prev_wall_h + proj_b_wall_h <= 10.0, f"Projected total wall exceeds 10.0h"

    schedule_doc = {
        "at": now(),
        "idle_gpus": [hw1["probed_by_uuid"][str(p)] for p in idle_phys],
        "loads_by_gpu": {str(p): loads[p] for p in idle_phys},
        "proj_b_wall_hours": proj_b_wall_h,
        "queues": {str(p): queues[p] for p in idle_phys if queues[p]},
    }
    write_json(st_b / "schedule.json", schedule_doc)

    # Preflight 2: confirm allocation unchanged right before dispatch
    hw2 = targeted_gpu_preflight(st_b / "hardware_preflight_dispatch.json")
    for p in idle_phys:
        assert hw2["probed_by_uuid"][str(p)]["idle_eligible"], f"Allocation changed before dispatch on physical GPU {p}"

    # Dispatch parallel worker processes (1 sequence worker per GPU at a time)
    active_gpus = [p for p in idle_phys if queues[p]]
    attempts = []

    def _run_one(p: int) -> dict:
        uuid = hw2["probed_by_uuid"][str(p)]["uuid"]
        env_p = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": uuid,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONNOUSERSITE": "1",
        }
        return run_subproc(
            f"stage_b_gpu{p}",
            [
                str(SAM_PY),
                str(ROOT / "scripts/s47_stage_b.py"),
                "--worker",
                "--phys",
                str(p),
                "--uuid",
                uuid,
                "--jobs-json",
                json.dumps(queues[p]),
            ],
            RUN / "attempts",
            extra_env=env_p,
        )

    with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:
        futs = [pool.submit(_run_one, p) for p in active_gpus]
        for fut in as_completed(futs):
            attempts.append(fut.result())

    attempts.sort(key=lambda a: a["attempt_id"])
    write_json(st_b / "attempts_stage_b.json", attempts)
    failed = [a for a in attempts if a["exit_code"] != 0]
    if failed:
        raise RuntimeError(f"Stage B workers failed: {failed}")

    # CPU rendering of 33x8=264 files + 8 REF_MK3 files + parity & ledger lock
    from s36_engine import write_mot_txt
    from s36_st_idc import link_tracklets_bounded
    from s42_decoders import build_mix_tracklets_from_cache

    pred_root = st_b / "predictions"
    pred_hashes = {}
    cache_hashes = {}
    ledger_hashes = {}
    job_stats = []
    hist24 = read_json(st_a0 / "historical_24_hashes.json")["sequences"]
    hist_by_seq = {r["seq"]: r for r in hist24}

    for arm in EXECUTION_ORDER:
        for seq in dev8:
            c_path = st_b / "caches" / arm / f"{seq}.npz"
            l_path = st_b / "ledgers" / arm / f"{seq}_ledger.json.gz"
            s_path = st_b / "job_stats" / f"{arm}__{seq}.json"
            assert c_path.is_file() and l_path.is_file() and s_path.is_file()
            cache_hashes[f"{arm}/{seq}.npz"] = sha256_file(c_path)
            ledger_hashes[f"{arm}/{seq}_ledger.json.gz"] = sha256_file(l_path)
            job_stats.append(read_json(s_path))

            views = render_three_views_from_cache(c_path, alpha=ALPHA_MIX)
            for v in VIEWS:
                cond = f"{arm}_{v}"
                out_txt = pred_root / cond / f"{seq}.txt"
                write_mot_txt(views[v], out_txt)
                h_val = sha256_file(out_txt)
                pred_hashes[f"{cond}/{seq}.txt"] = h_val
                if arm == "S0":
                    exp_key = f"{v.lower()}_sha256"
                    assert h_val == hist_by_seq[seq][exp_key], f"S0 B parity drift on {cond}/{seq}: {h_val} vs {hist_by_seq[seq][exp_key]}"

    # Render standalone REF_MK3 identically from S36 cache & check hash
    for seq in dev8:
        trs_mix, _ = build_mix_tracklets_from_cache(S36_CACHE_TRAIN / f"{seq}.npz", alpha=ALPHA_MIX)
        mk3_rows, _ = link_tracklets_bounded(trs_mix, mode="kinematic", threshold=0.35)
        out_mk3 = pred_root / "REF_MK3" / f"{seq}.txt"
        write_mot_txt(mk3_rows, out_mk3)
        h_mk3 = sha256_file(out_mk3)
        assert h_mk3 == hist_by_seq[seq]["mk3_sha256"], f"REF_MK3 hash drift on {seq}"
        pred_hashes[f"REF_MK3/{seq}.txt"] = h_mk3

    assert len(pred_hashes) == 272 and len(cache_hashes) == 88 and len(ledger_hashes) == 88
    total_gpu_h = sum(float(a["wall_seconds"]) / 3600.0 for a in attempts)
    wall_s = time.perf_counter() - t0
    disk_gib = dir_size_bytes(st_b) / (1024 ** 3)
    max_vram_gib = max(float(js["peak_vram_gib"]) for js in job_stats)

    pred_lock = {
        "at": now(),
        "gt_read": False,
        "caches_count": len(cache_hashes),
        "ledgers_count": len(ledger_hashes),
        "predictions_count": len(pred_hashes),
        "s0_24_historical_parity": True,
        "ref_mk3_8_historical_parity": True,
        "prediction_sha256": pred_hashes,
        "cache_sha256": cache_hashes,
        "ledger_sha256": ledger_hashes,
    }
    write_json(st_b / "prediction_lock.json", pred_lock)

    summary = {
        "at": now(),
        "started_at": started_at,
        "stage": "B",
        "decision": "PASS_TO_C",
        "passed": True,
        "gt_read": False,
        "wall_seconds": round(wall_s, 4),
        "gpu_hours": round(total_gpu_h, 6),
        "new_disk_gib": round(disk_gib, 6),
        "peak_vram_gib": round(max_vram_gib, 4),
        "max_rss_mib": round(max_rss_mib(), 2),
        "active_gpus": active_gpus,
        "completed_rollouts": len(cache_hashes),
        "prediction_files": len(pred_hashes),
        "job_stats": job_stats,
        "prediction_lock_sha256": sha256_file(st_b / "prediction_lock.json"),
    }
    write_json(st_b / "stage_b_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stage", "decision", "active_gpus", "completed_rollouts", "prediction_files", "wall_seconds", "gpu_hours", "peak_vram_gib", "new_disk_gib")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
