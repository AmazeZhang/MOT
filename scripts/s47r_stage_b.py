#!/usr/bin/env python3
"""S47 v1.1 Stage B: parallel 88 rollouts across verified idle allowed GPUs {1,2,3,4,6,7} + immediate S0 parity + 33x8 render + REF_MK3 + full lock."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47r_common import (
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
    load_resolved_protocol,
    max_rss_mib,
    now,
    read_json,
    render_three_views_from_cache,
    rows_to_mot_text,
    run_subproc,
    sha256_file,
    sha256_text,
    targeted_gpu_preflight,
    verify_view_row_parity,
    write_csv,
    write_json,
)


def _worker_queue(phys: int, uuid: str, jobs_json: str) -> int:
    """Single-GPU worker sequentially processing assigned whole-(arm,seq) jobs; checks S0 3-view historical hashes immediately at each S0 sequence end."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    import torch
    from s36_engine import CleanSamModels
    from s47r_engine import run_s47r_sequence

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    obs_raw = str(props.uuid)
    obs_uuid = f"GPU-{obs_raw}" if not obs_raw.startswith("GPU-") else obs_raw
    assert obs_uuid.lower() == uuid.lower(), f"UUID drift in B worker phys={phys}: {obs_uuid} vs {uuid}"

    hist24 = read_json(RUN / "stage_a0/historical_24_hashes.json")["sequences"]
    hist_by_seq = {r["seq"]: r for r in hist24}

    jobs = json.loads(jobs_json)
    st_b = RUN / "stage_b"
    cache_dir = st_b / "caches"
    ledger_dir = st_b / "ledgers"
    meta_dir = st_b / "job_stats"
    meta_dir.mkdir(parents=True, exist_ok=True)

    t_init0 = time.perf_counter()
    device = torch.device("cuda:0")
    models = CleanSamModels(device=device, amodal_ckpt="")
    worker_init_s = time.perf_counter() - t_init0

    for idx_j, jb in enumerate(jobs):
        arm = jb["arm"]
        seq = jb["seq"]
        c_path = cache_dir / arm / f"{seq}.npz"
        l_path = ledger_dir / arm / f"{seq}_ledger.json.gz"
        res = run_s47r_sequence(models, seq, arm=arm, max_frame=None, save_cache_path=c_path, save_ledger_path=l_path)
        res["physical_gpu"] = int(phys)
        res["gpu_uuid"] = uuid
        res["gpu_name"] = str(props.name)
        res["worker_init_seconds"] = round(worker_init_s, 4) if idx_j == 0 else 0.0

        # Immediately verify 3-view row parity & if S0 check 3 historical SHA256 hashes right after sequence completion!
        views = render_three_views_from_cache(c_path, alpha=ALPHA_MIX)
        row_par = verify_view_row_parity(views)
        res["view_row_parity"] = row_par
        if arm == "S0":
            for v in VIEWS:
                sh_got = sha256_text(rows_to_mot_text(views[v]))
                sh_exp = hist_by_seq[seq][f"{v.lower()}_sha256"]
                if sh_got != sh_exp:
                    raise RuntimeError(f"IMMEDIATE S0 PARITY STOP on S0_{v}/{seq}: got {sh_got} != exp {sh_exp}")

        write_json(meta_dir / f"{arm}__{seq}.json", res)
        print(f"[GPU {phys}] {arm}/{seq}: f={res['frames']} fps={res['fps']} vram={res['peak_vram_gib']} GiB dt={res['elapsed_seconds_rounded']}s", flush=True)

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
    if st_b.exists():
        raise FileExistsError(f"Stage B directory already exists (no silent overwrite): {st_b}")
    st_b.mkdir(parents=True, exist_ok=False)

    sum_a0 = read_json(st_a0 / "stage_a0_summary.json")
    sum_a1 = read_json(st_a1 / "stage_a1_summary.json")
    assert sum_a0["decision"] == "PASS_TO_A1"
    assert sum_a1["decision"] == "PASS_TO_B"

    # Preflight 1: identify verified idle GPUs in allowed list {1,2,3,4,6,7}
    hw1 = targeted_gpu_preflight(st_b / "preflight_stage_b_schedule.json", attempt_id="stage_b_schedule")
    idle_phys = hw1["idle_eligible_gpus"]
    assert len(idle_phys) >= 1, "No idle GPUs in allowed set"

    spec = load_resolved_protocol()
    dev8 = load_motion_dev8()
    fc = spec["data"]["frame_counts"]
    loads = {p: 0 for p in idle_phys}
    queues: dict[int, list[dict]] = {p: [] for p in idle_phys}

    for arm in EXECUTION_ORDER:
        for seq in dev8:
            nf = int(fc[seq])
            target_p = min(idle_phys, key=lambda p: (loads[p], p))
            queues[target_p].append({"arm": arm, "seq": seq, "frames": nf})
            loads[target_p] += nf

    active_gpus = [p for p in idle_phys if queues[p]]
    max_load = max(loads[p] for p in active_gpus)
    proj = sum_a1["projection"]
    u_sec = float(proj["u_sec_per_frame"])
    init_per_w = float(proj["model_init_seconds"])
    omitted_init_all_s = float(len(active_gpus)) * init_per_w

    proj_b_gpu_s = 1.5 * u_sec * 83215.0 + omitted_init_all_s
    proj_b_wall_s = 1.5 * u_sec * float(max_load) + init_per_w + 180.0
    proj_b_disk_gib = float(proj["proj_b_disk_gib"])

    a0_wall_s = float(sum_a0["wall_seconds"])
    a1_wall_s = float(sum_a1["raw_wall_seconds"])
    a1_gpu_s = float(sum_a1["raw_wall_seconds"])
    a0_disk_gib = float(sum_a0["new_disk_gib"])
    a1_disk_gib = float(sum_a1["new_disk_gib"])

    assert proj_b_gpu_s <= 19440.0, f"Projected Stage B GPU seconds {proj_b_gpu_s:.2f} > 19440"
    assert proj_b_wall_s <= 10800.0, f"Projected Stage B wall seconds {proj_b_wall_s:.2f} > 10800"
    assert proj_b_disk_gib <= 18.0, f"Projected Stage B disk {proj_b_disk_gib:.4f} > 18.0 GiB"
    assert (a0_wall_s + a1_wall_s + proj_b_wall_s) <= 29580.0, "Projected cumulative wall exceeds 29580s"
    assert (a1_gpu_s + proj_b_gpu_s) <= 21233.0, "Projected cumulative GPU exceeds 21233s"
    assert (a0_disk_gib + a1_disk_gib + proj_b_disk_gib) <= 24.97, "Projected cumulative disk exceeds 24.97 GiB"

    schedule_doc = {
        "at": now(),
        "idle_gpus": [hw1["probed_by_uuid"][str(p)] for p in idle_phys],
        "active_gpus": active_gpus,
        "loads_by_gpu": {str(p): loads[p] for p in active_gpus},
        "proj_b_gpu_seconds": proj_b_gpu_s,
        "proj_b_wall_seconds": proj_b_wall_s,
        "proj_b_disk_gib": proj_b_disk_gib,
        "queues": {str(p): queues[p] for p in active_gpus},
    }
    write_json(st_b / "schedule.json", schedule_doc)

    # Preflight 2: confirm allocation unchanged right before dispatch
    hw2 = targeted_gpu_preflight(st_b / "preflight_stage_b_dispatch.json", attempt_id="stage_b_dispatch")
    for p in active_gpus:
        assert hw2["probed_by_uuid"][str(p)]["idle_eligible"], f"Allocation changed before dispatch on physical GPU {p}"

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
        att_rec = run_subproc(
            f"stage_b_gpu{p}",
            [
                str(SAM_PY),
                str(ROOT / "scripts/s47r_stage_b.py"),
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
        att_rec["preflight_file"] = str(st_b / "preflight_stage_b_dispatch.json")
        return att_rec

    with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:
        futs = [pool.submit(_run_one, p) for p in active_gpus]
        for fut in as_completed(futs):
            attempts.append(fut.result())

    attempts.sort(key=lambda a: a["attempt_id"])
    write_json(st_b / "attempts_stage_b.json", attempts)
    failed = [a for a in attempts if a["exit_code"] != 0]
    if failed:
        raise RuntimeError(f"Stage B workers failed: {failed}")

    # CPU rendering of 33x8=264 files + 8 standalone REF_MK3 + view row parity + S0 & MK3 historical lock
    from s36_engine import write_mot_txt
    from s36_st_idc import link_tracklets_bounded
    from s42_decoders import build_mix_tracklets_from_cache

    pred_root = st_b / "predictions"
    pred_hashes = {}
    cache_hashes = {}
    ledger_hashes = {}
    job_stats = []
    view_row_parity_rows = []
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
            vpar = verify_view_row_parity(views)
            view_row_parity_rows.append({"arm": arm, "sequence": seq, **vpar})
            for v in VIEWS:
                cond = f"{arm}_{v}"
                out_txt = pred_root / cond / f"{seq}.txt"
                write_mot_txt(views[v], out_txt)
                h_val = sha256_file(out_txt)
                pred_hashes[f"{cond}/{seq}.txt"] = h_val
                if arm == "S0":
                    exp_key = f"{v.lower()}_sha256"
                    assert h_val == hist_by_seq[seq][exp_key], f"S0 B parity drift on {cond}/{seq}: {h_val} vs {hist_by_seq[seq][exp_key]}"

    for seq in dev8:
        trs_mix, _ = build_mix_tracklets_from_cache(S36_CACHE_TRAIN / f"{seq}.npz", alpha=ALPHA_MIX)
        mk3_rows, _ = link_tracklets_bounded(trs_mix, mode="kinematic", threshold=0.35)
        out_mk3 = pred_root / "REF_MK3" / f"{seq}.txt"
        write_mot_txt(mk3_rows, out_mk3)
        h_mk3 = sha256_file(out_mk3)
        assert h_mk3 == hist_by_seq[seq]["mk3_sha256"], f"REF_MK3 hash drift on {seq}"
        pred_hashes[f"REF_MK3/{seq}.txt"] = h_mk3

    write_csv(st_b / "view_row_parity.csv", ["arm", "sequence", "rows", "unique_ft_keys", "max_score_diff", "passed"], view_row_parity_rows)
    assert len(pred_hashes) == 272 and len(cache_hashes) == 88 and len(ledger_hashes) == 88

    total_gpu_s = sum(float(a["raw_wall_seconds"]) for a in attempts)
    total_gpu_h = total_gpu_s / 3600.0
    wall_s = time.perf_counter() - t0
    disk_gib = dir_size_bytes(st_b) / (1024 ** 3)
    max_vram_gib = max(float(js["peak_vram_gib"]) for js in job_stats)

    assert wall_s <= 10800.0 and total_gpu_s <= 19440.0 and disk_gib <= 18.0 and max_vram_gib <= 18.0
    assert (a0_wall_s + a1_wall_s + wall_s) <= 29580.0
    assert (a1_gpu_s + total_gpu_s) <= 21233.0
    assert (a0_disk_gib + a1_disk_gib + disk_gib) <= 24.97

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
        "raw_wall_seconds": wall_s,
        "gpu_seconds": round(total_gpu_s, 4),
        "raw_gpu_seconds": total_gpu_s,
        "gpu_hours": round(total_gpu_h, 6),
        "new_disk_gib": round(disk_gib, 6),
        "peak_vram_gib": round(max_vram_gib, 4),
        "max_rss_mib": round(max_rss_mib(), 2),
        "active_gpus": active_gpus,
        "completed_rollouts": len(cache_hashes),
        "prediction_files": len(pred_hashes),
        "prediction_lock_sha256": sha256_file(st_b / "prediction_lock.json"),
    }
    write_json(st_b / "stage_b_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stage", "decision", "active_gpus", "completed_rollouts", "prediction_files", "wall_seconds", "gpu_hours", "peak_vram_gib", "new_disk_gib")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
