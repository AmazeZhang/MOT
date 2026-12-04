#!/usr/bin/env python3
"""Lock S17 compute from completed probes and proceed through its stop point."""

import hashlib
import json
import math
import shutil
import subprocess
import time
from datetime import datetime

from run_s16_guarded import run
from run_s16_stage_a import GPU_UUIDS, json_dump, now, sha256_file
from run_s17 import (
    ENV, GIB, PHYSICAL_GPUS, PROBE, PROTOCOL, ROOT, RUN_ROOT, SMOKE, SPEC, TRAIN, WORLD,
    check_storage, read, resolved_config, train_command,
)


CONDITIONS = ("DETR_COCO_INIT", "DETR_TRAIN32_CLEAN")
EVAL = ("s17_c_coco_dev8_v1", "s17_c_train32_dev8_v1")
SMOKE_FAILURE = "s17_a_smoke10_v1"
EVAL_RESERVE_SECONDS = 1800
EXPORT_RESERVE_SECONDS = 900
GPU_SECONDS_PER_HOUR = 3600


def completed_guard(run_id):
    path = RUN_ROOT / "guarded_attempts" / run_id / "result.json"
    result = read(path)
    before = read(RUN_ROOT / "preflights" / f"{run_id}.before.json")
    after = read(RUN_ROOT / "preflights" / f"{run_id}.after.json")
    expected = [1] if run_id in EVAL else PHYSICAL_GPUS
    expected_visibility = ",".join(GPU_UUIDS[index] for index in expected)
    if (result["status"] != "COMPLETED" or result["exit_code"] != 0 or before["status"] != "PASS"
            or after["status"] != "PASS" or after["new_kernel_gpu_errors"]
            or result["physical_gpus"] != expected or result["CUDA_VISIBLE_DEVICES"] != expected_visibility):
        raise RuntimeError(f"{run_id} did not complete under the frozen mapping and safety checks")
    return result


def verify_records(run_id, steps, epochs):
    guard = completed_guard(run_id)
    folder = RUN_ROOT / "attempts" / run_id
    summary = read(folder / "summary.json")
    if summary["rank_steps"] != steps or len(summary["epochs"]) != epochs:
        raise RuntimeError(f"wrong coverage for {run_id}")
    per_epoch = steps // epochs
    rank_paths = []
    for rank in range(WORLD):
        path = folder / f"rank{rank}.jsonl"
        count = 0
        with path.open() as handle:
            for count, line in enumerate(handle, 1):
                row = json.loads(line)
                if ((row["rank"], row["step"], row["epoch"]) != (rank, count, (count-1)//per_epoch+1)
                        or not all(math.isfinite(row[k]) for k in ("loss", "detr_grad_norm", "lr", "seconds"))):
                    raise RuntimeError(f"invalid rank record {path}:{count}")
        if count != steps:
            raise RuntimeError(f"incomplete rank coverage in {path}")
        rank_paths.append({"rank": rank, "rows": count, "path": str(path), "sha256": sha256_file(path)})
    return {"guard": guard, "summary": summary, "verified_rank_records": rank_paths}


def eval_command(run_id, condition):
    return [str(ENV / "bin/python"), str(ROOT / "scripts/run_s17_eval.py"), run_id, condition]


def save_source_snapshot(lock):
    snapshot = RUN_ROOT / "source_snapshot"
    for relative, expected in lock["source_sha256"].items():
        source = ROOT / relative
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if sha256_file(dest) != expected:
            raise RuntimeError(f"source changed while recording {relative}")


def lock_budget():
    source = read(RUN_ROOT / "source_audit.json")
    smoke = verify_records(SMOKE, 10, 1)
    probe = verify_records(PROBE, 100, 1)
    smoke_epoch = smoke["summary"]["epochs"][0]
    probe_epoch = probe["summary"]["epochs"][0]
    steps = probe_epoch["full_steps_per_epoch"]
    legal = probe_epoch["legal_frames_per_epoch"]
    if (smoke_epoch["full_steps_per_epoch"], smoke_epoch["legal_frames_per_epoch"]) != (steps, legal):
        raise RuntimeError("probes disagree on the training universe")
    batch = source["upstream_config"]["BATCH_SIZE"]
    if math.ceil(legal / (batch * WORLD)) != steps:
        raise RuntimeError("unexpected accelerate epoch padding")
    failed = read(RUN_ROOT / "guarded_attempts" / SMOKE_FAILURE / "result.json")
    if failed["status"] != "FAILED" or (RUN_ROOT / "attempts" / SMOKE_FAILURE).exists():
        raise RuntimeError("could not establish that the first smoke failed before optimization")
    if read(RUN_ROOT / "preflights" / f"{SMOKE_FAILURE}.after.json")["new_kernel_gpu_errors"]:
        raise RuntimeError("hardware failure disallows automatic continuation")
    earliest = datetime.fromisoformat(failed["started_at"])
    wall_already = (datetime.now(earliest.tzinfo) - earliest).total_seconds()
    gpu_already = WORLD * sum(r["elapsed_seconds"] for r in (failed, smoke["guard"], probe["guard"]))
    seconds_per_step = max(probe_epoch["seconds_by_rank"]) / 100
    startup_allowance = max(0, probe["guard"]["elapsed_seconds"] - max(probe_epoch["seconds_by_rank"]))
    # Include filesystem checkpointing/dataset warmup margin and fixed post-training reserves.
    projected_epoch = steps * seconds_per_step * 1.05
    limits = SPEC["budgets"]
    upstream_epochs = source["upstream_config"]["EPOCHS"]
    ladder = SPEC["training_and_schedule_policy"]["schedule_resolution_in_stage_a"]["candidate_epoch_ladder_descending"]
    projections = []
    for item in ladder:
        epochs = upstream_epochs if item == "upstream_default" else item
        train_seconds = epochs * projected_epoch + startup_allowance
        wall_hours = (train_seconds + wall_already + EVAL_RESERVE_SECONDS + EXPORT_RESERVE_SECONDS) / GPU_SECONDS_PER_HOUR
        gpu_hours = (WORLD * train_seconds + gpu_already + EVAL_RESERVE_SECONDS) / GPU_SECONDS_PER_HOUR
        projections.append({"epochs": epochs, "training_seconds": train_seconds,
                            "wall_hours": wall_hours, "gpu_hours": gpu_hours})
    approved = next((row for row in projections if row["wall_hours"] <= limits["wall_hours_target_max"]
                     and row["gpu_hours"] <= limits["gpu_hours_target_max"]), None)
    hard = projections[-1]["wall_hours"] > limits["hard_stop_wall_hours_max"] or projections[-1]["gpu_hours"] > limits["hard_stop_gpu_hours_max"]
    code = ("scripts/run_s17.py", "scripts/s17_pipeline.py", "scripts/run_s16_guarded.py", "scripts/run_s16_stage_a.py")
    lock = {
        "status": "PASS" if approved else ("STOP_HARD_LIMIT" if hard else "STOP_NO_TARGET_FIT"),
        "locked_at": now(), "project_commit": source["project_commit"], "protocol_sha256": sha256_file(PROTOCOL),
        "run_started_at": earliest.isoformat(), "checked_storage": check_storage(),
        "smoke": smoke, "probe": probe, "retained_failed_smoke": failed,
        "initial_smoke_repair": "Accelerate 0.31.0 static rendezvous passed port 0 to workers. Stopped before optimization and retried using unoccupied port 29617.",
        "slowest_rank_probe_seconds_per_step": seconds_per_step,
        "epoch_seconds_with_5_percent_margin": projected_epoch, "startup_seconds": startup_allowance,
        "stage_a_wall_seconds_charged_to_projection": wall_already, "stage_a_gpu_seconds": gpu_already,
        "evaluation_seconds_reserved_at_one_gpu": EVAL_RESERVE_SECONDS, "cpu_export_seconds_reserved": EXPORT_RESERVE_SECONDS,
        "all_candidate_projections": projections, "selected": approved,
        "steps_per_epoch": steps, "legal_frames_per_epoch": legal,
        "global_frame_exposures_per_epoch": WORLD * batch * steps,
        "source_audit_sha256": sha256_file(RUN_ROOT / "source_audit.json"),
        "source_sha256": {name: sha256_file(ROOT / name) for name in code},
        "stage_c_metric_policy": {
            "score_threshold": source["upstream_config"]["DET_THRESH"], "score_activation": "sigmoid",
            "max_image_short_side": 800, "max_image_long_side": source["upstream_config"]["INFERENCE_MAX_LONGER"],
            "assignment": "TrackEval HOTA on independent one-frame sequences after native pedestrian preprocessing",
            "report_metric_percent": "DetA DetRe DetPr LocA mean over native 19 IoU alphas, from pooled counts",
            "tp_fp_fn_iou": 0.50, "ap": "unavailable from the pinned MOTIP evaluation path",
            "sequence_frames_evaluated_once_per_condition": True,
        },
    }
    if approved:
        epochs = approved["epochs"]
        lock.update(
            expected_optimizer_steps=steps * epochs, expected_global_frame_exposures=WORLD * batch * steps * epochs,
            resolved_training_config=resolved_config(RUN_ROOT / "attempts" / TRAIN, epochs, source),
            commands={"B": train_command(TRAIN, epochs), "C": [eval_command(r, c) for r, c in zip(EVAL, CONDITIONS)],
                      "D_E": [str(ENV / "bin/python"), str(ROOT / "scripts/export_s17.py")]},
        )
    lock_path = RUN_ROOT / "runtime_lock.json"
    if lock_path.exists():
        raise FileExistsError(lock_path)
    json_dump(lock_path, lock)
    save_source_snapshot(lock)
    print(json.dumps({"stage": "A", "status": lock["status"], "selected": approved, "projections": projections}), flush=True)
    return lock


def seconds_available(lock, gpu_seconds_charged, devices, reserved_wall, reserved_gpu):
    limits = SPEC["budgets"]
    start = datetime.fromisoformat(lock["run_started_at"])
    elapsed = (datetime.now(start.tzinfo) - start).total_seconds()
    wall = limits["hard_stop_wall_hours_max"] * GPU_SECONDS_PER_HOUR - elapsed - reserved_wall
    gpu = (limits["hard_stop_gpu_hours_max"] * GPU_SECONDS_PER_HOUR - gpu_seconds_charged - reserved_gpu) / devices
    remaining = int(min(wall, gpu))
    if remaining < 1:
        raise RuntimeError("hard GPU/wall budget exhausted")
    return remaining


def lock_eval_sources(lock, train):
    final = train["summary"]["epochs"][-1]
    if final["reload_max_abs_diff"] != 0 or sha256_file(final_path := RUN_ROOT / "attempts" / TRAIN / f"epoch{final['epoch']}.pth") != final["checkpoint_sha256"]:
        raise RuntimeError("final checkpoint failed Stage B output verification")
    sources = [ROOT / "scripts/run_s17_eval.py", ROOT / "scripts/export_s17.py"]
    path = RUN_ROOT / "evaluation_lock.json"
    if path.exists():
        raise FileExistsError(path)
    result = {
        "locked_at": now(), "runtime_lock_sha256": sha256_file(RUN_ROOT / "runtime_lock.json"),
        "metric_policy": lock["stage_c_metric_policy"], "commands": lock["commands"]["C"],
        "training_checkpoint": str(final_path), "training_checkpoint_sha256": final["checkpoint_sha256"],
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
    }
    for path_source in sources:
        shutil.copyfile(path_source, RUN_ROOT / "source_snapshot" / path_source.relative_to(ROOT))
    json_dump(path, result)


def pipeline():
    if not (RUN_ROOT / "runtime_lock.json").exists():
        lock = lock_budget()
    else:
        lock = read(RUN_ROOT / "runtime_lock.json")
    if lock["status"] != "PASS":
        subprocess.run([str(ENV / "bin/python"), str(ROOT / "scripts/export_s17.py"), "--stage-a-only"],
                       check=True, cwd=ROOT)
        return {"status": "STOPPED_AT_A", "decision": lock["status"]}
    for name, expected in lock["source_sha256"].items():
        if sha256_file(ROOT / name) != expected:
            raise RuntimeError(f"locked source changed: {name}")
    charged = lock["stage_a_gpu_seconds"]
    duration = seconds_available(lock, charged, WORLD, EVAL_RESERVE_SECONDS + EXPORT_RESERVE_SECONDS, EVAL_RESERVE_SECONDS)
    run(TRAIN, PHYSICAL_GPUS, duration, lock["commands"]["B"], RUN_ROOT)
    train = verify_records(TRAIN, lock["expected_optimizer_steps"], lock["selected"]["epochs"])
    charged += WORLD * train["guard"]["elapsed_seconds"]
    json_dump(RUN_ROOT / "stage_b_verification.json", train)
    lock_eval_sources(lock, train)
    for run_id, command in zip(EVAL, lock["commands"]["C"]):
        check_storage()
        run(run_id, [1], seconds_available(lock, charged, 1, EXPORT_RESERVE_SECONDS, 0), command, RUN_ROOT)
        charged += completed_guard(run_id)["elapsed_seconds"]
    json_dump(RUN_ROOT / "resource_ledger.json", {
        "gpu_seconds": charged, "gpu_hours": charged / GPU_SECONDS_PER_HOUR,
        "checked_at": now(), "storage": check_storage(),
    })
    subprocess.run(lock["commands"]["D_E"], check=True, cwd=ROOT)
    return {"status": "COMPLETED", "stop": "E", "gpu_hours": charged / GPU_SECONDS_PER_HOUR}


if __name__ == "__main__":
    result = RUN_ROOT / "pipeline_result.json"
    if result.exists():
        raise FileExistsError(result)
    try:
        state = pipeline()
    except BaseException as exc:
        json_dump(result, {"status": "FAILED", "ended_at": now(), "reason": repr(exc)})
        raise
    json_dump(result, state | {"ended_at": now()})
