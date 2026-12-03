#!/usr/bin/env python3
"""Accept the two short probes, then run the fixed S16 C–E sequence."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_s16_c import CONDITIONS, PROTOCOL, ROOT, RUN_ROOT, SMOKE_STEPS, common_config
from run_s16_guarded import run
from run_s16_stage_a import COCO_WEIGHT, EXPECTED_COCO_SHA, GPU_UUID_VISIBILITY, PHYSICAL_GPUS, json_dump, now, sha256_file


TRAIN_IDS = ("s16_c_base_train_v1", "s16_c_tier1_train_v1")
EVAL_IDS = ("s16_c_base_dev8_v1", "s16_c_tier1_dev8_v1")
STAGE_ROOT = RUN_ROOT / "stage_c_v3"


def read_json(path):
    return json.loads(path.read_text())


def training_command(condition, run_id):
    return [
        str(Path(sys.executable).with_name("accelerate")), "launch", "--multi_gpu", "--num_processes", "6",
        "--mixed_precision", "no", "--main_process_port", "29616", "scripts/run_s16_c.py",
        "--condition", condition, "--run-id", run_id,
    ]


def inference_command(condition, train_id, eval_id):
    return [sys.executable, "-u", "scripts/run_s16_c_eval.py", "--condition", condition, "--train-id", train_id, "--run-id", eval_id]


def successful_guard(run_id, physical_gpus):
    pre = read_json(RUN_ROOT / "preflights" / f"{run_id}.before.json")
    post = read_json(RUN_ROOT / "preflights" / f"{run_id}.after.json")
    guard = read_json(RUN_ROOT / "guarded_attempts" / run_id / "result.json")
    if pre["physical_gpus"] != physical_gpus or pre["status"] != "PASS" or post["status"] != "PASS":
        raise RuntimeError(f"GPU mapping/health gate was not met: {run_id}")
    if guard["status"] != "COMPLETED" or guard["exit_code"] != 0 or post["new_kernel_gpu_errors"]:
        raise RuntimeError(f"unsuccessful guarded attempt: {run_id}")
    return guard


def check_storage():
    disk = Path("/media/imc/data")
    if not disk.is_mount():
        raise RuntimeError("data disk is not mounted")
    free = shutil.disk_usage(disk).free
    if free < 50 * 2**30:
        raise RuntimeError("Stage C minimum free space was crossed")


def verify_smoke(arm, run_id):
    summary = read_json(RUN_ROOT / "attempts" / run_id / "summary.json")
    launch_config = read_json(RUN_ROOT / "attempts" / run_id / "launch_config.json")
    if not summary["smoke"] or summary["steps"] != SMOKE_STEPS or summary["condition"] != arm:
        raise RuntimeError(f"not a successful {arm} smoke")
    per_rank = []
    for rank in range(6):
        path = RUN_ROOT / "attempts" / run_id / f"rank{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if [row["step"] for row in rows] != list(range(1, SMOKE_STEPS + 1)):
            raise RuntimeError(f"missing optimizer steps for {arm} rank {rank}")
        for key in ("loss", "detr_grad_norm", "tracking_grad_norm"):
            if not all(math.isfinite(row[key]) for row in rows):
                raise RuntimeError(f"nonfinite {key} for {arm} rank {rank}")
        evidence = {"rank": rank, "steps": len(rows), "sha256": sha256_file(path)}
        if arm == CONDITIONS[1]:
            for component in ("memory", "projection", "id_decoder"):
                grads = [row[f"{component}_max_grad"] for row in rows]
                if not all(math.isfinite(g) for g in grads) or max(grads) <= 0:
                    raise RuntimeError(f"no finite nonzero gradient for {component}, rank {rank}")
                evidence[f"{component}_max_grad"] = max(grads)
            for event in ("nce_anchors", "drops", "suppress_edges"):
                evidence[event] = sum(row[event] for row in rows)
                if evidence[event] <= 0:
                    raise RuntimeError(f"no {event} exercised on rank {rank}")
        per_rank.append(evidence)
    guard = successful_guard(run_id, PHYSICAL_GPUS)
    return {
        "arm": arm, "run_id": run_id, "guard": guard, "per_rank": per_rank,
        "cold_loop_seconds_per_step": max(summary["epochs"][0]["gpu_seconds_per_rank"]) / SMOKE_STEPS,
        "sample_sha": summary["epochs"][0]["unsharded_sample_sha256"], "launch_config": launch_config,
    }


def freeze_runtime(cpu_id, smoke_ids):
    check_storage()
    cpu = read_json(RUN_ROOT / "attempts" / cpu_id / "summary.json")
    if cpu["status"] != "PASS" or cpu["protocol_sha256"] != sha256_file(PROTOCOL):
        raise RuntimeError("CPU acceptance evidence does not match runtime protocol")
    for path, digest in cpu["source_sha256"].items():
        if sha256_file(Path(path)) != digest:
            raise RuntimeError(f"training input changed after CPU gate: {path}")
    probes = [verify_smoke(arm, run_id) for arm, run_id in zip(CONDITIONS, smoke_ids)]
    for probe in probes:
        config = probe["launch_config"]
        if (config["protocol_sha256"], config["coco_sha256"], config["shared_initial_parameter_sha256"]) != (
            sha256_file(PROTOCOL), EXPECTED_COCO_SHA, cpu["shared_initial_parameter_sha256"],
        ):
            raise RuntimeError("training protocol, COCO source, or shared init mismatch")
        if probe["guard"]["source_hashes"]["scripts/run_s16_c.py"] != cpu["source_sha256"]["scripts/run_s16_c.py"]:
            raise RuntimeError("short probe executed a different training runner")
    scrub = lambda c: {key: value for key, value in c.items() if key not in {"EXP_NAME", "OUTPUTS_DIR"}}
    if (scrub(probes[0]["launch_config"]["config"]) != scrub(probes[1]["launch_config"]["config"])
            or probes[0]["sample_sha"] != probes[1]["sample_sha"]):
        raise RuntimeError("short-probe recipe or unsharded exposure mismatch")
    seconds = sum(row["cold_loop_seconds_per_step"] * 16653 for row in probes)
    # Charge the complete cold smoke loop per step and reserve a fixed half-hour wall
    # and one GPU-hour for the two single-GPU evaluations, in addition to both smokes.
    predecessors = [read_json(path) for path in sorted((RUN_ROOT / "guarded_attempts").glob("s16_c_*_smoke_v*/result.json"))]
    predecessor_gpu_seconds = sum(row["elapsed_seconds"] * len(row.get("physical_gpus", [])) for row in predecessors)
    gpu_seconds = seconds * 6 + predecessor_gpu_seconds + 3600
    started_at = min(row["started_at"] for row in predecessors)
    used_wall = time.time() - datetime.fromisoformat(started_at).timestamp()
    projected_wall = used_wall + seconds + 1800
    commands = [
        [run_id, PHYSICAL_GPUS, training_command(arm, run_id)] for arm, run_id in zip(CONDITIONS, TRAIN_IDS)
    ] + [
        [eval_id, [1], inference_command(arm, train_id, eval_id)]
        for arm, train_id, eval_id in zip(CONDITIONS, TRAIN_IDS, EVAL_IDS)
    ]
    source = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (ROOT / "scripts").glob("*.py") if path.name in {
            "run_s16_c.py", "run_s16_c_eval.py", "s16_c_core.py", "s16_c_pipeline.py", "run_s16_guarded.py",
            "run_s16_stage_a.py", "s15_motip_core.py", "export_s16_c.py", "run_s15_motip.py",
            "run_s16_b1.py", "export_s16_report.py",
        }
    }
    if "scripts/export_s16_c.py" not in source:
        raise RuntimeError("report exporter required for automatic C–E pipeline")
    lock = {
        "status": "PASS" if projected_wall <= 22 * 3600 and gpu_seconds <= 132 * 3600 else "FAIL_BUDGET",
        "frozen_at": now(), "stage_started_at": started_at, "protocol_sha256": sha256_file(PROTOCOL),
        "cpu_acceptance": cpu, "smokes": probes, "source_sha256": source,
        "all_short_probe_attempts": predecessors, "predecessor_gpu_seconds": predecessor_gpu_seconds,
        "projected_total_wall_hours": projected_wall / 3600, "projected_total_gpu_hours": gpu_seconds / 3600,
        "projected_training_seconds": seconds, "expected_steps_per_arm": 16653,
        "expected_global_exposures_per_arm": 99918, "commands": commands,
        "launcher_environment": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
        "config_sha256": {run_id: hashlib.sha256(json.dumps(
            common_config(RUN_ROOT / "attempts" / run_id), sort_keys=True,
        ).encode()).hexdigest() for run_id in TRAIN_IDS},
        "cuda_visible_devices": GPU_UUID_VISIBILITY, "coco_checkpoint": str(COCO_WEIGHT),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    STAGE_ROOT.mkdir(parents=True, exist_ok=False)
    for relative, expected in source.items():
        destination = STAGE_ROOT / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
        if sha256_file(destination) != expected:
            raise RuntimeError(f"source snapshot hash mismatch: {relative}")
    shutil.copy2(PROTOCOL, STAGE_ROOT / "source_snapshot" / PROTOCOL.name)
    json_dump(STAGE_ROOT / "runtime_lock.json", lock)
    print({k: lock[k] for k in ("status", "projected_total_wall_hours", "projected_total_gpu_hours")}, flush=True)
    return lock


def finish(lock):
    if lock["status"] != "PASS":
        raise RuntimeError("Stage C failed the frozen compute gate")
    charged_gpu_seconds = lock["predecessor_gpu_seconds"]
    deadline = datetime.fromisoformat(lock["stage_started_at"]).timestamp() + 22 * 3600
    for run_id, gpus, command in lock["commands"]:
        check_storage()
        if any(sha256_file(Path(file)) != sha for file, sha in lock["source_sha256"].items()):
            raise RuntimeError("implementation changed after latest runtime lock")
        allotted = min(deadline - time.time(), (132 * 3600 - charged_gpu_seconds) / len(gpus))
        if allotted <= 0:
            raise RuntimeError("Stage C hard budget reached")
        print({"active": run_id, "physical_gpus": gpus, "hard_timeout_seconds": int(allotted)}, flush=True)
        run(run_id, gpus, int(allotted), command)
        guard = successful_guard(run_id, gpus)
        charged_gpu_seconds += guard["elapsed_seconds"] * len(gpus)
        if len(gpus) == 6:
            configuration = read_json(RUN_ROOT / "attempts" / run_id / "launch_config.json")
            if hashlib.sha256(json.dumps(configuration["config"], sort_keys=True).encode()).hexdigest() != lock["config_sha256"][run_id]:
                raise RuntimeError("resolved config changed after acceptance")
            train = read_json(RUN_ROOT / "attempts" / run_id / "summary.json")
            if train["steps"] != 16653 or configuration["shared_initial_parameter_sha256"] != lock["cpu_acceptance"]["shared_initial_parameter_sha256"]:
                raise RuntimeError("final training exposure or shared init changed")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable, "-u", "scripts/export_s16_c.py"], env=env, check=True)
    json_dump(STAGE_ROOT / "result.json", {"status": "COMPLETED", "ended_at": now(), "stage_c_gpu_hours": charged_gpu_seconds / 3600})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--base-smoke", required=True)
    parser.add_argument("--tier1-smoke", required=True)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    args_to_lock = [args.cpu, [args.base_smoke, args.tier1_smoke]]
    lock = freeze_runtime(*args_to_lock)
    try:
        finish(lock)
    except BaseException as error:
        json_dump(STAGE_ROOT / "result.json", {"status": "FAILED_OR_BLOCKED", "recorded_at": now(), "reason": str(error)})
        raise
