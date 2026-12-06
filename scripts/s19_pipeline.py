#!/usr/bin/env python3
"""Run the frozen S19 short-test gate and continue serially through Stage E."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from run_s16_guarded import run
from run_s19 import (
    CHECKPOINT_SHA, CONDITIONS, EPOCHS, EVAL_IDS, EXPOSURES, EXTRA_METRICS, PHYSICAL_GPUS, PROTOCOL, ROOT,
    RUN_ROOT, SAVE_EPOCHS, SMOKE_IDS, SMOKE_STEPS, SPEC, STEPS, TRAIN_IDS, check_environment, check_storage,
    config_for, environment, guarded_result, json_dump, now, read, sha256_file,
)
from s18_pipeline import elapsed, python_command, verify_training
from s18_protocol import git_output


GPU_CAP = SPEC["budgets"]["stage_a_to_e_gpu_hours_max"] * 3600
WALL_CAP = SPEC["budgets"]["stage_a_to_e_wall_hours_max"] * 3600
EVAL_RESERVE_WALL = 2700
EVAL_RESERVE_GPU = 1800
EXPORT_RESERVE_WALL = 900
FAILED_SMOKE_ID = "s19_a_base20_v1"
SOURCES = (
    "scripts/run_s19.py", "scripts/run_s19_eval.py", "scripts/s19_pipeline.py", "scripts/export_s19.py",
    "scripts/run_s18.py", "scripts/run_s18_eval.py", "scripts/s18_protocol.py", "scripts/s18_pipeline.py",
    "scripts/export_s18.py", "scripts/export_s17.py", "scripts/export_s16_c.py", "scripts/export_s16_report.py",
    "scripts/run_s16_c.py", "scripts/run_s16_c_eval.py", "scripts/s16_c_core.py", "scripts/run_s16_guarded.py",
    "scripts/run_s16_stage_a.py", "scripts/s15_motip_core.py", "scripts/run_s15_motip.py",
    "scripts/run_s16_b1.py", "tests/test_s16_c.py",
)


def training_command(condition, run_id, smoke=False):
    command = [str(Path(sys.executable).with_name("accelerate")), "launch", "--multi_gpu", "--num_processes", "6",
               "--num_machines", "1", "--mixed_precision", "no", "--main_process_port", "29619",
               "scripts/run_s19.py", "--condition", condition, "--run-id", run_id]
    return command + (["--smoke"] if smoke else [])


def verify_attempt(run_id, condition, smoke):
    return verify_training(
        run_id, condition, SMOKE_STEPS if smoke else STEPS, smoke, run_root=RUN_ROOT,
        guard_result=guarded_result, training_config=config_for, final_epoch=EPOCHS, capture_conflicts=False,
        extra_metrics=EXTRA_METRICS,
    )


def verify_sources(digests):
    for name, expected in digests.items():
        if sha256_file(ROOT/name) != expected or sha256_file(RUN_ROOT/"source_snapshot"/name) != expected:
            raise RuntimeError(f"locked source changed: {name}")


def freeze(started_at, source, dependencies, cpu, probes, repair):
    verify_sources(source)
    check_environment()
    for probe in probes:
        cfg = probe["launch_config"]
        if (cfg["shared_initial_parameter_sha256"] != cpu["shared_initial_parameter_sha256"]
                or cfg["protocol_sha256"] != sha256_file(PROTOCOL)):
            raise RuntimeError("smoke arms did not preserve the accepted shared initialization")
    short_epochs = [probe["summary"]["epochs"][0] for probe in probes]
    if short_epochs[0]["unsharded_sample_sha256"] != short_epochs[1]["unsharded_sample_sha256"]:
        raise RuntimeError("smoke arms sampled different clips")
    charged = 6 * sum(probe["guard"]["elapsed_seconds"] for probe in probes)
    if repair is not None:
        charged += len(repair["failed_guard"]["physical_gpus"])*repair["failed_guard"]["elapsed_seconds"]
    ratios = [max(epoch["gpu_seconds_per_rank"]) / SMOKE_STEPS for epoch in short_epochs]
    seconds = sum(ratios) * STEPS
    startup = sum(max(0, p["guard"]["elapsed_seconds"]-max(e["gpu_seconds_per_rank"])) for p,e in zip(probes,short_epochs))
    projected_wall = elapsed(started_at) + seconds + startup + EVAL_RESERVE_WALL
    projected_gpu = charged + 6*(seconds+startup) + EVAL_RESERVE_GPU
    lock = {
        "status": "PASS" if projected_wall <= WALL_CAP and projected_gpu <= GPU_CAP else "FAIL_BUDGET",
        "locked_at": now(), "stage_a_started_at": started_at, "project_commit": git_output(ROOT,"rev-parse","HEAD"),
        "protocol_sha256": sha256_file(PROTOCOL), "detector_init_sha256": CHECKPOINT_SHA,
        "source_sha256": source, "dependency_snapshot": dependencies, "cpu_acceptance": cpu, "a_probes": probes,
        "charged_a_gpu_seconds": charged, "cold_seconds_per_step_by_arm": ratios, "stage_a_repair": repair,
        "projected_wall_hours": projected_wall/3600, "projected_gpu_hours": projected_gpu/3600,
        "evaluation_wall_reserve_seconds": EVAL_RESERVE_WALL, "evaluation_gpu_reserve_seconds": EVAL_RESERVE_GPU,
        "expected_steps_per_arm": STEPS, "expected_exposures_per_arm": EXPOSURES,
        "checkpoint_epochs": SAVE_EPOCHS, "evaluation_checkpoint_epoch": EPOCHS,
        "training_configs": {r:config_for(RUN_ROOT/"attempts"/r) for r in TRAIN_IDS},
        "commands": {
            "B": [training_command(c,r) for c,r in zip(CONDITIONS,TRAIN_IDS)],
            "C": [python_command("run_s19_eval.py",c,r) for c,r in zip(CONDITIONS,EVAL_IDS)],
            "D_E": python_command("export_s19.py"),
        },
    }
    json_dump(RUN_ROOT/"runtime_lock.json", lock)
    print(json.dumps({k:lock[k] for k in ("status","projected_wall_hours","projected_gpu_hours")}),flush=True)
    if lock["status"] != "PASS":
        raise RuntimeError("S19 projection exceeds its frozen budget")
    return lock


def available(lock, charged, cards, wall_reserve, gpu_reserve):
    verify_sources(lock["source_sha256"])
    check_environment()
    check_storage()
    cap = int(min(WALL_CAP-elapsed(lock["stage_a_started_at"])-wall_reserve,
                  (GPU_CAP-charged-gpu_reserve)/cards))
    if cap <= 0:
        raise RuntimeError("S19 frozen budget exhausted")
    return cap


def pipeline(started_at, repair):
    check_storage()
    sha = {name:sha256_file(ROOT/name) for name in SOURCES}
    for name in SOURCES:
        destination = RUN_ROOT/"source_snapshot"/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,destination)
    verify_sources(sha)
    dependencies = {"observed_at":now(), "environment":environment()}
    json_dump(RUN_ROOT/"environment_before_stage_a.json", dependencies)
    subprocess.run(python_command("run_s19.py","--cpu-acceptance"),check=True)
    cpu = read(RUN_ROOT/"cpu_acceptance/summary.json")
    probes = []
    for condition, run_id in zip(CONDITIONS,SMOKE_IDS):
        verify_sources(sha)
        run(run_id,PHYSICAL_GPUS,900,training_command(condition,run_id,True),RUN_ROOT)
        probes.append(verify_attempt(run_id,condition,True))
    lock = freeze(started_at,sha,dependencies,cpu,probes,repair)
    charged = lock["charged_a_gpu_seconds"]
    trained = {}
    for condition, run_id, command in zip(CONDITIONS,TRAIN_IDS,lock["commands"]["B"]):
        limit = available(lock,charged,6,EVAL_RESERVE_WALL,EVAL_RESERVE_GPU)
        print(f"Stage B {condition} {run_id}, hard limit {limit}s",flush=True)
        run(run_id,PHYSICAL_GPUS,limit,command,RUN_ROOT)
        verified = verify_attempt(run_id,condition,False)
        if verified["launch_config"]["shared_initial_parameter_sha256"] != cpu["shared_initial_parameter_sha256"]:
            raise RuntimeError(f"S19 initial weights changed in {run_id}")
        stage = RUN_ROOT/"attempts"/run_id
        saved = {path.name for path in stage.glob("epoch*.pth")}
        if saved != {f"epoch{epoch}.pth" for epoch in SAVE_EPOCHS}:
            raise RuntimeError(f"Unexpected checkpoint set in {run_id}: {saved}")
        retained = read(stage/"epoch4.json")
        if sha256_file(stage/"epoch4.pth") != retained["checkpoint_sha256"]:
            raise RuntimeError("intermediate checkpoint SHA mismatch")
        verified["retained_intermediate_checkpoint"] = retained
        trained[condition] = verified
        charged += 6*verified["guard"]["elapsed_seconds"]
    epochs = [record["summary"]["epochs"] for record in trained.values()]
    if len(epochs[0]) != EPOCHS or len(epochs[1]) != EPOCHS or any(
        first["unsharded_sample_sha256"] != second["unsharded_sample_sha256"] or first["lr_groups"] != second["lr_groups"]
        for first,second in zip(*epochs)
    ):
        raise RuntimeError("S19 sampler or LR parity failed")
    json_dump(RUN_ROOT/"training_verification.json",trained)
    for run_id, command in zip(EVAL_IDS,lock["commands"]["C"]):
        print(f"Stage C {run_id}, epoch6 only",flush=True)
        run(run_id,[1],available(lock,charged,1,EXPORT_RESERVE_WALL,0),command,RUN_ROOT)
        charged += guarded_result(run_id,[1])["elapsed_seconds"]
    ledger = {"a_to_e_gpu_hours": charged/3600, "a_to_export_wall_hours": elapsed(started_at)/3600,
              "storage":check_storage()}
    json_dump(RUN_ROOT/"resource_ledger.json",ledger)
    subprocess.run(lock["commands"]["D_E"],check=True)
    return {"status":"COMPLETED","stop":"E","ended_at":now(),"a_to_e_wall_hours":elapsed(started_at)/3600,**ledger}


def archive_stage_a_failure():
    if (RUN_ROOT/"runtime_lock.json").exists() or (RUN_ROOT/"attempts"/FAILED_SMOKE_ID).exists():
        raise RuntimeError("the compatibility retry is limited to a smoke failure before optimization")
    failed = read(RUN_ROOT/"guarded_attempts"/FAILED_SMOKE_ID/"result.json")
    post = read(RUN_ROOT/"preflights"/f"{FAILED_SMOKE_ID}.after.json")
    outcome = read(RUN_ROOT/"pipeline_result.json")
    log = RUN_ROOT/"guarded_attempts"/FAILED_SMOKE_ID/"stdout.log"
    if (failed["status"]!="FAILED" or outcome["status"]!="FAILED_OR_BLOCKED" or post["status"]!="PASS"
            or post["new_kernel_gpu_errors"] or "runtime dependency snapshot changed" not in log.read_text()):
        raise RuntimeError("failure is outside the authorized dependency-check repair")
    archive = RUN_ROOT/"stage_a_attempt_v1"
    archive.mkdir(exist_ok=False)
    observed = read(RUN_ROOT/"environment_before_stage_a.json")["observed_at"]
    for name in ("environment_before_stage_a.json","source_snapshot","cpu_acceptance","pipeline_result.json"):
        (RUN_ROOT/name).rename(archive/name)
    repair = {
        "status":"RETRY_BEFORE_OPTIMIZATION","failed_guard":failed,"original_artifacts":str(archive),
        "repair":"Compare canonical dependency identities before accelerator initialization and retain runtime/build descriptions in the snapshot.",
        "first_short_attempt":FAILED_SMOKE_ID,"retry_short_attempt":SMOKE_IDS[0],"archive_at":now(),
    }
    json_dump(RUN_ROOT/"stage_a_repair.json",repair)
    return observed,repair


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("S19 pipeline parent must hide CUDA")
    cli = argparse.ArgumentParser()
    cli.add_argument("--retry-stage-a",action="store_true")
    args = cli.parse_args()
    if args.retry_stage_a:
        started,repair = archive_stage_a_failure()
    else:
        RUN_ROOT.mkdir(parents=True,exist_ok=False)
        started,repair = now(),None
    result = RUN_ROOT/"pipeline_result.json"
    try:
        outcome = pipeline(started,repair)
    except BaseException as error:
        json_dump(result,{"status":"FAILED_OR_BLOCKED","ended_at":now(),"reason":repr(error)})
        raise
    json_dump(result,outcome)
