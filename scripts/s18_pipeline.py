#!/usr/bin/env python3
"""Run S18 A1 scoring, A2 acceptance, guarded training/evaluation, and handoff."""

import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from run_s16_guarded import run
from run_s18 import config_for
from s18_protocol import (
    CHECKPOINT_SHA, CONDITIONS, EVAL_IDS, EXPOSURES, PHYSICAL_GPUS, PROTOCOL, ROOT, RUN_ROOT, SMOKE_IDS,
    SPEC, STEPS, SWEEP_ID, TRAIN_IDS, check_storage, git_output, guarded_result, json_dump, now, read, sha256_file,
)


SMOKE_STEPS = 20
EVAL_RESERVE_WALL = 2700
EVAL_RESERVE_GPU = 1800
WALL_CAP = SPEC["budgets"]["stage_a2_to_e_wall_hours_max"] * 3600
GPU_CAP = SPEC["budgets"]["stage_a2_to_e_gpu_hours_max"] * 3600


def python_command(script, *args):
    return [sys.executable, "-u", f"scripts/{script}", *args]


def train_command(condition, run_id, smoke=False):
    command = [str(Path(sys.executable).with_name("accelerate")), "launch", "--multi_gpu", "--num_processes", "6",
               "--num_machines", "1", "--mixed_precision", "no", "--main_process_port", "29618",
               "scripts/run_s18.py", "--condition", condition, "--run-id", run_id]
    return command + (["--smoke"] if smoke else [])


def verify_training(
    run_id, condition, steps, smoke, *, run_root=RUN_ROOT, guard_result=guarded_result,
    training_config=config_for, final_epoch=3, capture_conflicts=True, extra_metrics=(),
):
    guard = guard_result(run_id, PHYSICAL_GPUS)
    attempt = run_root/"attempts"/run_id
    summary, config = (read(attempt/f"{name}.json") for name in ("summary", "launch_config"))
    if (summary["status"] != "COMPLETED" or summary["condition"] != condition
            or summary["steps"] != steps or summary["smoke"] != smoke
            or config["config"] != training_config(attempt) or config["detector_init_sha256"] != CHECKPOINT_SHA):
        raise RuntimeError(f"incomplete or incompatible S18 attempt {run_id}")
    records = []
    for rank in range(6):
        path = attempt/f"rank{rank}.jsonl"
        maxima = dict.fromkeys(("memory_max_grad", "projection_max_grad", "id_decoder_max_grad"),0.0)
        events = dict.fromkeys(("nce_anchors", "drops", "suppress_edges"),0)
        if "nce_skipped" in extra_metrics:
            events["nce_skipped"] = 0
        count = 0
        with path.open() as handle:
            for count,line in enumerate(handle,1):
                row = json.loads(line)
                if (row["step"] != count or row["epoch"] != (count-1)//5551+1
                        or not all(math.isfinite(row[k]) for k in ("loss","detr_grad_norm","tracking_grad_norm","lr"))):
                    raise RuntimeError(f"incomplete/nonfinite S18 row {path}:{count}")
                if condition == CONDITIONS[1]:
                    if not all(math.isfinite(row[key]) for key in extra_metrics):
                        raise RuntimeError(f"nonfinite auxiliary metric {path}:{count}")
                    for key in events:
                        if row[key] < 0 or not float(row[key]).is_integer():
                            raise RuntimeError(f"invalid auxiliary count {path}:{count}:{key}")
                        events[key] += row[key]
                    if smoke:
                        for name in maxima:
                            if not math.isfinite(row[name]):
                                raise RuntimeError(f"nonfinite smoke gradient {name}")
                            maxima[name] = max(maxima[name],row[name])
        if count != steps:
            raise RuntimeError(f"wrong rank record count for {path}")
        record = {"rank":rank, "steps":count, "sha256":sha256_file(path)}
        if condition == CONDITIONS[1]:
            record.update(events)
            if smoke:
                if min(maxima.values()) <= 0 or min(events.values()) <= 0:
                    raise RuntimeError(f"missing S18 learning signal, {run_id} rank {rank}: {maxima} {events}")
                record.update(maxima)
                if capture_conflicts:
                    trace = attempt/f"conflicts_rank{rank}.jsonl"
                    record["conflicts_sha256"] = sha256_file(trace)
        records.append(record)
    result = {"run_id":run_id, "condition":condition, "guard":guard, "rank_records":records,
              "summary":summary, "launch_config":config}
    if not smoke:
        evidence = read(attempt/f"epoch{final_epoch}.json")
        if (evidence["cpu_reload_max_abs_difference"] != 0
                or sha256_file(attempt/f"epoch{final_epoch}.pth") != evidence["checkpoint_sha256"]):
            raise RuntimeError(f"end-of-training CPU reload or hash check failed for {run_id}")
        result["final_checkpoint"] = evidence
    return result


def elapsed(start):
    return time.time()-datetime.fromisoformat(start).timestamp()


def freeze(started_at, probes, cpu):
    a2_gpu = 6*sum(p["guard"]["elapsed_seconds"] for p in probes)
    cold_step = [max(p["summary"]["epochs"][0]["gpu_seconds_per_rank"])/SMOKE_STEPS for p in probes]
    train_seconds = sum(cold_step)*STEPS
    wall_hours = (elapsed(started_at)+train_seconds+EVAL_RESERVE_WALL)/3600
    gpu_hours = (a2_gpu+6*train_seconds+EVAL_RESERVE_GPU)/3600
    base, ours = probes
    for probe in probes:
        if (probe["launch_config"]["shared_initial_parameter_sha256"] != cpu["shared_initial_parameter_sha256"]
                or probe["launch_config"]["protocol_sha256"] != sha256_file(PROTOCOL)):
            raise RuntimeError("short probes did not use identical shared initialization")
    if base["summary"]["epochs"][0]["unsharded_sample_sha256"] != ours["summary"]["epochs"][0]["unsharded_sample_sha256"]:
        raise RuntimeError("short probes sampled different clips")
    source = [
        "scripts/run_s18.py","scripts/run_s18_sweep.py","scripts/score_s18_sweep.py","scripts/run_s18_eval.py",
        "scripts/s18_protocol.py","scripts/s18_pipeline.py","scripts/export_s18.py",
        "scripts/run_s16_c.py","scripts/run_s16_c_eval.py","scripts/s16_c_core.py","scripts/run_s16_stage_a.py",
        "scripts/run_s16_guarded.py","scripts/s15_motip_core.py","scripts/run_s15_motip.py","scripts/run_s16_b1.py",
        "scripts/export_s16_c.py","scripts/export_s17.py","tests/test_s16_c.py",
    ]
    lock = {
        "status":"PASS" if wall_hours*3600<=WALL_CAP and gpu_hours*3600<=GPU_CAP else "FAIL_BUDGET",
        "locked_at":now(),"stage_a2_started_at":started_at,"project_commit":git_output(ROOT,"rev-parse","HEAD"),
        "protocol_sha256":sha256_file(PROTOCOL),"detector_init_sha256":CHECKPOINT_SHA,"cpu_acceptance":cpu,
        "a2_probes":probes,"a2_gpu_seconds":a2_gpu,"cold_seconds_per_step_by_arm":cold_step,
        "projected_wall_hours":wall_hours,"projected_gpu_hours":gpu_hours,
        "sweep":read(RUN_ROOT/"a1_sweep/summary.json"),"source_sha256":{name:sha256_file(ROOT/name) for name in source},
        "training_configs":{run_id:config_for(RUN_ROOT/"attempts"/run_id) for run_id in TRAIN_IDS},
        "expected_steps_per_arm":STEPS,"expected_exposures_per_arm":EXPOSURES,
        "commands":{
            "B":[train_command(c,r) for c,r in zip(CONDITIONS,TRAIN_IDS)],
            "C":[python_command("run_s18_eval.py",c,r) for c,r in zip(CONDITIONS,EVAL_IDS)],
            "D_E":python_command("export_s18.py"),
        },
        "environment":{key:os.environ.get(key) for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","CUDA_VISIBLE_DEVICES")},
    }
    for relative, expected in lock["source_sha256"].items():
        dest = RUN_ROOT/"source_snapshot"/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,dest)
        if sha256_file(dest) != expected:
            raise RuntimeError(f"source changed while locking {relative}")
    json_dump(RUN_ROOT/"runtime_lock.json",lock)
    print(json.dumps({k:lock[k] for k in ("status","projected_wall_hours","projected_gpu_hours")}),flush=True)
    if lock["status"] != "PASS":
        raise RuntimeError("A2 compute projection exceeds frozen bounds")
    return lock


def available(lock, charged, cards, reserve_wall, reserve_gpu):
    check_storage()
    for name, sha in lock["source_sha256"].items():
        if sha256_file(ROOT/name) != sha:
            raise RuntimeError(f"locked source changed: {name}")
    limit = int(min(WALL_CAP-elapsed(lock["stage_a2_started_at"])-reserve_wall,(GPU_CAP-charged-reserve_gpu)/cards))
    if limit <= 0:
        raise RuntimeError("S18 budget exhausted")
    return limit


def pipeline():
    guarded_result(SWEEP_ID,[1])
    if not (RUN_ROOT/"a1_sweep/summary.json").is_file():
        subprocess.run(python_command("score_s18_sweep.py"),check=True)
    start = now()
    subprocess.run(python_command("run_s18.py","--cpu-acceptance"),check=True)
    check_storage()
    cpu = read(RUN_ROOT/"cpu_acceptance/summary.json")
    probes = []
    for condition, run_id in zip(CONDITIONS,SMOKE_IDS):
        run(run_id,PHYSICAL_GPUS,900,train_command(condition,run_id,True),RUN_ROOT)
        probes.append(verify_training(run_id,condition,SMOKE_STEPS,True))
    lock = freeze(start,probes,cpu)
    charged = lock["a2_gpu_seconds"]
    recorded = {}
    for condition, run_id, command in zip(CONDITIONS,TRAIN_IDS,lock["commands"]["B"]):
        limit = available(lock,charged,6,EVAL_RESERVE_WALL,EVAL_RESERVE_GPU)
        print(f"Stage B {condition} {run_id}, hard limit {limit}s",flush=True)
        run(run_id,PHYSICAL_GPUS,limit,command,RUN_ROOT)
        attempt = verify_training(run_id,condition,STEPS,False)
        if attempt["launch_config"]["shared_initial_parameter_sha256"] != cpu["shared_initial_parameter_sha256"]:
            raise RuntimeError(f"final shared initialization changed: {run_id}")
        charged += 6*attempt["guard"]["elapsed_seconds"]
        recorded[condition] = attempt
    sample_hashes = [[epoch["unsharded_sample_sha256"] for epoch in record["summary"]["epochs"]] for record in recorded.values()]
    if sample_hashes[0] != sample_hashes[1] or any(len(hashes)!=3 for hashes in sample_hashes):
        raise RuntimeError("training exposure differed between S18 arms")
    json_dump(RUN_ROOT/"training_verification.json",recorded)
    for run_id, command in zip(EVAL_IDS,lock["commands"]["C"]):
        print(f"Stage C {run_id}",flush=True)
        run(run_id,[1],available(lock,charged,1,900,0),command,RUN_ROOT)
        charged += guarded_result(run_id,[1])["elapsed_seconds"]
    ledger = {"a1_gpu_hours":lock["sweep"]["seconds_gpu1"]/3600,"a2_to_e_gpu_hours":charged/3600,
              "a2_to_export_wall_hours":elapsed(start)/3600,"storage":check_storage()}
    json_dump(RUN_ROOT/"resource_ledger.json",ledger)
    subprocess.run(lock["commands"]["D_E"],check=True)
    return {"status":"COMPLETED","stop":"E","ended_at":now(),"a2_to_e_wall_hours":elapsed(start)/3600,**ledger}


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("pipeline parent must hide CUDA")
    outcome = RUN_ROOT/"pipeline_result.json"
    if outcome.exists():
        raise FileExistsError(outcome)
    try:
        result = pipeline()
    except BaseException as error:
        json_dump(outcome,{"status":"FAILED_OR_BLOCKED","ended_at":now(),"reason":repr(error)})
        raise
    json_dump(outcome,result)
