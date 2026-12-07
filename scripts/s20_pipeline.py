#!/usr/bin/env python3
"""Run the guarded S20 attempts and enforce the frozen schedule and stop point."""

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from run_s16_guarded import run
from run_s16_stage_a import json_dump, now
from run_s20 import (
    ENV, EVAL_IDS, PHYSICAL_GPUS, PROTOCOL, ROOT, RUN, SPEC, check_storage, config, read,
    sha256_file, train_command,
)


SMOKE = "s20_a_smoke10_v1"
PROBE = "s20_a_probe100_v1"
TRAIN = "s20_b_train32_v1"
RESERVE_EVALUATION_SECONDS = 2400
RESERVE_TRAIN_SETUP_SECONDS = 180
SCORER = RUN.parents[1]/"envs/s01-motip/bin/python"
SOURCES = ("run_s20.py", "run_s20_eval.py", "s20_pipeline.py", "export_s20.py",
           "run_s16_guarded.py", "run_s16_stage_a.py", "export_s17.py", "run_s15_motip.py",
           "export_s16_c.py", "run_s16_b1.py")


def gpu_records():
    return [read(path) for path in (RUN/"guarded_attempts").glob("*/result.json")]


def charged_seconds():
    return sum(row["elapsed_seconds"]*len(row.get("physical_gpus", [])) for row in gpu_records())


def audit_trial(run_id, steps):
    attempt = RUN/"attempts"/run_id
    rows = []
    records = []
    for rank in range(6):
        path = attempt/f"rank{rank}.jsonl"
        samples = [json.loads(line) for line in path.read_text().splitlines()]
        if len(samples) != steps or any(row["step"] != i or row["rank"] != rank or
                                        not all(math.isfinite(row[key]) for key in ("loss","grad_norm","lr","seconds"))
                                        for i,row in enumerate(samples,1)):
            raise RuntimeError(f"unexpected step coverage or nonfinite records: {path}")
        summary = read(attempt/f"rank{rank}_summary.json")
        if summary["status"] != "COMPLETED" or summary["steps"] != steps:
            raise RuntimeError(f"incomplete rank: {path}")
        rows.append(summary)
        records.append({"path": str(path), "sha256": sha256_file(path)})
    return {"steps_per_rank": steps, "train_seconds": max(x["train_seconds"] for x in rows),
            "peak_allocated_mib": max(x["peak_mib"] for x in rows), "rank_records": records}


def probe(steps, run_id):
    source = read(RUN/"source_audit.json")
    epochs = source["native_schedule"]["epochs"]
    if not run_id.startswith(f"s20_a_{'smoke10' if steps == 10 else 'probe100'}_v"):
        raise RuntimeError("unexpected smoke/probe ID")
    check_storage()
    run(run_id, PHYSICAL_GPUS, 1000, train_command(run_id, epochs, steps), RUN)
    evidence = audit_trial(run_id, steps)
    json_dump(RUN/f"{run_id}_verification.json", evidence)
    print(f"{run_id} passed: {evidence}", flush=True)


def lock(smoke, probe_id, started):
    source = read(RUN/"source_audit.json")
    smoke_report = read(RUN/f"{smoke}_verification.json")
    measurement = read(RUN/f"{probe_id}_verification.json")
    sec_step = measurement["train_seconds"] / 100
    elapsed = time.time() - started
    charged = charged_seconds()
    native = source["native_schedule"]["epochs"]
    candidates = sorted({native,12,10,8,6}, reverse=True)
    estimates = []
    for epochs in candidates:
        cfg = config(epochs, source)
        train_sec = cfg["steps_per_epoch"]*epochs*sec_step + RESERVE_TRAIN_SETUP_SECONDS
        wall = (elapsed+train_sec+RESERVE_EVALUATION_SECONDS)/3600
        gpu = (charged+train_sec*6+RESERVE_EVALUATION_SECONDS)/3600
        estimates.append(dict(epochs=epochs, wall_hours=wall, gpu_hours=gpu))
    budget = SPEC["budgets"]
    acceptable = [item for item in estimates if item["wall_hours"] <= budget["wall_hours_target_max"]
                  and item["gpu_hours"] <= budget["gpu_hours_target_max"]]
    snapshots = {}
    for filename in SOURCES:
        source_path = ROOT/"scripts"/filename
        target = RUN/"source_snapshot"/"scripts"/filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target)
        snapshots[f"scripts/{filename}"] = sha256_file(target)
    data = {"status": "PASS" if acceptable else "BUDGET_GATE_NOT_MET", "locked_at": now(),
            "project_commit": source["project_commit"], "source_audit_sha256": sha256_file(RUN/"source_audit.json"),
            "protocol_sha256": sha256_file(PROTOCOL), "source_sha256": snapshots,
            "smoke": {"id":smoke, **smoke_report}, "probe": {"id":probe_id, **measurement},
            "seconds_per_step": sec_step, "estimates": estimates, "candidate_ladder_as_written":[native,12,10,8,6],
            "timing_basis": "full 100-step wall, includes production resizing, CPU data and GPU synchronization",
            "evaluation_wall_and_gpu_seconds_reserved": RESERVE_EVALUATION_SECONDS,
            "training_setup_seconds_reserved": RESERVE_TRAIN_SETUP_SECONDS,
            "environment": source["environment"], "coco": source["coco"], "train_coco": source["train_coco"],
            "stage_a_repairs": read(RUN/"stage_a_repairs.json"),
            "trackeval_source": str(Path(SCORER).parents[3]/"third_party/MOTIP/TrackEval"),
            "scoring_python": str(SCORER)}
    if acceptable:
        choice = acceptable[0]
        cfg = config(choice["epochs"], source)
        data.update(selected=choice, training_config=cfg, training_command=train_command(TRAIN,cfg["epochs"],0))
    if (RUN/"runtime_lock.json").exists():
        raise FileExistsError("runtime_lock already exists")
    json_dump(RUN/"runtime_lock.json",data)
    print(f"S20 schedule estimates: {estimates}; selected: {data.get('selected')}", flush=True)
    return data


def guarded(run_id, indices, command, started, reserve=0):
    b = SPEC["budgets"]
    wall_left = b["hard_stop_wall_hours_max"]*3600 - (time.time()-started) - reserve
    gpu_left = (b["hard_stop_gpu_hours_max"]*3600 - charged_seconds() - reserve)/len(indices)
    limit = int(min(wall_left,gpu_left))
    if limit <= 0:
        raise RuntimeError("S20 hard budget exhausted")
    for filename, expected in read(RUN/"runtime_lock.json")["source_sha256"].items():
        if sha256_file(ROOT/filename)!=expected:
            raise RuntimeError(f"source changed after runtime lock: {filename}")
    source = read(RUN/"source_audit.json")
    from run_s20 import UPSTREAM, git_output
    if (git_output(UPSTREAM,"rev-parse","HEAD") != source["upstream_commit"]
            or git_output(UPSTREAM,"status","--porcelain","-uno")):
        raise RuntimeError("pinned OC-SORT checkout changed")
    check_storage()
    run(run_id, indices, limit, command, RUN)


def finish(status, stage, started, reason=None):
    outcome = {"status": status,"stop_stage": stage,"ended_at": now(),
               "wall_hours": (time.time()-started)/3600,"gpu_hours": charged_seconds()/3600,"reason":reason,
               "attempts":gpu_records(),"storage":check_storage()}
    json_dump(RUN/"pipeline_result.json",outcome)


def execute(smoke, probe_id, started):
    stage = "A"
    with (RUN/".pipeline.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            locked = lock(smoke, probe_id, started)
            if locked["status"] != "PASS":
                finish("STOPPED",stage,started,locked["status"])
                subprocess.run([str(SCORER),str(ROOT/"scripts/export_s20.py"),"stopped"],check=True)
                return
            stage = "B"
            guarded(TRAIN, PHYSICAL_GPUS, locked["training_command"], started, RESERVE_EVALUATION_SECONDS)
            epochs = locked["training_config"]["epochs"]
            steps = epochs*locked["training_config"]["steps_per_epoch"]
            verification = audit_trial(TRAIN,steps)
            import torch
            from run_s20 import experiment

            checkpoint = RUN/"attempts"/TRAIN/"final.pth"
            saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
            model = experiment().get_model()
            model.load_state_dict(saved["model"],strict=True)
            if saved["epoch"]!=epochs or saved["step"]!=steps or any(
                not torch.equal(value,saved["model"][name]) for name,value in model.state_dict().items()
            ):
                raise RuntimeError("CPU checkpoint reload differs")
            verification.update(checkpoint=str(checkpoint),checkpoint_sha256=sha256_file(checkpoint),
                                checkpoint_reload_max_abs_difference=0.0, epochs=epochs,
                                sample_exposure=steps*locked["training_config"]["batch"],
                                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
            json_dump(RUN/"training_verification.json",verification)
            stage = "C"
            for index,run_id in enumerate(EVAL_IDS):
                guarded(run_id,[1],[str(ENV/"bin/python"),str(ROOT/"scripts/run_s20_eval.py"),str(index)],started)
            stage = "D/E"
            subprocess.run([str(ENV/"bin/python"),str(ROOT/"scripts/export_s20.py"),"replay"],check=True)
            subprocess.run([str(SCORER),str(ROOT/"scripts/export_s20.py"),"score"],check=True)
            finish("COMPLETED","E",started)
            subprocess.run([str(SCORER),str(ROOT/"scripts/export_s20.py"),"finalize"],check=True)
        except Exception as error:
            finish("FAILED",stage,started,str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action",required=True)
    pre = sub.add_parser("probe")
    pre.add_argument("steps",type=int,choices=(10,100))
    pre.add_argument("run_id")
    main = sub.add_parser("execute")
    main.add_argument("smoke")
    main.add_argument("probe")
    main.add_argument("started",type=float)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("the S20 controller must start with CUDA disabled")
    if args.action == "probe":
        probe(args.steps,args.run_id)
    else:
        execute(args.smoke,args.probe,args.started)
