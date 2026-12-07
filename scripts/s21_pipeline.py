#!/usr/bin/env python3
"""Guard S21 Stage A and run only the arms admitted by its runtime lock."""

import argparse
import ast
import fcntl
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import run_s16_guarded
from run_s16_stage_a import command_postflight
import run_s20 as shared
from run_s21 import (
    CANDIDATES, COCO, ENV, MOT, PHYSICAL_GPUS, POLICY, PROTOCOL, ROOT, RUN, SCORER, SPEC,
    STARTED, WORLD, git_output, json_dump, now, resolve, sha256_file, train_command,
)

BUDGET = SPEC["budgets"]
SOURCES = (
    "run_s21.py","s21_pipeline.py","run_s21_eval.py","export_s21.py","run_s20.py",
    "s20_pipeline.py","export_s20.py","run_s16_guarded.py","run_s16_stage_a.py",
    "export_s17.py","export_s16_c.py","run_s15_motip.py","run_s16_b1.py",
)
GPU_LIMIT_PREFIX = "an allowlisted GPU is occupied: "
DEV_INFERENCE_RESERVE = 1200
CPU_EXPORT_RESERVE = 600
TRAIN_SETUP_RESERVE = 180


def read(path):
    return shared.read(path)


def budget_start():
    return float(STARTED.read_text())


def gpu_results():
    return [read(p) for p in sorted((RUN/"guarded_attempts").glob("*/result.json"))]


def gpu_seconds():
    return sum(a["elapsed_seconds"]*len(a.get("physical_gpus",[])) for a in gpu_results())


def storage():
    free = shutil.disk_usage(RUN).free
    mot = Path(SPEC["upstream"]["mot17_crowd_init_source"]["expected_storage"])
    extra = mot.stat().st_size if mot.is_file() else 0
    used = extra+sum(path.stat().st_size for path in RUN.rglob("*") if path.is_file())
    if free < BUDGET["minimum_remaining_free_gib"]*2**30 or used > BUDGET["extra_storage_gib_max"]*2**30:
        raise RuntimeError("storage cap or free-space reserve exceeded")
    return dict(bytes_used=used,bytes_free=free)


def postflight_with_settle(run_id,root):
    deadline = time.monotonic()+SPEC["gpu_safety"]["postflight_utilization_only_retry_seconds"]
    samples = root/"preflights"/f"{run_id}.postflight_utilization_samples.jsonl"
    while True:
        try:
            command_postflight(run_id,root)
            return
        except RuntimeError as exc:
            message = str(exc)
            if not message.startswith(GPU_LIMIT_PREFIX):
                raise
            rows = ast.literal_eval(message[len(GPU_LIMIT_PREFIX):])
            with samples.open("a") as handle:
                handle.write(json.dumps(dict(checked_at=now(),gpu_snapshot=rows,violation="idle"))+"\n")
            if any(row["memory_used_mib"]>256 for row in rows) or time.monotonic()>=deadline:
                raise
            time.sleep(min(3,max(0,deadline-time.monotonic())))


def guarded(run_id,indices,command,maximum=None):
    wall_left = BUDGET["hard_stop_wall_hours"]*3600-(time.time()-budget_start())
    gpu_left = (BUDGET["hard_stop_gpu_hours"]*3600-gpu_seconds())/len(indices)
    limit = int(min(wall_left,gpu_left,maximum if maximum is not None else wall_left))
    if limit<=0:
        raise RuntimeError("hard compute budget exhausted")
    storage()
    run_s16_guarded.command_postflight = postflight_with_settle
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    run_s16_guarded.run(run_id,indices,limit,command,RUN)


def rank_evidence(run_id,steps):
    records = []
    attempt = RUN/"attempts"/run_id
    for rank in range(WORLD):
        path = attempt/f"rank{rank}.jsonl"
        count = 0
        with path.open() as handle:
            for count,line in enumerate(handle,1):
                row = json.loads(line)
                if (row["rank"]!=rank or row["step"]!=count or not all(
                    math.isfinite(row[k]) for k in ("loss","grad_norm","lr","seconds")
                )):
                    raise RuntimeError(f"invalid rank telemetry {path}:{count}")
        result = read(attempt/f"rank{rank}_summary.json")
        if count!=steps or result["steps"]!=steps or result["status"]!="COMPLETED":
            raise RuntimeError(f"incomplete rank {rank}: {count}/{steps}")
        records.append(dict(result,path=str(path),sha256=sha256_file(path)))
    return dict(run_id=run_id,steps_per_rank=steps,rank_records=records,
                seconds=max(r["train_seconds"] for r in records),max_allocated_mib=max(r["peak_mib"] for r in records),
                max_reserved_mib=max(r["peak_reserved_mib"] for r in records))


def run_trial(run_id,params,steps):
    config_path = RUN/"configs"/f"{run_id}.json"
    if config_path.exists():
        raise FileExistsError(config_path)
    json_dump(config_path,params)
    try:
        guarded(run_id,PHYSICAL_GPUS,train_command(run_id,config_path,steps),maximum=900)
    except subprocess.CalledProcessError:
        path = RUN/"guarded_attempts"/run_id/"stdout.log"
        log = path.read_text(errors="replace").lower()
        acceptable = ("cuda out of memory","outofmemoryerror","nonfinite loss",
                      "nonfinite gradient","bf16 is unsupported")
        after = read(RUN/"preflights"/f"{run_id}.after.json")
        if after["status"]!="PASS" or after["new_kernel_gpu_errors"] or not any(reason in log for reason in acceptable):
            raise
        return dict(run_id=run_id,status="PRECISION_REJECTED",reason=next(s for s in acceptable if s in log))
    result = rank_evidence(run_id,steps)
    result["status"] = "PASS" if result["max_allocated_mib"]<=24.5*1024 else "PRECISION_REJECTED"
    return result


def probes():
    source = read(RUN/"source_audit.json")
    base = MOT if MOT in source["checkpoint_audit"] else COCO
    epochs = POLICY["arms"][base]["epoch_ladder_descending"][0]
    attempted = []
    for idx,candidate in enumerate(CANDIDATES,1):
        cfg = resolve(base,epochs,candidate)
        smoke = run_trial(f"s21_a_p{idx}_smoke10_v1",cfg,10)
        attempted.append(smoke)
        json_dump(RUN/"probes_in_progress.json",attempted)
        print(f"{smoke['run_id']}: {smoke['status']}",flush=True)
        if smoke["status"]!="PASS":
            continue
        timing = run_trial(f"s21_a_p{idx}_probe100_v1",cfg,100)
        attempted.append(timing)
        json_dump(RUN/"probes_in_progress.json",attempted)
        if timing["status"]=="PASS":
            record = dict(status="PASS",candidate=candidate,probe_init=base,attempts=attempted,chosen_timing=timing)
            json_dump(RUN/"precision_probe.json",record)
            print(f"Stage A selected {candidate['precision']} / batch {candidate['batch_global']}; "
                  f"100 steps in {timing['seconds']:.2f}s, peak {timing['max_allocated_mib']:.0f} MiB",flush=True)
            return
    json_dump(RUN/"precision_probe.json",dict(status="PRECISION_GATE_NOT_MET",attempts=attempted))


def verify_sources(lock):
    if sha256_file(PROTOCOL)!=lock["protocol_sha256"] or sha256_file(RUN/"source_audit.json")!=lock["source_audit_sha256"]:
        raise RuntimeError("protocol or source audit changed after lock")
    for path,expected in lock["source_sha256"].items():
        if sha256_file(ROOT/path)!=expected or sha256_file(RUN/"source_snapshot"/path)!=expected:
            raise RuntimeError(f"source changed: {path}")
    if (git_output(shared.UPSTREAM,"rev-parse","HEAD")!=SPEC["upstream"]["detector_code_commit"]
            or git_output(shared.UPSTREAM,"status","--porcelain","-uno")):
        raise RuntimeError("pinned OC-SORT checkout changed")


def freeze_runtime():
    source = read(RUN/"source_audit.json")
    probe = read(RUN/"precision_probe.json")
    if probe["status"]!="PASS":
        result = dict(status=probe["status"],locked_at=now(),probe=probe,protocol_sha256=sha256_file(PROTOCOL))
        json_dump(RUN/"runtime_lock.json",result)
        return result
    sec_step = probe["chosen_timing"]["seconds"]/100
    candidate = probe["candidate"]
    priced = []
    mot_ready = MOT in source["checkpoint_audit"]
    candidates = [
        [(MOT,16),(COCO,24)],[(MOT,16)],[(MOT,12)],
    ] if mot_ready else [[(COCO,epochs)] for epochs in POLICY["arms"][COCO]["epoch_ladder_descending"]]
    selected = []
    for choices in candidates:
        configurations = [resolve(arm,epochs,candidate) for arm,epochs in choices]
        effort = sum(cfg["epochs"]*cfg["steps_per_epoch"]*sec_step+TRAIN_SETUP_RESERVE for cfg in configurations)
        wall = time.time()-budget_start()+effort+len(choices)*DEV_INFERENCE_RESERVE+CPU_EXPORT_RESERVE
        gpu = gpu_seconds()+WORLD*effort+len(choices)*DEV_INFERENCE_RESERVE
        feasible = wall<=3600*BUDGET["wall_hours_target_max"] and gpu<=3600*BUDGET["gpu_hours_target_max"]
        priced.append(dict(arms=choices,projected_wall_hours=wall/3600,projected_gpu_hours=gpu/3600,eligible=feasible))
        if not selected and feasible:
            selected = configurations
    source_hashes = {}
    for filename in SOURCES:
        name = f"scripts/{filename}"
        dst = RUN/"source_snapshot"/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dst)
        source_hashes[name] = sha256_file(dst)
    scorer_inventory = subprocess.check_output([str(SCORER),"-c",
        "import importlib.metadata as m,json,sys; "
        "print(json.dumps({'python':sys.version,'packages':dict(sorted((d.metadata['Name'],d.version) "
        "for d in m.distributions() if d.metadata['Name']))}))"],text=True)
    scorer_root = RUN.parents[1]/"third_party/MOTIP"
    addresses = {}
    for cfg in selected:
        name = cfg["condition"]
        stem = "mot17ch" if cfg["arm"]==MOT else "cocoext"
        bid = f"s21_b_{stem}_v1"
        cid = f"s21_c_{stem}_dev8_v1"
        path = RUN/"configs"/f"{bid}.json"
        json_dump(path,cfg)
        addresses[name] = dict(training_config=cfg,train_run_id=bid,eval_run_id=cid,
                               config_path=str(path),train_config_sha256=sha256_file(path),
                               training_command=train_command(bid,path,0),
                               eval_command=[str(ENV/"bin/python"),str(ROOT/"scripts/run_s21_eval.py"),name,"dev"])
    result = dict(
        status="PASS" if selected else "BUDGET_GATE_NOT_MET",locked_at=now(),
        project_commit=source["project_commit"],source_sha256=source_hashes,
        protocol_sha256=sha256_file(PROTOCOL),source_audit_sha256=sha256_file(RUN/"source_audit.json"),
        probe=probe,budget_candidates=priced,seconds_per_step=sec_step,arms=addresses,
        training_order=list(addresses),checkpoint_audit=source["checkpoint_audit"],
        eval_wall_seconds_reserved_per_arm=DEV_INFERENCE_RESERVE,cpu_scoring_seconds_reserved=CPU_EXPORT_RESERVE,
        train_setup_seconds_reserved_per_arm=TRAIN_SETUP_RESERVE,
        training_environment=source["training_environment"],
        cuda_allocator="expandable_segments:True",
        scoring_environment=json.loads(scorer_inventory),scoring_python=str(SCORER),
        trackeval_repo_commit=git_output(scorer_root,"rev-parse","HEAD"),
        trackeval_tree=git_output(scorer_root,"rev-parse","HEAD:TrackEval"),
        gate_resolution={
            "absolute_thresholds_checked_jointly":[0.30,0.60],
            "per_sequence_wins_vs_s17_at":0.30,
            "selected_optional_cache_arm":"only jointly passing threshold; choose highest DetA, then crowd DetA and condition name",
        },
    )
    if (RUN/"runtime_lock.json").exists():
        raise FileExistsError("runtime lock already exists")
    json_dump(RUN/"runtime_lock.json",result)
    print("S21 budget lock:", priced, "selected",list(addresses),flush=True)
    return result


def verify_training(arm):
    import torch
    from run_s21 import experiment

    torch.set_num_threads(4)
    cfg = arm["training_config"]
    steps = cfg["steps_per_epoch"]*cfg["epochs"]
    evidence = rank_evidence(arm["train_run_id"],steps)
    path = RUN/"attempts"/arm["train_run_id"]/"final.pth"
    saved = torch.load(path,map_location="cpu",weights_only=True)
    model = experiment().get_model()
    model.load_state_dict(saved["model"],strict=True)
    if saved["epoch"]!=cfg["epochs"] or saved["step"]!=steps or any(
        not torch.equal(value,saved["model"][name]) for name,value in model.state_dict().items()
    ):
        raise RuntimeError("final EMA checkpoint CPU reload differs")
    evidence.update(checkpoint=str(path),checkpoint_sha256=sha256_file(path),checkpoint_reload_max_abs_difference=0.0,
                    epochs=cfg["epochs"],primary_image_exposures=steps*cfg["batch_global"],
                    trainable_params=sum(param.numel() for param in model.parameters() if param.requires_grad))
    json_dump(RUN/f"{arm['train_run_id']}_verification.json",evidence)


def cache_if_allowed(lock):
    gate = read(RUN/"foundation_gates.json")
    reason = "FOUNDATION_GATE_NOT_MET"
    record = {}
    if gate["decision"]=="FOUNDATION_GATE_MET":
        condition = gate["best_condition"]
        arm = lock["arms"][condition]
        results = {row["run_id"]:row for row in gpu_results()}
        dev_time = results[arm["eval_run_id"]]["elapsed_seconds"]
        ratio = SPEC["data"]["train_frames"]/SPEC["data"]["eval_frames"]
        expected_seconds = 1.25*dev_time*ratio+180
        wall_remaining = BUDGET["wall_hours_target_max"]*3600-(time.time()-budget_start())
        gpu_remaining = BUDGET["gpu_hours_target_max"]*3600-gpu_seconds()
        record = dict(condition=condition,projected_seconds=expected_seconds,
                      target_wall_remaining_seconds=wall_remaining,target_gpu_remaining_seconds=gpu_remaining)
        reason = "INSUFFICIENT_TARGET_BUDGET"
        if expected_seconds+300<=min(wall_remaining,gpu_remaining):
            verify_sources(lock)
            run_id = arm["eval_run_id"].replace("_dev8_","_train32_")
            guarded(run_id,[1],[str(ENV/"bin/python"),str(ROOT/"scripts/run_s21_eval.py"),condition,"train"])
            summary_file = RUN/"attempts"/run_id/"summary.json"
            summary = read(summary_file)
            if (summary["scope"]!="train" or summary["gt_read_by_inference"] or len(summary["sequences"])!=32
                    or sum(x["frames"] for x in summary["sequences"].values())!=34231):
                raise RuntimeError("optional train cache failed coverage or data boundary")
            record.update(status="COMPLETED",run_id=run_id,summary_path=str(summary_file))
    if "status" not in record:
        record.update(status="NOT_RUN",reason=reason)
    json_dump(RUN/"optional_train_cache.json",record)


def finish(status,stage,reason=None):
    result = dict(status=status,stop_stage=stage,ended_at=now(),wall_hours=(time.time()-budget_start())/3600,
                  gpu_hours=gpu_seconds()/3600,attempts=gpu_results(),reason=reason)
    try:
        result["storage"] = storage()
    except RuntimeError as error:
        result["storage_error"] = str(error)
    json_dump(RUN/"pipeline_result.json",result)


def export(action,interpreter=SCORER):
    subprocess.run([str(interpreter),str(ROOT/"scripts/export_s21.py"),action],check=True)


def execute():
    stage = "A"
    with (RUN/".pipeline.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/"runtime_lock.json").exists():
            raise FileExistsError("S21 already attempted Stage B resolution")
        try:
            lock = freeze_runtime()
            if lock["status"]!="PASS":
                finish("PARTIAL",stage,lock["status"])
                export("partial")
                return
            stage = "B"
            for arm in lock["arms"].values():
                verify_sources(lock)
                if sha256_file(Path(arm["config_path"]))!=arm["train_config_sha256"]:
                    raise RuntimeError("locked run config changed")
                guarded(arm["train_run_id"],PHYSICAL_GPUS,arm["training_command"])
                verify_training(arm)
            stage = "C"
            for arm in lock["arms"].values():
                verify_sources(lock)
                guarded(arm["eval_run_id"],[1],arm["eval_command"])
            export("replay",ENV/"bin/python")
            stage = "D"
            verify_sources(lock)
            export("score")
            cache_if_allowed(lock)
            stage = "E"
            finish("COMPLETED",stage)
            export("finalize")
        except Exception as error:
            finish("FAILED",stage,str(error))
            if stage!="E":
                export("partial")
            raise


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("probes","execute"))
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("the S21 controller must start without CUDA")
    {"probes":probes,"execute":execute}[args.action]()
