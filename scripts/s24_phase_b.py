#!/usr/bin/env python3
"""Launch S24's authorized zero-update Phase B independently of external downloads."""

import fcntl
import os
from pathlib import Path
import shutil
import time

from s24_assets import B0M, B_ARMS, BASE, RECAL, STRICT, PHYSICAL_GPUS, PROTOCOL, ROOT, RUN, SCORER, SPEC, key, now, read, sha256_file
from s24_guard import assert_budget, command, ready, run_cpu, waves, write_record


def plan():
    source=read(RUN/"source_audit.json")
    if source["protocol_sha256"]!=sha256_file(PROTOCOL) or source["status"]!="PASS":
        raise RuntimeError("input audit does not match the updated S24 protocol")
    stage_sources=("s24_phase_b","s24_assets","s24_guard","s24_track","export_s24","s23_track","s23_model",
                   "s22_track","s22_model","s22b_model","s22b_track","s22b_assets","s23_assets",
                   "run_s16_stage_a","run_s16_guarded","s22_train","run_s15_motip","run_s16_b1",
                   "export_s16_c","export_s20","run_s20","export_s23")
    hashes={}
    for module in stage_sources:
        filename=f"scripts/{module}.py"
        target=RUN/"phase_b_sources"/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/filename,target)
        hashes[filename]=sha256_file(target)
    since=float((RUN/"started_epoch").read_text())
    preflight={gpu:ready(gpu,since) for gpu in PHYSICAL_GPUS}
    calibrations=[]
    for i,(condition,seed) in enumerate(B_ARMS):
        gpu=PHYSICAL_GPUS[i%6]
        run=f"s24_b_cal{i:02d}_v1"
        calibrations.append(dict(run_id=run,condition=condition,seed=seed,physical_gpu=gpu,
                                 command=command("s24_track","calibrate",condition,seed,gpu,"dance","s21")))
    cases={}
    for scope in ("dev","val"):
        jobs=[]
        for preset,arms in ((BASE,((B0M,0),)), (RECAL,B_ARMS),(STRICT,B_ARMS)):
            for condition,seed in arms:
                gpu=PHYSICAL_GPUS[len(jobs)%6]
                run=f"s24_b_{scope}_{preset.lower()}_{key(condition,seed)}_v1"
                jobs.append(dict(run_id=run,scope=scope,condition=condition,seed=seed,preset=preset,physical_gpu=gpu,
                    command=command("s24_track","run",condition,seed,gpu,"dance","s21","--scope",scope,"--preset",preset,"--attempt",run)))
        cases[scope]=jobs
    return dict(created_at=now(),project_commit=source["project_commit"],source_sha256=hashes,
                protocol_sha256=source["protocol_sha256"],inputs_sha256=sha256_file(RUN/"source_audit.json"),
                preflight=preflight,calibration=calibrations,evaluation=cases,external_download_dependency=False,
                zero_gradient_steps=True,strict_emission_retains_low_state_updates=True,
                strict_calibration="identical threshold tuples from RECAL_PENALIZED",
                preset_tie="lower B2 high-overlap IDSW, then higher mean HOTA, then preset name",
                promotion_requires_reduced_high_overlap_against_paired_B1=True,
                test35_arms=list(SPEC["phase2_stage_c_test35_policy"]["arms_to_package"]))


def execute():
    with (RUN/".phase_b.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any((RUN/f).exists() for f in ("phase_b_plan.json","phase_b_result.json")):
            raise FileExistsError("immutable Phase B attempt already exists")
        if not (RUN/"started_epoch").exists():
            first = min((RUN/f).stat().st_mtime for f in ("acquire_dance.log","acquire_sports.log"))
            (RUN/"started_epoch").write_text(str(first))
        try:
            assert_budget()
            locked=plan()
            write_record(RUN/"phase_b_plan.json",locked)
            print("S24 Stage B: eight penalized fit-free train32 calibrations",flush=True)
            waves([(x["run_id"],x["physical_gpu"],x["command"]) for x in locked["calibration"]])
            for x in locked["calibration"]:
                value=read(RUN/"calibration"/key(x["condition"],x["seed"])/"summary.json")
                if value["dev_val_test_read"] or len(value["suffixes"])!=4:
                    raise RuntimeError("calibration accessed unauthorised inputs")
            print("S24 Stage B: 17 fresh dev8 and 17 fresh val25 rollouts",flush=True)
            for scope,items in locked["evaluation"].items():
                waves([(j["run_id"],j["physical_gpu"],j["command"]) for j in items])
                run_cpu(command("export_s24",f"phase_b_{scope}",python=SCORER),f"phase_b_{scope}_official")
            run_cpu(command("export_s24","select",python=SCORER),"phase_b_gate")
        except Exception as error:
            write_record(RUN/"phase_b_result.json",dict(status="FAILED",detail=str(error),ended_at=now()))
            raise
        write_record(RUN/"phase_b_result.json",dict(status="COMPLETED",ended_at=now(),
                     selected=read(RUN/"phase_b_gate.json")["picked"]))
        print("S24 Stage B complete",flush=True)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("Phase B controller CUDA must be disabled")
    execute()
