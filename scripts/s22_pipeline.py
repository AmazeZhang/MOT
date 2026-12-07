#!/usr/bin/env python3
"""Run the locked S22 engineering gates, parallel training, dev8 scoring, and stop."""

import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from s22_assets import CONDITIONS,DIM,ENV,GRID,PHYSICAL_GPUS,PROTOCOL,ROOT,RUN,SCORER,json_dump,now,read,sha256_file
from s22_guard import BUDGET,assert_budget,parallel,storage,usage
from s22_model import parameter_counts
from s22_track import SHARED_INFERENCE
from s22_train import BATCH,EPOCHS,FRAME_STRIDE,LR,LOSS_WEIGHTS,PAST,SEED,TrainSequences

ASSIGNED = dict(zip(CONDITIONS,(4,1,2,3)))
SOURCES = ("s22_assets","s22_model","s22_train","s22_track","s22_guard","s22_pipeline","export_s22",
           "export_s20","run_s20","run_s16_stage_a","run_s16_guarded","export_s16_c","run_s16_b1","run_s15_motip")
ENCODERS = CONDITIONS[1:]


def command(file,*args,python=ENV):
    return [str(python),str(ROOT/"scripts"/(file+".py")),*map(str,args)]


def await_extraction():
    expected = [RUN/"guards"/f"s22_a_extract_g{gpu}_v1"/"result.json" for gpu in PHYSICAL_GPUS]
    while True:
        records = [read(path) if path.exists() else None for path in expected]
        if any(item is not None and item["status"]!="COMPLETED" for item in records):
            raise RuntimeError("one of the required extraction shards failed; inspect archived guards")
        if all(item is not None for item in records):
            break
        assert_budget()
        if usage()["wall_seconds"]>5400:
            raise RuntimeError("extraction failed to close within its engineering allocation")
        time.sleep(5)
    from s22_assets import sequence_data
    src = read(RUN/"source_audit.json")
    expected = src["sequences"]["train"]|src["sequences"]["dev"]
    if {path.name for path in (RUN/"tokens").iterdir() if path.is_dir()}!=set(expected):
        raise RuntimeError("token sequence coverage differs")
    records=[]
    for seq,item in expected.items():
        base=RUN/"tokens"/seq
        row=read(base/"summary.json")
        det=item["detection"]
        if (row["frames"]!=det["frames"] or row["boxes"]!=det["boxes"]
                or row["cache_sha256"]!=det["sha256"] or row["extractor_sha256"]!=src["backbone"]["sha256"]
                or row["gt_read"] or sha256_file(base/"index.npz")!=row["index_sha256"]
                or sha256_file(base/"tokens.npy")!=row["tokens_sha256"]):
            raise RuntimeError(f"invalid token provenance {seq}")
        boxes,offset,feature=sequence_data(seq)
        if (len(offset)!=det["frames"]+1 or offset[-1]!=len(boxes) or feature.shape!=(len(boxes),GRID*GRID,DIM)
                or str(feature.dtype)!="float16"):
            raise RuntimeError(f"invalid token geometry {seq}")
        records.append(row)
    disk=storage()
    if (disk["used_bytes"]>BUDGET["extra_storage_gib_max"]*2**30
            or disk["free_bytes"]<BUDGET["minimum_remaining_free_gib"]*2**30):
        raise RuntimeError("completed extraction exceeds S22 storage limits")
    json_dump(RUN/"token_coverage.json",dict(status="PASS",records=records,cutoff=.10,gt_read=False,storage=disk))
    print("S22 40-sequence token coverage verified",flush=True)


def trial_jobs():
    smoke={}
    for i,name in enumerate(ENCODERS,1):
        run_id=f"s22_a_train{i}_smoke100_v1"
        gpu=ASSIGNED[name]
        smoke[name]=(run_id,gpu,command("s22_train","train",name,run_id,gpu,"--smoke",100))
    prefix={}
    for i,name in enumerate(CONDITIONS):
        run_id=f"s22_a_prefix{i}_v1"
        gpu=ASSIGNED[name]
        prefix[name]=(run_id,gpu,command("s22_track",name,run_id,gpu,"--smoke"))
    return smoke,prefix


def freeze():
    src=read(RUN/"source_audit.json")
    hashes={}
    for name in SOURCES:
        key=f"scripts/{name}.py"
        dst=RUN/"source_snapshot"/key
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/key,dst)
        hashes[key]=sha256_file(dst)
    counts=parameter_counts(ENCODERS)
    ratio=abs(counts[ENCODERS[0]]/counts[ENCODERS[-1]]-1)
    if ratio>.05:
        raise RuntimeError("B1/X trainable capacity differs by more than 5%")
    smoke,prefix=trial_jobs()
    parallel(list(smoke.values()))
    parallel(list(prefix.values()))
    training={}
    evaluation={}
    pace={}
    sizes=TrainSequences()
    expected_updates=math.ceil(len(sizes.fit)/BATCH)*EPOCHS
    for i,(name,(run_id,gpu,_)) in enumerate(smoke.items(),1):
        evidence=read(RUN/"train"/run_id/"summary.json")
        if evidence["steps"]!=100 or evidence["parameters"]!=counts[name]:
            raise RuntimeError("training smoke coverage/count mismatch")
        pace[name]=evidence["elapsed_seconds"]/100
        slot=f"s22_b_arm{i}_v1"
        training[name]=dict(run_id=slot,physical_gpu=gpu,command=command("s22_train","train",name,slot,gpu),
                            optimizer_steps=expected_updates,fit_items_per_epoch=len(sizes.fit))
    ep={}
    for i,(name,(run_id,gpu,_)) in enumerate(prefix.items()):
        row=read(RUN/"prefix_smoke"/run_id/"summary.json")
        proof=row["sequence_results"]["dancetrack0001"]["prefix"]
        if proof["frames"]!=200 or proof["suffix_removed_frames"]<1 or row["gt_read"]:
            raise RuntimeError("invalid physical prefix smoke coverage")
        ep[name]=row["elapsed_seconds"]/(703+200)
        slot=f"s22_c_rollout{i}_v1"
        evaluation[name]=dict(run_id=slot,physical_gpu=gpu,command=command("s22_track",name,slot,gpu))
    elapsed=usage()
    train=[expected_updates*speed*1.25 for speed in pace.values()]
    evals=[(7565+8*200)*speed*1.25 for speed in ep.values()]
    estimated_wall=(elapsed["wall_seconds"]+max(train)+max(evals)+900)/3600
    estimated_gpu=(elapsed["gpu_seconds"]+sum(train)+sum(evals)+600)/3600
    calibration="s22_b_static_calibrate_v1"
    lock=dict(status="PASS",locked_at=now(),project_commit=src["project_commit"],
              protocol_sha256=sha256_file(PROTOCOL),source_sha256=hashes,
              feature_origin=src["backbone"],source_audit_sha256=sha256_file(RUN/"source_audit.json"),
              feature_manifest_sha256=sha256_file(RUN/"token_coverage.json"),
              extraction_guard_sha256=sha256_file(RUN/"extraction_controller_snapshot.py"),
              count=counts,base_full_capacity_relative_error=ratio,
              stage_a_smoke={name:run_id for name,(run_id,_,_) in smoke.items()},
              stage_a_prefix={name:run_id for name,(run_id,_,_) in prefix.items()},
              training=training,evaluation=evaluation,calibration_run_id=calibration,
              calibration_command=command("s22_train","calibrate",calibration,ASSIGNED[CONDITIONS[0]]),
              recipe=dict(seed=SEED,epochs=EPOCHS,optimizer="AdamW",batch=BATCH,lr=LR,min_lr=LR*.10,
                          decay="cosine",fit_frame_stride=FRAME_STRIDE,historical_offsets=PAST,
                          loss_weights=LOSS_WEIGHTS,augmentation="synthetic local strip; y2 pseudo masks only on train32",
                          held_back_sequences=sorted({seq for seq,_ in sizes.calibrate}),
                          held_back_rule="last 128 frames in every eighth train-only sequence; prefix excludes the suffix"),
              inference=SHARED_INFERENCE,
              training_projection=dict(estimated_wall_hours=estimated_wall,estimated_gpu_hours=estimated_gpu,
                                       train_seconds_per_step=pace,time_reserve_multiplier=1.25),
              software=src["environment"],
              checkpoint_policy="exact fixed final epoch, zero CPU reload difference")
    if estimated_wall>BUDGET["wall_hours_target_max"] or estimated_gpu>BUDGET["gpu_hours_target_max"]:
        lock.update(status="BUDGET_GATE_NOT_MET")
    json_dump(RUN/"runtime_lock.json",lock)
    print("S22 resolved lock",lock["status"],"wall h",estimated_wall,"GPUh",estimated_gpu,"counts",counts,flush=True)
    return lock


def verify_sources(lock):
    if sha256_file(PROTOCOL)!=lock["protocol_sha256"] or sha256_file(RUN/"source_audit.json")!=lock["source_audit_sha256"]:
        raise RuntimeError("protocol or input lock changed")
    for path,want in lock["source_sha256"].items():
        if sha256_file(ROOT/path)!=want or sha256_file(RUN/"source_snapshot"/path)!=want:
            raise RuntimeError(f"source mismatch after lock: {path}")


def finish(status,stage,reason=None):
    spent=usage()
    json_dump(RUN/"pipeline_result.json",dict(status=status,stop_stage=stage,ended_at=now(),reason=reason,
                  wall_hours=spent["wall_seconds"]/3600,gpu_hours=spent["gpu_seconds"]/3600,storage=storage()))


def execute():
    stage="A"
    with (RUN/".pipeline.lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/"runtime_lock.json").exists() or (RUN/"pipeline_result.json").exists():
            raise FileExistsError("S22 pipeline already has an immutable execution record")
        try:
            await_extraction()
            lock=freeze()
            if lock["status"]!="PASS":
                finish("PARTIAL","A",lock["status"])
                subprocess.run(command("export_s22","partial",python=SCORER),check=True)
                return
            verify_sources(lock)
            stage="B"
            jobs=[(x["run_id"],x["physical_gpu"],x["command"]) for x in lock["training"].values()]
            jobs.append((lock["calibration_run_id"],ASSIGNED[CONDITIONS[0]],lock["calibration_command"]))
            parallel(jobs)
            for name,info in lock["training"].items():
                got=read(RUN/"train"/info["run_id"]/"summary.json")
                if (got["steps"]!=info["optimizer_steps"] or got["cpu_reload_difference"]!=0
                        or got["samples"]!=info["fit_items_per_epoch"]*EPOCHS):
                    raise RuntimeError(f"training verification failed {name}")
            stage="C"
            verify_sources(lock)
            parallel([(x["run_id"],x["physical_gpu"],x["command"]) for x in lock["evaluation"].values()])
            stage="D"
            subprocess.run(command("export_s22","score",python=SCORER),check=True)
            stage="E"
            assert_budget()
            finish("COMPLETED","E")
            subprocess.run(command("export_s22","finalize",python=SCORER),check=True)
        except Exception as error:
            finish("FAILED",stage,str(error))
            subprocess.run(command("export_s22","partial",python=SCORER),check=False)
            raise


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("S22 controller starts with CUDA hidden")
    execute()
