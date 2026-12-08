#!/usr/bin/env python3
"""Carry the Stage B policy into test35 packaging and local SportsMOT evaluation."""

import csv
import fcntl
import math
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np

from export_s20 import cache_arrays
from s24_assets import B0, B0M, B1, B2, BASE, DIM, EXT_ARMS, GRID, PHYSICAL_GPUS, PROTOCOL, ROOT, RUN, SCORER, SEEDS, SPEC, external_root, key, metadata, now, read, sequence_data, sha256_file
from s24_guard import BUDGET, assert_budget, command, distribute, parallel, run_cpu, storage, usage, waves, write_record

INDOMAIN=tuple((condition,seed) for seed in SEEDS for condition in (B1,B2))
GIB=1024**3


class ResourceLimit(RuntimeError):
    pass


def wait_result(path):
    while not path.is_file():
        assert_budget()
        time.sleep(5)
    return read(path)


def launch_assets(scope,detector,action,version):
    root=external_root(scope,detector)
    data=metadata(scope)
    if action=="detect":
        weights={s:x["frames"] for s,x in data.items()}
    else:
        weights={s:read(root/"detections"/s/"summary.json")["boxes"] for s in data}
    split=distribute(data,weights)
    write_record(RUN/f"{scope}_{detector}_{action}_{version}_plan.json",dict(scope=scope,detector=detector,
                 action=action,shards=split,weights=weights))
    group=[(f"s24_{scope}_{detector}_{action}_g{gpu}_{version}",gpu,
           command("s24_assets",action,scope,detector,gpu,*seqs)) for gpu,seqs in split.items() if seqs]
    parallel(group)
    result={}
    for seq,item in data.items():
        det=read(root/"detections"/seq/"summary.json")
        p=Path(det["path"])
        if det["gt_read"] or det["detector"]!=detector or det["frames"]!=item["frames"] or sha256_file(p)!=det["sha256"]:
            raise RuntimeError(f"detector coverage changed: {scope}/{seq}")
        result[seq]=dict(detection=det)
        if action=="extract":
            folder=root/"tokens"/seq
            token=read(folder/"summary.json")
            boxes,offsets,feat=sequence_data(scope,seq,detector)
            arrays=cache_arrays(p,det)
            want=np.r_[0,np.cumsum([len(arrays.get(i,())) for i in range(1,item["frames"]+1)])]
            expected=np.concatenate([arrays[i] for i in range(1,item["frames"]+1) if i in arrays])
            if (token["gt_read"] or token["frames"]!=item["frames"] or token["cache_sha256"]!=det["sha256"]
                    or sha256_file(folder/"tokens.npy")!=token["tokens_sha256"]
                    or sha256_file(folder/"index.npz")!=token["index_sha256"] or not np.array_equal(offsets,want)
                    or not np.array_equal(boxes,expected) or feat.shape!=(len(boxes),49,DIM) or feat.dtype!=np.float16):
                raise RuntimeError(f"token coverage or lineage mismatch: {scope}/{seq}")
            result[seq]["token"]=token
    out=dict(status="COMPLETE",gt_read=False,scope=scope,detector=detector,sequences=result,
             frames=sum(item["frames"] for item in data.values()),boxes=sum(x["detection"]["boxes"] for x in result.values()))
    write_record(RUN/f"{scope}_{detector}_{action}_{version}_coverage.json",out)
    return out


def estimate_tokens(scope,detector):
    root=external_root(scope,detector)
    return sum(read(path)["boxes"] for path in (root/"detections").glob("*/summary.json")) * GRID * GRID * DIM * 2


def has_space(extra,reserve=1*GIB):
    disk=storage(fresh=True)
    return (disk["used_bytes"]+extra+reserve<BUDGET["extra_storage_gib_max"]*GIB
            and disk["free_bytes"]-extra-reserve>=BUDGET["minimum_remaining_free_gib"]*GIB)


def release_tokens(scope,detector,reason):
    # Only reclaim S24-generated, verified features after their current use has completed.
    root=external_root(scope,detector)/"tokens"
    if not root.exists():
        return
    record=RUN/"retired_features"/scope/detector
    record.mkdir(parents=True)
    entries={}
    for folder in sorted(root.iterdir()):
        summary=read(folder/"summary.json")
        path=folder/"tokens.npy"
        if sha256_file(path)!=summary["tokens_sha256"]:
            raise RuntimeError("attempt to reclaim unverified S24 features")
        entries[folder.name]=dict(sha256=summary["tokens_sha256"],bytes=path.stat().st_size)
        path.unlink()
        folder.rename(record/folder.name)
    root.rmdir()
    write_record(record/"retirement.json",dict(reason=reason,entries=entries,scope=scope,detector=detector,
                                              source_images_and_detections_retained=True))


def plan_rollouts(arms,scope,preset,jurisdiction,detector,label):
    jobs=[]
    for condition,seed in arms:
        gpu=-1 if condition==B0 else PHYSICAL_GPUS[sum(j["physical_gpu"]!=-1 for j in jobs)%6]
        name=f"s24_{label}_{key(condition,seed)}_v1"
        cmd=command("s24_track","run",condition,seed,gpu,jurisdiction,detector,"--scope",scope,
                    "--preset",preset,"--attempt",name)
        jobs.append(dict(run_id=name,condition=condition,seed=seed,physical_gpu=gpu,command=cmd,preset=preset))
    write_record(RUN/f"{label}_plan.json",jobs)
    for j in jobs:
        if j["physical_gpu"]==-1:
            run_cpu(j["command"],f"{j['run_id']}_native")
    waves([(j["run_id"],j["physical_gpu"],j["command"]) for j in jobs if j["physical_gpu"]!=-1])
    return jobs


def pack_test(jobs,policy,seqmap):
    root=RUN.parents[1]/"submissions"/"s24"
    root.mkdir(parents=True,exist_ok=True)
    out={}
    tracks=metadata("test")
    for j in jobs:
        run=j["run_id"]
        status=read(RUN/"rollouts"/run/"summary.json")
        if status["gt_read"] or status["scope"]!="test" or set(status["sequences"])!=set(seqmap):
            raise RuntimeError("test35 receipt coverage or GT boundary differs")
        path=root/f"{key(j['condition'],j['seed'])}_{policy}.zip"
        rows_total,events=0,{}
        ids={}
        with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for seq in seqmap:
                trajectory=Path(status["trackers"])/f"{seq}.txt"
                record=status["sequences"][seq]
                if trajectory.stat().st_size==0 or sha256_file(trajectory)!=record["sha256"]:
                    raise RuntimeError(f"empty or changed test trajectory: {run}/{seq}")
                pairs=set()
                idset=set()
                with trajectory.open() as f:
                    for row in csv.reader(f):
                        frame,ident=int(row[0]),int(row[1])
                        geom=list(map(float,row[2:6]))
                        if (len(row)!=10 or not 1<=frame<=tracks[seq]["frames"] or ident<1 or (frame,ident) in pairs
                                or not all(math.isfinite(x) for x in geom) or min(geom[2:])<=0):
                            raise RuntimeError("invalid MOT submission row")
                        pairs.add((frame,ident))
                        idset.add(ident)
                if len(pairs)!=record["rows"]:
                    raise RuntimeError("test35 row count differs")
                rows_total+=len(pairs)
                ids[seq]=len(idset)
                for mode,n in record["assignments"].items():
                    events[mode]=events.get(mode,0)+n
                archive.writestr(f"{seq}.txt",trajectory.read_bytes())
        with zipfile.ZipFile(path) as archive:
            if set(archive.namelist())!={s+".txt" for s in seqmap} or archive.testzip() is not None:
                raise RuntimeError("submission ZIP roster or CRC differs")
        out[run]=dict(path=str(path),sha256=sha256_file(path),bytes=path.stat().st_size,frames=sum(x["frames"] for x in tracks.values()),
                      trajectories=sum(ids.values()),rows=rows_total,mean_track_length=rows_total/sum(ids.values()),
                      assignments=events if j["condition"]!=B0 else None,preset=policy,
                      condition=j["condition"],seed=j["seed"],gt_read=False)
    if len(out)!=len(EXT_ARMS):
        raise RuntimeError("updated Stage C roster incomplete")
    write_record(RUN/"test35_package_manifest.json",dict(status="PACKAGES_VERIFIED",n_sequences=len(seqmap),
        sequence_map_sha256=sha256_file(RUN/"acquisition/dancetrack/official_test_seqmap.txt"),
        selected_policy=policy,packages=out,official_online_result="NOT_SUBMITTED",public_gt=False))


def stage_c(policy):
    scope="test"
    seqmap=(RUN/"acquisition/dancetrack/official_test_seqmap.txt").read_text().split()[1:]
    if len(seqmap)!=35 or set(seqmap)!=set(metadata(scope)):
        raise RuntimeError("test35 official sequence map and official images differ")
    if B0M not in SPEC["phase2_stage_c_test35_policy"]["arms_to_package"] or len(EXT_ARMS)!=9:
        raise RuntimeError("updated test35 B0_KALMAN_MATCHED roster missing")
    launch_assets(scope,"s21","detect","v1")
    if not has_space(estimate_tokens(scope,"s21")):
        raise ResourceLimit("test35 token writing would exceed S24 disk budget")
    launch_assets(scope,"s21","extract","v1")
    jobs=plan_rollouts(EXT_ARMS,scope,policy,"dance","s21","test35")
    pack_test(jobs,policy,seqmap)
    return dict(status="COMPLETED",packages=len(jobs),policy=policy)


def sports_training(detector):
    plans={}
    smoke=[]
    for (condition,seed),gpu in zip(INDOMAIN,PHYSICAL_GPUS):
        name=key(condition,seed)
        cmd=command("s24_train",condition,seed,detector,gpu)
        plans[name]=dict(condition=condition,seed=seed,detector=detector,physical_gpu=gpu,command=cmd)
        smoke.append((f"s24_d_smoke_{name}_v1",gpu,[*cmd,"--smoke","100"]))
    write_record(RUN/"sports_training_plan.json",plans)
    parallel(smoke)
    from s24_train import SportsTraining
    from s23_train import training_size
    projections=[]
    for name,p in plans.items():
        row=read(RUN/"sports_training_smoke"/name/"summary.json")
        if row["steps"]!=100:
            raise RuntimeError("SportsMOT finite smoke has wrong step coverage")
        size=SportsTraining(p["condition"],p["seed"],detector)
        steps=training_size(p["condition"],size)[2]
        projections.append(row["elapsed_seconds"]*steps/100*1.3)
    spent=usage()
    estimate=dict(wall_hours=(spent["wall_seconds"]+max(projections)+2200)/3600,
                  gpu_hours=(spent["gpu_seconds"]+sum(projections)+5000)/3600)
    write_record(RUN/"sports_training_projection.json",estimate)
    if estimate["wall_hours"]>BUDGET["hard_stop_wall_hours"] or estimate["gpu_hours"]>BUDGET["hard_stop_gpu_hours"]:
        raise ResourceLimit("remaining hard compute budget insufficient for SportsMOT train45 six-arm wave")
    parallel([(f"s24_d_train_{name}_v1",p["physical_gpu"],p["command"]) for name,p in plans.items()])
    cal=[]
    for name,p in plans.items():
        row=read(RUN/"sports_training"/name/"summary.json")
        if row["cpu_reload_difference"]!=0 or sha256_file(Path(row["checkpoint"]))!=row["checkpoint_sha256"]:
            raise RuntimeError("SportsMOT final checkpoint failed immutable CPU reload check")
        f,n=p["condition"],p["seed"]
        gpu=p["physical_gpu"]
        cal.append((f"s24_d_cal_{name}_v1",gpu,command("s24_track","calibrate",f,n,gpu,"sports",detector)))
    parallel(cal)
    for name in plans:
        chosen=read(RUN/"sports_calibration"/name/"summary.json")
        if chosen["dev_val_test_read"] or len(chosen["suffixes"])!=5:
            raise RuntimeError("SportsMOT calibration invalid")
    return plans


def stage_d(policy):
    launch_assets("sports_val","coco","detect","v1")
    run_cpu(command("s24_detector_gate",python=SCORER),"sports_detector_cpu")
    gate=read(RUN/"sports_detector_gate.json")
    detector=gate["selected"]
    if detector!="coco":
        launch_assets("sports_val",detector,"detect","v1")
    launch_assets("sports_train",detector,"detect","v1")
    size_val=estimate_tokens("sports_val",detector)
    size_train=estimate_tokens("sports_train",detector)
    if not has_space(size_val+size_train):
        if (RUN/"test35_package_manifest.json").exists():
            release_tokens("test","s21","Test packages verified, reclaim S24 test embeddings for SportsMOT")
    if not has_space(size_val):
        raise ResourceLimit("SportsMOT val45 embeddings exceed the S24 data disk cap")
    fit_can_fit_after_val_release=has_space(size_train)
    keep_both=has_space(size_val+size_train)
    val_first=launch_assets("sports_val",detector,"extract","v1")
    plan_rollouts(EXT_ARMS,"sports_val",policy,"dance",detector,"sports_zero")
    run_cpu(command("export_s24","sports_zero",python=SCORER),"sports_zero_official")
    if not fit_can_fit_after_val_release:
        return dict(status="PARTIAL_RESOURCE_BUDGET",zero_shot_conditions=len(EXT_ARMS),in_domain_conditions=0,
                    reason="SportsMOT train45 embedding cache exceeds data budget even after releasing val45 features",
                    selection=gate)
    if not keep_both:
        release_tokens("sports_val",detector,"Keep one verified SportsMOT embedding split at a time")
    launch_assets("sports_train",detector,"extract","v1")
    sports_training(detector)
    if not keep_both:
        release_tokens("sports_train",detector,"Training and train-only suffix calibration complete")
        val_next=launch_assets("sports_val",detector,"extract","v2")
        equal=all(x["token"]["tokens_sha256"]==val_next["sequences"][seq]["token"]["tokens_sha256"]
                  for seq,x in val_first["sequences"].items())
        write_record(RUN/"sports_val_feature_reproduction.json",dict(status="EXACT" if equal else "DIFFERENT",
                     per_sequence_expected=len(val_first["sequences"])))
        if not equal:
            raise RuntimeError("re-extracted val45 feature bytes differ from zero-shot inputs")
    plan_rollouts(INDOMAIN,"sports_val",policy,"sports",detector,"sports_in")
    run_cpu(command("export_s24","sports_in",python=SCORER),"sports_in_official")
    return dict(status="COMPLETED",zero_shot_conditions=len(EXT_ARMS),in_domain_conditions=len(INDOMAIN),
                selection=gate,train45_tuning_only=True)


def finish(states):
    spent=usage()
    write_record(RUN/"pipeline_result.json",dict(status="COMPLETED" if all(x["status"]=="COMPLETED" for x in states.values()) else "PARTIAL",
                 stop_stage="E",ended_at=now(),stages=states,wall_hours=spent["wall_seconds"]/3600,
                 gpu_hours=spent["gpu_seconds"]/3600,storage=storage(fresh=True)))


def lock_sources():
    first=read(RUN/"phase_b_plan.json")
    if first["protocol_sha256"]!=sha256_file(PROTOCOL) or first["inputs_sha256"]!=sha256_file(RUN/"source_audit.json"):
        raise RuntimeError("Phase B inputs changed before transfer")
    for filename,digest in first["source_sha256"].items():
        if sha256_file(ROOT/filename)!=digest or sha256_file(RUN/"phase_b_sources"/filename)!=digest:
            raise RuntimeError(f"Phase B source changed after closure: {filename}")
    names=("s24_acquire","s24_transfer","s24_train","s24_detector_gate","s24_report","export_s17",
           "s24_assets","s24_track","s24_guard","export_s24")
    records={}
    for name in names:
        filename=f"scripts/{name}.py"
        target=RUN/"phase2_sources"/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/filename,target)
        records[filename]=sha256_file(target)
    selector=read(RUN/"phase_b_gate.json")
    write_record(RUN/"phase2_runtime_lock.json",dict(status="PASS",checked_at=now(),source_sha256=records,
                 protocol_sha256=first["protocol_sha256"],phase_b_gate_sha256=sha256_file(RUN/"phase_b_gate.json"),
                 selected=selector["picked"],test35_submit_to_server=False,
                 sports_official_split_subset=["train","val"],source_artifact_compatibility_repairs=1,
                 cache_management="Reclaim only verified S24 test or SportsMOT tokens as needed; retain source/detector SHA and receipts."))


def execute():
    with (RUN/".transfer.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/"pipeline_result.json").exists():
            raise RuntimeError("S24 transfer already has an immutable terminal report")
        states={}
        phase=wait_result(RUN/"phase_b_result.json")
        states["B"]=phase
        stage="B"
        try:
            if phase["status"]=="COMPLETED":
                lock_sources()
                for stage,package,fn in (("C","dancetrack",stage_c),("D","sportsmot",stage_d)):
                    data=wait_result(RUN/"acquisition"/package/"result.json")
                    if data["status"]!="AVAILABLE":
                        states[stage]=dict(status=data["status"],reason=data.get("reason"))
                        continue
                    print("S24 Stage",stage,"starting with",phase["selected"],flush=True)
                    try:
                        states[stage]=fn(phase["selected"])
                    except ResourceLimit as exc:
                        states[stage]=dict(status="BLOCKED_RESOURCE_BUDGET",reason=str(exc))
                    write_record(RUN/f"stage_{stage.lower()}_result.json",states[stage])
        except Exception as exc:
            states[stage]=dict(status="FAILED",reason=str(exc))
            finish(states)
            run_cpu(command("s24_report",python=SCORER),"stage_e_report",False)
            raise
        finish(states)
        run_cpu(command("s24_report",python=SCORER),"stage_e_report",False)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("Stage C/D controller starts with CUDA disabled")
    execute()
