#!/usr/bin/env python3
"""Run S22 workers concurrently with target-only preflight and a shared hard budget."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from run_s16_guarded import terminate_group
from run_s16_stage_a import (
    GPU_PCI_BUS_IDS,GPU_UUIDS,PHYSICAL_GPUS,QUARANTINED_GPU5,kernel_gpu_errors,proc_gpu_inventory,
)
from s22_assets import ENV,ROOT,RUN,SPEC,json_dump,now,read,sha256_file

BUDGET = SPEC["budgets"]
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def write_record(path,payload):
    temporary = path.with_suffix(".tmp")
    json_dump(temporary,payload)
    temporary.replace(path)


def hardware_mapping():
    observed = {r["index"]:(r["uuid"],r["pci_bus_id"]) for r in proc_gpu_inventory()}
    actual = {i:observed.get(i) for i in PHYSICAL_GPUS}
    expected = {i:(GPU_UUIDS[i],GPU_PCI_BUS_IDS[i]) for i in PHYSICAL_GPUS}
    if (actual!=expected or 0 not in observed
            or observed.get(5)!=(QUARANTINED_GPU5["uuid"],QUARANTINED_GPU5["pci_bus_id"])):
        raise RuntimeError("GPU PCI/UUID inventory changed")
    return actual


def nvidia(index,query):
    uuid = GPU_UUIDS[index]
    result = subprocess.run(["nvidia-smi","-i",uuid,query,"--format=csv,noheader,nounits"],
                            text=True,capture_output=True,check=True,timeout=8)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def target_state(index):
    mapping = hardware_mapping()
    attrs = nvidia(index,"--query-gpu=index,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu")
    if len(attrs)!=1:
        raise RuntimeError("unexpected targeted device response")
    idx,uuid,pci,total,used,utilization = [item.strip() for item in attrs[0].split(",")]
    pci = pci.lower().replace("00000000:","0000:")
    if int(idx)!=index or (uuid,pci)!=mapping[index]:
        raise RuntimeError("targeted PCI/UUID mapping changed")
    apps = nvidia(index,"--query-compute-apps=gpu_uuid,pid,process_name,used_memory")
    return dict(index=index,uuid=uuid,pci=pci,memory_total_mib=int(total),
                memory_used_mib=int(used),utilization_percent=int(utilization),compute_apps=apps)


def idle(index,since=None):
    found = kernel_gpu_errors(since)
    if found:
        raise RuntimeError(f"GPU hardware error gate: {found[-5:]}")
    state = target_state(index)
    if state["compute_apps"] or state["memory_used_mib"]>256:
        raise RuntimeError(f"assigned GPU {index} is occupied: {state}")
    return state


def usage():
    result = {"wall_seconds":time.time()-int((RUN/"started_epoch").read_text()),"gpu_seconds":0.0}
    for folder in (RUN/"guards").glob("*"):
        terminal = folder/"result.json"
        launch = folder/"launch.json"
        if terminal.is_file():
            row = read(terminal)
            result["gpu_seconds"] += row.get("gpu_seconds",0)
        elif launch.is_file():
            row = read(launch)
            result["gpu_seconds"] += max(0,time.time()-row["launch_epoch"])
    return result


def storage():
    disk = shutil.disk_usage(RUN)
    used = sum(p.stat().st_size for p in RUN.rglob("*") if p.is_file())
    return dict(used_bytes=used,free_bytes=disk.free)


def assert_budget():
    spent = usage()
    if spent["wall_seconds"]>=BUDGET["hard_stop_wall_hours"]*3600 or spent["gpu_seconds"]>=BUDGET["hard_stop_gpu_hours"]*3600:
        raise RuntimeError("S22 hard compute budget exhausted")


def guard(run_id,index,command):
    if index not in PHYSICAL_GPUS:
        raise RuntimeError("GPU outside S22 whitelist")
    records = RUN/"guards"
    records.mkdir(exist_ok=True)
    stage = records/run_id
    stage.mkdir()
    active = None
    end = "FAILED"
    reason = None
    since = None
    start = None
    boot = BOOT_ID.read_text()
    with (records/f".gpu{index}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            assert_budget()
            before = idle(index)
            if before["utilization_percent"]:
                raise RuntimeError(f"GPU {index} must be idle at preflight")
            available = storage()
            if available["free_bytes"]<BUDGET["minimum_remaining_free_gib"]*2**30 or available["used_bytes"]>BUDGET["extra_storage_gib_max"]*2**30:
                raise RuntimeError("S22 data disk guard")
            write_record(stage/"before.json",dict(status="PASS",checked_at=now(),state=before,new_kernel_gpu_errors=[]))
            since = time.time()
            start = time.monotonic()
            env = os.environ|{"CUDA_VISIBLE_DEVICES":GPU_UUIDS[index],"CUDA_DEVICE_ORDER":"PCI_BUS_ID"}
            source = next(Path(x) for x in command if x.endswith(".py"))
            write_record(stage/"launch.json",dict(run_id=run_id,physical_gpu=index,uuid=GPU_UUIDS[index],boot_id=boot.strip(),
                      status="RUNNING",command=command,launch_epoch=since,checked_at=now(),
                      source_file=str(source),source_sha256=sha256_file(source)))
            with (stage/"stdout.log").open("xb") as log:
                active = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while active.poll() is None:
                    assert_budget()
                    if BOOT_ID.read_text()!=boot or hardware_mapping()[index]!=(GPU_UUIDS[index],GPU_PCI_BUS_IDS[index]):
                        raise RuntimeError("boot or hardware mapping changed")
                    err = kernel_gpu_errors(since)
                    if err:
                        raise RuntimeError(f"detected GPU hardware errors: {err[-5:]}")
                    time.sleep(3)
            samples = []
            deadline = time.monotonic()+SPEC["gpu_safety"]["postflight_utilization_only_retry_seconds"]
            while True:
                post = idle(index,since)
                samples.append(post)
                if post["utilization_percent"]==0:
                    break
                if time.monotonic()>=deadline:
                    raise RuntimeError(f"GPU {index} postflight did not settle")
                time.sleep(2)
            write_record(stage/"after.json",dict(status="PASS",checked_at=now(),samples=samples,new_kernel_gpu_errors=[]))
            if active.returncode:
                raise subprocess.CalledProcessError(active.returncode,command)
            end = "COMPLETED"
        except BaseException as exc:
            reason = str(exc)
            if active is not None and active.poll() is None:
                terminate_group(active)
            raise
        finally:
            write_record(stage/"result.json",dict(run_id=run_id,status=end,physical_gpu=index,uuid=GPU_UUIDS[index],
                      started_at=None if since is None else datetime.fromtimestamp(since).astimezone().isoformat(),
                      ended_at=now(),reason=reason,gpu_seconds=time.monotonic()-start if start is not None else 0.0,
                      exit_code=active.poll() if active is not None else None))


def parallel(jobs):
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        runs = [pool.submit(guard,run_id,index,cmd) for run_id,index,cmd in jobs]
        for run in runs:
            run.result()


def extract():
    audit = read(RUN/"source_audit.json")
    sequences = audit["sequences"]["train"]|audit["sequences"]["dev"]
    serialized = sorted(sequences,key=lambda s:(-sequences[s]["image"]["frames"],s))
    shards = {index:[] for index in PHYSICAL_GPUS}
    workload = {index:0 for index in PHYSICAL_GPUS}
    for seq in serialized:
        index = min(workload,key=workload.get)
        shards[index].append(seq)
        workload[index] += sequences[seq]["image"]["frames"]
    jobs = []
    for i,seqs in shards.items():
        name = f"s22_a_extract_g{i}_v1"
        jobs.append((name,i,[str(ENV),str(ROOT/"scripts/s22_assets.py"),"extract",name,str(i),*seqs]))
    json_dump(RUN/"extraction_plan.json",dict(shards=shards,frame_counts=workload,checked_at=now()))
    parallel(jobs)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("S22 controller must start without CUDA")
    extract()
