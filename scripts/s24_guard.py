#!/usr/bin/env python3
"""Guard S24's UUID-scoped jobs and stop the whole phase on a worker failure."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from run_s16_guarded import terminate_group
from run_s16_stage_a import GPU_PCI_BUS_IDS, kernel_gpu_errors
from s22_assets import GPU_UUIDS
from s22_guard import BOOT_ID, hardware_mapping, target_state, write_record
from s24_assets import ENV, PHYSICAL_GPUS, ROOT, RUN, SPEC, now, read, sha256_file

BUDGET = SPEC["budgets"]


def usage():
    gpu_seconds = 0.0
    for directory in (RUN / "guards").glob("*"):
        record = directory / "result.json"
        launch = directory / "launch.json"
        if record.is_file():
            gpu_seconds += read(record)["gpu_seconds"]
        elif launch.is_file():
            gpu_seconds += max(0, time.time() - read(launch)["launch_epoch"])
    return dict(wall_seconds=time.time() - float((RUN / "started_epoch").read_text()), gpu_seconds=gpu_seconds)


disk_lock = threading.Lock()
disk_recent = {}


def storage(fresh=False):
    # Count staged acquisitions plus the two data roots S24 introduces.
    with disk_lock:
        when = time.monotonic()
        if not fresh and disk_recent and when - disk_recent["at"] < 20:
            return disk_recent["value"]
        top = RUN.parents[1]
        dirs = [RUN, top/"datasets/dancetrack/test", top/"datasets/sportsmot", top/"submissions/s24"]
        existing = [str(path) for path in dirs if path.exists()]
        result = subprocess.run(["du", "-sb", "--", *existing],text=True,capture_output=True,timeout=25)
        if result.returncode and not result.stdout:
            raise RuntimeError("could not measure S24 data disk usage")
        used = sum(int(line.split(None,1)[0]) for line in result.stdout.splitlines())
        value = dict(used_bytes=used, free_bytes=shutil.disk_usage(RUN).free)
        disk_recent.update(at=when,value=value)
        return value


def assert_budget():
    spent = usage()
    if (spent["wall_seconds"] >= BUDGET["hard_stop_wall_hours"] * 3600
            or spent["gpu_seconds"] >= BUDGET["hard_stop_gpu_hours"] * 3600):
        raise RuntimeError("S24 hard compute budget exceeded")
    disk = storage()
    if (disk["used_bytes"] >= BUDGET["extra_storage_gib_max"] * 2**30
            or disk["free_bytes"] < BUDGET["minimum_remaining_free_gib"] * 2**30):
        raise RuntimeError("S24 disk budget exceeded")


def ready(index, begin, allow_utilization=False):
    errors = kernel_gpu_errors(begin)
    if errors:
        raise RuntimeError(f"new kernel GPU errors: {errors[-5:]}")
    sample = target_state(index)
    if (sample["compute_apps"] or sample["memory_used_mib"] > 256
            or (not allow_utilization and sample["utilization_percent"])):
        raise RuntimeError(f"allowed GPU {index} is not idle: {sample}")
    return sample


def guard(run_id, index, command, cancel):
    if index not in PHYSICAL_GPUS:
        raise RuntimeError("target GPU outside frozen whitelist")
    begin = float((RUN / "started_epoch").read_text())
    guards = RUN / "guards"
    guards.mkdir(exist_ok=True)
    records = guards / run_id
    records.mkdir()
    status, reason, worker, launched = "FAILED", None, None, None
    boot = BOOT_ID.read_text().strip()
    with (guards / f".g{index}.lock").open("a") as mutex:
        try:
            fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if cancel.is_set():
                raise RuntimeError("parallel phase cancelled")
            assert_budget()
            before = ready(index, begin)
            env = {"CUDA_VISIBLE_DEVICES": GPU_UUIDS[index], "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            record = dict(index=index, logical=0, uuid=GPU_UUIDS[index], pci=GPU_PCI_BUS_IDS[index], environment=env)
            write_record(records / "before.json", dict(status="PASS", checked_at=now(), state=before, mapping=record))
            launched = time.time()
            write_record(records / "launch.json", dict(run_id=run_id, launch_epoch=launched, mapping=record,
                         command=command, source_sha256=sha256_file(Path(command[1])), boot=boot, checked_at=now()))
            with (records / "stdout.log").open("xb") as log:
                worker = subprocess.Popen(command, cwd=ROOT, env=os.environ | env, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
                while worker.poll() is None:
                    if cancel.is_set():
                        raise RuntimeError("parallel phase cancelled after another job failed")
                    assert_budget()
                    if BOOT_ID.read_text().strip() != boot or hardware_mapping()[index] != (
                            GPU_UUIDS[index], GPU_PCI_BUS_IDS[index]):
                        raise RuntimeError("boot or target PCI/UUID mapping changed")
                    errors = kernel_gpu_errors(begin)
                    if errors:
                        raise RuntimeError(f"new kernel GPU errors: {errors[-5:]}")
                    cancel.wait(3)
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, command)
            samples = []
            deadline = time.monotonic() + SPEC["gpu_safety"]["postflight_utilization_only_retry_seconds"]
            while True:
                if cancel.is_set():
                    raise RuntimeError("parallel phase cancelled during postflight")
                sample = ready(index, begin, allow_utilization=True)
                samples.append(sample)
                if sample["utilization_percent"] == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"GPU {index} utilization did not settle")
                cancel.wait(2)
            write_record(records / "after.json", dict(status="PASS", checked_at=now(), samples=samples,
                         new_kernel_gpu_errors=[]))
            status = "COMPLETED"
        except BaseException as error:
            cancel.set()
            reason = str(error)
            if worker is not None and worker.poll() is None:
                terminate_group(worker)
            raise
        finally:
            write_record(records / "result.json", dict(run_id=run_id, status=status, reason=reason,
                         physical_gpu=index, uuid=GPU_UUIDS[index], ended_at=now(),
                         started_at=datetime.fromtimestamp(launched).astimezone().isoformat() if launched else None,
                         gpu_seconds=time.time() - launched if launched else 0,
                         exit_code=worker.poll() if worker else None))


def parallel(jobs):
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        work = [pool.submit(guard, run_id, index, command, cancel) for run_id, index, command in jobs]
        for item in as_completed(work):
            item.result()


def command(module, *args, python=ENV):
    return [str(python), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def distribute(items, weights):
    shards = {gpu: [] for gpu in PHYSICAL_GPUS}
    accum = dict.fromkeys(shards, 0)
    for name in sorted(items, key=lambda item: (-weights[item], item)):
        gpu = min(accum, key=accum.get)
        shards[gpu].append(name)
        accum[gpu] += weights[name]
    return shards


def run_cpu(cmd, label, bounded=True):
    env = {"CUDA_VISIBLE_DEVICES":"", "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1",
           "PYTHONDONTWRITEBYTECODE":"1", "PYTHONPYCACHEPREFIX":str(ROOT/"local/s24-cpu-pycache")}
    with (RUN/f"{label}.log").open("xb") as out:
        job = subprocess.Popen(cmd,cwd=ROOT,env=os.environ|env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while job.poll() is None:
                if bounded:
                    assert_budget()
                time.sleep(3)
            if job.returncode:
                raise subprocess.CalledProcessError(job.returncode,cmd)
        finally:
            if job.poll() is None:
                terminate_group(job)


def waves(commands):
    if len(commands)!=len({k for k,_,_ in commands}):
        raise RuntimeError("duplicate run IDs")
    for offset in range(0,len(commands),len(PHYSICAL_GPUS)):
        parallel(commands[offset:offset+len(PHYSICAL_GPUS)])
