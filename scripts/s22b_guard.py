#!/usr/bin/env python3
"""Guard S22b's UUID-scoped jobs and stop the whole phase on a worker failure."""

import argparse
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
from s22b_assets import ENV, PHYSICAL_GPUS, ROOT, RUN, SPEC, now, read, sha256_file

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


def storage():
    return dict(used_bytes=sum(path.stat().st_size for path in RUN.rglob("*") if path.is_file()),
                free_bytes=shutil.disk_usage(RUN).free)


def assert_budget():
    spent = usage()
    if (spent["wall_seconds"] >= BUDGET["hard_stop_wall_hours"] * 3600
            or spent["gpu_seconds"] >= BUDGET["hard_stop_gpu_hours"] * 3600):
        raise RuntimeError("S22b hard compute budget exceeded")
    disk = storage()
    if (disk["used_bytes"] >= BUDGET["extra_storage_gib_max"] * 2**30
            or disk["free_bytes"] < BUDGET["minimum_remaining_free_gib"] * 2**30):
        raise RuntimeError("S22b disk budget exceeded")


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


def extract(revision, plan):
    source = read(RUN / "source_audit.json")
    if source["status"] != "PASS" or source["backbone"]["gt_read_during_extraction"]:
        raise RuntimeError("frozen source gate not met")
    inputs = source["sequences"]["train"] | source["sequences"]["dev"]
    shards = {index: [] for index in PHYSICAL_GPUS}
    counts = dict.fromkeys(shards, 0)
    for seq, row in sorted(inputs.items(), key=lambda item: (-item[1]["detection"]["boxes"], item[0])):
        index = min(counts, key=counts.get)
        shards[index].append(seq)
        counts[index] += row["detection"]["boxes"]
    initial = {index: ready(index, float((RUN / "started_epoch").read_text())) for index in PHYSICAL_GPUS}
    write_record(plan, dict(shards=shards, box_counts=counts, preflight=initial,
                 checked_at=now(), source_sha256={str(path.relative_to(ROOT)): sha256_file(path)
                 for path in [ROOT / "scripts" / filename for filename in (
                     "s22b_assets.py", "s22b_guard.py", "s22_assets.py", "s22_guard.py", "run_s16_stage_a.py",
                     "run_s16_guarded.py", "export_s20.py", "run_s20.py")]}))
    jobs = []
    for index, sequences in shards.items():
        attempt = f"s22b_a_extract_g{index}_v{revision}"
        jobs.append((attempt, index, command("s22b_assets", "extract", attempt, index, *sequences)))
    parallel(jobs)
    assert_budget()


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("controller must run with CUDA disabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", type=int, choices=(1, 2), default=1)
    revision = parser.parse_args().revision
    suffix = "" if revision == 1 else f"_v{revision}"
    plan = RUN / f"extraction_plan{suffix}.json"
    result = RUN / f"extraction_result{suffix}.json"
    with (RUN / ".extraction.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if plan.exists() or result.exists():
            raise FileExistsError("extraction already has an attempt")
        if revision == 1:
            with (RUN / "started_epoch").open("x") as marker:
                marker.write(str(time.time()))
        elif read(RUN / "extraction_result.json")["status"] != "FAILED" or (RUN / "tokens").exists():
            raise RuntimeError("revision 2 is reserved for the pre-launch path compatibility failure")
        try:
            extract(revision, plan)
        except Exception as exc:
            write_record(result, dict(status="FAILED", error=str(exc), ended_at=now()))
            raise
        write_record(result, dict(status="COMPLETED", ended_at=now(), **usage()))
