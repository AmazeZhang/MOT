#!/usr/bin/env python3
"""UUID-scoped GPU execution guard with kernel/disk/compute/RAM monitoring for S26."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from run_s16_guarded import terminate_group
from run_s16_stage_a import kernel_gpu_errors
from s22_guard import BOOT_ID, hardware_mapping, target_state
from s26_assets import ROOT, RUN, SPEC, read, sha, write


ENV = "/home/imc/anaconda3/envs/mot-det/bin/python"
SCORER = "/media/imc/data/mot-data/envs/s01-motip/bin/python"
GPU = tuple(SPEC["gpu_safety"]["physical_gpu_allowed"])
UUID = {int(k): v for k, v in SPEC["gpu_safety"]["six_gpu_uuids"].items()}
GIB = 1024 ** 3
_DISK_LOCK = threading.Lock()
_DISK_CACHE = {}


def now():
    return datetime.now().astimezone().isoformat()


def started():
    return datetime.fromisoformat(read(RUN / "stage_a0.json")["begin"]).timestamp()


def resources():
    elapsed = time.time() - started()
    seconds = 0.0
    for attempt in (RUN / "guards").glob("*/launch.json"):
        data = read(attempt)
        end = attempt.with_name("result.json")
        cost = read(end)["gpu_seconds"] if end.exists() else max(0.0, time.time() - data["started_epoch"]) * len(data["physical"])
        seconds += cost
    return dict(wall_hours=elapsed / 3600.0, gpu_hours=seconds / 3600.0)


def disk_usage(fresh=False):
    with _DISK_LOCK:
        t = time.monotonic()
        if not fresh and _DISK_CACHE and t - _DISK_CACHE["at"] < 20.0:
            return _DISK_CACHE["val"]
        used = int(subprocess.check_output(["du", "-sb", str(RUN)], text=True, timeout=25).split()[0])
        val = dict(used_bytes=used, free_bytes=shutil.disk_usage(RUN).free)
        _DISK_CACHE.update(at=t, val=val)
        return val


def assert_budget():
    budget = SPEC["budgets"]
    usage = resources()
    if usage["wall_hours"] >= budget["hard_stop_wall_hours"] or usage["gpu_hours"] >= budget["hard_stop_gpu_hours"]:
        raise RuntimeError(f"S26 hard compute budget exceeded: {usage}")
    disk = disk_usage()
    if disk["used_bytes"] >= budget["extra_storage_gib_max"] * GIB or disk["free_bytes"] < budget["minimum_remaining_free_gib"] * GIB:
        raise RuntimeError(f"S26 disk budget exceeded: {disk}")


def available_ram_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def env_for(cards=(), extra=None):
    base = dict(os.environ)
    base.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=",".join(UUID[i] for i in cards),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=f"{ROOT / 'scripts'}:{RUN / 'python_deps'}:{base.get('PYTHONPATH', '')}".rstrip(":"),
    )
    if extra:
        base.update({str(k): str(v) for k, v in extra.items()})
    return base


def command(module, *args, ddp=None, master_port=None, python=ENV):
    torchrun = []
    if ddp:
        port_arg = ["--master_port", str(master_port)] if master_port else []
        torchrun = ["-m", "torch.distributed.run", "--standalone", *port_arg, "--nproc-per-node", str(ddp)]
    return [python, *torchrun, str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def healthy(mapping, boot):
    if BOOT_ID.read_text().strip() != boot or hardware_mapping() != mapping:
        raise RuntimeError("system boot or GPU PCI/UUID mapping changed during S26")
    issues = kernel_gpu_errors(started())
    if issues:
        raise RuntimeError(f"new kernel GPU events: {issues[-6:]}")


def idle(index, check_utilization=True):
    card = target_state(index)
    if card["compute_apps"] or card["memory_used_mib"] > 256 or (check_utilization and card["utilization_percent"]):
        raise RuntimeError(f"physical GPU {index} is busy: {card}")
    return card


def launch(run_id, cards, argv, extra_env=None, cancel_event=None):
    cards = tuple(cards)
    if not cards or tuple(sorted(set(cards))) != cards or any(i not in GPU for i in cards):
        raise RuntimeError(f"GPU attempt outside S26 whitelist: {cards}")
    if GPU != (1, 2, 3, 4, 6, 7) or SPEC["gpu_safety"]["physical_gpu_forbidden"] != [0, 5]:
        raise RuntimeError("S26 visibility protocol mismatch")
    base = RUN / "guards"
    base.mkdir(exist_ok=True)
    record = base / run_id
    record.mkdir()
    worker, launched = None, None
    status, reason = "FAILED", None
    with ExitStack() as locks:
        try:
            for card in cards:
                mutex = locks.enter_context((base / f".gpu{card}.lock").open("a"))
                fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("parallel wave cancelled")
            boot = BOOT_ID.read_text().strip()
            mapping = hardware_mapping()
            healthy(mapping, boot)
            assert_budget()
            states = [idle(i) for i in cards]
            if any(card["uuid"] != UUID[i] for card, i in zip(states, cards)):
                raise RuntimeError("GPU UUID differs from S26 allowlist")
            env = env_for(cards, extra_env)
            launched = time.time()
            write(
                record / "launch.json",
                dict(
                    run_id=run_id,
                    physical=cards,
                    command=argv,
                    gpu_states=states,
                    CUDA_VISIBLE_DEVICES=env["CUDA_VISIBLE_DEVICES"],
                    CUDA_DEVICE_ORDER="PCI_BUS_ID",
                    started_epoch=launched,
                    logical_to_physical=list(enumerate(cards)),
                    checked_at=now(),
                    boot=boot,
                    source_sha256={a: sha(a) for a in argv if a.endswith(".py") and Path(a).is_file()},
                ),
            )
            with (record / "stdout.log").open("xb") as out:
                worker = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                while worker.poll() is None:
                    if cancel_event and cancel_event.is_set():
                        raise RuntimeError("parallel wave cancelled after sibling failure")
                    healthy(mapping, boot)
                    assert_budget()
                    time.sleep(3)
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, argv)
            healthy(mapping, boot)
            deadline = time.monotonic() + SPEC["gpu_safety"]["postflight_utilization_only_retry_seconds"]
            while True:
                post = [idle(i, check_utilization=False) for i in cards]
                if not any(row["utilization_percent"] for row in post):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"GPUs {cards} utilization did not settle")
                time.sleep(2)
            write(record / "postflight.json", dict(status="PASS", states=post, checked_at=now()))
            status = "COMPLETED"
        except BaseException as error:
            if cancel_event:
                cancel_event.set()
            reason = str(error)
            if worker is not None and worker.poll() is None:
                terminate_group(worker)
            raise
        finally:
            elapsed = time.time() - launched if launched else 0.0
            write(
                record / "result.json",
                dict(
                    run_id=run_id,
                    status=status,
                    reason=reason,
                    physical=cards,
                    ended_at=now(),
                    started_at=datetime.fromtimestamp(launched).astimezone().isoformat() if launched else None,
                    gpu_seconds=elapsed * len(cards),
                    elapsed_seconds=elapsed,
                    exit_code=worker.poll() if worker else None,
                ),
            )


def parallel(jobs):
    """Run (run_id, cards, argv, extra_env) jobs concurrently on disjoint GPUs."""
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(launch, run_id, cards, argv, extra_env, cancel)
            for run_id, cards, argv, extra_env in jobs
        ]
        for f in as_completed(futures):
            f.result()


def distribute(items, cards=GPU, weight_fn=None):
    shards = {c: [] for c in cards}
    loads = {c: 0 for c in cards}
    for name in sorted(items, key=lambda s: (-(weight_fn(s) if weight_fn else 1), s)):
        c = min(cards, key=lambda idx: (loads[idx], idx))
        shards[c].append(name)
        loads[c] += weight_fn(name) if weight_fn else 1
    return {c: seqs for c, seqs in shards.items() if seqs}


def cpu(label, argv):
    env = env_for()
    with (RUN / f"{label}.log").open("wb") as out:
        subprocess.run(argv, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)
