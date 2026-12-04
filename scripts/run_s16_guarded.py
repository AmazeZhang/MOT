#!/usr/bin/env python3
"""Launch an S16 GPU attempt after checking its mapping and monitor the kernel."""

import argparse
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

from run_s16_stage_a import (
    GPU_PCI_BUS_IDS,
    GPU_UUIDS,
    RUN_ROOT,
    command_postflight,
    command_preflight,
    json_dump,
    kernel_gpu_errors,
    now,
    proc_gpu_inventory,
    sha256_file,
)


def terminate_group(process: subprocess.Popen) -> None:
    for sig, seconds in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=seconds)
            return
        except subprocess.TimeoutExpired:
            continue


def run(run_id: str, selected: list[int], time_limit_seconds: int, command: list[str], run_root: Path = RUN_ROOT) -> None:
    records = run_root / "guarded_attempts"
    records.mkdir(parents=True, exist_ok=True)
    with (records / ".launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = records / run_id
        record.mkdir()
        started_at = now()
        started = time.monotonic()
        since_epoch = time.time()
        state = {"run_id": run_id, "command": command, "cwd": str(Path.cwd()), "started_at": started_at}
        process = None
        status = "FAILED"
        reason = None
        try:
            command_preflight(run_id, selected, run_root)
            statuses = proc_gpu_inventory()
            expected_devices = {(row["index"], row["uuid"], row["pci_bus_id"]) for row in statuses}
            for index in selected:
                if (index, GPU_UUIDS[index], GPU_PCI_BUS_IDS[index]) not in expected_devices:
                    raise RuntimeError(f"GPU mapping changed before launch: {index}")
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(GPU_UUIDS[index] for index in selected))
            state["physical_gpus"] = selected
            state["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
            state["source_hashes"] = {item: sha256_file(Path(item)) for item in command if item.endswith(".py") and Path(item).is_file()}
            boot_id_path = Path("/proc/sys/kernel/random/boot_id")
            boot_id = boot_id_path.read_text().strip()
            json_dump(record / "launch.json", dict(state, boot_id=boot_id, status="RUNNING"))
            with (record / "stdout.log").open("xb") as log:
                process = subprocess.Popen(command, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
                while True:
                    returncode = process.poll()
                    errors = kernel_gpu_errors(since_epoch)
                    if errors:
                        raise RuntimeError(f"new kernel GPU events: {errors[-10:]}")
                    current = {(row["index"], row["uuid"], row["pci_bus_id"]) for row in proc_gpu_inventory()}
                    if boot_id_path.read_text().strip() != boot_id or current != expected_devices:
                        raise RuntimeError("GPU inventory or system boot changed")
                    if returncode is not None:
                        break
                    if time.monotonic() - started >= time_limit_seconds:
                        raise TimeoutError(f"attempt exceeded {time_limit_seconds} seconds")
                    time.sleep(3)
            command_postflight(run_id, run_root)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
            status = "COMPLETED"
        except BaseException as exc:
            reason = str(exc)
            if process is not None and process.poll() is None:
                terminate_group(process)
            raise
        finally:
            json_dump(record / "result.json", dict(
                state, status=status, reason=reason, ended_at=now(), elapsed_seconds=time.monotonic() - started,
                exit_code=None if process is None else process.poll(),
            ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--physical-gpus", required=True)
    parser.add_argument("--time-limit-seconds", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command or Path(args.run_id).name != args.run_id or args.run_id in {"", ".", ".."} or args.time_limit_seconds < 1:
        parser.error("a command, safe run ID and positive time limit are required")
    run(args.run_id, [int(value) for value in args.physical_gpus.split(",")], args.time_limit_seconds, command)


if __name__ == "__main__":
    main()
