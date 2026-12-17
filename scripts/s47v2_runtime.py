"""Versioned S47 execution paths and resource/telemetry controls."""
from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from s47r_common import DATA, ROOT, load_protocol, now, read_json, sha256_file, write_json
from s47v2_budget import project_b

ID = "s47_online_lifecycle_v2_20261217"
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
PROTOCOL_SHA = "c2d09b24ddb8d2f7ff4f3382594718984ca05f900695051530aa8b0e4bde9ae0"
PRIOR = ROOT / "reports/feasibility/s47_online_lifecycle_v1_1_20261216"
START_FILE = RUN / "execution_start.json"
GIB = 2**30


@lru_cache(maxsize=1)
def protocol() -> dict:
    assert sha256_file(PROTOCOL) == PROTOCOL_SHA, "Frozen v2 protocol hash mismatch"
    return load_protocol(PROTOCOL)


def limits() -> dict:
    return protocol()["resources"]


def elapsed_wall() -> float:
    return time.monotonic() - read_json(START_FILE)["monotonic_s"]


def bytes_in(path: Path) -> int:
    size = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                size += (Path(root) / name).stat().st_size
            except FileNotFoundError:
                # An atomic artifact can be renamed during a monitoring sweep.
                continue
    return size


def check_wall_disk(stage: str, *, c_reserved: bool = False) -> float:
    wall_limit = limits()["total"]["wall_s"]
    if c_reserved:
        wall_limit -= protocol()["forecast"]["c_reserve_s"]
    if elapsed_wall() >= wall_limit:
        raise RuntimeError(f"{stage} remaining wall budget exhausted")
    disk = bytes_in(RUN / f"stage_{stage.lower()}") / GIB
    if disk > limits()[stage]["disk_GiB"] or (bytes_in(RUN) + bytes_in(REPORT)) / GIB > limits()["total"]["disk_GiB"]:
        raise RuntimeError(f"{stage} storage cap exceeded")
    return disk


def plan_jobs(spec: dict, cards) -> dict[int, list[dict]]:
    allowed = spec["resources"]["physical_allowlist"]
    cards = list(cards)
    if not cards or len(set(cards)) != len(cards) or any(type(p) is not int or p not in allowed for p in cards):
        raise ValueError("Expected unique verified allowed physical GPUs")
    loads = {p: 0 for p in allowed if p in cards}
    queues = {p: [] for p in loads}
    for arm in spec["execution"]["order"]:
        for sequence, frames in spec["data"]["frame_counts"].items():
            card = min(loads, key=loads.get)
            queues[card].append(dict(arm=arm, seq=sequence, frames=frames))
            loads[card] += frames
    return queues


def project_schedule(spec: dict, **kwargs) -> tuple[dict, dict]:
    plan = plan_jobs(spec, kwargs["idle_physical"])
    forecast = project_b(spec, **kwargs)
    actual_loads = {p: sum(job["frames"] for job in jobs) for p, jobs in plan.items()}
    assert actual_loads == forecast["loads"], "Dispatch and reference queue loads disagree"
    return plan, forecast


def smoke_projection_row(smoke: dict) -> dict:
    return dict(worker_s=smoke["full_worker_seconds"], bytes=smoke["full_bytes"],
                peak_gib=max(smoke["full_res"][k] for k in ("peak_vram_gib", "peak_reserved_gib")))


def summarize_a1(folder: Path, *, forecast=None, reason=None) -> dict:
    """Use persisted acceptance records as the sole completion source."""
    names = {
        "s36_297": "substep_01_s36_297.json", "fp32_24": "substep_02_fp32_24.json",
        "bf16_24": "substep_03_bf16_24.json", "edge_tests": "substep_04_edge_tests.json",
        "S0_smoke": "substep_05_s0_smoke.json", "S7_smoke": "substep_06_s7_smoke.json",
        "projection": "substep_07_projection.json",
    }
    records = {k: read_json(folder / fn) if (folder / fn).is_file() else None for k, fn in names.items()}
    completed = [k for k, doc in records.items() if doc is not None and doc.get("passed", True)]
    ready = len(completed) == len(names) and forecast is not None and forecast["state"] == "FITS"
    state = "PASS_TO_B" if ready and reason is None else "INCONCLUSIVE"
    if not ready and reason is None and records["S0_smoke"] is not None and records["S7_smoke"] is None:
        state = "NEED_S7"
    return dict(stage="A1", decision=state, passed=state == "PASS_TO_B", gt_read=False,
                completed_substeps=completed, not_completed=[k for k in names if k not in completed],
                smoke={arm: records[f"{arm}_smoke"] for arm in ("S0", "S7")}, projection=forecast,
                reason=reason)


def cpu_env(threads: int) -> dict:
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               OPENCV_FOR_THREADS_NUM="1")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = str(threads)
    return env


def worker_env(mapping: dict, threads: int) -> dict:
    env = cpu_env(threads)
    env.update(CUDA_VISIBLE_DEVICES=mapping["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID")
    return env


def check_sources() -> None:
    lock = read_json(RUN / "stage_a0/stage_a0_lock.json")
    repair_path = RUN / "repair_001/repair_lock.json"
    hashes = dict(lock["execution_source_hashes"])
    if repair_path.is_file():
        changes = read_json(repair_path)["changed_sources"]
        assert all(hashes.get(rel) == d["previous_sha256"] for rel, d in changes.items())
        hashes.update({rel: d["repaired_sha256"] for rel, d in changes.items()})
    for rel, digest in hashes.items():
        if sha256_file(ROOT / rel) != digest:
            raise RuntimeError(f"Execution source drift after A0: {rel}")


def verify_cuda_mapping(phys: int, uuid: str):
    import torch
    from s47r_common import EXPECTED_ALLOWED_UUIDS
    assert phys in limits()["physical_allowlist"] and EXPECTED_ALLOWED_UUIDS[phys][1] == uuid
    assert os.environ["CUDA_VISIBLE_DEVICES"] == uuid and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix("gpu-") == uuid.lower().removeprefix("gpu-")
    return props


class Worker:
    """An immutable attempt with its own process group, log and resource record."""

    def __init__(self, stage: str, attempt: str, cmd: list[str], env: dict, mapping=None, preflight=None):
        self.stage, self.attempt, self.mapping = stage, attempt, mapping
        self.path = RUN / "attempts" / attempt
        self.path.mkdir(parents=True, exist_ok=False)
        self.log = self.path / "stdout.log"
        self.started = time.monotonic()
        self.finished = None
        self.peak_mib = 0.0
        self.record = dict(stage=stage, attempt_id=attempt, started_at=now(), command=cmd, cwd=str(ROOT),
                           cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"], cuda_device_order=env.get("CUDA_DEVICE_ORDER"),
                           logical_devices={"cuda:0": mapping} if mapping else {}, preflight=preflight,
                           status="RUNNING", log_path=str(self.log))
        write_json(self.path / "attempt.json", self.record)
        with self.log.open("xb") as log:
            self.process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
                                            start_new_session=True)
        self.record["pid"] = self.process.pid
        write_json(self.path / "attempt.json", self.record)

    def cost(self) -> float:
        return (self.finished if self.finished is not None else time.monotonic()) - self.started

    def poll(self):
        code = self.process.poll()
        if code is None or self.finished is not None:
            return code
        self.finished = time.monotonic()
        self.record.update(ended_at=now(), status="COMPLETED" if code == 0 else "FAILED", exit_code=code,
                           raw_wall_seconds=self.cost(), wall_seconds=self.cost(),
                           gpu_seconds=self.cost() if self.mapping else 0.0, peak_process_mib=self.peak_mib,
                           log_sha256=sha256_file(self.log))
        write_json(self.path / "attempt.json", self.record)
        return code


def stop_workers(workers: list[Worker]) -> None:
    live = [w for w in workers if w.poll() is None]
    for w in live:
        try:
            os.killpg(w.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for w in live:
        try:
            w.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(w.process.pid, signal.SIGKILL)
            w.process.wait()
        w.poll()


def check_hardware(workers: list[Worker], snapshot: dict) -> None:
    by_phys = {w.mapping["physical_index"]: w for w in workers if w.mapping}
    cap = limits()["total"]["vram_per_card_GiB"] * 1024
    for phys, worker in by_phys.items():
        state = snapshot["probed_by_uuid"][str(phys)]
        for row in state["compute_apps"]:
            pid, _, mem = row.split(",", 2)
            if int(pid) != worker.process.pid:
                raise RuntimeError(f"External compute allocation on physical GPU {phys}: {row}")
            worker.peak_mib = max(worker.peak_mib, float(mem.strip()))
        if worker.peak_mib > cap or state["memory_used_mib"] > cap:
            raise RuntimeError(f"Physical GPU {phys} exceeds v2 memory cap")
        if not state["compute_apps"] and not state["idle_eligible"] and worker.poll() is not None:
            raise RuntimeError(f"Unexpected allocation on physical GPU {phys}: {state}")


_FAULT = re.compile(r"\bXid\b|Link Down|Card not present|fallen off the bus", re.I)


def check_kernel(since: str, *, timeout: float = 4) -> dict:
    p = subprocess.run(["journalctl", "-q", "-k", "-b", "--since", since, "--no-pager", "-o", "short-iso"],
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode or "insufficient permissions" in p.stderr.lower():
        raise RuntimeError(f"Cannot verify new kernel GPU/PCIe events: {p.stderr.strip()}")
    faults = [line for line in p.stdout.splitlines() if _FAULT.search(line)]
    if faults:
        raise RuntimeError("New kernel GPU/PCIe event: " + " | ".join(faults))
    return {"since": since, "checked_at": now(), "matching_faults": faults}


def host_memory_gib(workers: list[Worker]) -> float:
    pids = {w.process.pid for w in workers if w.poll() is None} | {os.getpid()}
    output = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], text=True)
    procs = [tuple(map(int, line.split())) for line in output.splitlines()]
    while (children := {pid for pid, parent, _ in procs if parent in pids} - pids):
        pids |= children
    rss = sum(rss for pid, _, rss in procs if pid in pids) / 2**20
    if not math.isfinite(rss) or rss > limits()["total"]["total_host_rss_GiB"]:
        raise RuntimeError(f"S47 process tree host RSS cap exceeded: {rss:.3f} GiB")
    return rss
