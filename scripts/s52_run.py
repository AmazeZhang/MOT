"""CPU-only S52 orchestrator running A0 -> A1 -> D -> P -> conditional F -> V -> R in tmux."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

from s47r_common import targeted_gpu_preflight
from s47v2_runtime import check_kernel
from s51_preflight_inputs import count_fit_items
from s52_common import (
    ALLOWED_GPUS,
    DATA,
    DET_PY,
    FORBIDDEN_GPUS,
    PROTOCOL,
    PROTOCOL_SHA,
    REPORT,
    ROOT,
    RUN,
    SCORE_PY,
    SOURCE,
    SPEC,
    TRACKEVAL_ROOT,
    OC_SORT_ROOT,
    PARENT_PROTOCOL,
    PARENT_RUN,
    bytes_in,
    cpu_env,
    engine_packages,
    git,
    gt_access_events,
    install_gt_guard,
    inventory,
    key_label,
    load_inventory_doc,
    load_split_doc,
    load_uuid_map,
    now,
    read_json,
    rehash,
    runtime_pythonpath,
    sha256_file,
    worker_env,
    write_json,
)
import s52_design as design
from s52_report import export_report

GIB = 2**30
BUDGET = SPEC["budget"]
UUID_MAP = load_uuid_map()


class Worker:
    def __init__(self, location: Path, command: list[str], env: dict[str, str], mapping: dict[str, Any] | None = None, preflight_path: Path | None = None) -> None:
        self.location = location
        location.mkdir(parents=True, exist_ok=False)
        self.mapping = mapping
        self.peak_mib = 0.0
        self.start = time.monotonic()
        self.end: float | None = None
        self.log = location / "stdout.log"
        self.record: dict[str, Any] = {
            "status": "RUNNING",
            "at": now(),
            "command": command,
            "cwd": str(ROOT),
            "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
            "cuda_device_order": env.get("CUDA_DEVICE_ORDER"),
            "logical_devices": {"cuda:0": mapping} if mapping else {},
            "preflight": str(preflight_path) if preflight_path else None,
        }
        write_json(location / "receipt.json", self.record)
        with self.log.open("xb") as stream:
            self.process = subprocess.Popen(
                command, cwd=ROOT, env=env, start_new_session=True, stdout=stream, stderr=subprocess.STDOUT
            )
        self.record["pid"] = int(self.process.pid)
        write_json(location / "receipt.json", self.record)

    def cost(self) -> float:
        return (self.end if self.end is not None else time.monotonic()) - self.start

    def poll(self) -> int | None:
        code = self.process.poll()
        if code is not None and self.end is None:
            self.end = time.monotonic()
            self.record.update(
                status="COMPLETED" if code == 0 else "FAILED",
                ended_at=now(),
                exit_code=int(code),
                wall_seconds=float(self.cost()),
                gpu_seconds=float(self.cost()) if self.mapping else 0.0,
                peak_process_mib=float(self.peak_mib),
                log_sha256=sha256_file(self.log),
            )
            write_json(self.location / "receipt.json", self.record)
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
            try:
                os.killpg(w.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            w.process.wait()
        w.poll()


class Orchestrator:
    def __init__(self, attempt_name: str, *, reuse_r3: bool = True) -> None:
        if attempt_name not in BUDGET["attempts"]:
            raise ValueError(f"Invalid attempt name: {attempt_name}")
        self.reuse_r3 = bool(reuse_r3)
        RUN.mkdir(parents=True, exist_ok=True)
        self.attempt = RUN / "attempts" / attempt_name
        self.attempt.mkdir(parents=True, exist_ok=False)

        dispatch_path = RUN / "dispatch.json"
        if not dispatch_path.is_file():
            write_json(
                dispatch_path,
                {
                    "at": now(),
                    "timezone": str(datetime.now().astimezone().tzinfo),
                    "monotonic_start": time.monotonic(),
                    "deadline_monotonic": time.monotonic() + BUDGET["wall_minutes"] * 60.0,
                    "head": git("rev-parse", "HEAD"),
                    "protocol_sha256": PROTOCOL_SHA,
                },
            )
        self.dispatch = read_json(dispatch_path)
        self.kernel_since = datetime.fromisoformat(self.dispatch["at"]).strftime("%Y-%m-%d %H:%M:%S")
        self.prior_gpu = sum(
            float(read_json(p).get("gpu_seconds", 0.0)) for p in sorted(RUN.glob("attempts/*/processes/*/receipt.json"))
        )
        self.workers: list[Worker] = []
        self.stage = "A0"
        self.last_limit_check = 0.0
        self.next_gpu_check = 0.0
        self.hardware_fault = False
        self.locked_sources: dict[str, str] = {}
        self.py_path = runtime_pythonpath()
        self.f_skip_reason = ""
        self.stop_reason = "Completed planned execution"

    def elapsed(self) -> float:
        return time.monotonic() - float(self.dispatch["monotonic_start"])

    def gpu_seconds(self) -> float:
        return self.prior_gpu + sum(w.cost() for w in self.workers if w.mapping is not None)

    def check_limits(self, throttle: bool = False) -> None:
        soft_wall = (BUDGET["wall_minutes"] - BUDGET["reserve_R_minutes"]) * 60.0
        if self.elapsed() >= soft_wall:
            raise RuntimeError(f"Wall-clock limit reached ({self.elapsed():.1f}s >= {soft_wall:.1f}s reserving R)")
        if self.gpu_seconds() >= BUDGET["GPUh"] * 3600.0:
            raise RuntimeError(f"GPU budget exhausted ({self.gpu_seconds()/3600.0:.3f} GPUh >= {BUDGET['GPUh']})")
        if throttle and time.monotonic() < self.last_limit_check:
            return
        self.last_limit_check = time.monotonic() + 10.0
        used = bytes_in(RUN)
        if used >= BUDGET["additional_GiB"] * GIB:
            raise RuntimeError(f"Disk budget exceeded: {used / GIB:.2f} GiB >= {BUDGET['additional_GiB']} GiB")

    def preflight(self, label: str, persist: bool = True) -> tuple[dict[str, Any], Path | None]:
        self.check_limits(throttle=True)
        try:
            snap = targeted_gpu_preflight(attempt_id=label)
            if tuple(snap["allowed_order"]) != ALLOWED_GPUS or tuple(snap["forbidden_never_probed"]) != FORBIDDEN_GPUS:
                raise RuntimeError(f"GPU allowlist mismatch: {snap['allowed_order']}")
            for phys in ALLOWED_GPUS:
                if snap["probed_by_uuid"][str(phys)]["uuid"] != UUID_MAP[phys]:
                    raise RuntimeError(f"UUID drift on GPU {phys}")
            snap["kernel"] = check_kernel(self.kernel_since)
        except Exception:
            self.hardware_fault = True
            raise
        path = None
        if persist:
            path = self.attempt / "preflight" / f"{label}.json"
            assert not path.exists()
            write_json(path, snap)
        return snap, path

    def _heartbeat(self, msg: str) -> None:
        write_json(
            RUN / "heartbeat.json",
            {
                "at": now(),
                "attempt": self.attempt.name,
                "stage": self.stage,
                "elapsed_minutes": self.elapsed() / 60.0,
                "gpu_hours": self.gpu_seconds() / 3600.0,
                "message": msg,
            },
        )
        with (RUN / "progress.log").open("a", encoding="utf-8") as f:
            f.write(f"[{now()}] [{self.stage}] gpu_h={self.gpu_seconds()/3600.0:.3f} wall_m={self.elapsed()/60.0:.1f} {msg}\n")

    def start_worker(
        self,
        name: str,
        command: list[str],
        mapping: dict[str, Any] | None = None,
        preflight_path: Path | None = None,
        *,
        is_score: bool = False,
    ) -> Worker:
        for rel, expected_sha in self.locked_sources.items():
            if sha256_file(ROOT / rel) != expected_sha:
                raise RuntimeError(f"Locked execution source mutated: {rel}")
        pp = str(ROOT / "scripts") if is_score else self.py_path
        env = worker_env(mapping, 2, pp) if mapping else cpu_env(2, pp)
        w = Worker(self.attempt / "processes" / name, command, env, mapping, preflight_path)
        self.workers.append(w)
        return w

    def monitor(self, jobs: list[Worker]) -> list[Worker]:
        self.check_limits(throttle=True)
        alive = [w for w in jobs if w.poll() is None]
        if any(w.mapping for w in alive) and time.monotonic() >= self.next_gpu_check:
            self.next_gpu_check = time.monotonic() + 12.0
            state, _ = self.preflight(f"{self.stage}_monitor", persist=False)
            for w in alive:
                if not w.mapping:
                    continue
                card = state["probed_by_uuid"][str(w.mapping["physical_index"])]
                for app in card["compute_apps"]:
                    pid_s, _, mem_s = app.split(",", 2)
                    if int(pid_s) != w.process.pid:
                        self.hardware_fault = True
                        raise RuntimeError(f"Unexpected concurrent process on GPU {card['physical_index']}: {app}")
                    w.peak_mib = max(w.peak_mib, float(mem_s))
            with (self.attempt / f"{self.stage.lower()}_monitor.jsonl").open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "at": now(),
                            "gpu_seconds": self.gpu_seconds(),
                            "kernel": state["kernel"],
                            "active": {w.location.name: w.mapping["physical_index"] for w in alive if w.mapping},
                        }
                    )
                    + "\n"
                )
        for w in jobs:
            code = w.poll()
            if code is not None and code != 0:
                tail = "\n".join(w.log.read_text(errors="replace").splitlines()[-35:])
                raise RuntimeError(f"Worker {w.location.name} exited {code}:\n{tail}")
        return alive

    def wait_all(self, jobs: list[Worker]) -> None:
        while self.monitor(jobs):
            time.sleep(2.0)

    def run_gpu_queue(self, prefix: str, tasks: list[tuple[str, list[str]]]) -> None:
        """Schedule tasks dynamically onto verified idle allowed GPUs in physical order."""
        todo = deque(tasks)
        active: list[Worker] = []
        while todo or active:
            active = self.monitor(active)
            if todo:
                snap, pf_path = self.preflight(f"{prefix}_{len(todo)}_avail", persist=False)
                busy = {w.mapping["physical_index"] for w in active if w.mapping}
                for phys in snap["idle_eligible_gpus"]:
                    if todo and phys not in busy:
                        name, cmd_tail = todo.popleft()
                        mapping = snap["probed_by_uuid"][str(phys)]
                        snap_p, pf_file = self.preflight(f"{prefix}_{name}")
                        mapping = snap_p["probed_by_uuid"][str(phys)]
                        if not mapping["idle_eligible"]:
                            raise RuntimeError(f"GPU {phys} became busy before launch of {name}")
                        cmd = [str(DET_PY), "-B", "scripts/s52_worker.py", *cmd_tail, "--physical", str(phys), "--uuid", mapping["uuid"]]
                        active.append(self.start_worker(name, cmd, mapping, pf_file))
                        self._heartbeat(f"Launched {name} on GPU {phys}")
            if todo or active:
                time.sleep(2.0)

    # ---------------- Stage A0 ----------------
    def stage_a0(self) -> None:
        self.stage = "A0"
        self._heartbeat("Starting Stage A0 static & asset verification (zero GT reads)")
        a0 = self.attempt / "stage_a0"
        a0.mkdir(parents=True, exist_ok=False)

        # 1. Section 2 static checks (verify both v1 parent locks and v1.1 locks)
        for label, args in (
            ("v1_handoff_check", ["scripts/s52_check_handoff.py"]),
            ("v11_handoff_check", ["scripts/s52_v11_check_handoff.py"]),
            ("unit_tests", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_s52*.py", "-v"]),
        ):
            cmd = [str(DET_PY), "-B", *args]
            res = subprocess.run(cmd, cwd=ROOT, env=cpu_env(1, self.py_path), text=True, capture_output=True)
            write_json(a0 / f"{label}.json", {"command": cmd, "exit_code": res.returncode, "stdout": res.stdout, "stderr": res.stderr})
            if res.returncode != 0:
                raise RuntimeError(f"A0 {label} failed:\n{res.stderr}")

        # 2. Verify packages & score_python
        pkgs = engine_packages()
        if pkgs["torch"] != "2.6.0+cu124" or pkgs["scipy"] != "1.13.0":
            raise RuntimeError(f"Package mismatch vs S51 r4: {pkgs}")
        score_check = subprocess.run(
            [str(SCORE_PY), "-B", "-c", "import numpy, scipy, yaml; print(numpy.__version__, scipy.__version__)"],
            cwd=ROOT,
            env=cpu_env(1, str(ROOT / "scripts")),
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()

        # 3. Verify S51 asset_locks.json (65 caches, zero GT open!)
        install_gt_guard(set(), allow_historical=False)
        ref_assets = read_json(ROOT / SPEC["data"]["asset_lock"])
        inv_doc = load_inventory_doc()
        split_doc = load_split_doc()

        if sha256_file(Path(ref_assets["detector_checkpoint"]["path"])) != SPEC["data"]["detector_sha256"]:
            raise RuntimeError("Detector checkpoint SHA mismatch")
        s26_inv = read_json(SOURCE / "input_inventory.json")
        if sha256_file(Path(s26_inv["pafpn_proj"]["path"])) != ref_assets["projection_sha256"]:
            raise RuntimeError("PAFPN projection SHA mismatch")
        if git("rev-parse", "HEAD", cwd=OC_SORT_ROOT) != ref_assets["ocsort_commit"]:
            raise RuntimeError("OC-SORT commit mismatch")
        if git("rev-parse", "HEAD:TrackEval", cwd=TRACKEVAL_ROOT.parent) != ref_assets["trackeval_tree"]:
            raise RuntimeError("TrackEval tree mismatch")

        d_fit_seqs = set(split_doc["motion_train"]["sequences"])
        d_tails = SPEC["data"]["dev_training_tails"]
        pf_tails = inv_doc["calibration"]
        d_fit_count = 0
        pf_fit_count = 0
        verified_caches = {}
        for split_name in ("train", "val"):
            for seq, meta in sorted(inv_doc[split_name].items()):
                seq_dir = Path(meta["path"])
                if sha256_file(seq_dir / "seqinfo.ini") != meta["seqinfo_sha256"]:
                    raise RuntimeError(f"seqinfo.ini mismatch: {seq}")
                cache_dir = SOURCE / "detector_features" / split_name / seq
                info = read_json(cache_dir / "summary.json")
                exp_cache = ref_assets["cache"][f"{split_name}/{seq}"]
                if sha256_file(cache_dir / "summary.json") != exp_cache["summary"]:
                    raise RuntimeError(f"Cache summary mismatch: {split_name}/{seq}")
                n = int(info["boxes"])
                if (
                    info["frames"] != meta["frames"]
                    or info["gt_read"] is not False
                    or info["conf_min"] != 0.1
                    or info["nms_iou"] != 0.7
                    or info["roi_shape"] != [256, 7, 7]
                    or info["roi_dtype"] != "float16"
                ):
                    raise RuntimeError(f"Cache schema mismatch: {split_name}/{seq}")
                for fname, exp_sha in exp_cache["files"].items():
                    if sha256_file(cache_dir / fname) != exp_sha:
                        raise RuntimeError(f"Cache file mismatch: {split_name}/{seq}/{fname}")
                if (cache_dir / "roi.bin").stat().st_size != n * 256 * 49 * 2 or (cache_dir / "boxes.bin").stat().st_size != n * 5 * 4:
                    raise RuntimeError(f"Cache byte size mismatch: {split_name}/{seq}")
                with np.load(cache_dir / "index.npz", allow_pickle=False) as packed:
                    offsets = packed["offsets"]
                if offsets.shape != (meta["frames"] + 1,) or offsets[0] != 0 or offsets[-1] != n or not (np.diff(offsets) >= 0).all():
                    raise RuntimeError(f"Invalid offsets: {split_name}/{seq}")
                if split_name == "train":
                    pf_end = pf_tails[seq][0] - 1 if seq in pf_tails else meta["frames"]
                    pf_fit_count += count_fit_items(offsets, pf_end)
                    if seq in d_fit_seqs:
                        d_end = d_tails[seq][0] - 1 if seq in d_tails else meta["frames"]
                        d_fit_count += count_fit_items(offsets, d_end)
                verified_caches[f"{split_name}/{seq}"] = {"frames": meta["frames"], "boxes": n}

        if len(verified_caches) != 65 or d_fit_count != 16681 or pf_fit_count != 20355:
            raise RuntimeError(f"A0 counts mismatch: caches={len(verified_caches)}, D={d_fit_count}, PF={pf_fit_count}")

        # 4. A0 JSON round-trip, scalar guard, GT boundary, missing row, and free disk checks
        test_json = a0 / "roundtrip_test.json"
        write_json(test_json, {"ok": True, "d_fit": d_fit_count, "pf_fit": pf_fit_count})
        assert read_json(test_json)["d_fit"] == 16681
        for bad in ({"x": np.int64(1)}, {"x": float("nan")}):
            try:
                json.dumps(bad, allow_nan=False)
                raise AssertionError("Expected TypeError/ValueError on non-standard JSON")
            except (TypeError, ValueError):
                pass
        try:
            design.evaluate("dev8", {})
            raise AssertionError("Expected ValueError on empty evaluation")
        except ValueError:
            pass
        try:
            (Path(inv_doc["train"]["dancetrack0012"]["path"]) / "gt/gt.txt").read_text()
            raise AssertionError("Expected PermissionError reading GT in A0")
        except PermissionError:
            pass

        free_gib = shutil.disk_usage(DATA).free / GIB
        if free_gib < BUDGET["additional_GiB"]:
            raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB")

        write_json(
            a0 / "asset_locks.json",
            {
                "at": now(),
                "caches_verified": len(verified_caches),
                "d_fit_queries": d_fit_count,
                "pf_fit_queries": pf_fit_count,
                "detector_checkpoint": ref_assets["detector_checkpoint"],
                "projection_sha256": ref_assets["projection_sha256"],
                "ocsort_commit": ref_assets["ocsort_commit"],
                "trackeval_tree": ref_assets["trackeval_tree"],
                "gt_read": False,
                "gt_access_events": gt_access_events(),
            },
        )

        # Lock all S52 execution scripts & frozen protocol files
        s52_scripts = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "scripts").glob("s52_*.py"))
        all_lock_paths = sorted(set(SPEC["locks"]) | set(s52_scripts) | {str(PROTOCOL.relative_to(ROOT)), str(PARENT_PROTOCOL.relative_to(ROOT))})
        self.locked_sources = {rel: sha256_file(ROOT / rel) for rel in all_lock_paths}
        src_snap = a0 / "sources"
        src_snap.mkdir()
        for rel in all_lock_paths:
            dst = src_snap / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dst)
        write_json(
            a0 / "execution_lock.json",
            {
                "at": now(),
                "head": git("rev-parse", "HEAD"),
                "protocol_sha256": PROTOCOL_SHA,
                "locked_files": self.locked_sources,
            },
        )
        write_json(
            a0 / "preflight.json",
            {
                "status": "PASS_ASSET_LOCKS",
                "at": now(),
                "protocol_sha256": PROTOCOL_SHA,
                "asset_locks_sha256": sha256_file(a0 / "asset_locks.json"),
                "engine_packages": pkgs,
                "score_env": score_check,
                "free_gib": free_gib,
                "gt_read": False,
            },
        )
        self._heartbeat("Stage A0 PASSED (65 caches, D=16681, PF=20355, 0 GT reads)")

    # ---------------- Stage A1 ----------------
    def stage_a1(self) -> dict[str, Any]:
        self.stage = "A1"
        self._heartbeat("Starting Stage A1 parity + 7x12-step smoke on GPU 1")
        snap, pf_path = self.preflight("a1_smoke")
        card1 = snap["probed_by_uuid"]["1"]
        if not card1["idle_eligible"]:
            raise RuntimeError("Physical GPU 1 is not idle for A1 smoke")
        cmd = [
            str(DET_PY),
            "-B",
            "scripts/s52_worker.py",
            "a1_smoke",
            str(self.attempt),
            "--physical",
            "1",
            "--uuid",
            card1["uuid"],
        ]
        self.wait_all([self.start_worker("a1_smoke", cmd, card1, pf_path)])
        smoke = read_json(self.attempt / "stage_a1/smoke.json")
        if smoke["status"] != "PASS":
            raise RuntimeError("A1 smoke failed")

        # Resource forecast
        avail_snap, _ = self.preflight("a1_avail", persist=False)
        n_cards = max(1, len(avail_snap["idle_eligible_gpus"]))
        steady_max = max(v["steady_seconds_per_step"] for v in smoke["smoke_fits"].values())
        d_fit_s = steady_max * 33366
        pf_fit_s = steady_max * 40710
        # S50 C reference: 1518.745 GPU-s for 96,768 cal + 60,520 formal frames, x 1.3 safety
        s50_rate = 1518.745 / (96768 + 60520) * 1.3
        d_c_s = s50_rate * (324 * 512 + 166430) + 300
        p_c_s = s50_rate * (324 * 640 + 459144)
        f_c_s = s50_rate * (648 * 640 + 765240)

        d_gpu_s = 300.0 if self.reuse_r3 else (6 * d_fit_s + d_c_s)
        p_gpu_s = 6 * pf_fit_s + p_c_s
        f_gpu_s = 12 * pf_fit_s + f_c_s
        total_gpu_h = (self.gpu_seconds() + d_gpu_s + p_gpu_s + f_gpu_s) / 3600.0
        est_wall_s = self.elapsed() + (d_gpu_s + p_gpu_s + f_gpu_s) / n_cards + 1200 + BUDGET["reserve_R_minutes"] * 60.0
        forecast = {
            "at": now(),
            "reuse_r3_stage_d": self.reuse_r3,
            "idle_gpus": avail_snap["idle_eligible_gpus"],
            "steady_seconds_per_step_max": steady_max,
            "projected_d_gpuh": d_gpu_s / 3600.0,
            "projected_p_gpuh": p_gpu_s / 3600.0,
            "projected_f_gpuh": f_gpu_s / 3600.0,
            "projected_total_gpuh": total_gpu_h,
            "projected_wall_minutes": est_wall_s / 60.0,
            "fits_full_budget": total_gpu_h <= BUDGET["GPUh"] and est_wall_s <= BUDGET["wall_minutes"] * 60.0,
        }
        write_json(self.attempt / "stage_a1/forecast.json", forecast)
        self._heartbeat(f"Stage A1 PASSED (proj D+P+F={total_gpu_h:.2f} GPUh, {est_wall_s/60.0:.1f} min on {n_cards} GPUs)")
        return forecast

    # ---------------- Blind Seal Helper ----------------
    def _seal_scope(self, scope: str, rollouts_root: Path, blind_path: Path, expected_keys: list[tuple[int, str, str, str]]) -> dict[str, Any]:
        inv_doc = load_inventory_doc()
        split_doc = load_split_doc()
        split_name = "train" if scope == "D" else "val"
        seqs = sorted(split_doc["motion_dev"]["sequences"]) if scope == "D" else sorted(inv_doc["val"])

        conditions: dict[str, Any] = {}
        total_rows = 0
        for seed, arm, policy, cal_mode in expected_keys:
            label = key_label(scope, seed, arm, policy, cal_mode)
            rdir = rollouts_root / label
            rec = read_json(rdir / "receipt.json")
            if rec["status"] != "COMPLETED" or rec["gt_read"] is not False or rec["prefix"]["status"] != "PASS":
                raise RuntimeError(f"Rollout check failed for {label}")
            for seq in seqs:
                srec = rec["sequences"][seq]
                txt_path = rdir / f"{seq}.txt"
                led_path = rdir / f"{seq}.jsonl.gz"
                if sha256_file(txt_path) != srec["txt_sha256"] or sha256_file(led_path) != srec["ledger_sha256"]:
                    raise RuntimeError(f"Hash mismatch sealing {label}/{seq}")
                raw_lines = txt_path.read_text(encoding="utf-8").splitlines()
                with gzip.open(led_path, "rt", encoding="utf-8") as gz:
                    logs = [json.loads(ln) for ln in gz]
                if len(logs) != srec["frames"]:
                    raise RuntimeError(f"Ledger frame count mismatch on {label}/{seq}")
                cache = SOURCE / "detector_features" / split_name / seq
                with np.load(cache / "index.npz", allow_pickle=False) as packed:
                    offsets = packed["offsets"]
                boxes = np.memmap(cache / "boxes.bin", np.float32, mode="r", shape=(int(offsets[-1]), 5))
                rebuilt = []
                for entry in logs:
                    f = entry["t"]
                    if int(offsets[f] - offsets[f - 1]) != int(entry["n"]):
                        raise RuntimeError(f"Detection count mismatch on {label}/{seq}/f{f}")
                    for det_i, tid in entry["emitted"]:
                        x1, y1, x2, y2 = boxes[int(offsets[f - 1]) + int(det_i), :4]
                        rebuilt.append(f"{f},{tid},{x1:.9g},{y1:.9g},{x2 - x1:.9g},{y2 - y1:.9g},1,-1,-1,-1")
                if Counter(raw_lines) != Counter(rebuilt):
                    raise RuntimeError(f"MOT row reconstruction mismatch on {label}/{seq}")
                total_rows += len(raw_lines)

            conditions[label] = {
                "scope": scope,
                "seed": int(seed),
                "arm": arm,
                "policy": policy,
                "calibration_mode": cal_mode,
                "trackers": str(rdir),
                "gt_read": False,
                "prefix": rec["prefix"],
                "sequences": rec["sequences"],
            }

        payload = {
            "at": now(),
            "scope": scope,
            "gt_read": False,
            "total_conditions": len(conditions),
            "total_sequences": len(conditions) * len(seqs),
            "total_emitted_rows": total_rows,
            "conditions": conditions,
        }
        write_json(blind_path, payload)
        return payload

    # ---------------- Stage D ----------------
    def _verify_and_reuse_r3_stage_d(self, d_dir: Path) -> None:
        from s52_common import PARENT_PROTOCOL_SHA

        r3_root = PARENT_RUN / "attempts/r3"
        r3_a0 = read_json(r3_root / "stage_a0/preflight.json")
        r3_a1 = read_json(r3_root / "stage_a1/smoke.json")
        r3_state = read_json(r3_root / "run_state.json")
        if (
            r3_a0["status"] != "PASS_ASSET_LOCKS"
            or r3_a0["gt_read"] is not False
            or r3_a0["protocol_sha256"] != PARENT_PROTOCOL_SHA
            or r3_a1["status"] != "PASS"
            or r3_state["hardware_fault"] is not False
        ):
            raise RuntimeError("Parent r3 A0/A1/hardware state invalid for reuse")

        inv_doc = load_inventory_doc()
        split_doc = load_split_doc()
        dev8_seqs = sorted(split_doc["motion_dev"]["sequences"])
        val_seqs = set(inv_doc["val"])
        forbidden_gt = set(dev8_seqs) | val_seqs
        for gfile in sorted((r3_root / "gt_logs").glob("*.json")):
            for ev in read_json(gfile).get("events", []):
                if any(seq in ev["path"] for seq in forbidden_gt):
                    raise RuntimeError(f"Parent r3 violated GT boundary: {ev}")

        d_arms = list(design.DEV)
        seed = 73
        r3_d = r3_root / "stage_d"
        fit_hashes = {}
        streams = set()
        for arm in d_arms:
            fdir = r3_d / "fits" / f"{arm}_s{seed}"
            fit = read_json(fdir / "summary.json")
            if (
                fit["status"] != "COMPLETED"
                or fit["epochs"] != 6
                or fit["steps"] != 33366
                or fit["samples"] != 100086
                or fit["reload"] != "EXACT"
            ):
                raise RuntimeError(f"Parent r3 fit incomplete: {arm}")
            if sha256_file(fdir / "final.pt") != fit["checkpoint_sha256"]:
                raise RuntimeError(f"Parent r3 checkpoint hash mismatch: {arm}")
            if sha256_file(fdir / "steps.jsonl") != fit["steps_log_sha256"]:
                raise RuntimeError(f"Parent r3 steps log hash mismatch: {arm}")
            streams.add(fit["curves"][0]["raw_sample_stream_sha256"])
            fit_hashes[arm] = fit["checkpoint_sha256"]
        if len(streams) != 1:
            raise RuntimeError("Parent r3 training sample streams diverged")

        cal_hashes = {}
        for arm in d_arms:
            for policy in design.POLICIES:
                rpath = r3_d / "calibration" / f"{arm}_s{seed}_{policy}_AUTO/receipt.json"
                cal = read_json(rpath)
                if (
                    cal["status"] != "COMPLETED"
                    or cal["eval_gt_read"] is not False
                    or len(cal["candidates"]) != 27
                    or cal["checkpoint_sha256"] != fit_hashes[arm]
                ):
                    raise RuntimeError(f"Parent r3 calibration invalid: {arm}/{policy}")
                cal_hashes[f"{arm}_{policy}"] = sha256_file(rpath)

        d_keys = list(design.matrix("dev8"))
        rollout_hashes = {}
        for k_seed, arm, policy, cal_mode in d_keys:
            label = key_label("D", k_seed, arm, policy, cal_mode)
            rdir = r3_d / "rollouts" / label
            rec = read_json(rdir / "receipt.json")
            if rec["status"] != "COMPLETED" or rec["gt_read"] is not False or rec["prefix"]["status"] != "PASS":
                raise RuntimeError(f"Parent r3 rollout incomplete: {label}")
            if set(rec["sequences"]) != set(dev8_seqs):
                raise RuntimeError(f"Parent r3 rollout coverage mismatch: {label}")
            for seq in dev8_seqs:
                srec = rec["sequences"][seq]
                if (
                    sha256_file(rdir / f"{seq}.txt") != srec["txt_sha256"]
                    or sha256_file(rdir / f"{seq}.jsonl.gz") != srec["ledger_sha256"]
                ):
                    raise RuntimeError(f"Parent r3 rollout hash mismatch: {label}/{seq}")
            rollout_hashes[label] = sha256_file(rdir / "receipt.json")

        for sub in ("fits", "calibration", "rollouts"):
            (d_dir / sub).symlink_to(r3_d / sub, target_is_directory=True)
        write_json(
            d_dir / "reused_from_r3.json",
            {
                "at": now(),
                "parent_attempt": str(r3_root),
                "parent_gpu_seconds": float(r3_state["gpu_seconds"]),
                "parent_wall_seconds": float(r3_state["wall_seconds"]),
                "dev8_gt_read_in_r3": False,
                "val25_gt_read_in_r3": False,
                "verified_fits": fit_hashes,
                "verified_calibrations": cal_hashes,
                "verified_rollouts": rollout_hashes,
            },
        )
        self._heartbeat("Verified and reused r3 Stage D (6 fits, 12 cals, 22 dev8 rollouts, 0 GT reads)")

    def stage_d(self) -> dict[str, Any]:
        self.stage = "D"
        d_dir = self.attempt / "stage_d"
        d_dir.mkdir(parents=True, exist_ok=False)
        d_arms = list(design.DEV)
        d_keys = list(design.matrix("dev8"))
        seed = 73

        if self.reuse_r3:
            self._heartbeat("Starting Stage D (reusing verified r3 fits/cals/rollouts, running 4 GPU1 profiles + TrackEval)")
            self._verify_and_reuse_r3_stage_d(d_dir)
        else:
            self._heartbeat("Starting Stage D (6 fits, 12 AUTO cals, 22 dev8 rollouts, 4 GPU1 profiles)")
            # 1. Fit 6 arms
            fit_tasks = [
                (
                    f"d_fit_{arm}_s{seed}",
                    ["fit", str(self.attempt), "--scope", "D", "--arm", arm, "--seed", str(seed), "--dest", str(d_dir / "fits" / f"{arm}_s{seed}")],
                )
                for arm in d_arms
            ]
            self.run_gpu_queue("d_fit", fit_tasks)
            streams = {
                read_json(d_dir / "fits" / f"{arm}_s{seed}/summary.json")["curves"][0]["raw_sample_stream_sha256"]
                for arm in d_arms
            }
            if len(streams) != 1:
                raise RuntimeError("D training raw sample streams diverged across arms")

            # 2. Calibrate 6 arms (12 receipts)
            cal_tasks = [
                (
                    f"d_cal_{arm}_s{seed}",
                    [
                        "cal",
                        str(self.attempt),
                        "--scope",
                        "D",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--fit_dir",
                        str(d_dir / "fits" / f"{arm}_s{seed}"),
                        "--dest",
                        str(d_dir / "calibration"),
                    ],
                )
                for arm in d_arms
            ]
            self.run_gpu_queue("d_cal", cal_tasks)

            # 3. 22 dev8 rollouts
            infer_tasks = []
            for k_seed, arm, policy, cal_mode in d_keys:
                cal_arm = arm if cal_mode == "AUTO" else "BASE"
                cal_receipt = d_dir / "calibration" / f"{cal_arm}_s{k_seed}_{policy}_AUTO/receipt.json"
                label = key_label("D", k_seed, arm, policy, cal_mode)
                infer_tasks.append(
                    (
                        f"d_inf_{label}",
                        [
                            "infer",
                            str(self.attempt),
                            "--scope",
                            "D",
                            "--arm",
                            arm,
                            "--seed",
                            str(k_seed),
                            "--policy",
                            policy,
                            "--cal_mode",
                            cal_mode,
                            "--cal_receipt",
                            str(cal_receipt),
                            "--fit_dir",
                            str(d_dir / "fits" / f"{arm}_s{k_seed}"),
                            "--dest",
                            str(d_dir / "rollouts" / label),
                        ],
                    )
                )
            self.run_gpu_queue("d_inf", infer_tasks)

        # 4. GPU 1 synchronous profiling (BASE, V_OUT x PLAIN, HYBRID)
        prof_dir = d_dir / "profile"
        prof_dir.mkdir(parents=True, exist_ok=False)
        for arm in ("BASE", "V_OUT"):
            for policy in ("PLAIN", "HYBRID"):
                snap, pf_path = self.preflight(f"d_prof_{arm}_{policy}")
                card1 = snap["probed_by_uuid"]["1"]
                if not card1["idle_eligible"]:
                    raise RuntimeError(f"Physical GPU 1 unavailable for profiling {arm}/{policy}")
                cal_receipt = d_dir / "calibration" / f"{arm}_s73_{policy}_AUTO/receipt.json"
                cmd = [
                    str(DET_PY),
                    "-B",
                    "scripts/s52_worker.py",
                    "profile",
                    str(self.attempt),
                    "--scope",
                    "D",
                    "--arm",
                    arm,
                    "--seed",
                    "73",
                    "--policy",
                    policy,
                    "--cal_receipt",
                    str(cal_receipt),
                    "--fit_dir",
                    str(d_dir / "fits" / f"{arm}_s73"),
                    "--dest",
                    str(prof_dir / f"{arm}_{policy}.json"),
                    "--physical",
                    "1",
                    "--uuid",
                    card1["uuid"],
                ]
                self.wait_all([self.start_worker(f"d_prof_{arm}_{policy}", cmd, card1, pf_path)])

        # 5. Blind seal and CPU TrackEval
        blind_path = d_dir / "blind_lock_d.json"
        self._seal_scope("D", d_dir / "rollouts", blind_path, d_keys)
        self.wait_all(
            [
                self.start_worker(
                    "d_cpu_score",
                    [str(SCORE_PY), "-B", "scripts/s52_score.py", str(self.attempt), str(blind_path), "D"],
                    is_score=True,
                )
            ]
        )
        decision = read_json(d_dir / "decision.json")
        self._heartbeat(f"Stage D PASSED: authorize_F={decision['authorize_F']}, ref={decision['verdict']['reference']}")
        return decision

    # ---------------- Stage P ----------------
    def stage_p(self, d_decision: dict[str, Any]) -> list[tuple[int, str, str, str]]:
        self.stage = "P"
        self._heartbeat("Starting Stage P (6 fits, 12 AUTO cals, 18 val25 rollouts)")
        p_dir = self.attempt / "stage_p"
        p_dir.mkdir(parents=True, exist_ok=False)

        fit_pairs = [(seed, arm) for seed in design.SEEDS for arm in design.BRIDGE]
        fit_tasks = [
            (
                f"p_fit_{arm}_s{seed}",
                ["fit", str(self.attempt), "--scope", "PF", "--arm", arm, "--seed", str(seed), "--dest", str(p_dir / "fits" / f"{arm}_s{seed}")],
            )
            for seed, arm in fit_pairs
        ]
        self.run_gpu_queue("p_fit", fit_tasks)
        for seed in design.SEEDS:
            s_base = read_json(p_dir / "fits" / f"BASE_s{seed}/summary.json")["curves"][0]["raw_sample_stream_sha256"]
            s_k0 = read_json(p_dir / "fits" / f"K0_s{seed}/summary.json")["curves"][0]["raw_sample_stream_sha256"]
            if s_base != s_k0:
                raise RuntimeError(f"P training sample stream mismatch on seed {seed}")

        cal_tasks = [
            (
                f"p_cal_{arm}_s{seed}",
                [
                    "cal",
                    str(self.attempt),
                    "--scope",
                    "PF",
                    "--arm",
                    arm,
                    "--seed",
                    str(seed),
                    "--fit_dir",
                    str(p_dir / "fits" / f"{arm}_s{seed}"),
                    "--dest",
                    str(p_dir / "calibration"),
                ],
            )
            for seed, arm in fit_pairs
        ]
        self.run_gpu_queue("p_cal", cal_tasks)

        p_keys = list(design.matrix("bridge"))
        infer_tasks = []
        for seed, arm, policy, cal_mode in p_keys:
            cal_arm = arm if cal_mode == "AUTO" else "BASE"
            cal_receipt = p_dir / "calibration" / f"{cal_arm}_s{seed}_{policy}_AUTO/receipt.json"
            label = key_label("PF", seed, arm, policy, cal_mode)
            infer_tasks.append(
                (
                    f"p_inf_{label}",
                    [
                        "infer",
                        str(self.attempt),
                        "--scope",
                        "PF",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--policy",
                        policy,
                        "--cal_mode",
                        cal_mode,
                        "--cal_receipt",
                        str(cal_receipt),
                        "--fit_dir",
                        str(p_dir / "fits" / f"{arm}_s{seed}"),
                        "--dest",
                        str(p_dir / "rollouts" / label),
                    ],
                )
            )
        self.run_gpu_queue("p_inf", infer_tasks)

        # Update throughput forecast for F
        p_fit_times = [read_json(p_dir / "fits" / f"{arm}_s{seed}/summary.json")["elapsed_seconds"] for seed, arm in fit_pairs]
        p_inf_times = [read_json(p_dir / "rollouts" / key_label("PF", *k) / "receipt.json")["seconds"] for k in p_keys]
        avg_pf_fit = max(p_fit_times)
        avg_pf_inf = sum(p_inf_times) / len(p_inf_times)
        snap, _ = self.preflight("p_avail", persist=False)
        n_cards = max(1, len(snap["idle_eligible_gpus"]))
        est_f_gpu_s = 12 * avg_pf_fit + 30 * avg_pf_inf + 600
        est_f_wall_s = math.ceil(12 / n_cards) * avg_pf_fit + math.ceil(30 / n_cards) * avg_pf_inf + 900
        rem_wall_s = (BUDGET["wall_minutes"] - BUDGET["reserve_R_minutes"]) * 60.0 - self.elapsed()
        rem_gpu_s = BUDGET["GPUh"] * 3600.0 - self.gpu_seconds()
        fits_f = (est_f_gpu_s <= rem_gpu_s) and (est_f_wall_s <= rem_wall_s)
        write_json(
            p_dir / "forecast.json",
            {
                "at": now(),
                "authorize_F_from_D": bool(d_decision["authorize_F"]),
                "est_f_gpu_hours": est_f_gpu_s / 3600.0,
                "est_f_wall_minutes": est_f_wall_s / 60.0,
                "remaining_gpu_hours": rem_gpu_s / 3600.0,
                "remaining_wall_minutes": rem_wall_s / 60.0,
                "budget_sufficient_for_F": fits_f,
            },
        )
        self._heartbeat(f"Stage P completed (18 val25 rollouts); F_auth={d_decision['authorize_F']}, budget_ok={fits_f}")
        return p_keys

    # ---------------- Stage F ----------------
    def stage_f(self) -> list[tuple[int, str, str, str]]:
        self.stage = "F"
        self._heartbeat("Starting Stage F (12 fits, 24 AUTO cals, 30 val25 rollouts)")
        f_dir = self.attempt / "stage_f"
        p_dir = self.attempt / "stage_p"
        f_dir.mkdir(parents=True, exist_ok=False)

        fit_pairs = [(seed, arm) for arm in design.EXTRA for seed in design.SEEDS]
        fit_tasks = [
            (
                f"f_fit_{arm}_s{seed}",
                ["fit", str(self.attempt), "--scope", "PF", "--arm", arm, "--seed", str(seed), "--dest", str(f_dir / "fits" / f"{arm}_s{seed}")],
            )
            for seed, arm in fit_pairs
        ]
        self.run_gpu_queue("f_fit", fit_tasks)

        cal_tasks = [
            (
                f"f_cal_{arm}_s{seed}",
                [
                    "cal",
                    str(self.attempt),
                    "--scope",
                    "PF",
                    "--arm",
                    arm,
                    "--seed",
                    str(seed),
                    "--fit_dir",
                    str(f_dir / "fits" / f"{arm}_s{seed}"),
                    "--dest",
                    str(f_dir / "calibration"),
                ],
            )
            for seed, arm in fit_pairs
        ]
        self.run_gpu_queue("f_cal", cal_tasks)

        f_keys = list(design.matrix("confirm"))
        infer_tasks = []
        for seed, arm, policy, cal_mode in f_keys:
            if cal_mode == "AUTO":
                cal_receipt = f_dir / "calibration" / f"{arm}_s{seed}_{policy}_AUTO/receipt.json"
            else:
                cal_receipt = p_dir / "calibration" / f"BASE_s{seed}_{policy}_AUTO/receipt.json"
            label = key_label("PF", seed, arm, policy, cal_mode)
            infer_tasks.append(
                (
                    f"f_inf_{label}",
                    [
                        "infer",
                        str(self.attempt),
                        "--scope",
                        "PF",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--policy",
                        policy,
                        "--cal_mode",
                        cal_mode,
                        "--cal_receipt",
                        str(cal_receipt),
                        "--fit_dir",
                        str(f_dir / "fits" / f"{arm}_s{seed}"),
                        "--dest",
                        str(f_dir / "rollouts" / label),
                    ],
                )
            )
        self.run_gpu_queue("f_inf", infer_tasks)
        self._heartbeat("Stage F completed (30 val25 rollouts)")
        return f_keys

    # ---------------- Stage V ----------------
    def stage_v(self, p_keys: list[tuple[int, str, str, str]], f_keys: list[tuple[int, str, str, str]]) -> None:
        self.stage = "V"
        self._heartbeat(f"Starting Stage V (sealing {len(p_keys) + len(f_keys)} val25 conditions, single CPU TrackEval)")
        v_dir = self.attempt / "stage_v"
        v_dir.mkdir(parents=True, exist_ok=False)

        # Combine P and F rollouts into a unified sealed symlink folder under stage_v/rollouts
        sealed_root = v_dir / "rollouts"
        sealed_root.mkdir()
        for k in p_keys:
            label = key_label("PF", *k)
            (sealed_root / label).symlink_to(self.attempt / "stage_p/rollouts" / label, target_is_directory=True)
        for k in f_keys:
            label = key_label("PF", *k)
            (sealed_root / label).symlink_to(self.attempt / "stage_f/rollouts" / label, target_is_directory=True)

        blind_path = v_dir / "blind_lock_v.json"
        self._seal_scope("PF", sealed_root, blind_path, [*p_keys, *f_keys])
        self.wait_all(
            [
                self.start_worker(
                    "v_cpu_score",
                    [str(SCORE_PY), "-B", "scripts/s52_score.py", str(self.attempt), str(blind_path), "V"],
                    is_score=True,
                )
            ]
        )
        self._heartbeat("Stage V PASSED")

    def run(self) -> int:
        terminal_status = "COMPLETED"
        p_keys: list[tuple[int, str, str, str]] = []
        f_keys: list[tuple[int, str, str, str]] = []
        try:
            self.stage_a0()
            self.stage_a1()
            d_decision = self.stage_d()
            p_keys = self.stage_p(d_decision)
            p_forecast = read_json(self.attempt / "stage_p/forecast.json")
            if d_decision["authorize_F"] and p_forecast["budget_sufficient_for_F"]:
                try:
                    f_keys = self.stage_f()
                except BaseException as f_exc:
                    stop_workers(self.workers)
                    self.f_skip_reason = f"Stage F stopped mid-run: {f_exc}"
                    self.stop_reason = self.f_skip_reason
                    f_keys = []
                    self._heartbeat(f"Stage F failed/stopped cleanly ({f_exc}); proceeding to score P in Stage V")
            else:
                self.f_skip_reason = (
                    "D gate failed (authorize_F=False)"
                    if not d_decision["authorize_F"]
                    else "Budget insufficient for F after P"
                )
                self._heartbeat(f"Skipping Stage F: {self.f_skip_reason}")
            self.stage_v(p_keys, f_keys)
        except BaseException as exc:
            stop_workers(self.workers)
            terminal_status = "PARTIAL" if p_keys or (self.attempt / "stage_d/decision.json").is_file() else "FAILED"
            self.stop_reason = f"{self.stage} stopped: {exc}"
            write_json(
                self.attempt / "failure.json",
                {
                    "at": now(),
                    "stage": self.stage,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "hardware_fault": self.hardware_fault,
                },
            )
            self._heartbeat(f"STOP at {self.stage}: {exc}")
        finally:
            stop_workers(self.workers)
            for w in self.workers:
                w.poll()
            self.stage = "R"
            write_json(
                self.attempt / "run_state.json",
                {
                    "at": now(),
                    "terminal_status": terminal_status,
                    "last_stage": self.stage,
                    "stop_reason": self.stop_reason,
                    "f_skip_reason": self.f_skip_reason,
                    "wall_seconds": self.elapsed(),
                    "gpu_seconds": self.gpu_seconds(),
                    "hardware_fault": self.hardware_fault,
                },
            )
            report_ok = True
            try:
                manifest = export_report(self.attempt, REPORT)
                self._heartbeat(f"Stage R report exported: {manifest['status']} decisions={manifest['decisions']}")
            except BaseException:
                report_ok = False
                write_json(self.attempt / "report_failure.json", {"at": now(), "traceback": traceback.format_exc()})
                traceback.print_exc()
        return 0 if (terminal_status == "COMPLETED" and report_ok) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", default="r4")
    parser.add_argument("--no-reuse-r3", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("s52_run.py orchestrator must remain CPU-only (CUDA_VISIBLE_DEVICES='')")
    if Path(sys.executable) != DET_PY:
        raise RuntimeError(f"Expected mot-det python {DET_PY}")

    def _on_term(signum, _frame):
        raise KeyboardInterrupt(f"Orchestrator received signal {signum}")

    signal.signal(signal.SIGTERM, _on_term)
    raise SystemExit(Orchestrator(args.attempt, reuse_r3=not args.no_reuse_r3).run())


if __name__ == "__main__":
    main()
