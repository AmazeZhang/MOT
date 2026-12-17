"""S47 v2 staged runner, with bounded automatic advancement and fail-closed reporting."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import time
import traceback

from s47r_common import (ROOT, SAM_PY, SCORE_PY, VIEWS, ALPHA_MIX, max_rss_mib, now, read_json,
                         rows_to_mot_text, sha256_file, targeted_gpu_preflight, write_csv, write_json)
from s47v2_report import export, replay
from s47v2_runtime import (GIB, ID, PROTOCOL_SHA, REPORT, RUN, START_FILE, Worker, bytes_in, check_hardware,
                           check_kernel, check_sources, check_wall_disk, cpu_env, elapsed_wall, host_memory_gib,
                           limits, project_schedule, protocol, smoke_projection_row, stop_workers, summarize_a1,
                           worker_env)


class StageStop(RuntimeError):
    pass


def optional_json(path: Path, default=None):
    return read_json(path) if path.is_file() else default


def collect_progress(workers, cards, queues, u, init_s, init_folder, finished):
    remaining = {}
    for card, queue in queues.items():
        if card in finished:
            remaining[card] = 0.0
            continue
        pending = [(i, j) for i, j in enumerate(queue) if not (RUN / f"stage_b/job_stats/{j['arm']}__{j['seq']}.json").is_file()]
        if not pending:
            remaining[card] = 0.0
            continue
        progress = optional_json(RUN / f"stage_b/progress/gpu{card}.json", {})
        _, first = pending[0]
        active = progress.get("job") == f"{first['arm']}__{first['seq']}"
        queue_frames = sum(j["frames"] for _, j in pending)
        if active:
            # Heartbeat precedes the reported detection fetch; charge that frame as remaining.
            completed = progress["next_frame"] - 1
            remaining[card] = u * (queue_frames - completed)
            if progress["phase"] == "render_and_lock":
                remaining[card] += max(1.0, u * 16 - (time.monotonic() - progress["at_mono"]))
        else:
            elapsed_init = next((w.cost() for w in workers if w.mapping["physical_index"] == card), 0.0)
            remaining[card] = u * queue_frames
            if not (init_folder / f"gpu{card}.json").exists():
                remaining[card] += max(0.0, init_s - elapsed_init)
    return remaining


class Monitor:
    def __init__(self):
        self.stage = "A0"
        self.workers = []
        self.resources = {}
        self.stage_t0 = time.monotonic()
        self.kernel_since = datetime.fromisoformat(read_json(START_FILE)["at"]).strftime("%Y-%m-%d %H:%M:%S")
        self.peak_host = 0.0
        self.prior_a1 = {}

    def start(self, stage):
        self.stage = stage
        self.workers = []
        self.peak_host = 0.0
        self.stage_t0 = time.monotonic()
        print(f"S47 v2 {stage} started {now()}", flush=True)

    def resources_for_current(self):
        st = self.stage
        old = self.prior_a1 if st == "A1" else {}
        peaks = [w.peak_mib for w in self.workers if w.mapping]
        if old.get("peak_process_mib") is not None:
            peaks.append(old["peak_process_mib"])
        return {"wall_seconds": time.monotonic() - self.stage_t0 + old.get("wall_seconds", 0.0),
                "gpu_seconds": sum(w.cost() for w in self.workers if w.mapping) + old.get("gpu_seconds", 0.0),
                "disk_gib": bytes_in(RUN / f"stage_{st.lower()}") / GIB,
                "peak_process_mib": max(peaks, default=None),
                "peak_host_rss_gib": max(self.peak_host, old.get("peak_host_rss_gib", 0.0))}

    def save(self):
        self.resources[self.stage] = self.resources_for_current()
        write_json(RUN / "execution_resources.json", {"stages": self.resources, "wall_seconds": elapsed_wall(),
                   "total_gpu_seconds": sum(r["gpu_seconds"] for r in self.resources.values()),
                   "disk_gib": (bytes_in(RUN) + bytes_in(REPORT)) / GIB,
                   "prior": {"v1_gpu_hours": 0.101760, "v1_1_gpu_hours": 0.089285}, "at": now()})

    def start_worker(self, attempt, cmd, env, mapping=None, preflight=None):
        w = Worker(self.stage, attempt, cmd, env, mapping, preflight)
        self.workers.append(w)
        return w

    def wait(self, *, queue_plan=None, dispatch=None, forecast=None, init_s=0.0):
        st = self.stage
        hardware_at = 0.0
        next_status = 0.0
        telemetry = (RUN / "stage_a1/r1" if st == "A1" and self.prior_a1 else RUN / f"stage_{st.lower()}") / "monitor_latest.json"
        active_gpu = any(w.mapping for w in self.workers)
        while True:
            codes = [w.poll() for w in self.workers]
            errors = [(w.attempt, code) for w, code in zip(self.workers, codes) if code not in (None, 0)]
            if errors:
                raise StageStop(f"{st} worker exited unsuccessfully: {errors}")
            calc = self.resources_for_current()
            check_wall_disk(st, c_reserved=st in ("A0", "A1", "B"))
            self.peak_host = max(self.peak_host, host_memory_gib(self.workers))
            used_gpu_s = calc["gpu_seconds"]
            if used_gpu_s > limits()[st]["gpu_s"]:
                raise StageStop(f"{st} actual GPU budget exceeded: {used_gpu_s:.6f}s")
            done = all(code == 0 for code in codes)
            current = time.monotonic()
            if active_gpu and (done or current >= hardware_at):
                hardware_at = current + 5.0
                try:
                    observed = targeted_gpu_preflight(attempt_id=f"{ID}_{st}_monitor")
                    check_hardware(self.workers, observed)
                    kernel = check_kernel(self.kernel_since)
                except Exception as exc:
                    write_json(telemetry, {"at": now(), "error": f"{type(exc).__name__}: {exc}"})
                    raise
                write_json(telemetry, {"at": now(), "devices": observed, "kernel": kernel, **calc})
            if st == "B" and not done:
                finished = {w.mapping["physical_index"] for w, code in zip(self.workers, codes) if code == 0}
                cards = tuple(queue_plan)
                rate = (forecast["gpu_s"] - len(cards) * init_s) / protocol()["render"]["totals"]["inference_frame_steps"]
                remaining = collect_progress(self.workers, cards, queue_plan, rate, init_s,
                                             RUN / "stage_b/initialization", finished)
                project_gpu_s = used_gpu_s + sum(remaining.values())
                project_wall_s = elapsed_wall() + max(remaining.values()) + protocol()["forecast"]["render_reserve_s"] + protocol()["forecast"]["c_reserve_s"]
                prior_gpu = self.resources["A1"]["gpu_seconds"]
                if (project_gpu_s > limits()["B"]["gpu_s"] or project_gpu_s + prior_gpu > limits()["total"]["gpu_s"]
                        or project_wall_s > limits()["total"]["wall_s"]):
                    write_json(RUN / "stage_b/runtime_projection_stop.json", {"used_gpu_s": used_gpu_s, "project_gpu_s": project_gpu_s,
                               "project_wall_s": project_wall_s, "remaining_by_gpu": remaining, "at": now()})
                    raise StageStop("B forecast became infeasible during dispatch")
            if done:
                return
            if current >= next_status:
                self.save()
                next_status = current + 40
                if st == "B":
                    complete = sum(1 for p in (RUN / "stage_b/job_stats").glob("*.json") if read_json(p)["status"] == "COMPLETED")
                    print(f"B {complete}/88 complete, {used_gpu_s / 3600:.3f} GPUh used, "
                          f"{project_gpu_s / 3600:.3f} GPUh projected", flush=True)
            headroom = float(limits()[st]["gpu_s"]) - used_gpu_s
            time.sleep(min(1.0, max(0.05, headroom / max(1, len(self.workers) * 2))) if active_gpu else 1.0)


def recalibrate(idle, a1_s, init_s, smokes):
    return project_schedule(protocol(), idle_physical=idle, elapsed_wall_s=elapsed_wall(), a1_gpu_s=a1_s,
                            init_s=init_s, s0=smoke_projection_row(smokes["S0"]),
                            s7=smoke_projection_row(smokes["S7"]) if smokes["S7"] is not None else None,
                            pre_b_disk_gib=(bytes_in(RUN) + bytes_in(REPORT)) / GIB)


def verify_hardware_preflight(path: Path, mon: Monitor) -> dict:
    kernel = check_kernel(mon.kernel_since)
    snapshot = targeted_gpu_preflight(attempt_id=path.stem)
    snapshot["kernel"] = kernel
    write_json(path, snapshot)
    return snapshot


def finish_stage_b(root: Path, schedule: dict, mon: Monitor) -> None:
    from s36_st_idc import link_tracklets_bounded
    from s42_decoders import build_mix_tracklets_from_cache
    from s47r_common import S36_CACHE_TRAIN

    history = {row["seq"]: row for row in read_json(RUN / "stage_a0/historical_24_hashes.json")["sequences"]}
    hashes = {"prediction_sha256": {}, "cache_sha256": {}, "ledger_sha256": {}}
    parity = []
    stats = []
    for phys, queue in schedule.items():
        for job in queue:
            arm, seq, frames = job["arm"], job["seq"], job["frames"]
            item = read_json(root / f"job_stats/{arm}__{seq}.json")
            assert item["status"] == "COMPLETED" and item["frames"] == frames and item["physical_gpu"] == phys
            stats.append(item)
            parity.append({"arm": arm, "sequence": seq, **item["view_row_parity"]})
            for rel, expected in item["output_hashes"].items():
                base, name = rel.split("/", 1)
                dest = {"predictions": "prediction_sha256", "caches": "cache_sha256", "ledgers": "ledger_sha256"}[base]
                assert name not in hashes[dest] and sha256_file(root / rel) == expected
                hashes[dest][name] = expected
    old_scores = {r["arm"] + "__" + r["sequence"]: r for r in stats}
    paired_bits = protocol()["factorial"]
    inactive = []
    for enabled, bits in paired_bits.items():
        for bit, exposure in ((1, "acm_extra_reads"), (2, "motion_suppressions")):
            if not bits[bit]:
                continue
            off_bits = list(bits)
            off_bits[bit] = 0
            disabled = next(a for a, b in paired_bits.items() if b == off_bits)
            for seq in history:
                on = old_scores[f"{enabled}__{seq}"]
                if on["counters"][exposure] == 0:
                    off = old_scores[f"{disabled}__{seq}"]
                    assert all(on["output_hashes"][f"predictions/{enabled}_{v}/{seq}.txt"] == off["output_hashes"][f"predictions/{disabled}_{v}/{seq}.txt"] for v in VIEWS), (enabled, seq, exposure)
                    inactive.append({"arm": enabled, "control": disabled, "sequence": seq, "zero_exposure": exposure, "identical_view_hashes": True})
    write_json(root / "inactive_mechanisms.json", inactive)
    for seq, anchor in history.items():
        tracklets, _ = build_mix_tracklets_from_cache(S36_CACHE_TRAIN / f"{seq}.npz", alpha=ALPHA_MIX)
        rows, _ = link_tracklets_bounded(tracklets, mode="kinematic", threshold=0.35)
        ref = root / "predictions/REF_MK3" / f"{seq}.txt"
        ref.parent.mkdir(exist_ok=True)
        with ref.open("x", encoding="utf-8") as handle:
            handle.write(rows_to_mot_text(rows))
        digest = sha256_file(ref)
        assert digest == anchor["mk3_sha256"], f"REF_MK3 historical drift: {seq}"
        hashes["prediction_sha256"][f"REF_MK3/{seq}.txt"] = digest
    assert tuple(map(len, hashes.values())) == (272, 88, 88)
    write_csv(root / "view_row_parity.csv", list(parity[0]), parity)
    pred_lock = root / "prediction_lock.json"
    write_json(pred_lock, {**hashes, "gt_read": False, "s0_24_historical_parity": True, "ref_mk3_8_historical_parity": True,
                           "caches_count": 88, "ledgers_count": 88, "predictions_count": 272, "at": now()})
    b_disk = check_wall_disk("B", c_reserved=True)
    gpu_s = sum(w.cost() for w in mon.workers)
    assert gpu_s <= limits()["B"]["gpu_s"] and gpu_s + mon.resources["A1"]["gpu_seconds"] <= limits()["total"]["gpu_s"]
    write_json(root / "stage_b_summary.json", {"decision": "PASS_TO_C", "passed": True, "gt_read": False,
               "wall_seconds": time.monotonic() - mon.stage_t0, "active_gpus": list(schedule), "new_disk_gib": b_disk,
               "completed_rollouts": 88, "prediction_files": 272, "gpu_seconds": gpu_s,
               "max_peak_allocated_gib": max(s["peak_vram_gib"] for s in stats),
               "max_peak_reserved_gib": max(s["peak_reserved_gib"] for s in stats),
               "prediction_lock_sha256": sha256_file(pred_lock)})


def stage_progress(stage: str, result: str, reason: str) -> None:
    p = ROOT / "docs/progress_log.md"
    with p.open("a", encoding="utf-8") as handle:
        handle.write(f"\n- {now()} · S47 v2 `{stage}` `{result}`。{reason}\n")


def register_report(manifest: dict, reason: str):
    ident = ID
    report_rel = REPORT.relative_to(ROOT)
    stage = manifest["final_stage"]
    decision = manifest["decision"]
    cover = manifest["coverage"]
    elapsed = manifest["resources"]["wall_seconds"]
    used = manifest["resources"]["total_gpu_seconds"] / 3600
    status = manifest["status"]
    if decision == "INCONCLUSIVE":
        action = "研究端核对当前为首的工程停点和对应原始证据后再决定是否另行下发。"
    elif decision == "ELIGIBLE_FOR_SEPARATE_CONFIRMATION":
        action = "研究端审阅同一 W 的 18 项判门与身份损伤证据，再裁决是否下发独立确认。"
    else:
        action = "研究端审阅失败门槛和身份损伤，归档并停止本方法。"
    description = (f"`{status}` / `{decision}`，停于 `{stage}`。正式闭环 `{cover['completed']}/88`，"
                   f"总体 `{cover['aggregate']}/34`，逐段 `{cover['per_sequence']}/272`。"
                   f"v2 墙钟 `{elapsed:.3f}s`，占用 `{used:.6f} GPUh`。{reason} {action}")
    latest = ROOT / "docs/a2a/LATEST.md"
    current = latest.read_text(encoding="utf-8")
    start = current.index("## 当前 · 2026-12-17 · S47 v2")
    boundary = current.index("\n## 历史", start)
    current_block = (f"## 当前 · 2026-12-17 · S47 v2 `{status}` / `{decision}`\n\n"
                     f"{description}\n\n[权威报告](../../{report_rel}/README.md) · [任务书](S47_ONLINE_LIFECYCLE_V2_TASK.md) · "
                     f"[冻结协议](../../manifests/protocols/{ident}.yaml) · [完整性验收](../../{report_rel}/checks.json)\n")
    latest.write_text(current[:start] + current_block + current[boundary:], encoding="utf-8")
    idx = ROOT / "reports/README.md"
    with idx.open("a", encoding="utf-8") as handle:
        handle.write(f"\n- 2026-12-17 · [S47 v2 回传](feasibility/{ident}/README.md)。{description}\n")
    stage_progress("handoff", decision, f"{description} [权威报告](../{report_rel}/README.md)。\n")


def accept_serialization_repair(folder: Path) -> None:
    failed = RUN / "stage_a1"
    first = read_json(failed / "worker_failure.json")
    outcome = read_json(RUN / "outcome.json")
    assert outcome["stage"] == "A1" and not outcome["gt_read"] and not (RUN / "stage_b").exists()
    assert first["error"] == "TypeError: Object of type bool_ is not JSON serializable"
    lock = read_json(folder / "repair_lock.json")
    assert lock["repair_id"] == "repair_001" and lock["parent_attempt_id"] == "v2_a1_physical1_r0"
    assert lock["patch_sha256"] == sha256_file(folder / "serialization.patch")
    assert lock["fixture_sha256"] == sha256_file(folder / "fixture_result.json")
    for rel, digest in lock["changed_sources"].items():
        assert digest["repaired_sha256"] == sha256_file(ROOT / rel)
    repair = RUN / "repair_001"
    repair.mkdir(exist_ok=False)
    for name in ("repair_lock.json", "serialization.patch", "fixture_result.json"):
        shutil.copyfile(folder / name, repair / name)
    shutil.copytree(REPORT, repair / "initial_report")
    for name in ("execution_resources.json", "outcome.json", "failure.json", "report_replay.json"):
        shutil.copyfile(RUN / name, repair / f"initial_{name}")
    stage_progress("A1", "COMPATIBILITY_REPAIR_001", "首试 S7 跟踪完成后在盲态账本写入处遇到 NumPy bool_ 序列化异常。保留首试缓存、截断账本和退出证据。CPU 夹具验证仅转换 JSON 标量，随后从新的 A1 尝试继续，累计原卡时。")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--started-at")
    p.add_argument("--start-monotonic", type=float)
    p.add_argument("--serialization-repair", type=Path)
    args = p.parse_args()
    os.environ.update(cpu_env(2))
    repaired = args.serialization_repair is not None
    if repaired:
        accept_serialization_repair(args.serialization_repair)
    else:
        assert not REPORT.exists(), "v2 report directory already exists"
        assert args.started_at is not None and args.start_monotonic is not None
        RUN.mkdir(exist_ok=False)
        write_json(START_FILE, {"at": args.started_at, "monotonic_s": args.start_monotonic,
                               "recorded_at": now(), "protocol_sha256": PROTOCOL_SHA, "dispatch": "explicit user authorization"})
    assert 0 <= elapsed_wall() < limits()["total"]["wall_s"]
    mon = Monitor()
    if repaired:
        old = read_json(RUN / "repair_001/initial_execution_resources.json")["stages"]
        mon.resources = dict(old)
        mon.prior_a1 = old["A1"]
    reason = ""
    complete = False
    old_handler = signal.getsignal(signal.SIGTERM)

    def stop_signal(signum, _frame):
        raise StageStop(f"Supervisor interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, stop_signal)
    try:
        if not repaired:
            mon.start("A0")
            mon.start_worker("v2_a0_r0", [str(SCORE_PY), "-B", "scripts/s47v2_stage_a0.py"], cpu_env(8))
            mon.wait()
            assert read_json(RUN / "stage_a0/stage_a0_summary.json")["decision"] == "PASS_TO_A1"
            mon.save()
            stage_progress("A0", "PASS_TO_A1", f"输入与 CPU 回归已验收。证据 `{RUN}/stage_a0`。下一步进入物理 1 的 A1。")

        mon.start("A1")
        check_sources()
        a1 = RUN / "stage_a1" / "r1" if repaired else RUN / "stage_a1"
        a1.mkdir(exist_ok=False)
        preflight_a1 = a1 / "preflight_stage_a1.json"
        hw = verify_hardware_preflight(preflight_a1, mon)
        gpu1 = hw["probed_by_uuid"]["1"]
        assert gpu1["idle_eligible"], "Physical GPU 1 is not idle"
        cmd = [str(SAM_PY), "-B", "scripts/s47v2_worker.py", "A1", "1", gpu1["uuid"]]
        mon.start_worker("v2_a1_physical1_r1" if repaired else "v2_a1_physical1_r0", cmd, worker_env(gpu1, 4), gpu1, str(preflight_a1))
        mon.wait()
        mon.save()
        init = read_json(a1 / "initialization.json")["elapsed_seconds"]
        smokes = summarize_a1(a1)["smoke"]
        assert all(smokes.values()), "A1 missing persisted smoke"
        a1_schedule = verify_hardware_preflight(a1 / "preflight_a1_forecast.json", mon)
        a1_gpu = mon.resources["A1"]["gpu_seconds"]
        _, initial = recalibrate(a1_schedule["idle_eligible_gpus"], a1_gpu, init, smokes)
        write_json(a1 / "substep_07_projection.json", {**initial, "passed": initial["state"] == "FITS"})
        summary = summarize_a1(a1, forecast=initial)
        write_json(a1 / "stage_a1_summary.json", {**summary, **mon.resources["A1"], "init_seconds": init})
        if not summary["passed"]:
            raise StageStop(f"A1 joint smoke forecast overflowed: {initial}")
        stage_progress("A1", "PASS_TO_B", f"双冒烟及实际空闲卡预测通过。证据 `{a1}`。下一步按派发时实测资源启动 88 个任务。")

        mon.start("B")
        check_sources()
        stage_b = RUN / "stage_b"
        stage_b.mkdir(exist_ok=False)
        first = verify_hardware_preflight(stage_b / "preflight_stage_b_schedule.json", mon)
        _, pre = recalibrate(first["idle_eligible_gpus"], a1_gpu, init, smokes)
        write_json(stage_b / "initial_schedule_forecast.json", pre)
        preflight_dispatch = stage_b / "preflight_stage_b_dispatch.json"
        dispatch = verify_hardware_preflight(preflight_dispatch, mon)
        plan, admission = recalibrate(dispatch["idle_eligible_gpus"], a1_gpu, init, smokes)
        write_json(stage_b / "schedule.json", {"queues": plan, "initial_forecast": pre, "final_forecast": admission,
                   "mappings": {str(p): dispatch["probed_by_uuid"][str(p)] for p in plan}, "at": now()})
        if admission["state"] != "FITS":
            raise StageStop(f"B dispatch plan outside frozen budget: {admission}")
        threads = (limits()["total"]["total_cpu_threads"] - 2) // len(plan)
        for physical, queue in plan.items():
            gpu = dispatch["probed_by_uuid"][str(physical)]
            work = stage_b / f"queue_gpu{physical}.json"
            write_json(work, queue)
            attempt_pf = stage_b / f"preflight_gpu{physical}_r0.json"
            write_json(attempt_pf, {"dispatch": str(preflight_dispatch), "digest": sha256_file(preflight_dispatch),
                                   "logical_cuda0": gpu, "allocation_verified_at": dispatch["at"]})
            cmd = [str(SAM_PY), "-B", "scripts/s47v2_worker.py", "B", str(physical), gpu["uuid"], str(work)]
            mon.start_worker(f"v2_b_physical{physical}_r0", cmd, worker_env(gpu, threads), gpu, str(attempt_pf))
        mon.wait(queue_plan=plan, dispatch=dispatch, forecast=admission, init_s=init)
        finish_stage_b(stage_b, plan, mon)
        mon.save()
        stage_progress("B", "PASS_TO_C", f"完成 88/88 闭环并锁定 448 个文件。证据 `{stage_b}`。下一步进行 CPU 复验后评分。")

        mon.start("C")
        check_sources()
        mon.start_worker("v2_c_r0", [str(SCORE_PY), "-B", "scripts/s47v2_stage_c.py"], cpu_env(8))
        mon.wait()
        c = read_json(RUN / "stage_c/stage_c_summary.json")
        assert c["historical_parity_ok"]
        complete = True
        reason = "完成一次冻结 TrackEval 评测及预定机制诊断。"
    except BaseException as exc:
        stop_workers(mon.workers)
        reason = f"{type(exc).__name__}: {exc}"
        write_json(RUN / "failure.json", {"stage": mon.stage, "at": now(), "reason": reason, "traceback": traceback.format_exc()})
        if mon.stage == "A1":
            target = a1 / "stage_a1_summary.json"
            existing = optional_json(target, {})
            forecast = existing.get("projection")
            write_json(target, {**summarize_a1(target.parent, forecast=forecast, reason=reason), **mon.resources_for_current()})
        print(reason, flush=True)
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        mon.save()
    write_json(RUN / "outcome.json", {"stage": mon.stage, "reason": reason, "complete": complete,
               "gt_read": (RUN / "stage_c/gt_phase_opened.json").is_file(),
               "deviations": [{"id": "repair_001", "scope": "ledger JSON scalar encoding only", "scores_previously_inspected": False}] if repaired else [], "at": now()})
    manifest = export()
    check = replay()
    write_json(RUN / "report_replay.json", check)
    # A second export includes the completed report-generation time before the final byte check.
    resource = read_json(RUN / "execution_resources.json")
    resource["wall_seconds"] = elapsed_wall()
    resource["report_replay"] = check
    write_json(RUN / "execution_resources.json", resource)
    manifest = export()
    assert replay()["decision"] == manifest["decision"]
    register_report(manifest, reason)
    print(json.dumps({"stage": mon.stage, "decision": manifest["decision"], "report": str(REPORT), "replay": check}, ensure_ascii=False), flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
