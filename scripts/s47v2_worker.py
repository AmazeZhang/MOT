"""One UUID-bound S47 v2 GPU attempt. The inherited tracker stays read-only."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import sys
import subprocess
from datetime import datetime
import time

import numpy as np

from s47r_common import (
    ALPHA_MIX, VIEWS, max_rss_mib, now, read_json, render_three_views_from_cache,
    rows_to_mot_text, sha256_file, sha256_text, verify_view_row_parity, write_csv, write_json,
)
from s47v2_runtime import GIB, PRIOR, RUN, limits, protocol, summarize_a1, verify_cuda_mapping


def hist_by_sequence() -> dict:
    return {r["seq"]: r for r in read_json(RUN / "stage_a0/historical_24_hashes.json")["sequences"]}


def inspect_rollout(cache: Path, ledger: Path, arm: str, seq: str, frames: int) -> dict:
    with np.load(cache, allow_pickle=False) as data:
        for key in data.files:
            assert np.isfinite(data[key]).all(), f"Nonfinite cached {key} in {arm}/{seq}"
        f, t, d = (data[key].tolist() for key in ("frames", "tids", "det_ids"))
    assert all(1 <= frame <= frames for frame in f) and all(tid > 0 for tid in t)
    assert len(set(zip(f, t))) == len(f)
    detected = [(frame, det) for frame, det in zip(f, d) if det >= 0]
    assert len(set(detected)) == len(detected), f"Duplicate detection ownership in {arm}/{seq}"
    with gzip.open(ledger, "rt", encoding="utf-8") as handle:
        doc = json.load(handle)
    assert doc["seq"] == seq and doc["arm"] == arm and doc["counters"]["frames"] == frames
    assert [fr["t"] for fr in doc["frames"]] == list(range(1, frames + 1))
    age_reads = promotions = reprompts = 0
    emitted = []
    for frame in doc["frames"]:
        assert not set(frame["acm_promoted"]) & {r["tid"] for r in frame["reprompt_events"]}
        age_reads += sum(int(r["k"]) >= 2 for r in frame["read_details"].values())
        promotions += len(frame["acm_promoted"])
        reprompts += len(frame["reprompt_events"])
        assert len(frame["emitted_tids"]) == len(frame["emitted_det_ids"])
        emitted.extend((frame["t"], tid, det) for tid, det in zip(frame["emitted_tids"], frame["emitted_det_ids"]))
    assert emitted == list(zip(f, t, d)), f"Emission ledger/cache mismatch in {arm}/{seq}"
    first = doc["frames"][0]
    assert not first["read_details"] and not first["lost_recovery_attempts"], "State carried across rollouts"
    if emitted and emitted[0][0] == 1:
        assert emitted[0][1] == 1
    return dict(rows=len(f), detection_owned_rows=len(detected), actual_multi_anchor_reads=age_reads,
                promotions=promotions, reprompts=reprompts, first_frame_empty_state=True)


def record_peaks(torch, device, result: dict) -> None:
    result["peak_vram_gib"] = torch.cuda.max_memory_allocated(device) / GIB
    result["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / GIB
    assert max(result["peak_vram_gib"], result["peak_reserved_gib"]) <= limits()["total"]["vram_per_card_GiB"]


def parity_suite(root: Path, device, reuse_compatible: bool) -> dict:
    from s47r_parity import run_a1_edge_tests, run_multi_anchor_parity, run_s0_parity_suite

    steps = [
        ("s36_297", "substep_01_s36_297.json", lambda: run_s0_parity_suite(device)),
        ("fp32_24", "substep_02_fp32_24.json", lambda: run_multi_anchor_parity(device, precision="fp32")),
        ("bf16_24", "substep_03_bf16_24.json", lambda: run_multi_anchor_parity(device, precision="bf16")),
        ("edge_tests", "substep_04_edge_tests.json", run_a1_edge_tests),
    ]
    reused = {}
    rows = []
    for unit, name, run in steps:
        origin = PRIOR / "evidence" / ("edge_tests_a1.json" if unit == "edge_tests" else name)
        provenance = {"unit": unit, "mode": "FRESH"}
        if reuse_compatible and origin.is_file():
            result = read_json(origin)
            provenance.update(mode="REUSED", source=str(origin.relative_to(PRIOR)), sha256=sha256_file(origin),
                              parent_attempt="stage_a1_parity_smoke")
        else:
            begin = time.monotonic()
            result = run()
            result["elapsed_seconds"] = time.monotonic() - begin
        write_json(root / name, result)
        assert result["passed"], f"A1 step failed: {unit}"
        if unit == "s36_297":
            assert result["checked_object_steps"] == 297
        if unit == "edge_tests":
            assert len(result["checks"]) == 8
        if unit in ("fp32_24", "bf16_24"):
            assert len(result["cases"]) == 24 and all(c["all_finite"] for c in result["cases"])
            if unit == "fp32_24":
                assert max(result["max_diffs"].values()) < 1e-4
            for c in result["cases"]:
                rows.append({"precision": unit[:4], "K": c["K"], "tid": c["tid"],
                             "fifo_regime": c["fifo_regime"], "all_finite": c["all_finite"],
                             **{f"diff_{k}": v for k, v in c["max_diffs"].items()}})
        reused[unit] = provenance
        write_json(root / "reuse.json", reused)
        print(f"A1 {unit}: {provenance['mode']} PASS", flush=True)
    write_csv(root / "parity.csv", list(rows[0]), rows)
    return reused


def smoke(root: Path, models, arm: str, hist: dict) -> dict:
    import torch
    from s47r_engine import run_s47r_sequence
    from s47r_parity import _extract_ledger_f96_tid38

    seq = protocol()["forecast"]["sequence"]
    frames = protocol()["data"]["frame_counts"][seq]
    smoke_dir = root / "smoke"
    cache = smoke_dir / f"{arm}_0020_full.npz"
    ledger = smoke_dir / f"{arm}_0020_full_ledger.json.gz"
    t0 = time.monotonic()
    result = run_s47r_sequence(models, seq, arm=arm, max_frame=frames, save_cache_path=cache, save_ledger_path=ledger)
    record_peaks(torch, models.device, result)
    views = render_three_views_from_cache(cache, alpha=ALPHA_MIX)
    row_parity = verify_view_row_parity(views)
    texts = {v: rows_to_mot_text(views[v]) for v in VIEWS}
    torch.cuda.synchronize(models.device)
    dt = time.monotonic() - t0
    checks = inspect_rollout(cache, ledger, arm, seq, frames)
    full_note = dict(full_res=result, full_worker_seconds=dt,
                     full_bytes=cache.stat().st_size + ledger.stat().st_size + sum(len(s.encode()) for s in texts.values()),
                     rows_full=row_parity["rows"], view_row_parity=row_parity, ledger_checks=checks,
                     hashes={v: sha256_text(texts[v]) for v in VIEWS},
                     file_hashes={p.name: sha256_file(p) for p in (cache, ledger)})
    write_json(root / f"{arm}_full_accepted_inputs.json", full_note)
    if arm == "S0":
        assert row_parity["rows"] == 18423
        assert all(full_note["hashes"][v] == hist[f"{v.lower()}_sha256"] for v in VIEWS)
        trace = _extract_ledger_f96_tid38(ledger)
        assert trace["reprompted"] and not trace["acm_promoted_f96"]
        full_note["f96_tid38_trace"] = trace
    else:
        assert checks["actual_multi_anchor_reads"] > 0, "S7 had no actual K>=2 read"
    prefix = smoke_dir / f"{arm}_0020_prefix200.npz"
    prefix_ledger = smoke_dir / f"{arm}_0020_prefix200_ledger.json.gz"
    prefix_started = time.monotonic()
    pre = run_s47r_sequence(models, seq, arm=arm, max_frame=200, save_cache_path=prefix, save_ledger_path=prefix_ledger)
    record_peaks(torch, models.device, pre)
    pref = render_three_views_from_cache(prefix, alpha=ALPHA_MIX)
    verify_view_row_parity(pref)
    pre_checks = inspect_rollout(prefix, prefix_ledger, arm, seq, 200)
    matches = {v: rows_to_mot_text([r for r in views[v] if r[0] <= 200]) == rows_to_mot_text(pref[v]) for v in VIEWS}
    prefix_note = {"prefix_checks": matches, "rows_prefix200": len(pref["RAW"]), "prefix": pre,
                   "prefix_elapsed_seconds": time.monotonic() - prefix_started, "prefix_ledger_checks": pre_checks,
                   "prefix_file_hashes": {p.name: sha256_file(p) for p in (prefix, prefix_ledger)}}
    write_json(root / f"{arm}_prefix200_evidence.json", prefix_note)
    assert all(matches.values()), f"{arm} failed the independent prefix check: {matches}"
    assert arm != "S0" or len(pref["RAW"]) == 6399
    return {**full_note, **prefix_note, "passed": True, "prefix_exact_match": True, "provenance": "FRESH"}


def a1(physical: int, gpu_uuid: str) -> None:
    import torch
    from s36_engine import CleanSamModels

    assert physical == 1
    verify_cuda_mapping(physical, gpu_uuid)
    root = RUN / "stage_a1" / "r1"
    reuse = read_json(RUN / "stage_a0/reuse_eligibility.json")
    current = read_json(root / "preflight_stage_a1.json")["probed_by_uuid"]["1"]
    prior_mapping = read_json(PRIOR / "evidence/preflight.json")["preflight_stage_a1_parity_smoke"]["probed_by_uuid"]["1"]
    device_equal = all(current[k] == prior_mapping[k] for k in ("physical_index", "pci_bus_id", "uuid", "memory_total_mib"))
    previous_at = datetime.fromisoformat(read_json(PRIOR / "evidence/preflight.json")["preflight_stage_a1_parity_smoke"]["at"])
    boot_at = datetime.fromisoformat(subprocess.check_output(["uptime", "-s"], text=True).strip()).astimezone()
    same_boot = boot_at < previous_at
    compatible = device_equal and same_boot and all(reuse[k] for k in ("environment_matches", "sequence_inputs_match", "previous_sources_match"))
    write_json(root / "runtime_compatibility.json", {"device_equal": device_equal, "eligible": compatible, "boot_at": boot_at.isoformat(), "same_boot": same_boot,
                "driver_current": Path("/proc/driver/nvidia/version").read_text(),
                "driver_prior": "not separately recorded; matching environment and same boot",
                "torch_cuda": torch.version.cuda, "physical_index": physical, "uuid": gpu_uuid})
    device = torch.device("cuda:0")
    reused = parity_suite(root, device, compatible)
    t0 = time.monotonic()
    models = CleanSamModels(device=device, amodal_ckpt="")
    torch.cuda.synchronize(device)
    write_json(root / "initialization.json", {"elapsed_seconds": time.monotonic() - t0, "physical_gpu": physical,
                                               "gpu_uuid": gpu_uuid, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]})
    if compatible and reuse["prior_s0"]["eligible"]:
        source = PRIOR / "evidence/smoke_s0_0020.json"
        s0 = read_json(source)
        # Previous acceptance is reused; its now-obsolete cost decision is excluded.
        s0.pop("min_proj_b_gpu_seconds_excl_init", None)
        s0.update(passed=True, provenance="REUSED")
        reused["S0_full_and_prefix"] = {"mode": "REUSED", "source": str(source.relative_to(PRIOR)),
                                      "sha256": sha256_file(source), "parent_attempt": "stage_a1_parity_smoke",
                                      "revalidated_raw_inputs": reuse["prior_s0"]}
    else:
        s0 = smoke(root, models, "S0", hist_by_sequence()[protocol()["forecast"]["sequence"]])
        reused["S0_full_and_prefix"] = {"mode": "FRESH"}
    write_json(root / "substep_05_s0_smoke.json", s0)
    write_json(root / "reuse.json", reused)
    write_json(root / "interim_s0_only.json", summarize_a1(root))
    print(f"A1 S0 smoke: {s0['provenance']} PASS. Starting new S7", flush=True)
    s7 = smoke(root, models, "S7", {})
    failed_cache = root.parent / "smoke/S7_0020_full.npz"
    fresh_cache = root / "smoke/S7_0020_full.npz"
    with np.load(failed_cache, allow_pickle=False) as before, np.load(fresh_cache, allow_pickle=False) as after:
        assert before.files == after.files
        equal = {k: np.array_equal(before[k], after[k]) for k in before.files}
        assert all(equal.values()), "S7 outputs changed after the serialization-only repair"
    s7["repair_cache_comparison"] = {"all_arrays_equal": all(equal.values()), "arrays": equal,
                                      "failed_attempt_cache_sha256": sha256_file(failed_cache),
                                      "repaired_attempt_cache_sha256": sha256_file(fresh_cache)}
    write_json(root / "substep_06_s7_smoke.json", s7)
    print(f"A1 S7 smoke: fresh PASS in {s7['full_worker_seconds']:.3f}s", flush=True)


def b_worker(physical: int, gpu_uuid: str, queue: list[dict]) -> None:
    import torch
    from s36_engine import CleanSamModels
    import s47r_engine as engine

    verify_cuda_mapping(physical, gpu_uuid)
    root = RUN / "stage_b"
    tick = root / "progress" / f"gpu{physical}.json"
    begin = time.monotonic()
    device = torch.device("cuda:0")
    models = CleanSamModels(device=device, amodal_ckpt="")
    torch.cuda.synchronize(device)
    write_json(root / "initialization" / f"gpu{physical}.json", {"elapsed_seconds": time.monotonic() - begin,
                                                                    "physical_gpu": physical, "gpu_uuid": gpu_uuid})
    history = hist_by_sequence()
    base_detection_reader = engine.SeqDetections
    for job in queue:
        arm, seq, frames = job["arm"], job["seq"], job["frames"]
        job_id = f"{arm}__{seq}"
        info = root / "job_stats" / f"{job_id}.json"
        inflight = root / "inflight" / job_id
        inflight.mkdir(parents=True, exist_ok=False)
        started = now()
        t0 = time.monotonic()

        def heartbeat(frame: int, phase: str) -> None:
            write_json(tick, {"job": job_id, "next_frame": frame, "phase": phase, "at_mono": time.monotonic(),
                              "job_started_mono": t0, "frames": frames})

        class ObservedDetections(base_detection_reader):
            def get(self, frame_1based, img_wh):
                if frame_1based == 1 or frame_1based % 16 == 0:
                    heartbeat(frame_1based, "rollout")
                return super().get(frame_1based, img_wh)

        heartbeat(1, "rollout")
        engine.SeqDetections = ObservedDetections
        try:
            cache = inflight / f"{seq}.npz"
            ledger = inflight / f"{seq}_ledger.json.gz"
            result = engine.run_s47r_sequence(models, seq, arm=arm, save_cache_path=cache, save_ledger_path=ledger)
            torch.cuda.synchronize(device)
            record_peaks(torch, device, result)
            heartbeat(frames + 1, "render_and_lock")
            ledger_checks = inspect_rollout(cache, ledger, arm, seq, frames)
            views = render_three_views_from_cache(cache, alpha=ALPHA_MIX)
            row_parity = verify_view_row_parity(views)
            outputs = [(cache, root / "caches" / arm / cache.name), (ledger, root / "ledgers" / arm / ledger.name)]
            for view in VIEWS:
                text = rows_to_mot_text(views[view])
                if arm == "S0":
                    assert sha256_text(text) == history[seq][f"{view.lower()}_sha256"], f"Immediate S0 parity failure {seq}/{view}"
                txt = inflight / f"{view}.txt"
                txt.write_text(text, encoding="utf-8")
                outputs.append((txt, root / "predictions" / f"{arm}_{view}" / f"{seq}.txt"))
            hashes = {}
            for src, dest in outputs:
                dest.parent.mkdir(parents=True, exist_ok=True)
                assert not dest.exists(), f"Output already exists: {dest}"
                hashes[str(dest.relative_to(root))] = sha256_file(src)
                src.replace(dest)
            result.update(status="COMPLETED", job_id=job_id, physical_gpu=physical, gpu_uuid=gpu_uuid,
                          cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], logical_device="cuda:0",
                          started_at=started, ended_at=now(), job_wall_seconds=time.monotonic() - t0,
                          output_hashes=hashes, view_row_parity=row_parity, ledger_checks=ledger_checks,
                          max_rss_mib=max_rss_mib(), gt_read=False)
            write_json(info, result)
            print(f"B gpu{physical} {job_id}: {frames} frames, {result['job_wall_seconds']:.2f}s, {result['fps']} fps", flush=True)
        except BaseException as exc:
            write_json(info, {"job_id": job_id, "arm": arm, "sequence": seq, "physical_gpu": physical,
                              "gpu_uuid": gpu_uuid, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                              "started_at": started, "ended_at": now(), "job_wall_seconds": time.monotonic() - t0})
            raise
        finally:
            engine.SeqDetections = base_detection_reader
    write_json(tick, {"phase": "finished", "at_mono": time.monotonic()})


def block_ground_truth() -> None:
    dataset_root = RUN.parents[1] / "datasets"

    def deny_gt(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        filename = os.fsdecode(args[0])
        if "gt" not in Path(filename).parts and "gt.txt" not in filename:
            return
        path = Path(filename).resolve()
        if path.is_relative_to(dataset_root):
            raise PermissionError(f"Ground truth is disabled for online workers: {filename}")

    sys.addaudithook(deny_gt)


def main() -> None:
    block_ground_truth()
    stage, physical, uuid, *rest = sys.argv[1:]
    if not (RUN / "repair_001/repair_lock.json").is_file():
        raise RuntimeError("Expected the locked S47 v2 serialization repair")
    import s47r_engine
    from s47v2_serialization import configure_ledger_encoding
    configure_ledger_encoding(s47r_engine)
    if stage == "A1":
        try:
            a1(int(physical), uuid)
        except BaseException as exc:
            write_json(RUN / "stage_a1/r1/worker_failure.json", {"error": f"{type(exc).__name__}: {exc}", "at": now()})
            raise
    elif stage == "B":
        b_worker(int(physical), uuid, read_json(Path(rest[0])))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
