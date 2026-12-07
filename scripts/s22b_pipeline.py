#!/usr/bin/env python3
"""Run S22b through the frozen gates and stop at the Stage E handoff."""

import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from export_s20 import cache_arrays
from run_s16_guarded import terminate_group
from run_s16_stage_a import git_output
from s22b_assets import CONDITIONS, DIM, GRID, PHYSICAL_GPUS, PROTOCOL, ROOT, RUN, SCORER, sha256_file, sequence_data
from s22b_guard import BUDGET, assert_budget, command, now, parallel, read, storage, usage, write_record
from s22b_model import VisibilityAssociation, parameter_counts
from s22b_track import INFERENCE
from s22b_train import BATCH, BOX_JITTER, EPOCHS, FRAME_STRIDE, GAP_KEEP_PROBABILITY, LR, MAX_GAP, SEED, WEIGHTS, TrainSequences

ASSIGNED = dict(zip(CONDITIONS, (4, 1, 2, 3)))
LEARNED = CONDITIONS[1:]
SOURCES = (
    "s22b_assets", "s22b_guard", "s22b_model", "s22b_pipeline", "s22b_train", "s22b_track", "export_s22b",
    "s22_assets", "s22_guard", "s22_model", "s22_train", "s22_track", "export_s22", "export_s20", "run_s20",
    "run_s15_motip", "run_s16_stage_a", "run_s16_guarded", "run_s16_b1", "export_s16_c",
)


def await_features():
    evidence = RUN / "extraction_result_v2.json"
    while not evidence.is_file():
        assert_budget()
        time.sleep(5)
    if read(evidence)["status"] != "COMPLETED":
        raise RuntimeError("feature extraction failed; preserve the original attempt")
    for index in PHYSICAL_GPUS:
        outcome = read(RUN / "guards" / f"s22b_a_extract_g{index}_v2" / "result.json")
        if outcome["status"] != "COMPLETED" or outcome["physical_gpu"] != index:
            raise RuntimeError("feature shard did not pass its GPU guard")
    audit = read(RUN / "source_audit.json")
    inputs = audit["sequences"]["train"] | audit["sequences"]["dev"]
    plan = read(RUN / "extraction_plan_v2.json")
    for filename, digest in plan["source_sha256"].items():
        if sha256_file(ROOT / filename) != digest:
            raise RuntimeError(f"extraction source differs from its recorded hash: {filename}")
    if set(inputs) != {path.name for path in (RUN / "tokens").iterdir()}:
        raise RuntimeError("missing or extra feature sequence")
    rows = []
    for seq, item in inputs.items():
        folder = RUN / "tokens" / seq
        row = read(folder / "summary.json")
        det = item["detection"]
        boxes, offsets, features = sequence_data(seq)
        reference = cache_arrays(Path(det["path"]), det)
        expected = np.r_[0, np.cumsum([len(reference.get(i, ())) for i in range(1, det["frames"] + 1)])]
        raw = np.concatenate([reference[i] for i in range(1, det["frames"] + 1) if i in reference])
        if (row["frames"] != det["frames"] or row["boxes"] != det["boxes"] or row["gt_read"]
                or row["extractor_sha256"] != audit["backbone"]["sha256"] or row["cache_sha256"] != det["sha256"]
                or not np.array_equal(boxes, raw) or not np.array_equal(offsets, expected)
                or features.shape != (len(boxes), GRID * GRID, DIM) or features.dtype != np.float16
                or sha256_file(folder / "index.npz") != row["index_sha256"]
                or sha256_file(folder / "tokens.npy") != row["tokens_sha256"]):
            raise RuntimeError(f"token provenance or geometry differs: {seq}")
        rows.append(row)
    assert_budget()
    write_record(RUN / "token_coverage.json", dict(status="PASS", records=rows, counts=audit["counts"],
                 storage=storage(), gt_read=False, strict_cache_row_and_offsets_equivalence=True))
    print("40 sequence feature caches verified", flush=True)


def arm_jobs(stage, module, action, arms, suffix=()):
    jobs = {}
    for name in arms:
        run_id = f"s22b_{stage}{CONDITIONS.index(name)}_v1"
        gpu = ASSIGNED[name]
        args = [name, run_id, gpu, *suffix]
        if action:
            args.insert(0, action)
        jobs[name] = dict(run_id=run_id, physical_gpu=gpu, command=command(module, *args))
    return jobs


def run_all(jobs):
    parallel([(row["run_id"], row["physical_gpu"], row["command"]) for row in jobs.values()])


def lock_runtime():
    import torch

    counts = parameter_counts(LEARNED)
    ratio = abs(counts[LEARNED[0]] / counts[LEARNED[-1]] - 1)
    if ratio > .05:
        raise RuntimeError("trainable capacity differs by more than 5%")
    models = {}
    for arm in LEARNED:
        torch.manual_seed(SEED)
        models[arm] = VisibilityAssociation(arm).state_dict()
    common = set.intersection(*(set(state) for state in models.values()))
    if any(not torch.equal(models[LEARNED[0]][key], models[LEARNED[-1]][key]) or
           not torch.equal(models[LEARNED[0]][key], models[LEARNED[1]][key]) for key in common):
        raise RuntimeError("shared model initialization mismatch")
    smoke = arm_jobs("a_smoke", "s22b_train", None, LEARNED, ("--smoke", 100))
    prefix = arm_jobs("a_prefix", "s22b_track", "run", CONDITIONS, ("--smoke",))
    training = arm_jobs("b_train", "s22b_train", None, LEARNED)
    calibration = arm_jobs("b_calibrate", "s22b_track", "calibrate", CONDITIONS)
    evaluation = arm_jobs("c_rollout", "s22b_track", "run", CONDITIONS)
    # Archive the resolved code before the first dependent CUDA command.
    hashes = {}
    for module in SOURCES:
        filename = f"scripts/{module}.py"
        path = RUN / "source_snapshot" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / filename, path)
        hashes[filename] = sha256_file(path)
    audit = read(RUN / "source_audit.json")
    motip = RUN.parents[1] / "third_party/MOTIP"
    from run_s20 import UPSTREAM
    oc_sort = UPSTREAM
    trackeval_tree = git_output(motip, "rev-parse", "HEAD:TrackEval")
    untracked = git_output(motip, "ls-files", "--others", "--exclude-standard", "TrackEval").splitlines()
    if any(Path(name).suffix != ".pyc" or "__pycache__" not in Path(name).parts for name in untracked):
        raise RuntimeError("untracked TrackEval files other than generated Python bytecode")
    if git_output(motip, "status", "--porcelain", "-uno", "--", "TrackEval"):
        raise RuntimeError("TrackEval source is dirty")
    sources = dict(trackeval_commit=git_output(motip, "rev-parse", "HEAD"), trackeval_tree=trackeval_tree,
                   ocsort_commit=git_output(oc_sort, "rev-parse", "HEAD"),
                   ocsort_source_sha256=sha256_file(oc_sort / "trackers/ocsort_tracker/ocsort.py"))
    scorer_software = subprocess.run([str(SCORER), "-c", "import sys, torch, numpy, scipy; "
        "print(sys.version, torch.__version__, numpy.__version__, scipy.__version__)"],
        check=True, capture_output=True, text=True).stdout.strip()
    data = TrainSequences()
    fit_count = len(data.fit)
    expected_steps = math.ceil(fit_count / BATCH) * EPOCHS
    for item in training.values():
        item.update(optimizer_steps=expected_steps, fit_items_per_epoch=fit_count)
    lock = dict(status="STAGE_A_GATES_PENDING", created_at=now(), project_commit=audit["project_commit"],
                protocol_sha256=sha256_file(PROTOCOL), source_sha256=hashes, feature_origin=audit["backbone"],
                source_audit_sha256=sha256_file(RUN / "source_audit.json"),
                token_coverage_sha256=sha256_file(RUN / "token_coverage.json"),
                extraction_plan_sha256=sha256_file(RUN / "extraction_plan_v2.json"),
                extraction_v1=read(RUN / "extraction_result.json"), execution_revision="pipeline_v2_with_extraction_v2",
                training=training, calibration=calibration, evaluation=evaluation, smoke=smoke, prefix=prefix,
                recipe=dict(seed=SEED, epochs=EPOCHS, batch=BATCH, fit_stride=FRAME_STRIDE, first_eligible_frame=MAX_GAP + 1,
                            optimizer="AdamW", weight_decay=.01, peak_lr=LR, floor_lr=LR*.1, lr_schedule="cosine",
                            gap_range=[1, MAX_GAP], window_draws_without_replacement=4,
                            gap_keep_probability=GAP_KEEP_PROBABILITY, box_jitter_center_and_size=BOX_JITTER,
                            train_loss_weights=WEIGHTS, calibration_suffixes=data.calibration,
                            preselection="S22 recipe inherits 6 epochs, AdamW and frame stride; fixed final checkpoint",
                            calibration_selection="closed-loop matched-IDF1 proxy, then fewer switches and tuple order",
                            cut_paste="current-frame other labeled person token strip; never zeros for pasted content",
                            kalman_training_proxy="latest two causal detector-IoU centers extrapolated, then center/size jitter"),
                compatibility_repairs=[
                  dict(failed_attempt="extraction_v1", change="pass a Path to the source SHA helper",
                       gpu_work_started=False, scientific_change=False),
                  dict(failed_attempt="pipeline_v1", change="distinguish source changes from generated TrackEval bytecode",
                       gpu_work_started=False, scientific_change=False)],
              inference=INFERENCE, capacity=counts, capacity_error=ratio, shared_initial_tensors=len(common),
                software=dict(detector_environment=audit["environment"], scorer_python=str(SCORER),
                              scorer_versions=scorer_software, **sources))
    write_record(RUN / "runtime_plan.json", lock)
    run_all(smoke)
    run_all(prefix)
    train_times, eval_times = [], []
    for condition, spec in smoke.items():
        trial = read(RUN / "train" / spec["run_id"] / "summary.json")
        if (trial["steps"], trial["samples"], trial["parameters"]) != (100, 100 * BATCH, counts[condition]):
            raise RuntimeError("S22b 100-step smoke receipt differs")
        train_times.append(trial["elapsed_seconds"] * expected_steps / 100 * 1.25)
    for condition, spec in prefix.items():
        trial = read(RUN / "prefix_smoke" / spec["run_id"] / "summary.json")
        info = trial["sequence_results"]["dancetrack0001"]
        if trial["gt_read"] or info["prefix"]["frames"] != 200 or info["prefix"]["suffix_removed_frames"] <= 0:
            raise RuntimeError("invalid smoke prefix result")
        eval_times.append(trial["elapsed_seconds"] / (info["frames"] + 200) * (7565 + 8*200) * 1.25)
    spent = usage()
    # Calibrating each arm on the fixed 21-point suffix grid plus CPU scoring.
    reserve = (1200, 3600)
    wall = (spent["wall_seconds"] + max(train_times) + max(eval_times) + reserve[0]) / 3600
    gpu = (spent["gpu_seconds"] + sum(train_times) + sum(eval_times) + reserve[1]) / 3600
    gate = wall <= BUDGET["wall_hours_target_max"] and gpu <= BUDGET["gpu_hours_target_max"]
    lock.update(status="PASS" if gate else "TARGET_BUDGET_GATE_NOT_MET", locked_at=now(),
                projection=dict(wall_hours=wall, gpu_hours=gpu, reserve_seconds=list(reserve),
                                train_seconds=train_times, eval_seconds=eval_times))
    write_record(RUN / "runtime_lock.json", lock)
    if not gate:
        raise RuntimeError(f"projected target compute budget not met: {wall:.3f} hours, {gpu:.3f} GPUh")
    print(f"Stage A PASS. Projected {wall:.3f} h, {gpu:.3f} GPUh", flush=True)
    return lock


def verify_sources(lock):
    if (sha256_file(PROTOCOL) != lock["protocol_sha256"]
            or sha256_file(RUN / "source_audit.json") != lock["source_audit_sha256"]
            or sha256_file(RUN / "token_coverage.json") != lock["token_coverage_sha256"]):
        raise RuntimeError("protocol or source evidence changed during run")
    for filename, digest in lock["source_sha256"].items():
        if sha256_file(ROOT / filename) != digest or sha256_file(RUN / "source_snapshot" / filename) != digest:
            raise RuntimeError(f"source changed after lock: {filename}")


def cpu_run(action):
    cmd = command("export_s22b", action, python=SCORER)
    log_path = RUN / f"export_{action}.log"
    runner_env = {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
                  "PYTHONPYCACHEPREFIX": str(ROOT / "local" / "s22b-scorer-pycache")}
    with log_path.open("xb") as log:
        child = subprocess.Popen(cmd, env=os.environ | runner_env,
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                if action != "partial":
                    assert_budget()
                time.sleep(3)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, cmd)
        finally:
            if child.poll() is None:
                terminate_group(child)


def terminal(status, stage, reason=None):
    spent = usage()
    write_record(RUN / "pipeline_result.json", dict(status=status, stop_stage=stage, ended_at=now(), reason=reason,
        wall_hours=spent["wall_seconds"] / 3600, gpu_hours=spent["gpu_seconds"] / 3600, storage=storage()))


def execute():
    stage = "A"
    with (RUN / ".pipeline.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((RUN / name).exists() for name in ("pipeline_result.json", "runtime_plan.json")):
            raise RuntimeError("S22b pipeline already has an archived attempt")
        try:
            await_features()
            lock = lock_runtime()
            verify_sources(lock)
            stage = "B"
            run_all(lock["training"] | {CONDITIONS[0]: lock["calibration"][CONDITIONS[0]]})
            for name, item in lock["training"].items():
                row = read(RUN / "train" / item["run_id"] / "summary.json")
                if (row["cpu_reload_difference"] != 0 or row["steps"] != item["optimizer_steps"]
                        or row["samples"] != item["fit_items_per_epoch"] * EPOCHS):
                    raise RuntimeError(f"formal training receipt differs: {name}")
            run_all({name: lock["calibration"][name] for name in LEARNED})
            for name, item in lock["calibration"].items():
                row = read(RUN / "calibration" / item["run_id"] / "summary.json")
                if (row["status"] != "COMPLETED" or row["dev8_read"] or len(row["suffixes"]) != 4
                        or len(row["candidates"]) != len(INFERENCE["calibration_grid"])):
                    raise RuntimeError(f"incomplete train-only calibration: {name}")
            verify_sources(lock)
            stage = "C"
            run_all(lock["evaluation"])
            stage = "D"
            cpu_run("score")
            stage = "E"
            assert_budget()
            terminal("COMPLETED", stage)
            cpu_run("finalize")
        except Exception as exc:
            terminal("FAILED", stage, str(exc))
            cpu_run("partial")
            raise


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("pipeline controller must start with CUDA hidden")
    execute()
