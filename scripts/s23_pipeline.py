#!/usr/bin/env python3
"""Execute the frozen S23 A–E schedule and stop after the report handoff."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np

from export_s20 import cache_arrays
from run_s16_guarded import terminate_group
from s23_assets import (
    B0, B1, B2, DIM, GRID, LONG, MASK, PHYSICAL_GPUS, PROTOCOL, QMEM, ROOT, RUN, SCORER,
    SPEC, STATIC, now, read, sequence_data, sha256_file,
)
from s23_guard import BUDGET, assert_budget, command, guard, parallel, storage, usage, write_record
from s23_model import Association
from s23_track import INFERENCE
from s23_train import WEIGHTS, TrainSequences, arm_name, training_size

SHORT = ((B1,37), (B2,37), (B1,73), (B2,73), (MASK,13), (QMEM,13))
SCALED = tuple((name, 13) for name in LONG)
NEW = SHORT + SCALED
CORE = ((B0,0), (STATIC,0), (B1,13), (B2,13), *SHORT[:4])
ALL = CORE + SHORT[4:] + SCALED
SOURCE_NAMES = (
    "s23_assets", "s23_model", "s23_track", "s23_train", "s23_guard", "s23_pipeline", "export_s23",
    "s22_assets", "s22_model", "s22_train", "s22_track", "s22_guard", "s22b_assets", "s22b_model",
    "s22b_train", "s22b_track", "run_s15_motip", "run_s16_stage_a", "run_s16_guarded", "run_s16_b1",
    "run_s20", "export_s20", "export_s16_c", "s15_motip_core",
)


def cpu(command_line, label, enforce_budget=True):
    path = RUN / f"{label}.log"
    env = {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPYCACHEPREFIX": str(ROOT / "local" / "s23-scorer-pycache")}
    with path.open("xb") as log:
        process = subprocess.Popen(command_line, cwd=ROOT, env=os.environ | env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if enforce_budget:
                    assert_budget()
                time.sleep(3)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command_line)
        finally:
            if process.poll() is None:
                terminate_group(process)


def await_val_features():
    path = RUN / "val_asset_result.json"
    while not path.exists():
        assert_budget()
        time.sleep(5)
    if read(path)["status"] != "COMPLETED":
        raise RuntimeError("val25 input worker failed; see archived guards")
    source = read(RUN / "source_audit.json")
    before = read(RUN / "val_detection_plan.json")
    for filename, want in before["source_sha256"].items():
        if sha256_file(ROOT / filename) != want or sha256_file(RUN / "asset_source_snapshot" / filename) != want:
            raise RuntimeError(f"val25 asset source changed: {filename}")
    for phase in ("detect", "tokens"):
        for physical in PHYSICAL_GPUS:
            got = read(RUN / "guards" / f"s23_a_{phase}_g{physical}_v2" / "result.json")
            if got["status"] != "COMPLETED" or got["physical_gpu"] != physical:
                raise RuntimeError("missing successful val25 guard receipt")
    entries = {}
    for seq, meta in source["sequences"]["val"].items():
        result = read(RUN / "detections" / seq / "summary.json")
        folder = RUN / "tokens" / seq
        token = read(folder / "summary.json")
        boxes, offsets, features = sequence_data("val", seq)
        path = Path(result["path"])
        rows = cache_arrays(path, result)
        offsets_expected = np.r_[0, np.cumsum([len(rows.get(i, ())) for i in range(1, meta["frames"] + 1)])]
        expected = np.concatenate([rows[i] for i in range(1, meta["frames"] + 1) if i in rows])
        if (result["gt_read"] or token["gt_read"] or result["frames"] != meta["frames"]
                or result["checkpoint_sha256"] != source["s21_detector"]["sha256"]
                or sha256_file(path) != result["sha256"] or token["cache_sha256"] != result["sha256"]
                or token["extractor_sha256"] != source["s22b_vit"]["sha256"]
                or sha256_file(folder / "index.npz") != token["index_sha256"]
                or sha256_file(folder / "tokens.npy") != token["tokens_sha256"]
                or not np.array_equal(offsets, offsets_expected) or not np.array_equal(boxes, expected)
                or features.shape != (len(boxes), GRID * GRID, DIM) or features.dtype != np.float16):
            raise RuntimeError(f"val25 token or detector verification failed for {seq}")
        entries[seq] = dict(detection=result, feature=token)
    if len(entries) != 25 or sum(x["feature"]["frames"] for x in entries.values()) != 25508:
        raise RuntimeError("val25 coverage differs")
    write_record(RUN / "token_coverage.json", dict(status="PASS", sequences=entries, gt_read=False, storage=storage()))
    print("Stage A val25 detector and token cache reconciliation passed", flush=True)


def job(module, action, condition, seed, gpu, attempt, scope, extra=()):
    if module == "s23_train":
        args = [condition, seed, attempt, gpu, *extra]
    else:
        args = [action, condition, seed, scope, attempt, gpu, *extra]
    return dict(run_id=attempt, condition=condition, seed=seed, physical_gpu=gpu, command=command(module, *args))


def run_group(group):
    parallel([(row["run_id"], row["physical_gpu"], row["command"]) for row in group])


def batches(rows):
    return [rows[begin:begin + len(PHYSICAL_GPUS)] for begin in range(0, len(rows), len(PHYSICAL_GPUS))]


def resolve():
    import torch
    from run_s16_stage_a import git_output

    source = read(RUN / "source_audit.json")
    hashes = {}
    for name in SOURCE_NAMES:
        filename = f"scripts/{name}.py"
        path = RUN / "source_snapshot" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / filename, path)
        hashes[filename] = sha256_file(path)
    software = RUN.parents[1] / "third_party/MOTIP"
    if (git_output(software, "status", "--porcelain", "-uno", "--", "TrackEval")
            or git_output(software, "rev-parse", "HEAD:TrackEval") != source["sources"]["trackeval_tree"]):
        raise RuntimeError("pinned evaluator tree differs")
    counts, initial = {}, {}
    for arm in (B1, B2, MASK, QMEM, *LONG):
        torch.manual_seed(13)
        model = Association(arm)
        counts[arm] = sum(parameter.numel() for parameter in model.parameters())
        initial[arm] = model.state_dict()
    family128 = (B1, B2, MASK, QMEM)
    capacity_ratios = {}
    for family in (family128, LONG):
        cap = max(counts[a] for a in family) / min(counts[a] for a in family) - 1
        if cap > .05:
            raise RuntimeError("trainable parameter mismatch exceeds 5% in a width family")
        common = set.intersection(*(set(initial[a]) for a in family))
        if any(not torch.equal(initial[family[0]][key], initial[arm][key])
               for key in common for arm in family[1:]):
            raise RuntimeError("common initialization is not exact within a width family")
        capacity_ratios[str(family)] = dict(max_relative_spread=cap, equal_shared_tensors=len(common))

    training, smoke, calibrations, scans = {}, {}, {}, {}
    for i, (condition, seed) in enumerate(NEW):
        key = arm_name(condition, seed)
        gpu = PHYSICAL_GPUS[i % 6]
        full = job("s23_train", None, condition, seed, gpu, f"s23_b_train{i:02d}_v1", "train")
        data = TrainSequences(condition, seed)
        epochs, batch, steps = training_size(condition, data)
        full.update(epochs=epochs, batch=batch, optimizer_steps=steps, fit_items_per_epoch=len(data.fit),
                    training_sample_exposure=len(data.fit)*epochs, calibration_suffixes=data.calibration)
        training[key] = full
        smoke[key] = job("s23_train", None, condition, seed, gpu, f"s23_a_smoke{i:02d}_v1", "train", ("--smoke", 100))
        cal_gpu = (3,4,6,7,3,4,1,2)[i]
        calibrations[key] = job("s23_track", "calibrate", condition, seed, cal_gpu, f"s23_b_cal{i:02d}_v1", "train")
    for i, (condition, seed) in enumerate(ALL):
        gpu = -1 if condition == B0 else PHYSICAL_GPUS[(i-1) % 6]
        key = arm_name(condition, seed)
        scans[key] = job("s23_track", "run", condition, seed, gpu, f"s23_a_prefix{i:02d}_v1", "smoke")
    evaluation = {}
    for scope, rows in (("dev", NEW), ("val", CORE + SCALED)):
        planned = {}
        for i, (condition, seed) in enumerate(rows):
            gpu = -1 if condition == B0 else PHYSICAL_GPUS[(i - (scope == "val")) % 6]
            spec = job("s23_track", "run", condition, seed, gpu, f"s23_{scope}{i:02d}_v1", scope)
            spec["conditional"] = scope == "val" and condition in LONG
            planned[arm_name(condition, seed)] = spec
        evaluation[scope] = planned
    config = dict(status="PENDING_ENGINEERING_GATES", created_at=now(), project_commit=source["project_commit"],
                  protocol_sha256=sha256_file(PROTOCOL), source_sha256=hashes,
                  source_audit_sha256=sha256_file(RUN / "source_audit.json"),
                  val_feature_sha256=sha256_file(RUN / "token_coverage.json"),
                  training=training, smoke=smoke, prefix_smoke=scans, calibration=calibrations, evaluation=evaluation,
                  inference=INFERENCE, parameters=counts, capacity=capacity_ratios,
                  train_loss_weights=WEIGHTS, previous_results=source["inherited_source_paths"],
                  source_software=source["sources"], historical_exposure=source["disclosure"],
                  allowed_compatibility_repairs=2, used_compatibility_repairs=1,
                  inherited_seed13=source["seed13"], condition_policies=SPEC["model_and_training_policy"]["conditions"])
    write_record(RUN / "runtime_plan.json", config)
    return config


def acceptance(config):
    smoke = list(config["smoke"].values())
    for group in batches(smoke):
        run_group(group)
    prefix = list(config["prefix_smoke"].values())
    cpu(prefix[0]["command"], "stage_a_native_prefix")
    for group in batches(prefix[1:]):
        run_group(group)
    train_seconds = {}
    for key, item in config["smoke"].items():
        got = read(RUN / "train" / item["run_id"] / "summary.json")
        if got["steps"] != 100 or got["parameters"] != config["parameters"][item["condition"]]:
            raise RuntimeError("100-step or parameter gate failed")
        train_seconds[key] = got["elapsed_seconds"] / 100 * config["training"][key]["optimizer_steps"] * 1.25
    prefix_rates = {}
    for key, item in config["prefix_smoke"].items():
        got = read(RUN / "prefix_smoke" / item["run_id"] / "summary.json")
        parts = got["sequence_results"]
        if (got["gt_read"] or {v["split"] for v in parts.values()} != {"train", "dev", "val"}
                or any(v["prefix"]["frames"] != 200 or v["prefix"]["suffix_removed_frames"] <= 0 for v in parts.values())):
            raise RuntimeError("one of the frozen prefix gates did not pass")
        prefix_rates[key] = got["elapsed_seconds"] / sum(v["frames"] + 200 for v in parts.values())
    prior = usage()
    short = [train_seconds[arm_name(*arm)] for arm in SHORT]
    long = [train_seconds[arm_name(*arm)] for arm in SCALED]
    eval_seconds = [prefix_rates[key] * 1.25 * ((7565 if scope == "dev" else 25508) + 200)
                    for scope, policies in config["evaluation"].items() for key in policies]
    # Sum rollout time across the GPU waves in the budget projection, even where later measured batching will overlap.
    reserve_wall, reserve_gpu = 1500, 4800
    wall = (prior["wall_seconds"] + max(short) + max(long) + sum(eval_seconds) + reserve_wall)/3600
    gpu = (prior["gpu_seconds"] + sum(train_seconds.values()) + sum(eval_seconds) + reserve_gpu)/3600
    passed = wall <= BUDGET["wall_hours_target_max"] and gpu <= BUDGET["gpu_hours_target_max"]
    config.update(status="PASS" if passed else "TARGET_BUDGET_GATE_NOT_MET", locked_at=now(), projection=dict(
        wall_hours=wall, gpu_hours=gpu, train_seconds=train_seconds, prefix_seconds_per_frame=prefix_rates,
        reserve_wall_seconds=reserve_wall, reserve_gpu_seconds=reserve_gpu))
    write_record(RUN / "runtime_lock.json", config)
    if not passed:
        raise RuntimeError(f"projected budget does not meet frozen targets: {wall:.3f}h / {gpu:.3f} GPUh")
    print(f"Stage A PASS. Projected {wall:.3f} h / {gpu:.3f} GPUh", flush=True)


def verify_sources(lock):
    if (sha256_file(PROTOCOL) != lock["protocol_sha256"]
            or sha256_file(RUN / "source_audit.json") != lock["source_audit_sha256"]
            or sha256_file(RUN / "token_coverage.json") != lock["val_feature_sha256"]):
        raise RuntimeError("frozen protocol or input artifacts changed")
    for filename, want in lock["source_sha256"].items():
        if sha256_file(ROOT / filename) != want or sha256_file(RUN / "source_snapshot" / filename) != want:
            raise RuntimeError(f"locked source was modified: {filename}")


def train_and_calibrate(lock):
    entries = list(lock["training"].values())
    cal = list(lock["calibration"].values())
    print("Stage B Wave 1: six paired-seed and ablation trainings", flush=True)
    run_group(entries[:6])
    print("Stage B Wave 2: two LONG trainings and four train32 calibration workers", flush=True)
    queue = {i: [] for i in PHYSICAL_GPUS}
    for row in (*entries[6:], *cal[:6]):
        queue[row["physical_gpu"]].append(row)
    cancel = threading.Event()

    def chain(items):
        for row in items:
            guard(row["run_id"], row["physical_gpu"], row["command"], cancel)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in as_completed(pool.submit(chain, items) for items in queue.values()):
            result.result()
    run_group(cal[6:])
    for key, row in lock["training"].items():
        final = read(RUN / "train" / row["run_id"] / "summary.json")
        chosen = read(RUN / "calibration" / lock["calibration"][key]["run_id"] / "summary.json")
        if (final["steps"] != row["optimizer_steps"] or final["samples"] != row["training_sample_exposure"]
                or final["cpu_reload_difference"] != 0 or sha256_file(Path(final["checkpoint"])) != final["checkpoint_sha256"]
                or chosen["status"] != "COMPLETED" or chosen["dev_or_val_read"]
                or len(chosen["candidates"]) != len(INFERENCE["calibration_grid"])
                or chosen["suffixes"] != row["calibration_suffixes"]):
            raise RuntimeError(f"formal train or calibration finalization failed: {key}")
    print("Stage B eight checkpoints and calibration selections verified", flush=True)


def finish(status, stage, reason=None):
    spent = usage()
    write_record(RUN / "pipeline_result.json", dict(status=status, stop_stage=stage, ended_at=now(), reason=reason,
                 wall_hours=spent["wall_seconds"]/3600, gpu_hours=spent["gpu_seconds"]/3600, storage=storage()))


def execute():
    stage = "A"
    with (RUN / ".pipeline.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((RUN / name).exists() for name in ("runtime_plan.json", "pipeline_result.json")):
            raise RuntimeError("S23 pipeline has an immutable attempt already")
        try:
            await_val_features()
            lock = resolve()
            acceptance(lock)
            verify_sources(lock)
            stage = "B"
            train_and_calibrate(read(RUN / "runtime_lock.json"))
            verify_sources(lock)
            stage = "C"
            print("Stage C dev8 fresh-arm closed-loop evaluation", flush=True)
            for group in batches(list(lock["evaluation"]["dev"].values())):
                run_group(group)
            cpu(command("export_s23", "dev", python=SCORER), "stage_c_official")
            stage = "D"
            verify_sources(lock)
            promoted = read(RUN / "stage_c_gate.json")["long_status"] == "LONG_PROMOTED_TO_VAL25"
            print(f"Stage D fixed val25 rollout; LONG promoted={promoted}", flush=True)
            policies = [j for j in lock["evaluation"]["val"].values() if not j["conditional"] or promoted]
            cpu(policies[0]["command"], "stage_d_native")
            for group in batches(policies[1:]):
                run_group(group)
            cpu(command("export_s23", "val", python=SCORER), "stage_d_official")
            stage = "E"
            assert_budget()
            finish("COMPLETED", stage)
            cpu(command("export_s23", "finalize", python=SCORER), "stage_e_export")
        except Exception as error:
            finish("FAILED", stage, str(error))
            cpu(command("export_s23", "partial", python=SCORER), "stage_partial_export", False)
            raise


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("controller requires CUDA disabled")
    execute()
