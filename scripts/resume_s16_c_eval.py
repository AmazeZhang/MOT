#!/usr/bin/env python3
"""Resume the first dev8 readout using already completed Stage C checkpoints."""

from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_s16_c import CONDITIONS, PROTOCOL
from run_s16_guarded import run
from run_s16_stage_a import PHYSICAL_GPUS, RUN_ROOT, json_dump, now, sha256_file
from s16_c_pipeline import EVAL_IDS, STAGE_ROOT, TRAIN_IDS, check_storage, inference_command, read_json, successful_guard


FAILED_EVAL = EVAL_IDS[0]
RECOVERY_ORDER = ("s16_c_base_dev8_v2", EVAL_IDS[1])
RECOVERY = STAGE_ROOT / "eval_compatibility_retry_v1"


def main():
    lock = read_json(STAGE_ROOT / "runtime_lock.json")
    pipeline_result = read_json(STAGE_ROOT / "result.json")
    if lock["status"] != "PASS" or lock["protocol_sha256"] != sha256_file(PROTOCOL):
        raise RuntimeError("frozen Stage C gate does not match")
    if pipeline_result["status"] != "FAILED_OR_BLOCKED" or FAILED_EVAL not in pipeline_result["reason"]:
        raise RuntimeError("the requested recovery does not match the original pipeline stop")
    failed_dir = RUN_ROOT / "guarded_attempts" / FAILED_EVAL
    failure = read_json(failed_dir / "result.json")
    postflight = read_json(RUN_ROOT / "preflights" / f"{FAILED_EVAL}.after.json")
    if (failure["exit_code"] != 1 or postflight["status"] != "PASS" or postflight["new_kernel_gpu_errors"]
            or "f must be a string filename in order to use mmap argument" not in (failed_dir / "stdout.log").read_text()):
        raise RuntimeError("unexpected failure or hardware incident, evaluation recovery forbidden")
    if any((RUN_ROOT / "attempts" / eval_id).exists() for eval_id in (*EVAL_IDS, *RECOVERY_ORDER)):
        raise RuntimeError("evaluation already emitted inference artifacts, automatic recovery forbidden")
    eval_changes = {"scripts/run_s16_c_eval.py", "scripts/export_s16_c.py"}
    for source, digest in lock["source_sha256"].items():
        if source not in eval_changes and sha256_file(Path(source)) != digest:
            raise RuntimeError(f"historical training source changed: {source}")
    check_storage()
    charged = lock["predecessor_gpu_seconds"] + failure["elapsed_seconds"]
    for train_id in TRAIN_IDS:
        guard = successful_guard(train_id, PHYSICAL_GPUS)
        summary = read_json(RUN_ROOT / "attempts" / train_id / "summary.json")
        if summary["status"] != "COMPLETED" or summary["steps"] != 16653:
            raise RuntimeError(f"missing completed training attempt: {train_id}")
        charged += guard["elapsed_seconds"] * len(PHYSICAL_GPUS)
    deadline = datetime.fromisoformat(lock["stage_started_at"]).timestamp() + 22 * 3600
    commands = [inference_command(arm, train_id, eval_id)
                for arm, train_id, eval_id in zip(CONDITIONS, TRAIN_IDS, RECOVERY_ORDER)]
    RECOVERY.mkdir(exist_ok=False)
    sources = [*sorted(eval_changes), str(Path(__file__).relative_to(Path.cwd()))]
    snapshot = RECOVERY / "source_snapshot"
    snapshot.mkdir()
    for file in sources:
        shutil.copy2(file, snapshot / Path(file).name)
    plan = {
        "status": "AUTHORIZED_EXISTING_CHECKPOINT_EVAL_RETRY", "created_at": now(),
        "original_runtime_lock_sha256": sha256_file(STAGE_ROOT / "runtime_lock.json"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "supersedes_failed_eval": FAILED_EVAL, "prior_inference_frames": 0, "prior_metrics_seen": False,
        "reason": "Pinned Torch mmap requires a string filename, and its weights-only loader does not support native MultiStepLR Counter. Each checkpoint is the pipeline's own guarded output and must match its recorded SHA-256 before trusted local load. Evaluation recipe unchanged.",
        "authoritative_eval_ids": list(RECOVERY_ORDER), "commands": commands,
        "source_sha256": {file: sha256_file(Path(file)) for file in sources},
    }
    json_dump(RECOVERY / "plan.json", plan)
    try:
        for eval_id, command in zip(RECOVERY_ORDER, commands):
            if any(sha256_file(Path(file)) != sha for file, sha in plan["source_sha256"].items()):
                raise RuntimeError("locked evaluation source changed")
            allotted = min(deadline - time.time(), 132 * 3600 - charged)
            if allotted <= 0:
                raise RuntimeError("no Stage C budget remains")
            print({"active": eval_id, "physical_gpu": 1, "remaining_budget_seconds": int(allotted)}, flush=True)
            run(eval_id, [1], int(allotted), command)
            charged += successful_guard(eval_id, [1])["elapsed_seconds"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-u", "scripts/export_s16_c.py", "--recovery-lock", str(RECOVERY / "plan.json")],
                       env=env, check=True)
        json_dump(RECOVERY / "result.json", {
            "status": "COMPLETED", "ended_at": now(), "stage_c_gpu_hours": charged / 3600,
            "authoritative_eval_ids": list(RECOVERY_ORDER),
        })
    except BaseException as exc:
        json_dump(RECOVERY / "result.json", {"status": "FAILED_OR_BLOCKED", "ended_at": now(), "reason": str(exc)})
        raise


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    main()
