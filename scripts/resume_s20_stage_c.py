#!/usr/bin/env python3
"""Resume the interrupted S20 evaluation from its verified caches and final weights."""

from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import run_s16_guarded
from export_s20 import cache_arrays
from run_s16_stage_a import command_postflight, json_dump, kernel_gpu_errors, now
from run_s20 import ENV, EVAL_IDS, PROTOCOL, ROOT, RUN, WEIGHTS, read, sha256_file
from s20_pipeline import SCORER, TRAIN, finish, guarded

RECOVERY = RUN/"stage_c_recovery"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def check_finished_coco(lock):
    coco_id = EVAL_IDS[0]
    folder = RUN/"guarded_attempts"/coco_id
    attempt = read(folder/"result.json")
    launch = read(folder/"launch.json")
    stage_a = read(RUN/"source_audit.json")
    preflight = read(RUN/"preflights"/f"{coco_id}.before.json")
    summary_path = RUN/"attempts"/coco_id/"summary.json"
    summary = read(summary_path)
    if (attempt["status"] != "FAILED" or attempt["exit_code"] != 0
            or not attempt["reason"].startswith("an allowlisted GPU is occupied:")
            or attempt["physical_gpus"] != [1] or preflight["status"] != "PASS"
            or launch["boot_id"] != BOOT_ID.read_text().strip()
            or kernel_gpu_errors(preflight["kernel_baseline_epoch"])
            or summary["status"] != "COMPLETED" or summary["run_id"] != coco_id
            or summary["condition"] != "YOLOX_COCO_INIT" or summary["gt_read_by_inference"]
            or summary["input_size"] != [800,1440] or summary["cache_conf"] != .10 or summary["nms_iou"] != .70
            or summary["checkpoint_sha256"] != lock["coco"]["sha256"]
            or sha256_file(WEIGHTS) != lock["coco"]["sha256"]
            or summary["sequences"].keys() != stage_a["dev"].keys()):
        raise RuntimeError("COCO recovery could not verify run, checkpoint, policy, or GPU lineage")
    frames = 0
    boxes = 0
    for sequence,row in summary["sequences"].items():
        path = Path(row["path"])
        if (row["frames"] != stage_a["dev"][sequence]["frames"]
                or sha256_file(path) != row["sha256"]):
            raise RuntimeError(f"COCO cache differs for {sequence}")
        arrays = cache_arrays(path,row)
        frames += row["frames"]
        boxes += sum(len(values) for values in arrays.values())
    if frames != 7565:
        raise RuntimeError("incomplete COCO cache")
    return {"run_id":coco_id,"summary_sha256":sha256_file(summary_path),"sequences":len(summary["sequences"]),
            "frames":frames,"boxes":boxes,"guard_exit_code":attempt["exit_code"],
            "original_guard_status":attempt["status"]}


def checked_postflight(run_id, run_root):
    """Allow the same idle test to settle after process exit, retaining all failed samples."""
    deadline = time.monotonic() + 30
    samples = []
    while True:
        try:
            command_postflight(run_id,run_root)
            break
        except RuntimeError as error:
            if not str(error).startswith("an allowlisted GPU is occupied:"):
                raise
            samples.append({"sampled_at":now(),"error":str(error)})
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
    json_dump(RECOVERY/f"{run_id}.postflight_samples.json",
              {"run_id":run_id,"retry_samples":samples,"status":"PASS","checked_at":now()})


def resume():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("recovery controller must have CUDA disabled")
    with (RUN/".pipeline.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        terminal = RUN/"pipeline_result.json"
        interrupted = read(terminal)
        if interrupted["status"]!="FAILED" or interrupted["stop_stage"]!="C":
            raise RuntimeError("expected S20 interruption in Stage C")
        started = datetime.fromisoformat(interrupted["ended_at"]).timestamp() - interrupted["wall_hours"]*3600
        locked = read(RUN/"runtime_lock.json")
        if locked["status"]!="PASS" or sha256_file(PROTOCOL)!=locked["protocol_sha256"]:
            raise RuntimeError("invalid Stage A lock")
        weight = read(RUN/"training_verification.json")
        train = read(RUN/"guarded_attempts"/TRAIN/"result.json")
        if (train["status"]!="COMPLETED" or train["exit_code"] != 0
                or read(RUN/"preflights"/f"{TRAIN}.after.json")["status"]!="PASS"
                or weight["checkpoint_reload_max_abs_difference"] != 0.0
                or weight["steps_per_rank"] != locked["training_config"]["steps_per_epoch"]*locked["training_config"]["epochs"]
                or sha256_file(Path(weight["checkpoint"])) != weight["checkpoint_sha256"]):
            raise RuntimeError("could not verify Stage B completion")
        reuse = check_finished_coco(locked)
        RECOVERY.mkdir()
        shutil.copyfile(terminal,RECOVERY/"pipeline_result_after_initial_stop.json")
        shutil.copyfile(__file__,RECOVERY/"resume_s20_stage_c.py")
        run_s16_guarded.command_postflight = checked_postflight
        # The original attempt remains FAILED. Record the delayed idle pass against
        # its archived preflight and all intervening kernel records.
        checked_postflight(EVAL_IDS[0],RUN)
        post = read(RUN/"preflights"/f"{EVAL_IDS[0]}.after.json")
        if post["status"] != "PASS" or post["new_kernel_gpu_errors"]:
            raise RuntimeError("late COCO check failed")
        repair = {"status":"PASS","checked_at":now(),"reused_coco":reuse,
                  "delayed_coco_postflight_at":post["checked_at"],
                  "controller_sha256":sha256_file(Path(__file__)),
                  "change":"Repeat the unchanged idle test for up to 30 seconds on utilization-only postflight failures; preserve initial failure. Inference, thresholds and scoring remain frozen.",
                  "started_at_original":datetime.fromtimestamp(started).astimezone().isoformat(),
                  "interruption_seconds":time.time()-datetime.fromisoformat(interrupted["ended_at"]).timestamp(),
                  "planned_clean_run":EVAL_IDS[1]}
        json_dump(RECOVERY/"recovery.json",repair)
        stage = "C"
        try:
            print("S20 COCO cache reused. Launching the remaining clean detector on physical GPU1.",flush=True)
            guarded(EVAL_IDS[1],[1],[str(ENV/"bin/python"),str(ROOT/"scripts/run_s20_eval.py"),"1"],started)
            stage = "D/E"
            export = str(ROOT/"scripts/export_s20.py")
            subprocess.run([str(ENV/"bin/python"),export,"replay"],check=True)
            subprocess.run([str(SCORER),export,"score"],check=True)
            finish("COMPLETED","E",started)
            subprocess.run([str(SCORER),export,"finalize"],check=True)
        except Exception as error:
            finish("FAILED",stage,started,str(error))
            raise


if __name__=="__main__":
    resume()
