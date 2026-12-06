"""Shared paths, immutable inputs, and guards for S18."""

import json
import shutil
from pathlib import Path

import yaml

from run_s16_stage_a import (
    CONFIG_PATH, DATA_ROOT, EXPECTED_MOTIP_COMMIT, GPU_UUIDS, GPU_UUID_VISIBILITY,
    MOTIP_ROOT, PHYSICAL_GPUS, ROOT, SPLIT_PATH, git_output, json_dump, now, sequence_inventory, sha256_file,
)


PROTOCOL = ROOT / "manifests/protocols/s18_clean_warm_motip_memory_20261204.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN_ROOT = DATA_ROOT.parents[1] / "runs" / SPEC["protocol_id"]
CHECKPOINT = Path(SPEC["shared_detector_init"]["checkpoint_expected"])
CHECKPOINT_SHA = SPEC["shared_detector_init"]["checkpoint_sha256"]
CONDITIONS = SPEC["stage_b_training_recipe"]["conditions"]
SPLIT_SHA = SPEC["data"]["split_sha256"]
STEPS = SPEC["stage_b_training_recipe"]["expected_optimizer_steps_per_arm_total"]
EXPOSURES = SPEC["stage_b_training_recipe"]["expected_global_exposures_per_arm_total_including_ddp_padding"]
TRAIN_IDS = ("s18_b_base_v1", "s18_b_ours_v1")
SMOKE_IDS = ("s18_a2_base20_v1", "s18_a2_ours20_v1")
EVAL_IDS = ("s18_c_base_dev8_v1", "s18_c_ours_dev8_v1")
SWEEP_ID = "s18_a1_det_sweep_v1"


def read(path):
    return json.loads(path.read_text())


def check_storage(*, run_root=RUN_ROOT, spec=SPEC):
    if not Path("/media/imc/data").is_mount():
        raise RuntimeError("data disk is not mounted")
    disk = shutil.disk_usage(run_root.parent)
    size = sum(p.stat().st_size for p in run_root.rglob("*") if p.is_file())
    if disk.free < spec["budgets"]["minimum_remaining_free_gib"] * 2**30 or size > spec["budgets"]["extra_storage_gib_max"] * 2**30:
        raise RuntimeError(f"storage gate failed: used={size} free={disk.free}")
    return {"used_bytes": size, "free_bytes": disk.free}


def validate_assets(*, spec=SPEC, protocol=PROTOCOL):
    if (spec["shared_detector_init"]["checkpoint_expected"] != str(CHECKPOINT)
            or spec["shared_detector_init"]["checkpoint_sha256"] != CHECKPOINT_SHA
            or spec["data"]["split_sha256"] != SPLIT_SHA
            or spec["stage_b_training_recipe"]["upstream_motip_commit"] != EXPECTED_MOTIP_COMMIT):
        raise RuntimeError("warm-start recipe differs from the pinned S17/MOTIP lineage")
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA or sha256_file(SPLIT_PATH) != SPLIT_SHA:
        raise RuntimeError("S18 checkpoint or split SHA mismatch")
    if git_output(MOTIP_ROOT, "rev-parse", "HEAD") != EXPECTED_MOTIP_COMMIT or git_output(MOTIP_ROOT, "status", "--porcelain", "-uno"):
        raise RuntimeError("pinned MOTIP source differs")
    inherited = read(CHECKPOINT.parents[2] / "evaluation_lock.json")
    s17 = read(CHECKPOINT.parents[2] / "source_audit.json")
    if (inherited["training_checkpoint_sha256"] != CHECKPOINT_SHA or Path(inherited["training_checkpoint"]) != CHECKPOINT
            or s17["split_sha256"] != SPLIT_SHA or s17["train_dev_sequence_name_overlap"]
            or s17["train_dev_resolved_path_overlap"]):
        raise RuntimeError("S17 training provenance differs from S18 contract")
    manifest = yaml.safe_load(SPLIT_PATH.read_text())
    train, dev = sequence_inventory("train"), sequence_inventory("dev8")
    for inv, key in ((train, "motion_train"), (dev, "motion_dev")):
        declared = manifest[key]
        if (inv["sequences"] != sorted(declared["sequences"]) or inv["frame_count"] != declared["frame_count"]
                or inv != s17["inventories"][key]):
            raise RuntimeError(f"local {key} inventory changed")
    if set(train["sequences"]) & set(dev["sequences"]) or set(train["resolved_paths"].values()) & set(dev["resolved_paths"].values()):
        raise RuntimeError("train32/dev8 overlap")
    devices = spec["gpu_safety"]
    if (devices["six_gpu_visibility"] != GPU_UUID_VISIBILITY or devices["physical_gpu_allowed"] != PHYSICAL_GPUS
            or devices["physical_gpu_forbidden"] != [0, 5] or devices["eval_physical_gpu"] != 1):
        raise RuntimeError("S18 UUID whitelist differs from guard")
    config = yaml.safe_load(CONFIG_PATH.read_text())
    if (config["DET_THRESH"], config["NEWBORN_THRESH"], config["ID_THRESH"], config["ASSIGNMENT_PROTOCOL"],
            config["DETR_NUM_TRAIN_FRAMES"]) != (0.30, 0.60, 0.20, "object-max", 4):
        raise RuntimeError("native S18 training or tracking defaults changed")
    return {"status": "PASS", "checked_at": now(), "protocol_sha256": sha256_file(protocol),
            "checkpoint": str(CHECKPOINT), "checkpoint_sha256": CHECKPOINT_SHA, "upstream": EXPECTED_MOTIP_COMMIT,
            "train32": train, "dev8": dev, "split_sha256": SPLIT_SHA}


def guarded_result(run_id, devices, *, run_root=RUN_ROOT):
    result = read(run_root/"guarded_attempts"/run_id/"result.json")
    before = read(run_root/"preflights"/f"{run_id}.before.json")
    after = read(run_root/"preflights"/f"{run_id}.after.json")
    expected = ",".join(GPU_UUIDS[gpu] for gpu in devices)
    if (result["status"] != "COMPLETED" or result["exit_code"] != 0 or result["physical_gpus"] != devices
            or result["CUDA_VISIBLE_DEVICES"] != expected or before["status"] != "PASS"
            or after["status"] != "PASS" or after["new_kernel_gpu_errors"]):
        raise RuntimeError(f"guard did not pass for {run_id}")
    return result
