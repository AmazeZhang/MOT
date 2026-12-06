#!/usr/bin/env python3
"""S19 recipe and CPU acceptance on the audited S18 model and native training loop."""

import argparse
import importlib.metadata
import importlib.util
import os
import platform
import sys
import sysconfig
from pathlib import Path

import torch
import yaml

from run_s16_c import train
from run_s18 import config_for as s18_config, cpu_acceptance, create_model as s18_model
from s16_c_core import instance_nce
from s18_protocol import (
    CHECKPOINT_SHA, DATA_ROOT, MOTIP_ROOT, PHYSICAL_GPUS, ROOT, check_storage as warm_storage,
    guarded_result as warm_result, json_dump, now, read, sha256_file, validate_assets as warm_assets,
)


PROTOCOL = ROOT/"manifests/protocols/s19_converged_warm_motip_20261205.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN_ROOT = DATA_ROOT.parents[1]/"runs"/SPEC["protocol_id"]
RECIPE = SPEC["stage_b_training_recipe"]
CONDITIONS = RECIPE["conditions"]
EPOCHS = RECIPE["epochs_per_arm"]
STEPS_PER_EPOCH = RECIPE["expected_optimizer_steps_per_epoch"]
STEPS = RECIPE["expected_optimizer_steps_per_arm_total"]
EXPOSURES = RECIPE["expected_global_exposures_per_arm_total_including_ddp_padding"]
SAVE_EPOCHS = RECIPE["checkpoint_save_epochs"]
EXTRA_METRICS = RECIPE["required_extra_step_metrics"]
SMOKE_IDS = ("s19_a_base20_v2", "s19_a_ours20_v1")
TRAIN_IDS = ("s19_b_base_v1", "s19_b_ours_v1")
EVAL_IDS = ("s19_c_base_dev8_v1", "s19_c_ours_dev8_v1")
SMOKE_STEPS = 20


def validate_assets():
    return warm_assets(spec=SPEC, protocol=PROTOCOL)


def check_storage():
    return warm_storage(run_root=RUN_ROOT, spec=SPEC)


def guarded_result(run_id, devices):
    return warm_result(run_id, devices, run_root=RUN_ROOT)


def config_for(stage):
    lr = RECIPE["lr_schedule"]
    return s18_config(stage) | {
        "EPOCHS": EPOCHS, "SCHEDULER_MILESTONES": lr["milestones_epoch_zero_based"], "SCHEDULER_GAMMA": lr["gamma"],
    }


def create_model(config, condition, enabled=True):
    return s18_model(config, condition, enabled=enabled, count_nce_skips=True)


def environment():
    package_versions = {(dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions()
                        if dist.metadata["Name"]}
    packages = [{"name":name,"version":version} for name,version in sorted(package_versions)]
    native = importlib.util.find_spec("MultiScaleDeformableAttention")
    if native is None or not native.origin:
        raise RuntimeError("pinned MOTIP deformable-attention extension is absent")
    binary = Path(native.origin).resolve()
    if not binary.is_relative_to(MOTIP_ROOT/"models/ops"):
        raise RuntimeError("unexpected location for MOTIP CUDA extension")
    driver = Path("/proc/driver/nvidia/version")
    packages_by_name = {row["name"].casefold(): row["version"] for row in packages}
    expected_packages = ("torch", "torchvision", "pyyaml", "scipy", "accelerate", "numpy")
    return {
        "python": sys.version.split()[0], "python_executable": str(Path(sys.executable).resolve()),
        "python_abi": sysconfig.get_config_var("SOABI"),
        "system": platform.platform(), "pytorch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "nvidia_driver": driver.read_text().splitlines() if driver.is_file() else None,
        "torch_build": torch.__config__.show(), "packages": packages,
        "key_packages": {name: packages_by_name[name] for name in expected_packages},
        "motip_extension": {"path": str(binary), "sha256": sha256_file(binary)},
    }


def check_environment():
    snapshot = read(RUN_ROOT/"environment_before_stage_a.json")
    actual = environment()
    keys = ("python","python_executable","python_abi","pytorch","cuda_build","nvidia_driver",
            "packages","key_packages","motip_extension")
    changed = [key for key in keys if snapshot["environment"][key] != actual[key]]
    if changed:
        raise RuntimeError(f"runtime dependency snapshot changed fields: {changed}")
    return snapshot


def nce_acceptance():
    rng = torch.Generator().manual_seed(19)
    shape = (1, 1, 3, 2)
    features = torch.randn(*shape, 256, generator=rng, requires_grad=True)
    boxes = torch.rand(*shape, 4, generator=rng)
    ids = torch.arange(2).view(1, 1, 1, 2).expand(shape)
    valid = torch.tensor([True, False, True, True, True, True]).view(shape)
    legacy_loss, legacy_count = instance_nce(features, boxes, valid, ids)
    loss, anchors, skipped = instance_nce(features, boxes, valid, ids, count_skips=True)
    if not torch.equal(legacy_loss, loss) or legacy_count != anchors or (int(anchors), int(skipped)) != (3, 2):
        raise RuntimeError("NCE telemetry perturbed the loss or counted the wrong anchors")
    loss.backward()
    if features.grad is None or not torch.isfinite(features.grad).all() or not torch.count_nonzero(features.grad):
        raise RuntimeError("NCE fixture has no finite nonzero gradients")
    empty_loss, used, missed = instance_nce(features, boxes, ~torch.ones_like(valid), ids, count_skips=True)
    if not (float(empty_loss.detach()) == 0 and int(used) == int(missed) == 0):
        raise RuntimeError("empty NCE observation fixture failed")
    return {"nce_valid_anchors": 5, "nce_anchors": 3, "nce_skipped": 2, "unchanged_nce_loss_with_counter": True}


def run_cpu_acceptance():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("S19 acceptance must hide CUDA")
    check_environment()
    cpu_acceptance(run_root=RUN_ROOT, check_assets=validate_assets, training_config=config_for,
                   model_factory=create_model, extra_evidence=nce_acceptance())


def run_training(args):
    attempts = SMOKE_IDS if args.smoke else TRAIN_IDS
    if args.run_id != attempts[CONDITIONS.index(args.condition)]:
        raise RuntimeError("invalid attempt ID for S19 condition")
    cpu = read(RUN_ROOT/"cpu_acceptance/summary.json")
    if cpu["status"] != "PASS" or cpu["protocol_sha256"] != sha256_file(PROTOCOL):
        raise RuntimeError("CPU acceptance missing or incompatible")
    check_environment()

    def check():
        validate_assets()
        check_storage()
        if not args.smoke:
            lock = read(RUN_ROOT/"runtime_lock.json")
            if lock["status"] != "PASS" or lock["training_configs"][args.run_id] != config_for(RUN_ROOT/"attempts"/args.run_id):
                raise RuntimeError("S19 long training requires the accepted locked configuration")

    train(args, run_root=RUN_ROOT, protocol=PROTOCOL, conditions=CONDITIONS, config_for=config_for,
          create_model=create_model, check_assets=check, init_evidence={"detector_init_sha256":CHECKPOINT_SHA},
          verify_final_reload=True, checkpoint_epochs=SAVE_EPOCHS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--cpu-acceptance", action="store_true")
    cli.add_argument("--condition", choices=CONDITIONS)
    cli.add_argument("--run-id")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.cpu_acceptance:
        run_cpu_acceptance()
    elif args.condition and args.run_id:
        run_training(args)
    else:
        cli.error("provide --cpu-acceptance or a training condition and attempt ID")
