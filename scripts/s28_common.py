#!/usr/bin/env python3
"""Shared configuration, frozen S26 asset verification, and UUID-scoped GPU guard for S28."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

sys.modules.setdefault("av", None)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "manifests/protocols/s28_yolox_vda_motip_v2_aligned_20261209.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())

S26 = Path(SPEC["predecessors"]["s26_run_dir"])
RUN = Path("/media/imc/data/mot-data/runs") / SPEC["protocol_id"]
REPORT = ROOT / SPEC["report_directory"]
DATASET = S26.parents[1] / "datasets/dancetrack"

ENV = "/home/imc/anaconda3/envs/mot-det/bin/python"
SCORER = "/media/imc/data/mot-data/envs/s01-motip/bin/python"
PYTHON_DEPS = S26 / "python_deps"
MOTIP_CHECKOUT = Path(SPEC["upstream"]["motip_local_checkout"])

SEED = int(SPEC["model_and_training_policy"]["seed"])
GPU = tuple(int(x) for x in SPEC["gpu_safety"]["physical_gpu_allowed"])
UUID = {int(k): str(v) for k, v in SPEC["gpu_safety"]["six_gpu_uuids"].items()}

BASE_V2 = "YOLOX_MOTIP_BASE_V2"
OUR_V2 = "YOLOX_VDA_MOTIP_OUR_V2"
ARMS = (BASE_V2, OUR_V2)

import s26_guard  # noqa: E402
from s22_guard import BOOT_ID, hardware_mapping, target_state  # noqa: E402
from s26_assets import read, sha, write  # noqa: E402

s26_guard.RUN = RUN
s26_guard.SPEC = SPEC
s26_guard.GPU = GPU
s26_guard.UUID = UUID

_BASE_ENV_FOR = s26_guard.env_for


def env_for(cards=(), extra=None):
    """Build subprocess environment with allowed UUID list and S26/MOTIP Python dependencies."""
    env = _BASE_ENV_FOR(cards, extra)
    paths = [str(ROOT / "scripts"), str(PYTHON_DEPS), str(MOTIP_CHECKOUT)]
    prior = env.get("PYTHONPATH", "")
    if prior:
        for item in prior.split(":"):
            if item and item not in paths:
                paths.append(item)
    env["PYTHONPATH"] = ":".join(paths)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env


s26_guard.env_for = env_for


def now():
    return datetime.now().astimezone().isoformat()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def resources():
    return s26_guard.resources()


def command(module, *args, ddp=None, master_port=None, python=ENV):
    return s26_guard.command(module, *args, ddp=ddp, master_port=master_port, python=python)


def launch(run_id, cards, argv, extra_env=None):
    return s26_guard.launch(run_id, cards, argv, extra_env=extra_env)


def parallel(tasks):
    return s26_guard.parallel(tasks)


def cpu(run_id, argv, extra_env=None):
    env = env_for((), extra_env)
    with (RUN / f"{run_id}.log").open("wb") as out:
        subprocess.run(argv, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)


def _ensure_sha(path, expected, label):
    observed = sha(path)
    if observed != expected:
        raise RuntimeError(f"Checksum mismatch for {label} ({path}): {observed} != {expected}")
    return observed


def verify_s26_inputs():
    """Verify frozen S26 detector, runtime lock, PAFPN caches, and GPU/disk safety without touching GPU 0/5."""
    refs = {
        "stage_b_detector_gate.json": SPEC["predecessors"]["s26_detector_gate_sha256"],
        "runtime_lock.json": SPEC["predecessors"]["s26_runtime_lock_sha256"],
    }
    verified = {name: _ensure_sha(S26 / name, wanted, name) for name, wanted in refs.items()}
    gate = read(S26 / "stage_b_detector_gate.json")
    if float(gate["deta"]) != float(SPEC["predecessors"]["s26_detector_deta_val25"]) or float(gate["threshold"]) != 0.45:
        raise RuntimeError(f"Unexpected S26 detector operating point: {gate}")

    rt_lock = read(S26 / "runtime_lock.json")
    inv_sha = _ensure_sha(S26 / "input_inventory.json", rt_lock["input_inventory_sha256"], "s26 input_inventory.json")
    inv = read(S26 / "input_inventory.json")

    det_meta = read(S26 / "detector_training/s26_stage_b_v1/final.json")
    det_sha = _ensure_sha(Path(det_meta["checkpoint"]), det_meta["sha256"], "S26 final detector checkpoint")
    _ensure_sha(Path(inv["pafpn_proj"]["path"]), inv["pafpn_proj"]["sha256"], "pafpn_proj")

    split_summary = {}
    for split in ("train", "val"):
        seqs = inv["sequences"][split]
        split_summary[split] = {}
        for seq, meta in sorted(seqs.items()):
            cache_dir = S26 / "detector_features" / split / seq
            rec = read(cache_dir / "summary.json")
            if (
                rec["gt_read"]
                or rec["frames"] != meta["frames"]
                or float(rec["conf_min"]) != 0.10
                or float(rec["nms_iou"]) != 0.70
                or rec["roi_shape"] != [256, 7, 7]
                or rec["roi_dtype"] != "float16"
            ):
                raise RuntimeError(f"S26 PAFPN cache contract mismatch for {split}/{seq}")
            for fname, fsha in rec["sha256"].items():
                _ensure_sha(cache_dir / fname, fsha, f"{split}/{seq}/{fname}")
            _ensure_sha(Path(meta["path"]) / "gt/gt.txt", meta["gt_sha256"], f"{split}/{seq}/gt.txt")
            _ensure_sha(Path(meta["path"]) / "seqinfo.ini", meta["seqinfo_sha256"], f"{split}/{seq}/seqinfo.ini")
            split_summary[split][seq] = dict(frames=meta["frames"], boxes=rec["boxes"])

    suffixes = inv["train40_calibration_suffixes"]
    if sorted(suffixes) != sorted(inv["sequences"]["train"])[::8] or sum(b - a + 1 for a, b in suffixes.values()) != 640:
        raise RuntimeError(f"Unexpected train40 calibration holdout structure: {suffixes}")

    mapping = hardware_mapping()
    if GPU != (1, 2, 3, 4, 6, 7) or SPEC["gpu_safety"]["physical_gpu_forbidden"] != [0, 5]:
        raise RuntimeError("S28 GPU allowlist mismatch")
    states = {}
    for card in GPU:
        if mapping[card][0] != UUID[card]:
            raise RuntimeError(f"Physical GPU {card} UUID mismatch: {mapping[card][0]} != {UUID[card]}")
        st = target_state(card)
        if st["compute_apps"] or st["memory_used_mib"] > 256 or st["utilization_percent"] != 0:
            raise RuntimeError(f"Allowed physical GPU {card} is not idle: {st}")
        states[card] = st

    capacity = shutil.disk_usage(S26)
    free_gib = capacity.free / (1024 ** 3)
    if free_gib < float(SPEC["budgets"]["minimum_remaining_free_gib"]):
        raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB")

    return dict(
        checked_at=now(),
        code_commit=git("rev-parse", "HEAD"),
        protocol_sha256=sha(PROTOCOL),
        s26_references=verified,
        s26_input_inventory_sha256=inv_sha,
        detector_checkpoint=det_meta["checkpoint"],
        detector_sha256=det_sha,
        pafpn_proj=inv["pafpn_proj"],
        splits=split_summary,
        train40_calibration_suffixes=suffixes,
        gpu_states=states,
        boot_id=BOOT_ID.read_text().strip(),
        disk_free_bytes=capacity.free,
        disk_free_gib=free_gib,
    )


def snapshot_dirty_sources(modules):
    """Capture SHA256s and dirty source/diff summary for exact reproducibility on data disk."""
    mod_hashes = {}
    for mod in modules:
        path = ROOT / "scripts" / f"{mod}.py"
        mod_hashes[str(path.relative_to(ROOT))] = sha(path)
    status = git("status", "--short")
    diff = git("diff", "HEAD")
    return dict(
        head_commit=git("rev-parse", "HEAD"),
        dirty=bool(status),
        git_status_lines=status.splitlines(),
        module_sha256=mod_hashes,
        diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),
    )


def freeze(name, modules, extra=None):
    info = snapshot_dirty_sources(modules)
    if extra:
        info["choices"] = extra
    info["frozen_at"] = now()
    info["protocol_sha256"] = sha(PROTOCOL)
    write(RUN / f"{name}_lock.json", info)
    return info


def initialize():
    RUN.mkdir(parents=True, exist_ok=True)
    if not (RUN / "stage_a0.json").exists():
        write(RUN / "stage_a0.json", dict(begin=now(), protocol=SPEC["protocol_id"]))
    shutil.copyfile(PROTOCOL, RUN / "protocol_runtime.yaml")
    preflight = verify_s26_inputs()
    write(RUN / "preflight_v1.json", preflight)
    return preflight
