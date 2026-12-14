#!/usr/bin/env python3
"""S39 Stage A0 preflight: GPU 0/5 exclusion, 3-env immutability, SAM 3.1 lock, and GPU 1 unit/API test."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s39_common import (
    DANCE_ROOT,
    DFINE,
    GPU,
    GPU_FORBIDDEN,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S26,
    S27,
    S34,
    S36_M3_TRAIN40_S73_CKPT,
    S36_V1,
    S37,
    SAM,
    SAM31,
    SAM31_CKPT,
    SAM3_REPO,
    UUID,
    command,
    freeze,
    guard,
    next_guard_id,
    now,
    read,
    sha,
    spec,
    split_sequences,
    write,
)


def pip_snapshot(python_exe: Path) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    raw = subprocess.check_output(
        [
            str(python_exe),
            "-c",
            "import importlib.metadata as m, json; print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))",
        ],
        env=env,
        text=True,
    )
    pkgs = json.loads(raw)
    return dict(at=now(), python=str(python_exe), package_count=len(pkgs), packages=pkgs)


def check_frozen_envs() -> dict:
    mot_before = read(S34 / "base_mot_environment_before.json")
    mot_cur = pip_snapshot(MOT)
    write(RUN / "base_mot_environment.json", mot_cur)
    if mot_cur["packages"] != mot_before["packages"]:
        raise RuntimeError("Base mot-det environment mutated!")

    sam_before = read(S36_V1 / "sam2_environment.json")
    sam_cur = pip_snapshot(SAM)
    write(RUN / "sam2_environment.json", sam_cur)
    if sam_cur["packages"] != sam_before["packages"]:
        raise RuntimeError("Isolated sam2 environment mutated!")

    dfine_before = read(S37 / "dfine_environment.json")
    dfine_cur = pip_snapshot(DFINE)
    write(RUN / "dfine_environment.json", dfine_cur)
    if dfine_cur["packages"] != dfine_before["packages"]:
        raise RuntimeError("Isolated dfine environment mutated!")

    sam31_cur = pip_snapshot(SAM31)
    write(RUN / "sam31_environment.json", sam31_cur)

    return {
        "mot_det": dict(package_count=mot_cur["package_count"], matches_s34_baseline=True),
        "sam2": dict(package_count=sam_cur["package_count"], matches_s36_baseline=True),
        "dfine": dict(package_count=dfine_cur["package_count"], matches_s37_baseline=True),
        "sam31": dict(package_count=sam31_cur["package_count"], isolated=True),
    }


def check_hardware_preflight() -> dict:
    import s22_guard as g22
    import run_s16_stage_a as sa

    mapping = g22.hardware_mapping()
    for bad in GPU_FORBIDDEN:
        if bad in GPU or bad in UUID:
            raise RuntimeError(f"Forbidden GPU {bad} in S39 config")
    hw_states = {}
    for p in GPU:
        if mapping[p][0] != UUID[p]:
            raise RuntimeError(f"GPU {p} UUID mismatch")
        st = g22.target_state(p)
        if st.get("compute_apps") or st.get("memory_used_mib", 0) > 256 or st.get("utilization_percent", 0) != 0:
            raise RuntimeError(f"Allowed GPU {p} not idle: {st}")
        hw_states[str(p)] = st
    errs = sa.kernel_gpu_errors()
    if errs:
        raise RuntimeError(f"Kernel GPU errors present: {errs}")
    payload = dict(
        at=now(),
        boot_id=g22.BOOT_ID.read_text().strip(),
        physical_allowed=list(GPU),
        physical_forbidden=list(GPU_FORBIDDEN),
        mapping={str(k): list(v) for k, v in mapping.items()},
        hw_states=hw_states,
        kernel_gpu_errors=errs,
    )
    write(RUN / "hardware_preflight.json", payload)
    return payload


def verify_assets(splits: dict, proto: dict) -> dict:
    if not SAM31_CKPT.exists():
        raise RuntimeError(f"BLOCKED_MISSING_SAM31_WEIGHTS: {SAM31_CKPT} missing")
    ckpt_resolved = SAM31_CKPT.resolve()
    sam31_bytes = int(ckpt_resolved.stat().st_size)
    sam31_sha = sha(ckpt_resolved)
    sam3_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SAM3_REPO, text=True).strip()

    assert S36_M3_TRAIN40_S73_CKPT.is_file()
    for s in splits["train40"]:
        assert read(S26 / "detector_features/train" / s / "summary.json").get("gt_read") is False
    for s in splits["val25"]:
        assert read(S26 / "detector_features/val" / s / "summary.json").get("gt_read") is False
    for s in splits["test35"]:
        assert read(S27 / "test_features" / s / "summary.json").get("gt_read") is False

    # Check DanceTrack image folders exist
    for sp, key in (("train", "train40"), ("val", "val25"), ("test", "test35")):
        for s in splits[key]:
            assert (DANCE_ROOT / sp / s / "img1").is_dir(), f"Missing {DANCE_ROOT / sp / s / 'img1'}"

    return {
        "sam31_checkpoint_path": str(SAM31_CKPT),
        "sam31_checkpoint_resolved": str(ckpt_resolved),
        "sam31_checkpoint_bytes": sam31_bytes,
        "sam31_checkpoint_sha256": sam31_sha,
        "sam31_license_disclosure": proto["frozen_assets_and_environments"]["sam31_license_disclosure"],
        "third_party_sam3_dir": str(SAM3_REPO),
        "third_party_sam3_commit": sam3_commit,
        "sam2_m3_train40_s73_ckpt": str(S36_M3_TRAIN40_S73_CKPT),
        "sam2_m3_train40_s73_sha256": sha(S36_M3_TRAIN40_S73_CKPT),
        "dancetrack_yolox_caches_gt_read_false": 100,
    }


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    RUN.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROTOCOL, RUN / "protocol_snapshot.yaml")

    proto = spec()
    begin_ts = now()
    write(RUN / "stage_a0.json", dict(status="RUNNING", begin=begin_ts, protocol_id=proto["protocol_id"]))

    hw = check_hardware_preflight()
    envs = check_frozen_envs()
    splits = split_sequences()
    assets = verify_assets(splits, proto)

    lock = freeze("stage_a0", choices={"gpu_allowlist": list(GPU), "gpu_forbidden": list(GPU_FORBIDDEN), "seeds": [13, 37, 73]})

    g = guard()
    unit_json = RUN / "stage_a0_unit_tests.json"
    tmp_npz = RUN / "stage_a0_smoke_dt0004_30f.npz"
    if not unit_json.exists():
        g.launch(
            next_guard_id("a0_unit_g1"),
            (1,),
            command("s39_unit_test", "--physical-gpu", "1", "--out-json", str(unit_json), "--tmp-npz", str(tmp_npz), mode="sam31"),
        )
    unit_res = read(unit_json)
    assert unit_res.get("passed") is True

    write(RUN / "runtime_lock.json", dict(
        at=now(),
        protocol_id=proto["protocol_id"],
        protocol_sha256=lock["protocol_sha256"],
        code_commit=lock["code_commit"],
        envs=envs,
        assets=assets,
        sam31_api_and_unit_tests=unit_res,
        hardware_boot_id=hw["boot_id"],
    ))
    write(RUN / "stage_a0.json", dict(
        status="PASS",
        begin=begin_ts,
        at=now(),
        sam31_checkpoint_sha256=assets["sam31_checkpoint_sha256"],
        third_party_sam3_commit=assets["third_party_sam3_commit"],
        sam31_obj_ptr_exposed=unit_res["sam31_obj_ptr_exposed"],
        sam31_obj_ptr_zero_padded=unit_res["sam31_obj_ptr_zero_padded"],
        passed=True,
    ))
    print("S39 STAGE A0 PASS:", json.dumps(assets, indent=2))


if __name__ == "__main__":
    main()
