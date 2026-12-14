#!/usr/bin/env python3
"""S38 Stage A0 preflight: GPU 0/5 exclusion, 3-env immutability, asset verification, and GPU 1 unit tests."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s38_common import (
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
    S36_M3_TRAIN32_CKPT,
    S36_REV2,
    S36_V1,
    S37,
    SAM,
    SAM2_LARGE_CKPT,
    SPORTS_ACQ,
    SPORTS_DET_H5,
    SPORTS_DET_T45,
    SPORTS_DET_V45,
    SPORTS_ROOT,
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

    return {
        "mot_det": dict(package_count=mot_cur["package_count"], matches_s34_baseline=True),
        "sam2": dict(package_count=sam_cur["package_count"], matches_s36_baseline=True),
        "dfine": dict(package_count=dfine_cur["package_count"], matches_s37_baseline=True),
    }


def check_hardware_preflight() -> dict:
    import s22_guard as g22
    import run_s16_stage_a as sa

    mapping = g22.hardware_mapping()
    for bad in GPU_FORBIDDEN:
        if bad in GPU or bad in UUID:
            raise RuntimeError(f"Forbidden GPU {bad} in S38 config")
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


def verify_reused_assets(splits: dict, proto: dict) -> dict:
    sam_cfg = proto["frozen_assets_and_environments"]["sam2_large_checkpoint"]
    assert SAM2_LARGE_CKPT.stat().st_size == int(sam_cfg["expected_bytes"])
    assert sha(SAM2_LARGE_CKPT) == sam_cfg["expected_sha256"]
    assert S36_M3_TRAIN32_CKPT.is_file()

    # DanceTrack YOLOX-X detection caches gt_read=False
    for s in splits["train40"]:
        assert read(S26 / "detector_features/train" / s / "summary.json").get("gt_read") is False
    for s in splits["val25"]:
        assert read(S26 / "detector_features/val" / s / "summary.json").get("gt_read") is False
    for s in splits["test35"]:
        assert read(S27 / "test_features" / s / "summary.json").get("gt_read") is False

    # SportsMOT D-FINE-X S37 caches gt_read=False
    for s in splits["sports_cal_holdout5"]:
        assert read(SPORTS_DET_H5 / s / "summary.json").get("gt_read") is False
    for s in splits["sports_train45"]:
        assert read(SPORTS_DET_T45 / s / "summary.json").get("gt_read") is False
    for s in splits["sports_val45"]:
        assert read(SPORTS_DET_V45 / s / "summary.json").get("gt_read") is False

    # S36-rev2 & S37 audits intact
    assert (ROOT / "reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/EXPERIMENT_AUDIT.md").exists()
    assert (ROOT / "reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/EXPERIMENT_AUDIT.md").exists()
    assert read(S37 / "stage_c2.json").get("passed") is True

    # SportsMOT GT check
    sp_acq = read(SPORTS_ACQ)
    for split_key, seqs in (("sports_train", splits["sports_train45"]), ("sports_val", splits["sports_val45"])):
        for seq in seqs:
            rec = sp_acq["sequences"][split_key][seq]
            p = Path(rec["path"])
            if sha(p / "gt/gt.txt") != rec["gt_sha256"]:
                raise RuntimeError(f"SportsMOT GT changed for {split_key}/{seq}")

    # Read-only check if SportsMOT test split exists locally (ZERO download)
    sp_test_dir = SPORTS_ROOT / "test"
    has_sp_test = sp_test_dir.is_dir() and any(sp_test_dir.iterdir())
    sp_test_status = "SPORTSMOT_TEST_LOCAL" if has_sp_test else "SPORTSMOT_TEST_NOT_LOCAL"

    return {
        "sam2_large_sha256": sha(SAM2_LARGE_CKPT),
        "s36_m3_train32_sha256": sha(S36_M3_TRAIN32_CKPT),
        "dancetrack_yolox_caches_gt_read_false": 100,
        "sportsmot_dfine_caches_gt_read_false": 95,
        "sportsmot_test_status": sp_test_status,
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
    assets = verify_reused_assets(splits, proto)

    lock = freeze("stage_a0", choices={"gpu_allowlist": list(GPU), "gpu_forbidden": list(GPU_FORBIDDEN), "seeds": [13, 37, 73]})

    g = guard()
    unit_json = RUN / "stage_a0_unit_tests.json"
    if not unit_json.exists():
        g.launch(
            next_guard_id("a0_unit_g1"),
            (1,),
            command("s38_unit_test", "--physical-gpu", "1", "--out-json", str(unit_json), mode="sam"),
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
        unit_tests=unit_res,
        hardware_boot_id=hw["boot_id"],
    ))
    write(RUN / "stage_a0.json", dict(
        status="PASS",
        begin=begin_ts,
        at=now(),
        sportsmot_test_status=assets["sportsmot_test_status"],
        passed=True,
    ))
    print("S38 STAGE A0 PASS:", json.dumps(assets, indent=2))


if __name__ == "__main__":
    main()
