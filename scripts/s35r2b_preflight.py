#!/usr/bin/env python3
"""S35-rev2b Stage A0 preflight + GPU 1 t_pos parity & M2 closed-bijection unit tests."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s35r2b_common import (
    CAL6_SEQS,
    DINO_CKPT,
    GPU,
    GPU_FORBIDDEN,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S34,
    S35_REV2,
    S35_V1,
    S35_V1_M3_TRAIN32_CKPT,
    SAM,
    SAM2_CFG,
    SAM2_LARGE_CKPT,
    SCORER,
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


def pip_snapshot(python_exe):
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


def check_base_mot_env():
    before = read(S34 / "base_mot_environment_before.json")
    cur = pip_snapshot(MOT)
    write(RUN / "base_mot_environment.json", cur)
    if cur["packages"] != before["packages"]:
        raise RuntimeError("Base mot-det environment mutated!")
    return dict(package_count=cur["package_count"], matches_s34_baseline=True)


def check_hardware_preflight():
    import s22_guard as g22
    import run_s16_stage_a as sa

    mapping = g22.hardware_mapping()
    for bad in GPU_FORBIDDEN:
        if bad in GPU or bad in UUID:
            raise RuntimeError(f"Forbidden GPU {bad} in S35-rev2b config")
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


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    RUN.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROTOCOL, RUN / "protocol_snapshot.yaml")

    proto = spec()
    begin_ts = now()
    write(RUN / "stage_a0.json", dict(status="RUNNING", begin=begin_ts, protocol_id=proto["protocol_id"]))

    hw = check_hardware_preflight()
    mot_env = check_base_mot_env()
    sam_env = pip_snapshot(SAM)
    write(RUN / "sam2_environment.json", sam_env)

    # Check S35 v1 AND S35-rev2 immutability + frozen v1 motion_train32 M3 ckpt
    s35_v1_sb = read(S35_V1 / "stage_b.json")
    assert s35_v1_sb["best_arm"] == "S3_CA_BI_AMODAL" and not s35_v1_sb["passed"]
    assert (ROOT / "reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/EXPERIMENT_AUDIT.md").exists()
    s35_r2_a1 = read(S35_REV2 / "stage_a1.json")
    assert not s35_r2_a1["passed"]
    assert (ROOT / "reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/EXPERIMENT_AUDIT.md").exists()
    assert S35_V1_M3_TRAIN32_CKPT.exists(), f"Missing frozen M3 smoke ckpt: {S35_V1_M3_TRAIN32_CKPT}"
    m3_smoke_sha = sha(S35_V1_M3_TRAIN32_CKPT)

    # Check SAM 2.1 Large & DINOv2 assets
    sam_cfg = proto["frozen_assets_and_environments"]["sam2_large_checkpoint"]
    sam_bytes = SAM2_LARGE_CKPT.stat().st_size
    sam_sha = sha(SAM2_LARGE_CKPT)
    assert sam_bytes == int(sam_cfg["expected_bytes"]) and sam_sha == sam_cfg["expected_sha256"]
    dino_bytes = DINO_CKPT.stat().st_size
    assert dino_bytes == int(proto["frozen_assets_and_environments"]["dinov2_checkpoint"]["expected_bytes"])
    dino_sha = sha(DINO_CKPT)

    seqs_dict = split_sequences()
    assert not (set(CAL6_SEQS) & set(seqs_dict["motion_dev8"]))
    assert not (set(CAL6_SEQS) & set(seqs_dict["val25"]))
    assert not (set(CAL6_SEQS) & set(seqs_dict["test35"]))

    # Run parity + bijection tests on GPU 1 via guard
    g = guard()
    parity_json = RUN / "stage_a0_parity.json"
    g.launch(
        next_guard_id("a0_parity_bijection_g1"),
        (1,),
        command("s35r2b_parity_test", "--physical-gpu", "1", "--out-json", str(parity_json), mode="sam"),
    )
    parity = read(parity_json)
    assert parity["passed"], f"Stage A0 parity/bijection test failed: {parity}"

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runtime_lock = dict(
        protocol_id=proto["protocol_id"],
        at=now(),
        code_commit=git_commit,
        protocol_sha256=sha(PROTOCOL),
        precision="bfloat16",
        sam2_checkpoint=dict(path=str(SAM2_LARGE_CKPT), config=SAM2_CFG, bytes=sam_bytes, sha256=sam_sha, license="Apache-2.0"),
        dinov2=dict(choice="dinov2_vitb14_reg", path=str(DINO_CKPT), bytes=dino_bytes, sha256=dino_sha, license="Apache-2.0"),
        s35_v1_m3_smoke_ckpt=dict(path=str(S35_V1_M3_TRAIN32_CKPT), sha256=m3_smoke_sha, trained_only_on="motion_train32"),
        base_mot_env=mot_env,
        sam_env=dict(python=str(SAM), package_count=sam_env["package_count"]),
        scorer_env=str(SCORER),
        gpu_allowlist=list(GPU),
        gpu_forbidden=list(GPU_FORBIDDEN),
        cal6_zero_overlap=CAL6_SEQS,
        s35_v1_and_rev2_intact_verified=True,
        parity_unit_test=parity,
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(RUN / "stage_a0.json", dict(status="PASS", begin=begin_ts, end=now(), protocol_id=proto["protocol_id"], parity_passed=True))
    freeze("stage_a0", choices={"cal6": CAL6_SEQS, "parity_t1_100_and_bijection": "PASS"})
    print("STAGE A0 + BIJECTION PASS:", json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
