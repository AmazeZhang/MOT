#!/usr/bin/env python3
"""S36 Stage A0 preflight: GPU 0/5 exclusion, asset/history checks, zero heuristic DINOv2 audit, & unit tests."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s36_common import (
    GPU,
    GPU_FORBIDDEN,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S26,
    S27,
    S34,
    S35_REV2,
    S35_REV2B,
    S35_V1,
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
            raise RuntimeError(f"Forbidden GPU {bad} in S36 config")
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

    # Verify S35 v1, S35-rev2, S35-rev2b reports/artifacts intact
    assert read(S35_V1 / "stage_b.json")["best_arm"] == "S3_CA_BI_AMODAL"
    assert not read(S35_REV2 / "stage_a1.json")["passed"]
    assert read(S35_REV2B / "stage_b.json")["best_arm"] == "S1_M3_ONLINE"
    for rpath in (
        "reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/EXPERIMENT_AUDIT.md",
        "reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/EXPERIMENT_AUDIT.md",
        "reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/EXPERIMENT_AUDIT.md",
    ):
        assert (ROOT / rpath).exists(), f"Missing historical audit: {rpath}"

    # Verify SAM 2.1 Large asset + S26/S27 caches & split disjointness
    sam_cfg = proto["frozen_assets_and_environments"]["sam2_large_checkpoint"]
    sam_bytes = SAM2_LARGE_CKPT.stat().st_size
    sam_sha = sha(SAM2_LARGE_CKPT)
    assert sam_bytes == int(sam_cfg["expected_bytes"]) and sam_sha == sam_cfg["expected_sha256"]

    splits = split_sequences()
    assert len(splits["train40"]) == 40 and len(splits["val25"]) == 25 and len(splits["test35"]) == 35
    assert set(splits["train40"]).isdisjoint(set(splits["val25"]))
    assert set(splits["train40"]).isdisjoint(set(splits["test35"]))

    # Verify zero heuristic DINOv2 / Meta-gated SAM3/DINOv3 usage in code lines across s36_* modules
    for spath in sorted((ROOT / "scripts").glob("s36_*.py")):
        if spath.name in ("s36_preflight.py", "s36_report.py"):
            continue
        for line in spath.read_text().splitlines():
            code_part = line.split("#", 1)[0].strip()
            if code_part.startswith(('"""', "'''")):
                continue
            low = code_part.lower()
            for bad in ("dino_ckpt", "dino_dir", "dino_repo", "dinov2_", "facebookresearch/dinov2", "sam3", "dinov3"):
                assert bad not in low, f"Forbidden asset/model token '{bad}' in {spath.name}: {code_part}"

    # Run GPU 1 unit tests (S0 parity + ST-IDC causal truncation invariance & param budget)
    g = guard()
    parity_json = RUN / "stage_a0_parity.json"
    g.launch(
        next_guard_id("a0_unit_tests_g1"),
        (1,),
        command("s36_parity_test", "--physical-gpu", "1", "--out-json", str(parity_json), mode="sam"),
    )
    parity = read(parity_json)
    assert parity["passed"], f"Stage A0 unit tests failed: {parity}"

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runtime_lock = dict(
        protocol_id=proto["protocol_id"],
        at=now(),
        code_commit=git_commit,
        protocol_sha256=sha(PROTOCOL),
        precision="bfloat16",
        sam2_checkpoint=dict(path=str(SAM2_LARGE_CKPT), config=SAM2_CFG, bytes=sam_bytes, sha256=sam_sha, license="Apache-2.0"),
        heuristic_dinov2_removed=True,
        base_mot_env=mot_env,
        sam_env=dict(python=str(SAM), package_count=sam_env["package_count"]),
        scorer_env=str(SCORER),
        gpu_allowlist=list(GPU),
        gpu_forbidden=list(GPU_FORBIDDEN),
        s35_history_intact=True,
        unit_tests=parity,
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(RUN / "stage_a0.json", dict(status="PASS", begin=begin_ts, end=now(), protocol_id=proto["protocol_id"], parity_passed=True))
    freeze("stage_a0", choices={"zero_dinov2": True, "unit_tests": "PASS"})
    print("STAGE A0 PASS:", json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
