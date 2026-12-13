#!/usr/bin/env python3
"""S36-rev2 Stage A0 preflight: GPU 0/5 exclusion, S36 v1 read-only cache lock & SHA-256 verification, & unit tests."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s36r2_common import (
    GPU,
    GPU_FORBIDDEN,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S34,
    S35_REV2,
    S35_REV2B,
    S35_V1,
    S36_V1,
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
    tracked_script_paths,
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
            raise RuntimeError(f"Forbidden GPU {bad} in S36-rev2 config")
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


def hash_reused_s36_v1_artifacts(splits: dict, anchors: dict) -> dict:
    a1 = read(S36_V1 / "stage_a1.json")
    for arm, expected in anchors.items():
        got = float(a1["combined"][arm]["HOTA"])
        if abs(got - float(expected)) > 1e-9:
            raise RuntimeError(f"S36 v1 anchor mismatch for {arm}: got {got}, expected {expected}")

    entries = {}
    def add(key: str, p: Path):
        if not p.exists():
            raise FileNotFoundError(f"Missing reused S36 v1 artifact: {p}")
        entries[key] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}

    for seq in sorted(splits["train40"]):
        add(f"cache_train40/{seq}", S36_V1 / f"cache/train40/{seq}.npz")
    for seq in sorted(splits["val25"]):
        add(f"cache_val25/{seq}", S36_V1 / f"cache/val25/{seq}.npz")
    add("m3_train32_pt", S36_V1 / "models/m3/m3_train32.pt")
    add("m3_train40_pt", S36_V1 / "models/m3/m3_train40.pt")
    add("m3_train32_json", S36_V1 / "models/m3/m3_train32.json")
    add("m3_train40_json", S36_V1 / "models/m3/m3_train40.json")
    add("m3_train32_curve", S36_V1 / "models/m3/m3_train32_curve.csv")
    add("m3_train40_curve", S36_V1 / "models/m3/m3_train40_curve.csv")
    add("s36_v1_stage_a1_json", S36_V1 / "stage_a1.json")
    for arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL", "A2_S0_M3_ONLINE"):
        for seq in sorted(splits["val25"]):
            add(f"val25_tracks/{arm}/{seq}", S36_V1 / f"stage_a1/tracks/{arm}/{seq}.txt")

    payload = dict(at=now(), count=len(entries), anchors_verified=anchors, files=entries)
    write(RUN / "reused_s36_v1_hashes.json", payload)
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

    # Verify historical S35 and S36 v1 artifacts intact
    assert read(S35_V1 / "stage_b.json")["best_arm"] == "S3_CA_BI_AMODAL"
    assert not read(S35_REV2 / "stage_a1.json")["passed"]
    assert read(S35_REV2B / "stage_b.json")["best_arm"] == "S1_M3_ONLINE"
    for rpath in (
        "reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/EXPERIMENT_AUDIT.md",
        "reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/EXPERIMENT_AUDIT.md",
        "reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/EXPERIMENT_AUDIT.md",
        "reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/EXPERIMENT_AUDIT.md",
    ):
        assert (ROOT / rpath).exists(), f"Missing historical audit: {rpath}"

    # Verify SAM 2.1 Large asset + split disjointness + S36 v1 read-only cache SHA-256 lock
    sam_cfg = proto["frozen_assets_and_environments"]["sam2_large_checkpoint"]
    sam_bytes = SAM2_LARGE_CKPT.stat().st_size
    sam_sha = sha(SAM2_LARGE_CKPT)
    assert sam_bytes == int(sam_cfg["expected_bytes"]) and sam_sha == sam_cfg["expected_sha256"]

    splits = split_sequences()
    assert len(splits["train40"]) == 40 and len(splits["val25"]) == 25 and len(splits["test35"]) == 35
    assert set(splits["train40"]).isdisjoint(set(splits["val25"]))
    assert set(splits["train40"]).isdisjoint(set(splits["test35"]))

    reused_lock = hash_reused_s36_v1_artifacts(splits, proto["predecessors"]["s36_v1_val25_verified_anchors"])

    # Verify zero heuristic DINOv2 / Meta-gated SAM3/DINOv3 usage in code lines
    for spath in tracked_script_paths():
        if spath.name in ("s36r2_preflight.py", "s36r2_report.py"):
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
        version=proto["version"],
        at=now(),
        code_commit=git_commit,
        protocol_sha256=sha(PROTOCOL),
        precision="bfloat16",
        sam2_checkpoint=dict(path=str(SAM2_LARGE_CKPT), config=SAM2_CFG, bytes=sam_bytes, sha256=sam_sha, license="Apache-2.0"),
        heuristic_dinov2_removed=True,
        reused_s36_v1_count=reused_lock["count"],
        reused_s36_v1_anchors=reused_lock["anchors_verified"],
        base_mot_env=mot_env,
        sam_env=dict(python=str(SAM), package_count=sam_env["package_count"]),
        scorer_env=str(SCORER),
        gpu_allowlist=list(GPU),
        gpu_forbidden=list(GPU_FORBIDDEN),
        s36_v1_history_intact=True,
        unit_tests=parity,
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(RUN / "stage_a0.json", dict(status="PASS", begin=begin_ts, end=now(), protocol_id=proto["protocol_id"], reused_files=reused_lock["count"], parity_passed=True))
    freeze("stage_a0", choices={"zero_dinov2": True, "reused_s36_v1": reused_lock["count"], "unit_tests": "PASS"})
    print(f"S36-REV2 STAGE A0 PASS: reused={reused_lock['count']} files, parity={parity['passed']}")


if __name__ == "__main__":
    main()
