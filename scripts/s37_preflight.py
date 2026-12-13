#!/usr/bin/env python3
"""S37 Stage A0 preflight: GPU 0/5 exclusion, env immutability, S36 v1 & SportsMOT verification, D-FINE smoke test."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s37_common import (
    DFINE,
    DFINE_WEIGHTS,
    GPU,
    GPU_FORBIDDEN,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S34,
    S36_REV2,
    S36_V1,
    SAM,
    SAM2_CFG,
    SAM2_LARGE_CKPT,
    SCORER,
    SPORTS_ACQ,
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
    tracked_script_paths,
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

    dfine_cur = pip_snapshot(DFINE)
    write(RUN / "dfine_environment.json", dfine_cur)
    return {
        "mot_det": dict(package_count=mot_cur["package_count"], matches_s34_baseline=True),
        "sam2": dict(package_count=sam_cur["package_count"], matches_s36_baseline=True),
        "dfine": dict(package_count=dfine_cur["package_count"]),
    }


def check_hardware_preflight() -> dict:
    import s22_guard as g22
    import run_s16_stage_a as sa

    mapping = g22.hardware_mapping()
    for bad in GPU_FORBIDDEN:
        if bad in GPU or bad in UUID:
            raise RuntimeError(f"Forbidden GPU {bad} in S37 config")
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
    # 1. Verify SAM 2.1 Large Apache-2.0 asset
    sam_cfg = proto["frozen_assets_and_environments"]["sam2_large_checkpoint"]
    sam_bytes = SAM2_LARGE_CKPT.stat().st_size
    sam_sha = sha(SAM2_LARGE_CKPT)
    assert sam_bytes == int(sam_cfg["expected_bytes"]) and sam_sha == sam_cfg["expected_sha256"]

    # 2. Verify all 147 reused S36 v1 files from S36-rev2 hash lock
    v1_lock = read(S36_REV2 / "reused_s36_v1_hashes.json")
    assert v1_lock["count"] == 147
    for k, rec in v1_lock["files"].items():
        p = Path(rec["path"])
        if not p.exists() or sha(p) != rec["sha256"]:
            raise RuntimeError(f"Reused S36 v1 file mutated or missing: {k}")
    assert (ROOT / "reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/EXPERIMENT_AUDIT.md").exists()

    # 3. Verify SportsMOT train45 & val45 directories and GT hashes against S24 acquisition
    sp_acq = read(SPORTS_ACQ)
    assert sp_acq["status"] == "AVAILABLE"
    for split_key, seqs in (("sports_train", splits["sports_train45"]), ("sports_val", splits["sports_val45"])):
        for seq in seqs:
            rec = sp_acq["sequences"][split_key][seq]
            p = Path(rec["path"])
            assert p.is_dir() and (p / "img1").is_dir() and (p / "gt/gt.txt").is_file()
            if sha(p / "gt/gt.txt") != rec["gt_sha256"]:
                raise RuntimeError(f"SportsMOT GT changed for {split_key}/{seq}")

    # 4. Lock local D-FINE-X weight files
    dfine_files = {}
    for p in sorted(DFINE_WEIGHTS.rglob("*")):
        if p.is_file():
            dfine_files[str(p.relative_to(DFINE_WEIGHTS))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    assert "model.safetensors" in dfine_files and "config.json" in dfine_files

    return {
        "sam2_checkpoint": dict(path=str(SAM2_LARGE_CKPT), bytes=sam_bytes, sha256=sam_sha),
        "s36_v1_reused_count": v1_lock["count"],
        "sportsmot_root": str(SPORTS_ROOT),
        "sportsmot_train45_verified": len(splits["sports_train45"]),
        "sportsmot_val45_verified": len(splits["sports_val45"]),
        "dfine_weights": dfine_files,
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
    assert len(splits["train40"]) == 40 and len(splits["val25"]) == 25 and len(splits["test35"]) == 35
    assert set(splits["train40"]).isdisjoint(set(splits["val25"]))
    assert set(splits["train40"]).isdisjoint(set(splits["test35"]))

    assets = verify_reused_assets(splits, proto)

    # Verify zero Meta-gated or heuristic DINOv2 usage across S37 scripts
    for spath in tracked_script_paths():
        if spath.name in ("s37_preflight.py", "s37_report.py"):
            continue
        for line in spath.read_text().splitlines():
            code_part = line.split("#", 1)[0].strip()
            if code_part.startswith(('"""', "'''")):
                continue
            low = code_part.lower()
            for bad in ("dino_ckpt", "dino_dir", "dino_repo", "dinov2_", "facebookresearch/dinov2", "sam3", "dinov3"):
                assert bad not in low, f"Forbidden token '{bad}' in {spath.name}: {code_part}"

    # GPU 1 D-FINE-X 1-image forward+backward finite-loss smoke test
    g = guard()
    smoke_json = RUN / "stage_a0_dfine_smoke.json"
    g.launch(
        next_guard_id("a0_dfine_smoke_g1"),
        (1,),
        command("s37_dfine_train", "--smoke-test", "--physical-gpu", "1", "--out-json", str(smoke_json), mode="dfine"),
    )
    smoke = read(smoke_json)
    assert smoke["passed"]

    # Re-verify mot-det and sam2 envs stayed immutable
    envs_after = check_frozen_envs()

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runtime_lock = dict(
        protocol_id=proto["protocol_id"],
        version=proto["version"],
        at=now(),
        code_commit=git_commit,
        protocol_sha256=sha(PROTOCOL),
        envs=envs_after,
        assets=assets,
        gpu_allowlist=list(GPU),
        gpu_forbidden=list(GPU_FORBIDDEN),
        dfine_smoke=smoke,
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(RUN / "stage_a0.json", dict(status="PASS", begin=begin_ts, end=now(), protocol_id=proto["protocol_id"], smoke_passed=True))
    freeze("stage_a0", choices={"envs_immutable": True, "dfine_smoke": "PASS"})
    print("S37 STAGE A0 PASS:", json.dumps({"envs": envs_after, "smoke_loss": smoke["smoke_loss"], "s36_v1_reused": assets["s36_v1_reused_count"]}, indent=2))


if __name__ == "__main__":
    main()
