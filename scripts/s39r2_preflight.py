#!/usr/bin/env python3
"""S39-rev2 Stage A0: GPU 0/5 exclusion, 4-env immutability, asset verification, & SAM 3.1 threshold inspection."""

import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from s39r2_common import (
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
    S39_V1,
    SAM,
    SAM31,
    SAM31_CKPT,
    SAM3_REPO,
    UUID,
    freeze,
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

    sam31_before = read(S39_V1 / "sam31_environment.json")
    sam31_cur = pip_snapshot(SAM31)
    write(RUN / "sam31_environment.json", sam31_cur)
    if sam31_cur["packages"] != sam31_before["packages"]:
        raise RuntimeError("Isolated sam31 environment mutated!")

    return {
        "mot_det": dict(package_count=mot_cur["package_count"], matches_s34_baseline=True),
        "sam2": dict(package_count=sam_cur["package_count"], matches_s36_baseline=True),
        "dfine": dict(package_count=dfine_cur["package_count"], matches_s37_baseline=True),
        "sam31": dict(package_count=sam31_cur["package_count"], matches_s39_v1_baseline=True),
    }


def check_hardware_preflight() -> dict:
    import s22_guard as g22
    import run_s16_stage_a as sa

    mapping = g22.hardware_mapping()
    for bad in GPU_FORBIDDEN:
        if bad in GPU or bad in UUID:
            raise RuntimeError(f"Forbidden GPU {bad} in S39-rev2 config")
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


def verify_assets_and_inspect_thresholds(splits: dict, proto: dict) -> dict:
    fa = proto["frozen_assets_and_environments"]
    ckpt_resolved = SAM31_CKPT.resolve()
    assert str(ckpt_resolved) == fa["sam31_checkpoint_resolved_expected"]
    assert ckpt_resolved.stat().st_size == int(fa["sam31_checkpoint_expected_bytes"])
    ckpt_sha = sha(ckpt_resolved)
    assert ckpt_sha == fa["sam31_checkpoint_expected_sha256"]

    sam3_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SAM3_REPO, text=True).strip()
    assert sam3_commit == fa["sam31_repo_expected_commit"]

    assert sha(S36_M3_TRAIN40_S73_CKPT) == fa["reused_readonly_assets"]["sam2_m3_train40_s73_sha256"]

    # Verify S39 v1 report SHA-256 ledger untouched
    s39_v1_rep = ROOT / "reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214"
    for ent in read(s39_v1_rep / "artifacts.json")["files"]:
        fp = Path(ent["path"]) if ent["location"] == "server" else (s39_v1_rep / ent["path"])
        assert fp.exists() and sha(fp) == ent["sha256"], f"S39 v1 artifact mutated: {fp}"

    for s in splits["train40"]:
        assert read(S26 / "detector_features/train" / s / "summary.json").get("gt_read") is False
    for s in splits["val25"]:
        assert read(S26 / "detector_features/val" / s / "summary.json").get("gt_read") is False
    for s in splits["test35"]:
        assert read(S27 / "test_features" / s / "summary.json").get("gt_read") is False

    # Static AST inspection of default_output_prob_thresh propagation in third_party/sam3 (CPU-safe)
    import ast
    track_py = (SAM3_REPO / "sam3/model/sam3_multiplex_tracking.py").read_text()
    base_py = (SAM3_REPO / "sam3/model/sam3_multiplex_base.py").read_text()
    track_tree = ast.parse(track_py)

    def _get_method_src(tree, src, cls_name, fn_name):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == fn_name:
                        return ast.get_source_segment(src, item) or ""
        return ""

    prop_inter = _get_method_src(track_tree, track_py, "Sam3MultiplexTrackingWithInteractivity", "propagate_in_video")
    prop_base = _get_method_src(track_tree, track_py, "Sam3MultiplexTracking", "propagate_in_video")
    body_base = prop_base.split("):", 1)[1] if "):" in prop_base else prop_base
    uses_out_thresh_in_prop = "output_prob_thresh" in body_base

    thresh_inspection = {
        "upstream_interactivity_propagate_accepts_output_prob_thresh": "output_prob_thresh" in prop_inter.split("):", 1)[0],
        "upstream_interactivity_forwards_to_super": "output_prob_thresh" in (prop_inter.split("super().propagate_in_video(", 1)[1].split(")", 1)[0] if "super().propagate_in_video(" in prop_inter else ""),
        "upstream_tracking_base_uses_output_prob_thresh_in_body": uses_out_thresh_in_prop,
        "effective_detector_thresh_attr": "predictor.model.score_threshold_detection (upstream builder default 0.4)",
        "effective_birth_thresh_attr": "predictor.model.new_det_thresh (upstream builder default 0.65)",
        "s39r2_synchronization_policy": "For each scanned prob_thresh in {0.50, 0.60, 0.70}: set default_output_prob_thresh=th AND synchronize predictor.model.score_threshold_detection=th and predictor.model.new_det_thresh=max(0.65, th).",
        "run_backbone_and_detection_uses_score_threshold_detection": "self.score_threshold_detection" in base_py,
    }

    return {
        "sam31_checkpoint_path": str(SAM31_CKPT),
        "sam31_checkpoint_resolved": str(ckpt_resolved),
        "sam31_checkpoint_bytes": ckpt_resolved.stat().st_size,
        "sam31_checkpoint_sha256": ckpt_sha,
        "third_party_sam3_commit": sam3_commit,
        "sam2_m3_train40_s73_sha256": sha(S36_M3_TRAIN40_S73_CKPT),
        "s39_v1_artifacts_verified": len(read(s39_v1_rep / "artifacts.json")["files"]),
        "dancetrack_yolox_caches_gt_read_false": 100,
        "threshold_propagation_inspection": thresh_inspection,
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
    assets = verify_assets_and_inspect_thresholds(splits, proto)

    # Pure CPU ST-IDC 2-cycle guard verification
    from s39r2_st_idc import Tracklet, link_tracklets_bounded
    import numpy as np

    tr1 = Tracklet(tid=1, frames=np.array([10, 11], dtype=np.int32), boxes=np.array([[100, 100, 160, 260], [101, 100, 161, 260]], dtype=np.float32), scores=np.array([0.9, 0.9], dtype=np.float32), nu=np.array([0.9, 0.9], dtype=np.float32), ell=np.array([3.0, 3.0], dtype=np.float32), miou=np.array([0.05, 0.05], dtype=np.float32), obj_ptrs=np.zeros((2, 256), dtype=np.float32), img_wh=(1280, 720))
    tr2 = Tracklet(tid=2, frames=np.array([10, 11], dtype=np.int32), boxes=np.array([[102, 100, 162, 260], [103, 100, 163, 260]], dtype=np.float32), scores=np.array([0.85, 0.85], dtype=np.float32), nu=np.array([0.9, 0.9], dtype=np.float32), ell=np.array([3.0, 3.0], dtype=np.float32), miou=np.array([0.05, 0.05], dtype=np.float32), obj_ptrs=np.zeros((2, 256), dtype=np.float32), img_wh=(1280, 720))
    rows, st_diag = link_tracklets_bounded([tr1, tr2], mode="kinematic", threshold=0.05)
    assert len(rows) > 0 and st_diag["max_lookahead_verified"] <= 60

    lock = freeze("stage_a0", choices={"gpu_allowlist": list(GPU), "gpu_forbidden": list(GPU_FORBIDDEN), "seeds": [13, 37, 73]})

    write(RUN / "runtime_lock.json", dict(
        at=now(),
        protocol_id=proto["protocol_id"],
        protocol_sha256=lock["protocol_sha256"],
        code_commit=lock["code_commit"],
        envs=envs,
        assets=assets,
        runtime_config=proto["sam31_runtime_config"],
        st_idc_2cycle_cpu_test={"rows": len(rows), **st_diag},
        hardware_boot_id=hw["boot_id"],
    ))
    write(RUN / "stage_a0.json", dict(
        status="PASS",
        begin=begin_ts,
        at=now(),
        sam31_checkpoint_sha256=assets["sam31_checkpoint_sha256"],
        third_party_sam3_commit=assets["third_party_sam3_commit"],
        threshold_inspection=assets["threshold_propagation_inspection"],
        passed=True,
    ))
    print("S39-REV2 STAGE A0 PASS:", json.dumps(assets["threshold_propagation_inspection"], indent=2))


if __name__ == "__main__":
    main()
