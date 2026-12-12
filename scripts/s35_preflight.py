#!/usr/bin/env python3
"""S35 Stage A0 preflight: GPU 0/5 exclusion, base mot-det check, frozen asset & cache locks, local DINOv2 staging."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from s35_common import (
    DANCE_ROOT,
    DATA,
    DINO_CKPT,
    DINO_DIR,
    DINO_REPO,
    EXPECTED_S26_DETECTOR_SHA256,
    GPU,
    GPU_FORBIDDEN,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S26,
    S27,
    S34,
    SAM,
    SAM2_CFG,
    SAM2_LARGE_CKPT,
    SCORER,
    UUID,
    freeze,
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
        diff = {
            k: (before["packages"].get(k), cur["packages"].get(k))
            for k in set(before["packages"]) | set(cur["packages"])
            if before["packages"].get(k) != cur["packages"].get(k)
        }
        raise RuntimeError(f"Base mot-det environment mutated vs S34 snapshot: {diff}")
    return dict(package_count=cur["package_count"], matches_s34_baseline=True)


def check_hardware_preflight():
    import s22_guard as g22
    import run_s16_stage_a as sa

    mapping = g22.hardware_mapping()
    for bad in GPU_FORBIDDEN:
        if bad in GPU or bad in UUID:
            raise RuntimeError(f"Forbidden GPU {bad} in S35 config")
    hw_states = {}
    for p in GPU:
        if p not in mapping:
            raise RuntimeError(f"Allowed physical GPU {p} missing from hardware_mapping()")
        if mapping[p][0] != UUID[p]:
            raise RuntimeError(f"GPU {p} UUID mismatch: {mapping[p][0]} != {UUID[p]}")
        st = g22.target_state(p)
        if st.get("compute_apps") or st.get("memory_used_mib", 0) > 256 or st.get("utilization_percent", 0) != 0:
            raise RuntimeError(f"Allowed GPU {p} not idle: {st}")
        hw_states[str(p)] = st
    cap = shutil.disk_usage(DATA)
    if cap.free < 50 * (1024 ** 3):
        raise RuntimeError(f"Insufficient free space on data disk: {cap.free}")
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
        free_bytes=cap.free,
        kernel_gpu_errors=errs,
    )
    write(RUN / "hardware_preflight.json", payload)
    return payload


def stage_and_verify_dinov2():
    DINO_DIR.mkdir(parents=True, exist_ok=True)
    src_repo = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
    src_ckpt = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
    if not DINO_REPO.exists():
        if not src_repo.exists():
            raise FileNotFoundError(f"DINOv2 hub repo missing at {src_repo}")
        shutil.copytree(src_repo, DINO_REPO, symlinks=True)
    if not DINO_CKPT.exists():
        if not src_ckpt.exists():
            raise FileNotFoundError(f"DINOv2 checkpoint missing at {src_ckpt}")
        shutil.copyfile(src_ckpt, DINO_CKPT)

    # Check license and zero gated weights
    for p in DINO_DIR.rglob("*"):
        low = p.name.lower()
        if "sam3" in low or "dinov3" in low:
            raise RuntimeError(f"Forbidden Meta-gated asset detected: {p}")

    # Load offline on CPU to verify structural integrity & parameter count
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    model = torch.hub.load(str(DINO_REPO), "dinov2_vitb14_reg", source="local", pretrained=False)
    sd = torch.load(str(DINO_CKPT), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    del model, sd
    return dict(
        resolved_choice="dinov2_vitb14_reg",
        license="Apache-2.0",
        repo_path=str(DINO_REPO),
        ckpt_path=str(DINO_CKPT),
        ckpt_bytes=DINO_CKPT.stat().st_size,
        ckpt_sha256=sha(DINO_CKPT),
        param_count=n_params,
        offline_local_load_verified=True,
    )


def verify_split_caches(seqs_dict):
    checks = {}
    specs = [
        ("train40", seqs_dict["train40"], S26 / "detector_features/train", DANCE_ROOT / "train", False),
        ("val25", seqs_dict["val25"], S26 / "detector_features/val", DANCE_ROOT / "val", False),
        ("test35", seqs_dict["test35"], S27 / "test_features", DANCE_ROOT / "test", True),
    ]
    for scope_name, seqs, feat_root, img_root, check_det_sha in specs:
        total_frames = 0
        total_boxes = 0
        sample_hashes = {}
        for seq in seqs:
            seq_dir = feat_root / seq
            summary_path = seq_dir / "summary.json"
            boxes_path = seq_dir / "boxes.bin"
            index_path = seq_dir / "index.npz"
            if not (summary_path.exists() and boxes_path.exists() and index_path.exists()):
                raise FileNotFoundError(f"Missing cache artifact for {scope_name}/{seq}")
            s = read(summary_path)
            if s.get("gt_read") is not False:
                raise RuntimeError(f"Cache {scope_name}/{seq} has gt_read != False: {s.get('gt_read')}")
            if check_det_sha and s.get("detector_sha256") != EXPECTED_S26_DETECTOR_SHA256:
                raise RuntimeError(f"Cache {scope_name}/{seq} detector_sha256 mismatch: {s.get('detector_sha256')}")
            img_dir = img_root / seq / "img1"
            n_imgs = len(list(img_dir.glob("*.jpg")))
            if n_imgs != int(s["frames"]):
                raise RuntimeError(f"Frame count mismatch for {scope_name}/{seq}: imgs={n_imgs}, cache={s['frames']}")
            total_frames += int(s["frames"])
            total_boxes += int(s["boxes"])
            if seq == seqs[0]:
                sample_hashes[seq] = dict(boxes_sha256=sha(boxes_path), index_sha256=sha(index_path), frames=int(s["frames"]))
        checks[scope_name] = dict(
            sequence_count=len(seqs),
            total_frames=total_frames,
            total_boxes=total_boxes,
            gt_read=False,
            detector_sha256_locked=(EXPECTED_S26_DETECTOR_SHA256 if check_det_sha else "S26_native"),
            sample=sample_hashes,
        )

    # Disjointness assertions
    t40 = set(seqs_dict["train40"])
    m32 = set(seqs_dict["motion_train32"])
    d8 = set(seqs_dict["motion_dev8"])
    v25 = set(seqs_dict["val25"])
    te35 = set(seqs_dict["test35"])
    assert len(t40) == 40 and len(m32) == 32 and len(d8) == 8 and len(v25) == 25 and len(te35) == 35
    assert m32 | d8 == t40 and not (m32 & d8)
    assert not (t40 & v25) and not (t40 & te35) and not (v25 & te35)
    checks["split_disjointness_verified"] = True
    checks["calibration5"] = seqs_dict["calibration5"]
    return checks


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

    # Verify SAM 2.1 Large weight & SHA-256
    sam_cfg = proto["frozen_assets_and_environments"]["sam2_large_checkpoint"]
    if not SAM2_LARGE_CKPT.exists():
        raise FileNotFoundError(SAM2_LARGE_CKPT)
    sam_bytes = SAM2_LARGE_CKPT.stat().st_size
    sam_sha = sha(SAM2_LARGE_CKPT)
    if sam_bytes != int(sam_cfg["expected_bytes"]) or sam_sha != sam_cfg["expected_sha256"]:
        raise RuntimeError(f"SAM2 weight mismatch: bytes={sam_bytes}, sha={sam_sha}")

    dino_info = stage_and_verify_dinov2()
    seqs_dict = split_sequences()
    cache_info = verify_split_caches(seqs_dict)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runtime_lock = dict(
        protocol_id=proto["protocol_id"],
        at=now(),
        code_commit=git_commit,
        protocol_sha256=sha(PROTOCOL),
        precision="bfloat16",
        sam2_checkpoint=dict(
            path=str(SAM2_LARGE_CKPT),
            config=SAM2_CFG,
            bytes=sam_bytes,
            sha256=sam_sha,
            license="Apache-2.0",
        ),
        dinov2=dino_info,
        base_mot_env=mot_env,
        sam_env=dict(python=str(SAM), package_count=sam_env["package_count"]),
        scorer_env=str(SCORER),
        gpu_allowlist=list(GPU),
        gpu_forbidden=list(GPU_FORBIDDEN),
        splits_and_caches=cache_info,
        calibration_grid="train40[::8] discrete grid (to be locked in Stage B)",
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(RUN / "stage_a0.json", dict(status="PASS", begin=begin_ts, end=now(), protocol_id=proto["protocol_id"]))
    freeze("stage_a0", choices={"dinov2": dino_info["resolved_choice"], "precision": "bfloat16"})
    print("Stage A0 PREFLIGHT PASS:", json.dumps(cache_info, indent=2))


if __name__ == "__main__":
    main()
