#!/usr/bin/env python3
"""S34 Stage A preflight: GPU 0/5 exclusion, base mot-det snapshot, asset SHA-256 lock, and ablation init parity."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import torch

from s34_common import (
    BACKUP_DIR,
    BYTETRACK_ABLATION,
    DATA,
    FDTA_DANCE_CKPT,
    FDTA_PY,
    FDTA_REPO,
    FDTA_SPORTS_CKPT,
    FIGURES,
    GPU,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S21,
    S26,
    S27,
    S27_SUB,
    S28,
    S30,
    S31,
    S32,
    S33,
    SAM,
    SAM2_LARGE_CKPT,
    SAM2_SMALL_CKPT,
    SCORER,
    UUID,
    freeze,
    now,
    read,
    sha,
    spec,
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
    import json
    pkgs = json.loads(raw)
    return dict(at=now(), python=str(python_exe), package_count=len(pkgs), packages=pkgs)


def verify_ablation_models():
    """Verify exact 356,482 param count and bitwise shared init parity with S27 B2_PAFPN_RT on seed 73."""
    import s26_detector as det_code
    import s26_trackers as native
    from s34_ablation_model import ABLATION_ARMS, build_ablation_model

    det_code.SEED = 73
    native.SEED = 73
    det_code.seeds()
    ref_b2 = native.build_pair_model(native.B2_PAFPN)
    ref_sd = ref_b2.state_dict()
    ref_params = sum(p.numel() for p in ref_b2.parameters() if p.requires_grad)

    det_code.seeds()
    ref_b1 = native.build_pair_model(native.B1_PAFPN)
    b1_params = sum(p.numel() for p in ref_b1.parameters() if p.requires_grad)

    results = dict(B1_PAFPN_RT_params=b1_params, B2_PAFPN_RT_params=ref_params, arms={})
    for arm in ABLATION_ARMS:
        det_code.seeds()
        m = build_ablation_model(arm)
        p_count = sum(p.numel() for p in m.parameters() if p.requires_grad)
        if p_count != ref_params:
            raise RuntimeError(f"Ablation param mismatch for {arm}: {p_count} != {ref_params}")
        sd = m.state_dict()
        if set(sd) != set(ref_sd) or not all(torch.equal(sd[k], ref_sd[k]) for k in ref_sd):
            raise RuntimeError(f"Shared init diverges from B2_PAFPN_RT seed 73 for {arm}")
        results["arms"][arm] = dict(
            params=p_count,
            spatial_mask=m.spatial_mask,
            quality_memory=m.quality_memory,
            neighbors=m.neighbors,
            learn_visibility=m.learn_visibility,
            init_bitwise_equal_to_s27_b2_s73=True,
        )
    return results


def run_preflight():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise RuntimeError("Preflight controller requires CPU-only environment (CUDA_VISIBLE_DEVICES='')")
    if (RUN / "preflight.json").exists():
        raise RuntimeError(f"Immutable S34 run directory already initialized: {RUN}")
    RUN.mkdir(parents=True, exist_ok=True)
    write(RUN / "stage_a0.json", dict(begin=now(), status="RUNNING", protocol_sha256=sha(PROTOCOL)))
    shutil.copyfile(PROTOCOL, RUN / "protocol_snapshot.yaml")

    # 1) Base mot-det package snapshot & equality check vs S31 historical 310-package snapshot.
    mot_before = pip_snapshot(MOT)
    write(RUN / "base_mot_environment_before.json", mot_before)
    s31_env = read(S31 / "base_mot_environment_before.json")
    if mot_before["packages"] != s31_env["packages"]:
        raise RuntimeError("Base MOT Python environment differs from S31 preflight!")

    # 2) Hardware UUID & idle check excluding GPUs 0 and 5.
    from s22_guard import BOOT_ID, hardware_mapping, target_state

    mapping = hardware_mapping()
    hw_states = {}
    for card in GPU:
        if mapping[card][0] != UUID[card]:
            raise RuntimeError(f"GPU {card} UUID mismatch: {mapping[card][0]} != {UUID[card]}")
        st = target_state(card)
        if st["compute_apps"] or st["memory_used_mib"] > 256 or st["utilization_percent"] != 0:
            raise RuntimeError(f"Allowed GPU {card} not idle: {st}")
        hw_states[card] = st
    cap = shutil.disk_usage(DATA)
    if cap.free < 50 * (1024 ** 3):
        raise RuntimeError(f"Insufficient free space on data disk: {cap.free}")

    nvidia_lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    observed = {}
    for line in nvidia_lines:
        idx_s, pci, uid = [x.strip() for x in line.split(",")]
        observed[int(idx_s)] = dict(pci=pci, uuid=uid)
    for card in GPU:
        if observed[card]["uuid"] != UUID[card]:
            raise RuntimeError(f"nvidia-smi UUID mismatch on GPU {card}")

    write(
        RUN / "hardware_preflight.json",
        dict(
            at=now(),
            boot_id=BOOT_ID.read_text().strip(),
            allowed=list(GPU),
            forbidden=[0, 5],
            states=hw_states,
            observed_all=observed,
            free_bytes=cap.free,
        ),
    )

    # 3) Verify reused weights, caches, and submissions (read-only).
    det_checks = {}
    s26_det_final = read(S26 / "detector_training/s26_stage_b_v1/final.json")
    s26_det_ckpt = Path(s26_det_final["checkpoint"])
    if sha(s26_det_ckpt) != s26_det_final["sha256"]:
        raise RuntimeError("S26 train40 YOLOX-X final.pth SHA mismatch")
    det_checks["s26_train40_yolox_x"] = dict(path=str(s26_det_ckpt), bytes=s26_det_ckpt.stat().st_size, sha256=s26_det_final["sha256"])

    bt_sha = sha(BYTETRACK_ABLATION)
    if bt_sha != "26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a":
        raise RuntimeError(f"bytetrack_ablation.pth.tar SHA mismatch: {bt_sha}")
    det_checks["bytetrack_ablation"] = dict(path=str(BYTETRACK_ABLATION), bytes=BYTETRACK_ABLATION.stat().st_size, sha256=bt_sha)

    s21_det = read(S30 / "preflight.json")["detector_s21"]
    if sha(s21_det["path"]) != s21_det["sha256"]:
        raise RuntimeError("S21 YOLOX-X detector SHA mismatch")
    det_checks["s21_yolox_x_sportsmot"] = dict(path=s21_det["path"], bytes=Path(s21_det["path"]).stat().st_size, sha256=s21_det["sha256"])

    s26_inv = read(S26 / "input_inventory.json")
    proj_path = Path(s26_inv["pafpn_proj"]["path"])
    if sha(proj_path) != s26_inv["pafpn_proj"]["sha256"]:
        raise RuntimeError("S26 pafpn_proj.pt SHA mismatch")
    det_checks["s26_pafpn_proj"] = dict(path=str(proj_path), bytes=proj_path.stat().st_size, sha256=s26_inv["pafpn_proj"]["sha256"])

    # Verify S26 DanceTrack train40/val25 feature cache headers and counts.
    cache_counts = {}
    for split in ("train", "val"):
        seqs = sorted(s26_inv["sequences"][split])
        for seq in seqs:
            fdir = S26 / "detector_features" / split / seq
            fsum = read(fdir / "summary.json")
            if fsum["gt_read"] or fsum["frames"] != s26_inv["sequences"][split][seq]["frames"]:
                raise RuntimeError(f"S26 cache mismatch on {split}/{seq}")
        cache_counts[split] = len(seqs)

    # Verify all 18+ core 356K associator weights across DanceTrack, SportsMOT, MOT17 + S30 Dance SAM2.
    assoc_weights = {}
    # DanceTrack s13 (S26) and s37/s73 (S27)
    for arm in ("B1_PAFPN_RT", "B2_PAFPN_RT"):
        s26_fit = read(S26 / "pair_fit" / arm / "summary.json")
        if sha(s26_fit["checkpoint"]) != s26_fit["checkpoint_sha256"]:
            raise RuntimeError(f"S26 {arm} s13 ckpt SHA mismatch")
        assoc_weights[f"dance_{arm}_s13"] = dict(path=s26_fit["checkpoint"], sha256=s26_fit["checkpoint_sha256"], bytes=Path(s26_fit["checkpoint"]).stat().st_size)
        for seed in (37, 73):
            s27_fit = read(S27 / f"conditions/seed{seed}/pair_fit/{arm}/summary.json")
            if sha(s27_fit["checkpoint"]) != s27_fit["checkpoint_sha256"]:
                raise RuntimeError(f"S27 {arm} s{seed} ckpt SHA mismatch")
            assoc_weights[f"dance_{arm}_s{seed}"] = dict(path=s27_fit["checkpoint"], sha256=s27_fit["checkpoint_sha256"], bytes=Path(s27_fit["checkpoint"]).stat().st_size)

    # Dance SAM2 s73 (for heatmap fig)
    s30_dance_sam2 = read(S30 / "students/dance/SAM2/seed73/pair_fit/B2_PAFPN_RT/summary.json")
    if sha(s30_dance_sam2["checkpoint"]) != s30_dance_sam2["checkpoint_sha256"]:
        raise RuntimeError("S30 dance SAM2 s73 ckpt SHA mismatch")
    assoc_weights["dance_SAM2_DISTILL_s73"] = dict(path=s30_dance_sam2["checkpoint"], sha256=s30_dance_sam2["checkpoint_sha256"], bytes=Path(s30_dance_sam2["checkpoint"]).stat().st_size)

    # SportsMOT S30 v2 (B1, Y2, SAM2 x seeds 13, 37, 73)
    for target in ("B1", "Y2", "SAM2"):
        for seed in (13, 37, 73):
            fit = read(S30 / f"students/sports/{target}/seed{seed}/pair_fit" / ("B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT") / "summary.json")
            if sha(fit["checkpoint"]) != fit["checkpoint_sha256"]:
                raise RuntimeError(f"S30 sports {target} s{seed} ckpt SHA mismatch")
            assoc_weights[f"sports_{target}_s{seed}"] = dict(path=fit["checkpoint"], sha256=fit["checkpoint_sha256"], bytes=Path(fit["checkpoint"]).stat().st_size)

    # MOT17 S32 Part 1 indomain (B1, Y2 x seeds 13, 37, 73)
    for target in ("B1", "Y2"):
        for seed in (13, 37, 73):
            fit = read(S32 / f"mot17_heads/indomain/{target}/seed{seed}/fit/pair_fit" / ("B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT") / "summary.json")
            if sha(fit["checkpoint"]) != fit["checkpoint_sha256"]:
                raise RuntimeError(f"S32 mot17 indomain {target} s{seed} ckpt SHA mismatch")
            assoc_weights[f"mot17_indomain_{target}_s{seed}"] = dict(path=fit["checkpoint"], sha256=fit["checkpoint_sha256"], bytes=Path(fit["checkpoint"]).stat().st_size)

    # S27 test35 ZIPs vs SHA256SUMS.txt
    sums_lines = [l.strip().split() for l in (S27_SUB / "SHA256SUMS.txt").read_text().splitlines() if l.strip()]
    zip_checks = {}
    for expected_sha, fname in sums_lines:
        zp = S27_SUB / fname
        actual_sha = sha(zp)
        if actual_sha != expected_sha:
            raise RuntimeError(f"S27 test35 ZIP SHA mismatch: {fname}")
        zip_checks[fname] = dict(path=str(zp), bytes=zp.stat().st_size, sha256=actual_sha)
    if len(zip_checks) != 7:
        raise RuntimeError(f"Expected 7 S27 test35 ZIPs, got {len(zip_checks)}")

    # Auxiliary upstream weights (SAM 2.1 + FDTA)
    aux_weights = {}
    for label, p, exp_sha in (
        ("sam2.1_hiera_large.pt", SAM2_LARGE_CKPT, "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"),
        ("sam2.1_hiera_small.pt", SAM2_SMALL_CKPT, None),
        ("FDTA_DanceTrack.pth", FDTA_DANCE_CKPT, "8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9"),
        ("FDTA_SportsMOT.pth", FDTA_SPORTS_CKPT, "fd3769f4485ff77120d8fff84c09609437a925e1ce204b2982035be39641104a"),
    ):
        actual = sha(p)
        if exp_sha and actual != exp_sha:
            raise RuntimeError(f"Aux weight SHA mismatch for {label}: {actual} != {exp_sha}")
        aux_weights[label] = dict(path=str(p), bytes=p.stat().st_size, sha256=actual)

    # 4) Verify isolated environments (sam2, fdta, scorer) on CPU
    env_checks = {}
    for name, exe, code in (
        ("sam2", SAM, "import torch, sam2; print(torch.__version__)"),
        ("fdta", FDTA_PY, "import torch, MultiScaleDeformableAttention; print(torch.__version__)"),
        ("scorer", SCORER, "import numpy, scipy; print(numpy.__version__)"),
    ):
        ver = subprocess.check_output([str(exe), "-c", code], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), text=True).strip()
        env_checks[name] = dict(python=str(exe), check=ver)

    # 5) Verify Part 1A ablation model param count & shared init parity
    ablation_check = verify_ablation_models()

    # Verify S27 bundle anchors
    s27_bundle = read(S27 / "official/stage_b/bundle.json")
    s27_anchors = {
        k: s27_bundle["scores"][k]["COMBINED_SEQ"]["HOTA"]
        for k in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED", "B1_PAFPN_RT_s13", "B2_PAFPN_RT_s13", "B1_PAFPN_RT_s37", "B2_PAFPN_RT_s37", "B1_PAFPN_RT_s73", "B2_PAFPN_RT_s73")
    }

    runtime_lock = dict(
        at=now(),
        protocol_id=spec()["protocol_id"],
        protocol_sha256=sha(PROTOCOL),
        base_mot_packages=mot_before["package_count"],
        detectors=det_checks,
        s26_cache_counts=cache_counts,
        assoc_weights=assoc_weights,
        test35_zips=zip_checks,
        aux_weights=aux_weights,
        isolated_envs=env_checks,
        ablation_init_check=ablation_check,
        s27_anchors_hota=s27_anchors,
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(
        RUN / "preflight.json",
        dict(
            status="PASS",
            at=now(),
            base_env_packages=mot_before["package_count"],
            assoc_weights_verified=len(assoc_weights),
            test35_zips_verified=len(zip_checks),
            aux_weights_verified=len(aux_weights),
            ablation_params=ablation_check["B2_PAFPN_RT_params"],
            s27_anchors_hota=s27_anchors,
        ),
    )
    freeze("stage_a0", dict(ablation_check=ablation_check, s27_anchors=s27_anchors))
    print("S34 Stage A preflight PASS", flush=True)


if __name__ == "__main__":
    run_preflight()
