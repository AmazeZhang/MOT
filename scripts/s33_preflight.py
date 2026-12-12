"""S33 Stage A0 preflight: GPU 0/5 exclusion, UUID lock, base env snapshot, FDTA/SAM2/S27/SportsMOT setup."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from s33_common import (
    DATA,
    FDTA_DANCE_CKPT,
    FDTA_PY,
    FDTA_REPO,
    FDTA_SPORTS_CKPT,
    GPU,
    MOT,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S26,
    S27,
    S31,
    SAM,
    SAM2_WEIGHT,
    UUID,
    freeze,
    now,
    read,
    sha,
    spec,
    sportsmot_inventory,
    dancetrack_test_inventory,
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


def setup_fdta_data_symlinks():
    root = RUN / "fdta_data"
    dance = root / "DanceTrack"
    sports = root / "SportsMOT"
    dance.mkdir(parents=True, exist_ok=True)
    sports.mkdir(parents=True, exist_ok=True)

    dance_src = DATA / "datasets/dancetrack"
    for split in ("train", "val", "test"):
        dst = dance / split
        if not dst.exists():
            dst.symlink_to(dance_src / split, target_is_directory=True)
        seqs = sorted(p.name for p in (dance_src / split).iterdir() if p.is_dir())
        lines = ["name\n", *[f"{s}\n" for s in seqs]]
        (dance / f"{split}_seqmap.txt").write_text("".join(lines))

    sports_src = DATA / "datasets/sportsmot"
    for split in ("train", "val"):
        dst = sports / split
        if not dst.exists():
            dst.symlink_to(sports_src / split, target_is_directory=True)
        seqs = sorted(p.name for p in (sports_src / split).iterdir() if p.is_dir())
        lines = ["name\n", *[f"{s}\n" for s in seqs]]
        (sports / f"{split}_seqmap.txt").write_text("".join(lines))
    return str(root)


def run_preflight():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise RuntimeError("Preflight controller requires CPU-only environment (CUDA_VISIBLE_DEVICES='')")
    if RUN.exists() and (RUN / "preflight.json").exists():
        raise RuntimeError(f"Immutable S33 run directory already initialized: {RUN}")
    RUN.mkdir(parents=True, exist_ok=True)
    write(RUN / "stage_a0.json", dict(begin=now(), status="RUNNING", protocol_sha256=sha(PROTOCOL)))
    shutil.copyfile(PROTOCOL, RUN / "protocol_snapshot.yaml")

    # 1) Base mot-det package snapshot & equality check vs historical S31 snapshot.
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

    # 3) Lock SAM 2.1 Large + S27 B2_PAFPN_RT seed73 + S26 val25/train40/test35 assets.
    s = spec()
    fa = s["frozen_assets_and_environments"]
    sam_exp = fa["sam2_large_checkpoint"]
    sam_sha = sha(SAM2_WEIGHT)
    sam_bytes = SAM2_WEIGHT.stat().st_size
    if sam_bytes != sam_exp["expected_bytes"] or sam_sha != sam_exp["expected_sha256"]:
        raise RuntimeError(f"SAM 2.1 Large asset mismatch: bytes={sam_bytes} sha={sam_sha}")

    b2_fit = read(S27 / "conditions/seed73/pair_fit/B2_PAFPN_RT/summary.json")
    b2_cal = read(S27 / "conditions/seed73/calibration/B2_PAFPN_RT/summary.json")
    b2_ckpt = Path(b2_fit["checkpoint"])
    if sha(b2_ckpt) != b2_fit["checkpoint_sha256"]:
        raise RuntimeError("S27 B2_PAFPN_RT seed73 checkpoint SHA mismatch")

    dance_inv = read(S26 / "input_inventory.json")
    test35_inv = dancetrack_test_inventory()
    test35_seqs = sorted(test35_inv)
    if len(test35_seqs) != 35 or sum(v["frames"] for v in test35_inv.values()) != 38551:
        raise RuntimeError("DanceTrack test35 inventory mismatch")
    if len(dance_inv["sequences"]["val"]) != 25 or sum(v["frames"] for v in dance_inv["sequences"]["val"].values()) != 25508:
        raise RuntimeError("DanceTrack val25 inventory mismatch")

    # 4) Verify isolated SAM2 & FDTA environments + FDTA weights + ops import on GPU 1.
    sam_ver = subprocess.check_output(
        [str(SAM), "-c", "import torch, sam2; print(torch.__version__, sam2.__file__)"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        text=True,
    ).strip()

    fdta_commit = subprocess.check_output(["git", "-C", str(FDTA_REPO), "rev-parse", "HEAD"], text=True).strip()
    fdta_dance_bytes = FDTA_DANCE_CKPT.stat().st_size
    fdta_sports_bytes = FDTA_SPORTS_CKPT.stat().st_size
    if fdta_dance_bytes != fa["fdta_upstream"]["hf_checkpoints"]["dancetrack"]["expected_bytes"]:
        raise RuntimeError(f"DanceTrack.pth size mismatch: {fdta_dance_bytes}")
    if fdta_sports_bytes != fa["fdta_upstream"]["hf_checkpoints"]["sportsmot"]["expected_bytes"]:
        raise RuntimeError(f"SportsMOT.pth size mismatch: {fdta_sports_bytes}")
    fdta_dance_sha = sha(FDTA_DANCE_CKPT)
    fdta_sports_sha = sha(FDTA_SPORTS_CKPT)

    fdta_gpu_check = subprocess.check_output(
        [
            str(FDTA_PY),
            "-c",
            "import torch, torchvision, numpy, accelerate, einops, cv2, scipy, MultiScaleDeformableAttention; print(torch.__version__, numpy.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))",
        ],
        env=dict(
            os.environ,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=UUID[1],
        ),
        text=True,
    ).strip()

    # 5) Inventory SportsMOT train/val45 + setup FDTA zero-copy data symlinks.
    sports_inv = sportsmot_inventory()
    if len(sports_inv["val"]) != 45 or len(sports_inv["train"]) != 45:
        raise RuntimeError(f"Expected 45/45 SportsMOT sequences, got {len(sports_inv['train'])}/{len(sports_inv['val'])}")
    write(RUN / "sportsmot_inventory.json", sports_inv)
    fdta_data_root = setup_fdta_data_symlinks()

    runtime_lock = dict(
        at=now(),
        protocol_id=s["protocol_id"],
        protocol_sha256=sha(PROTOCOL),
        sam2=dict(
            env=sam_ver,
            weight=str(SAM2_WEIGHT),
            bytes=sam_bytes,
            sha256=sam_sha,
            config=sam_exp["config"],
        ),
        part_a_b2_s73=dict(
            checkpoint=str(b2_ckpt),
            checkpoint_sha256=b2_fit["checkpoint_sha256"],
            calibration=b2_cal["selected"],
            dancetrack_val25_seqs=25,
            dancetrack_val25_frames=25508,
            dancetrack_train_cal_seqs=sorted(dance_inv["sequences"]["train"])[::8],
        ),
        part_b1_fdta=dict(
            repo=str(FDTA_REPO),
            commit=fdta_commit,
            env_check=fdta_gpu_check,
            fdta_data_root=fdta_data_root,
            dancetrack_ckpt=dict(path=str(FDTA_DANCE_CKPT), bytes=fdta_dance_bytes, sha256=fdta_dance_sha),
            sportsmot_ckpt=dict(path=str(FDTA_SPORTS_CKPT), bytes=fdta_sports_bytes, sha256=fdta_sports_sha),
            sportsmot_val45_seqs=len(sports_inv["val"]),
            sportsmot_val45_frames=sum(v["frames"] for v in sports_inv["val"].values()),
        ),
    )
    write(RUN / "runtime_lock.json", runtime_lock)
    write(RUN / "preflight.json", dict(status="PASS", at=now(), base_env_packages=mot_before["package_count"], fdta_gpu_check=fdta_gpu_check))
    freeze("stage_a0", runtime_lock)
    print(f"S33 Stage A0 preflight PASS: sam2={sam_sha[:12]}, fdta={fdta_gpu_check}", flush=True)


if __name__ == "__main__":
    run_preflight()
