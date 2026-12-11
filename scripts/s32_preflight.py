"""S32 Stage A1 preflight: hardware UUID check, base-env snapshot, and S31/S27/S26 immutable input verification."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from s32_common import (
    DATA,
    GPU,
    MOT,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S26,
    S27,
    S30,
    S31,
    UUID,
    freeze,
    guard,
    now,
    read,
    sha,
    spec,
    write,
)


def pip_snapshot():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    raw = subprocess.check_output(
        [str(MOT), "-c", "import importlib.metadata as m, json; print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"],
        env=env,
        text=True,
    )
    pkgs = json.loads(raw)
    return dict(at=now(), python=str(MOT), package_count=len(pkgs), packages=pkgs)


def run_preflight():
    RUN.mkdir(parents=True, exist_ok=False)
    write(RUN / "stage_a0.json", dict(begin=now(), protocol_sha256=sha(PROTOCOL)))
    shutil.copyfile(PROTOCOL, RUN / "protocol_snapshot.yaml")
    env_before = pip_snapshot()
    write(RUN / "base_mot_environment_before.json", env_before)
    s31_env = read(S31 / "base_mot_environment_before.json")
    if env_before["packages"] != s31_env["packages"]:
        raise RuntimeError("Base MOT environment changed prior to S32")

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
        raise RuntimeError(f"Insufficient free disk: {cap.free}")
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    observed = {}
    for line in lines:
        idx_s, pci, uid = [x.strip() for x in line.split(",")]
        observed[int(idx_s)] = dict(pci=pci, uuid=uid)
    for idx in GPU:
        if observed[idx]["uuid"] != UUID[idx]:
            raise RuntimeError(f"GPU {idx} UUID mismatch: {observed[idx]['uuid']} != {UUID[idx]}")
    write(
        RUN / "hardware_preflight.json",
        dict(at=now(), boot_id=BOOT_ID.read_text().strip(), allowed=list(GPU), forbidden=[0, 5], states=hw_states, observed_all=observed, free_bytes=cap.free),
    )

    # Verify S31 MOT17 assets cleanly (read-only reuse).
    mot17_lock = read(S31 / "mot17_runtime_lock.json")
    det = mot17_lock["detector"]
    if "bytetrack_x_mot17" in det["path"] or det["sha256"] != "26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a":
        raise RuntimeError("Unexpected or forbidden MOT17 detector in S31 lock")
    if sha(det["path"]) != det["sha256"]:
        raise RuntimeError("Approved ByteTrack ablation weight SHA-256 mismatch")

    train_seqs = mot17_lock["sequences"]["train"]
    val_seqs = mot17_lock["sequences"]["val"]
    if len(train_seqs) != 7 or len(val_seqs) != 7 or set(train_seqs) != set(val_seqs):
        raise RuntimeError("MOT17 train/val half split sequence set mismatch")
    if sum(v["frames"] for v in train_seqs.values()) != 2657 or sum(v["frames"] for v in val_seqs.values()) != 2659:
        raise RuntimeError("MOT17 half split frame totals mismatch")

    feat_summary = {}
    for split, meta in (("train", train_seqs), ("val", val_seqs)):
        feat_summary[split] = {}
        for seq, row in sorted(meta.items()):
            gt = Path(row["path"]) / "gt/gt.txt"
            ini = Path(row["path"]) / "seqinfo.ini"
            if sha(gt) != row["gt_sha256"] or sha(ini) != row["seqinfo_sha256"]:
                raise RuntimeError(f"MOT17 split GT/seqinfo hash mismatch on {split}/{seq}")
            fdir = S31 / "mot17_features" / split / seq
            fsum = read(fdir / "summary.json")
            if fsum["gt_read"] or fsum["detector_sha256"] != det["sha256"] or fsum["frames"] != row["frames"]:
                raise RuntimeError(f"MOT17 feature provenance mismatch on {split}/{seq}")
            for fname, digest in fsum["sha256"].items():
                if sha(fdir / fname) != digest:
                    raise RuntimeError(f"MOT17 feature SHA mismatch on {split}/{seq}/{fname}")
            feat_summary[split][seq] = dict(frames=fsum["frames"], boxes=fsum["boxes"], sha256=fsum["sha256"])

    # Verify S27/S26 DanceTrack B1 & Y2 (seeds 13, 37, 73) reused checkpoints.
    s31_pre = read(S31 / "preflight.json")
    reused_dance_heads = {}
    for target in ("B1", "Y2"):
        for seed in (13, 37, 73):
            key = f"dance_{target}_s{seed}"
            item = s31_pre["reused_weights"][key]
            ckpt = item["fit"]["checkpoint"]
            expected_sha = item["fit"]["checkpoint_sha256"]
            if sha(ckpt) != expected_sha:
                raise RuntimeError(f"Reused DanceTrack checkpoint hash mismatch: {key}")
            reused_dance_heads[key] = dict(
                checkpoint=ckpt,
                checkpoint_sha256=expected_sha,
                parameters=item["fit"]["parameters"],
                steps=item["fit"]["steps"],
                samples=item["fit"]["samples"],
                epochs=item["fit"]["epochs"],
            )

    preflight_obj = dict(
        at=now(),
        protocol_id=spec()["protocol_id"],
        protocol_sha256=sha(PROTOCOL),
        base_env_count=env_before["package_count"],
        mot17_lock=mot17_lock,
        mot17_features_verified=feat_summary,
        reused_dance_heads=reused_dance_heads,
        forbidden_detector="bytetrack_x_mot17.pth.tar",
        hybrid_oc_on_mot17=False,
    )
    write(RUN / "preflight.json", preflight_obj)
    freeze("a1_preflight", dict(mot17_split_frames=[2657, 2659], base_env_count=env_before["package_count"]))
    print("S32 PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    run_preflight()
