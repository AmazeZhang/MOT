"""Verify S30 v2 frozen dependencies and reused isolated SAM 2.1 assets without modifying v1 or MOT env."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess

from s30_v2_common import (
    CONFIG,
    DATA,
    GPU,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    RUN_V1,
    S24,
    S26,
    S27,
    SAM,
    SAM_REPO,
    UUID,
    WEIGHT,
    now,
    read,
    sha,
    write,
)


def prepare():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only preparation required")
    RUN.mkdir(parents=True, exist_ok=True)
    if not (RUN / "stage_a0.json").exists():
        code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        write(RUN / "stage_a0.json", dict(begin=now(), protocol_sha256=sha(PROTOCOL), code_commit=code_commit))
    shutil.copyfile(PROTOCOL, RUN / "protocol_runtime.yaml")

    # Verify GPU 0/5 exclusion & hardware allowlist.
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
    write(
        RUN / "hardware_preflight.json",
        dict(at=now(), boot_id=BOOT_ID.read_text().strip(), allowed=list(GPU), forbidden=[0, 5], states=hw_states, free_bytes=cap.free),
    )

    # Snapshot base MOT env before anything runs.
    pkgs = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    v1_pkgs = read(RUN_V1 / "base_mot_environment_before.json")["packages"]
    if pkgs != v1_pkgs:
        raise RuntimeError("Base MOT package snapshot differs from immutable S30 v1 baseline")
    write(RUN / "base_mot_environment_before.json", dict(at=now(), status="PASS", package_count=len(pkgs), packages=pkgs))

    # Verify reused SAM2 isolated env, checkout, and weight against S30 v1 locks.
    v1_sam = read(RUN_V1 / "sam2_environment.json")
    v1_pre = read(RUN_V1 / "preflight.json")
    sam_commit = subprocess.check_output(["git", "-C", str(SAM_REPO), "rev-parse", "HEAD"], text=True).strip()
    if not sam_commit.startswith("2b90b9f5") or sam_commit != v1_pre["sam2_commit"]:
        raise RuntimeError(f"SAM2 checkout commit mismatch: {sam_commit}")
    w_sha = sha(WEIGHT)
    if w_sha != v1_pre["sam2_weight"]["sha256"]:
        raise RuntimeError(f"SAM2 weight SHA256 mismatch: {w_sha}")
    sam_probe = subprocess.check_output(
        [str(SAM), "-c", "import json, platform, torch, sam2; print(json.dumps(dict(py=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, sam2_file=sam2.__file__)))"],
        text=True,
    ).strip()
    sam_info = json.loads(sam_probe)
    if sam_info["torch"] != v1_sam["torch"] or sam_info["sam2_file"] != v1_sam["sam2_file"]:
        raise RuntimeError(f"Reused SAM2 env differs from S30 v1: {sam_info}")
    write(
        RUN / "sam2_environment.json",
        dict(
            reused_from_v1=True,
            python=str(SAM),
            sam2_repo=str(SAM_REPO),
            sam2_commit=sam_commit,
            weight=str(WEIGHT),
            weight_sha256=w_sha,
            config=CONFIG,
            build_cuda=False,
            **sam_info,
            verified_at=now(),
        ),
    )

    # Reuse exact S27 + S24 + S21 + SportsMOT/DanceTrack verification.
    import s27_prepare

    inventory, references = s27_prepare.verify_references()
    caches = s27_prepare.verify_caches(inventory)
    old = read(S24 / "source_audit.json")
    detector = old["detector"]["s21"]
    if sha(detector["path"]) != detector["sha256"]:
        raise RuntimeError("Frozen S21 detector changed")
    source_report = ROOT / "reports/feasibility/s24_recal_test35_and_sportsmot_20261208"
    index = {r["path"]: r["sha256"] for r in read(source_report / "artifacts.json")["files"] if r["location"] == "server"}
    if sha(S24 / "source_audit.json") != index[str(S24 / "source_audit.json")]:
        raise RuntimeError("S24 detector lineage anchor changed")
    sports = read(S24 / "acquisition/sportsmot/result.json")
    if sports["status"] != "AVAILABLE":
        raise RuntimeError("SportsMOT unavailable")

    sequences = {"dance_train": inventory["sequences"]["train"], "dance_val": inventory["sequences"]["val"], **sports["sequences"]}
    for scope, videos in sequences.items():
        for seq, meta in videos.items():
            for filename, key in (("gt/gt.txt", "gt_sha256"), ("seqinfo.ini", "seqinfo_sha256")):
                if sha(Path(meta["path"]) / filename) != meta[key]:
                    raise RuntimeError(f"Input changed: {scope}/{seq}/{filename}")
            meta.setdefault("digits", 8)
    for a, b in (("dance_train", "dance_val"), ("sports_train", "sports_val")):
        if set(sequences[a]) & set(sequences[b]):
            raise RuntimeError("Train/val overlap")

    diagnostics = [("dance_train", s) for s in sorted(sequences["dance_train"])[:2]]
    diagnostics += [
        ("sports_train", next(s for s, m in sorted(sequences["sports_train"].items()) if m["sport"] == sport))
        for sport in ("basketball", "football", "volleyball")
    ]
    heldout = [("dance_val", s) for s in sorted(sequences["dance_val"])[:5]]
    heldout += [
        ("sports_val", s)
        for sport in ("basketball", "football", "volleyball")
        for s in [s for s, m in sorted(sequences["sports_val"].items()) if m["sport"] == sport][:2]
    ]

    baselines = {}
    for seed in (13, 37, 73):
        for arm in ("B1_PAFPN_RT", "B2_PAFPN_RT"):
            root = S26 if seed == 13 else S27 / "conditions" / f"seed{seed}"
            fit = read(root / "pair_fit" / arm / "summary.json")
            cal = read(root / "calibration" / arm / "summary.json")
            if sha(fit["checkpoint"]) != fit["checkpoint_sha256"] or fit["checkpoint_sha256"] != cal["checkpoint_sha256"]:
                raise RuntimeError("S27 reused checkpoint/calibration changed")
            baselines[f"{arm}_s{seed}"] = dict(fit=fit, calibration=cal)

    record = dict(
        status="PASS",
        at=now(),
        sequences=sequences,
        diagnostic_train=diagnostics,
        alignment_val=heldout,
        detector_s21=detector,
        detector_s26=references["detector"],
        projection=inventory["pafpn_proj"],
        caches_verified=caches,
        baselines=baselines,
        references=references,
        sports_provenance="CROSS_TRACKING_DETECTOR_TRANSFER",
        test35_gt_read=False,
        sam2_commit=sam_commit,
        sam2_weight=dict(path=str(WEIGHT), sha256=w_sha),
    )
    write(RUN / "preflight.json", record)
    print("S30 v2 preflight PASS:", sam_info, "free_gib=", round(cap.free / (1024 ** 3), 1), flush=True)


if __name__ == "__main__":
    prepare()
