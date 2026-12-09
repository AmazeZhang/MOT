#!/usr/bin/env python3
"""Check S27 reuse inputs on CPU and save a preparation record under ignored local/."""

import argparse
import configparser
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "manifests/protocols/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
S26 = Path(SPEC["predecessors"]["s26_run_dir"])
DATASET = S26.parents[1] / "datasets/dancetrack"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked(path, wanted):
    observed = sha(path)
    if observed != wanted:
        raise RuntimeError(f"S27 frozen input checksum mismatch at {path}")
    return observed


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def verify_references():
    references = {
        "stage_b_detector_gate.json": "s26_detector_gate_sha256",
        "runtime_lock.json": "s26_runtime_lock_sha256",
        "official/stage_c/bundle.json": "s26_stage_c_bundle_sha256",
    }
    verified = {name: checked(S26 / name, SPEC["predecessors"][key]) for name, key in references.items()}
    report = (ROOT / SPEC["predecessors"]["s26_report"]).parent
    report_files = read(report / "artifacts.json")["files"]
    archived = {row["path"]: row["sha256"] for row in report_files if row["location"] == "server"}
    frontier_path = report / "efficiency_frontier.csv"
    frontier_entry = next(row for row in report_files if row["location"] == "git" and row["path"].endswith("/efficiency_frontier.csv"))
    checked(frontier_path, frontier_entry["sha256"])
    with frontier_path.open(newline="") as stream:
        frontier = {row["condition"]: row for row in csv.DictReader(stream)}
    for name in references:
        if archived[str(S26 / name)] != verified[name]:
            raise RuntimeError(f"S26 report and S27 protocol reference disagree for {name}")
    terminal = read(S26 / "terminal.json")
    if terminal["failure"] or terminal["outcome"] != "COMPLETED_PROMOTION_GATE_NOT_MET":
        raise RuntimeError("S26 authoritative terminal state differs from the handoff")
    gate = read(S26 / "stage_b_detector_gate.json")
    if gate["deta"] != SPEC["predecessors"]["s26_detector_deta_val25"] or gate["threshold"] != .45:
        raise RuntimeError("S26 frozen detector operating point differs from S27")
    inventory = read(S26 / "input_inventory.json")
    checked(S26 / "input_inventory.json", read(S26 / "runtime_lock.json")["input_inventory_sha256"])
    detector = read(S26 / "detector_training/s26_stage_b_v1/final.json")
    checked(Path(detector["checkpoint"]), detector["sha256"])
    checked(Path(inventory["pafpn_proj"]["path"]), inventory["pafpn_proj"]["sha256"])
    results = {}
    bundle = read(S26 / "official/stage_c/bundle.json")
    for arm in ("B0_OCSORT_USEBYTE", "B1_PAFPN_RT", "B2_PAFPN_RT"):
        arm_files = [S26 / "efficiency" / f"{arm}.json", S26 / f"{arm}_val_receipt.json"]
        if arm != "B0_OCSORT_USEBYTE":
            train = read(S26 / "pair_fit" / arm / "summary.json")
            checkpoint = Path(train["checkpoint"])
            checked(checkpoint, train["checkpoint_sha256"])
            if train["seed"] != 13 or train["epochs"] != 6 or train["reload"] != "EXACT":
                raise RuntimeError(f"S26 seed 13 recipe receipt differs for {arm}")
            calibration = S26 / "calibration" / arm / "summary.json"
            if read(calibration)["val25_read"]:
                raise RuntimeError("reused calibration accessed val25")
            if read(calibration)["checkpoint_sha256"] != train["checkpoint_sha256"]:
                raise RuntimeError("S26 calibration and fitted checkpoint lineage differ")
            arm_files.extend((checkpoint, calibration, S26 / "pair_fit" / arm / "summary.json"))
        for path in arm_files:
            if str(path) in archived:
                checked(path, archived[str(path)])
        receipt = read(S26 / f"{arm}_val_receipt.json")
        if receipt != bundle["receipts"][arm]:
            raise RuntimeError(f"S26 score bundle and tracker receipt differ for {arm}")
        efficiency = read(S26 / "efficiency" / f"{arm}.json")
        if any(float(frontier[arm][field]) != efficiency[field] for field in ("fps", "peak_vram_gib", "ms_per_frame")):
            raise RuntimeError(f"S26 Git frontier differs from raw efficiency for {arm}")
        for seq, row in receipt["sequences"].items():
            checked(S26 / "val_trackers" / arm / f"{seq}.txt", row["sha256"])
        results[arm] = dict(reused=True, scores=bundle["scores"][arm]["COMBINED_SEQ"],
                            files={str(path): sha(path) for path in arm_files})
    return inventory, dict(references=verified, detector=detector, seed13=results,
        provenance_note="Some S26 raw checkpoints, calibration and cache files were omitted from its Git artifact index. "
        "Their current receipt digests and cross-file lineage are checked here; the detector gate, runtime and score "
        "bundle have exact historical SHA-256 anchors in the S27 protocol.")


def verify_caches(inventory):
    caches = {}
    for split, sequences in inventory["sequences"].items():
        caches[split] = {}
        for seq, meta in sorted(sequences.items()):
            path = S26 / "detector_features" / split / seq
            record = read(path / "summary.json")
            if (record["gt_read"] or record["frames"] != meta["frames"] or record["conf_min"] != .10
                    or record["nms_iou"] != .70 or record["roi_shape"] != [256, 7, 7]
                    or record["roi_dtype"] != "float16"):
                raise RuntimeError(f"PAFPN cache contract differs for {split}/{seq}")
            digests = {name: checked(path / name, expected) for name, expected in record["sha256"].items()}
            n = record["boxes"]
            if (path / "roi.bin").stat().st_size != n * 256 * 49 * 2:
                raise RuntimeError(f"PAFPN feature byte count differs for {split}/{seq}")
            if (path / "boxes.bin").stat().st_size != n * 5 * 4:
                raise RuntimeError(f"detection byte count differs for {split}/{seq}")
            with np.load(path / "index.npz", allow_pickle=False) as arrays:
                offsets = arrays["offsets"]
            if len(offsets) != meta["frames"] + 1 or offsets[0] != 0 or offsets[-1] != n or (np.diff(offsets) < 0).any():
                raise RuntimeError(f"PAFPN frame offsets differ for {split}/{seq}")
            checked(Path(meta["path"]) / "gt/gt.txt", meta["gt_sha256"])
            checked(Path(meta["path"]) / "seqinfo.ini", meta["seqinfo_sha256"])
            caches[split][seq] = dict(frames=meta["frames"], boxes=n, sha256=digests)
        print("Verified frozen S26 cache", split, len(caches[split]), flush=True)
    return caches


def test_inventory():
    # Preparation reads frame inventories only. No test annotation path is opened.
    rows = {}
    for path in sorted((DATASET / "test").glob("dancetrack*")):
        config = configparser.ConfigParser()
        config.read(path / "seqinfo.ini")
        info = config["Sequence"]
        frames = info.getint("seqLength")
        names = sorted(p.name for p in (path / info["imDir"]).glob("*.jpg") if p.name[:8].isdigit())
        if names != [f"{frame:08d}.jpg" for frame in range(1, frames + 1)]:
            raise RuntimeError(f"test image sequence differs from its seqinfo at {path}")
        rows[path.name] = dict(frames=frames, seqinfo_sha256=sha(path / "seqinfo.ini"))
    n_frames = sum(row["frames"] for row in rows.values())
    expected = SPEC["data"]["test_frames"]
    return dict(sequences=rows, expected_frames=expected, observed_frames=n_frames, gt_read=False,
                status="PASS" if len(rows) == 35 and n_frames == expected else "PROTOCOL_FRAME_COUNT_MISMATCH")


def hardware():
    from s22_guard import hardware_mapping, target_state

    allowed = SPEC["gpu_safety"]["physical_gpu_allowed"]
    if allowed != [1, 2, 3, 4, 6, 7] or SPEC["gpu_safety"]["physical_gpu_forbidden"] != [0, 5]:
        raise RuntimeError("S27 GPU safety scope differs from quarantine policy")
    mapping = hardware_mapping()
    expected = SPEC["gpu_safety"]["six_gpu_uuids"]
    if any(mapping[index][0] != expected[index] for index in allowed):
        raise RuntimeError("S27 physical GPU and UUID mapping differs")
    sampled = {index: target_state(index) for index in allowed}
    return dict(sampled_at=datetime.now().astimezone().isoformat(), states=sampled,
                all_idle=all(not row["compute_apps"] and row["memory_used_mib"] <= 256
                             and row["utilization_percent"] == 0 for row in sampled.values()),
                note="Read-only allowed-GPU allocation check. Recheck before every CUDA attempt.")


def prepare(output):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("S27 preparation must explicitly disable CUDA")
    if output.exists():
        raise FileExistsError("preparation receipts are immutable; select a new output name")
    inventory, reuse = verify_references()
    caches = verify_caches(inventory)
    tests = test_inventory()
    train, val, test = (set(inventory["sequences"]["train"]), set(inventory["sequences"]["val"]), set(tests["sequences"]))
    if train & val or train & test or val & test:
        raise RuntimeError("DanceTrack train/val/test overlap")
    suffixes = inventory["train40_calibration_suffixes"]
    if sorted(suffixes) != sorted(train)[::8] or sum(b-a+1 for a,b in suffixes.values()) != 640:
        raise RuntimeError("S26 calibration holdout differs from S27")
    capacity = shutil.disk_usage(S26)
    receipt = dict(prepared_at=datetime.now().astimezone().isoformat(), status="PREPARED_WITH_PROTOCOL_DISCREPANCY"
                   if tests["status"] != "PASS" else "PREPARED", code_commit=git("rev-parse", "HEAD"),
                   protocol_sha256=sha(PROTOCOL), source_sha256=sha(Path(__file__)), reuse=reuse,
                   caches=caches, train40_calibration_suffixes=suffixes, test_inventory=tests, hardware=hardware(),
                   disk_free_bytes=capacity.free, cuda_workloads_started=False, runtime_protocol_frozen=False,
                   pending=["Implement and freeze S27 run commands and configs", "Run MOTIP v2 engineering gates",
                            "Recheck allocation immediately before each CUDA attempt"])
    if capacity.free < SPEC["budgets"]["minimum_remaining_free_gib"] * 1024**3:
        raise RuntimeError("S27 minimum free disk requirement failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(receipt["status"], "test frames", tests["observed_frames"], "protocol", tests["expected_frames"],
          "GPU allocation idle", receipt["hardware"]["all_idle"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
