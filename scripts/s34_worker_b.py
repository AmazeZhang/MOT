#!/usr/bin/env python3
"""S34 Stage B workers: Part 1A (PAFPN_RT 2x2 & K ablation) + Part 1B (seed 13 STRICT_HIGH_EMIT) + CPU TrackEval."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from s34_common import RUN, S26, S27, now, read, sha, worker_device, write


def _setup_strict_calibration(previous):
    from s24_track import PolicyTracker

    class StrictCalibrationTracker(PolicyTracker):
        def __init__(self, model, calibration, strict_high_emit):
            super().__init__(model, calibration, True)

    previous.PolicyTracker = StrictCalibrationTracker


def _physical_prefix_check(previous, arm, model, cfg, seq0, out_folder, dev):
    from s27_pair import truncated

    reader = truncated(previous.FeatureReader("val", seq0), 200)
    lines, _ = previous.rollout_sequence(arm, model, cfg, reader, dict(frames=200), dev, collect=False)
    expected = [
        r for r in (out_folder / f"{seq0}.txt").read_text().splitlines(keepends=True) if int(r.split(",", 1)[0]) <= 200
    ]
    if lines != expected or not lines:
        raise RuntimeError(f"200-frame physical truncation prefix mismatch on {arm}/{seq0}")
    return dict(
        status="PASS",
        sequence=seq0,
        frames=200,
        rows=len(lines),
        sha256=hashlib.sha256("".join(lines).encode()).hexdigest(),
        gt_read=False,
    )


def run_ablation_arm(arm: str, physical: int):
    dev = worker_device(physical)
    import s26_detector as detector_code
    import s26_trackers as previous
    from s34_ablation_model import ABLATION_ARMS, build_ablation_model

    if arm not in ABLATION_ARMS:
        raise ValueError(f"Invalid ablation arm: {arm}")

    root = RUN / "part1a" / arm
    if (root / "val_receipt.json").exists():
        print(f"Part 1A {arm} already completed, skipping.", flush=True)
        return
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("input_inventory.json", "stage_b_detector_gate.json"):
        shutil.copyfile(S26 / name, root / name)

    # Bind S26 tracker runner to isolated S34 dir + seed 73 while keeping detector_code.RUN=S26 for PAFPN cache reads.
    previous.RUN = root
    previous.SEED = 73
    detector_code.SEED = 73
    previous.PAIR_ARMS = tuple(sorted(set(previous.PAIR_ARMS) | set(ABLATION_ARMS)))
    previous.ALL_LEARNED = tuple(sorted(set(previous.ALL_LEARNED) | set(ABLATION_ARMS)))
    previous.ALL_ARMS = (previous.B0, *previous.ALL_LEARNED)

    orig_build = previous.build_pair_model

    def patched_build(name):
        if name in ABLATION_ARMS:
            return build_ablation_model(name)
        return orig_build(name)

    previous.build_pair_model = patched_build
    _setup_strict_calibration(previous)

    # Use synthetic arm name containing 'PAFPN' so kind='pafpn' in train_pair / calibrate / eval_val.
    previous.train_pair(arm, physical)
    previous.calibrate(arm, physical)
    val_seqs = sorted(read(S26 / "input_inventory.json")["sequences"]["val"])
    previous.eval_val(arm, physical, val_seqs)

    model, digest = previous.load_trained_model(arm, dev)
    cfg = read(root / "calibration" / arm / "summary.json")["selected"]
    folder = root / "val_trackers" / arm
    prefix = _physical_prefix_check(previous, arm, model, cfg, val_seqs[0], folder, dev)
    write(root / "physical_prefix.json", prefix)
    write(
        root / "val_receipt.json",
        dict(
            status="COMPLETED",
            arm=arm,
            seed=73,
            ablation_config=ABLATION_ARMS[arm],
            calibration=cfg,
            calibration_policy="STRICT_HIGH_EMIT",
            checkpoint_sha256=digest,
            trackers=str(folder),
            gt_read=False,
            physical_prefix=prefix,
            sequences={seq: read(folder / f"{seq}.json") for seq in val_seqs},
            at=now(),
        ),
    )
    print(f"Part 1A {arm} COMPLETED on GPU {physical}", flush=True)


def run_seed13_strict(arm: str, physical: int):
    dev = worker_device(physical)
    import s26_detector as detector_code
    import s26_trackers as previous

    if arm not in ("B1_PAFPN_RT", "B2_PAFPN_RT"):
        raise ValueError(f"Invalid seed13 arm: {arm}")

    root = RUN / "part1b" / arm
    if (root / "val_receipt.json").exists():
        print(f"Part 1B {arm} seed13 strict already completed, skipping.", flush=True)
        return
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("input_inventory.json", "stage_b_detector_gate.json"):
        shutil.copyfile(S26 / name, root / name)

    fit_info = read(S26 / "pair_fit" / arm / "summary.json")
    ckpt_path = Path(fit_info["checkpoint"])
    ckpt_sha = fit_info["checkpoint_sha256"]
    if sha(ckpt_path) != ckpt_sha:
        raise RuntimeError(f"S26 {arm} seed 13 checkpoint SHA mismatch")

    previous.RUN = root
    previous.SEED = 13
    detector_code.SEED = 13
    _setup_strict_calibration(previous)

    # Zero retraining: load frozen S26 seed 13 checkpoint directly.
    def load_frozen_s13(req_arm, req_dev, allow_untrained=False):
        if req_arm != arm or allow_untrained:
            raise RuntimeError(f"Unexpected model load in Part 1B: {req_arm}")
        m = previous.build_pair_model(arm)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
        return m.to(req_dev).eval(), ckpt_sha

    previous.load_trained_model = load_frozen_s13
    previous.calibrate(arm, physical)

    val_seqs = sorted(read(S26 / "input_inventory.json")["sequences"]["val"])
    previous.eval_val(arm, physical, val_seqs)

    model, _ = load_frozen_s13(arm, dev)
    cfg = read(root / "calibration" / arm / "summary.json")["selected"]
    folder = root / "val_trackers" / arm
    prefix = _physical_prefix_check(previous, arm, model, cfg, val_seqs[0], folder, dev)
    write(root / "physical_prefix.json", prefix)
    write(
        root / "val_receipt.json",
        dict(
            status="COMPLETED",
            arm=arm,
            seed=13,
            zero_retraining=True,
            reused_checkpoint=str(ckpt_path),
            checkpoint_sha256=ckpt_sha,
            legacy_calibration=read(S26 / "calibration" / arm / "summary.json")["selected"],
            calibration=cfg,
            calibration_policy="STRICT_HIGH_EMIT",
            trackers=str(folder),
            gt_read=False,
            physical_prefix=prefix,
            sequences={seq: read(folder / f"{seq}.json") for seq in val_seqs},
            at=now(),
        ),
    )
    print(f"Part 1B {arm} seed13 STRICT COMPLETED on GPU {physical}", flush=True)


def score_stage_b():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise RuntimeError("Official TrackEval scoring requires CPU-only environment")
    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace
    from s34_ablation_model import ABLATION_ARMS

    val = read(S26 / "input_inventory.json")["sequences"]["val"]
    for seq, meta in val.items():
        if sha(Path(meta["path"]) / "gt/gt.txt") != meta["gt_sha256"]:
            raise RuntimeError(f"val25 GT changed: {seq}")

    root = RUN / "val_trackers"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    receipts = {}
    locations = {}
    for arm in ABLATION_ARMS:
        name = f"{arm}_s73"
        rec = read(RUN / "part1a" / arm / "val_receipt.json")
        receipts[name] = rec
        locations[name] = RUN / "part1a" / arm / "val_trackers" / arm

    for arm in ("B1_PAFPN_RT", "B2_PAFPN_RT"):
        name = f"{arm}_s13_STRICT"
        rec = read(RUN / "part1b" / arm / "val_receipt.json")
        receipts[name] = rec
        locations[name] = RUN / "part1b" / arm / "val_trackers" / arm

    for name, folder in locations.items():
        if receipts[name]["gt_read"] or set(receipts[name]["sequences"]) != set(val):
            raise RuntimeError(f"val25 coverage/GT mismatch for {name}")
        for seq, row in receipts[name]["sequences"].items():
            if sha(folder / f"{seq}.txt") != row["sha256"]:
                raise RuntimeError(f"val25 trajectory hash mismatch for {name}/{seq}")
        (root / name).symlink_to(folder, target_is_directory=True)

    dest = RUN / "official/stage_b"
    if dest.exists():
        shutil.rmtree(dest)
    data_root = Path(next(iter(val.values()))["path"]).parent
    scores = evaluate_trackers(root, sorted(locations), sorted(val), dest, data_root=data_root)
    dataset = trackeval_dataset(root, dest, data_root=data_root, conditions=sorted(locations))

    clear = {}
    events = {}
    gt_signatures = {}
    for name in sorted(locations):
        items = {}
        events[name] = {}
        gt_signatures[name] = {}
        for seq in sorted(val):
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name, seq), "pedestrian")
            gt_signatures[name][seq] = hashlib.sha256(
                json.dumps([(ids.tolist(), boxes.tolist()) for ids, boxes in zip(data["gt_ids"], data["gt_dets"])], separators=(",", ":")).encode()
            ).hexdigest()
            trace = clear_event_trace(data)
            rows = trace["idsw_events"]
            if len(rows) != scores[name]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR event mismatch vs official IDSW on {name}/{seq}")
            events[name][seq] = trace
            items[seq] = dict(
                idsw=len(rows),
                high_overlap=sum(r["heavy_gt_overlap_iou030"] for r in rows),
                after_gap=sum(r["gap_unmatched_frames"] > 0 for r in rows),
            )
        clear[name] = dict(
            per_sequence=items,
            combined={k: sum(r[k] for r in items.values()) for k in ("idsw", "high_overlap", "after_gap")},
        )

    if any(sig != next(iter(gt_signatures.values())) for sig in gt_signatures.values()):
        raise RuntimeError("Offline CLEAR GT signatures differ across S34 arms")
    write(dest / "gt_alignment.json", dict(status="PASS", signatures=gt_signatures))
    write(dest / "clear_events.json", events)

    # Also reference S27 anchors for unified table computation.
    s27_bundle = read(S27 / "official/stage_b/bundle.json")
    write(
        dest / "bundle.json",
        dict(
            scores=scores,
            clear=clear,
            receipts=receipts,
            s27_anchors={
                k: s27_bundle["scores"][k]
                for k in (
                    "B0_OCSORT_USEBYTE",
                    "B0_KALMAN_MATCHED",
                    "B1_PAFPN_RT_s13",
                    "B2_PAFPN_RT_s13",
                    "B1_PAFPN_RT_s37",
                    "B2_PAFPN_RT_s37",
                    "B1_PAFPN_RT_s73",
                    "B2_PAFPN_RT_s73",
                )
            },
            s27_clear={
                k: s27_bundle["clear"][k]
                for k in (
                    "B0_OCSORT_USEBYTE",
                    "B0_KALMAN_MATCHED",
                    "B1_PAFPN_RT_s13",
                    "B2_PAFPN_RT_s13",
                    "B1_PAFPN_RT_s37",
                    "B2_PAFPN_RT_s37",
                    "B1_PAFPN_RT_s73",
                    "B2_PAFPN_RT_s73",
                )
            },
            frames=sum(m["frames"] for m in val.values()),
            sequences=sorted(val),
            at=now(),
        ),
    )
    print("S34 Stage B TrackEval completed:", {k: round(v["COMBINED_SEQ"]["HOTA"], 6) for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    ab = sub.add_parser("ablation_arm")
    ab.add_argument("--arm", required=True)
    ab.add_argument("--physical", type=int, required=True)
    s13 = sub.add_parser("seed13_strict")
    s13.add_argument("--arm", required=True)
    s13.add_argument("--physical", type=int, required=True)
    sub.add_parser("score_stage_b")
    args = p.parse_args()
    if args.action == "ablation_arm":
        run_ablation_arm(args.arm, args.physical)
    elif args.action == "seed13_strict":
        run_seed13_strict(args.arm, args.physical)
    else:
        score_stage_b()
