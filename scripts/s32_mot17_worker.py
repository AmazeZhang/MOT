"""S32 Part 1 worker: plain PolicyTracker (STRICT_HIGH_EMIT) ONLY on MOT17-val-half. Zero Hybrid-OC."""
import argparse
import hashlib
from pathlib import Path
import torch

import s26_detector as detector
import s26_trackers as native
from s24_track import PolicyTracker
from s30_v2_student import NATIVE_DATASET
from s32_common import S31, RUN, now, read, sha, worker_device, write

ALIASES = {}


class Mot17Dataset(NATIVE_DATASET):
    def __init__(self, kind):
        self.kind = kind
        inv = read(native.RUN / "input_inventory.json")
        self.data = {}
        self.fit = []
        self.calibration = inv["train40_calibration_suffixes"]
        for seq, meta in sorted(inv["sequences"]["train"].items()):
            path = Path(meta["path"]) / "gt/gt.txt"
            if sha(path) != meta["gt_sha256"]:
                raise RuntimeError("MOT17 train-half GT changed")
            reader = native.FeatureReader("train", seq, kind=kind)
            self.data[seq] = (reader, native.gts(path))
            end = self.calibration[seq][0] - 1
            self.fit.extend((seq, f) for f in range(13, end + 1, 2) if reader.offsets[f] > reader.offsets[f - 1])
        if len(self.calibration) != 7 or len(self.data) != 7 or not self.fit:
            raise RuntimeError("MOT17 half-split sampler coverage invalid")


def bind(root, seed, create=False):
    global ALIASES
    lock = read(RUN / "preflight.json")["mot17_lock"]
    train = lock["sequences"]["train"]
    val = lock["sequences"]["val"]
    ALIASES = {f"mot17_{i:04d}": seq for i, seq in enumerate(sorted(train))}
    cal_tails = {a: [max(14, int(train[s]["frames"] * 0.85) + 1), train[s]["frames"]] for a, s in ALIASES.items()}
    inv = dict(
        sequences={"train": {a: train[s] for a, s in ALIASES.items()}, "val": val},
        train40_calibration_suffixes=cal_tails,
        note="MOT17-train-half uses last-15% (402 frames across 7 seqs) strictly isolated from fit and val-half.",
    )
    if create:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "input_inventory.json", inv)
    native.RUN = root
    native.SEED = seed
    detector.SEED = seed
    native.PairTrainDataset = Mot17Dataset
    native.feature_folder = lambda split, seq: S31 / "mot17_features" / split / (ALIASES[seq] if split == "train" else seq)
    return inv


def load_dance_head(target, seed, dev):
    pre = read(RUN / "preflight.json")
    info = pre["reused_dance_heads"][f"dance_{target}_s{seed}"]
    if sha(info["checkpoint"]) != info["checkpoint_sha256"]:
        raise RuntimeError("Reused DanceTrack checkpoint SHA-256 mismatch")
    arm = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
    model = native.build_pair_model(arm).to(dev).eval()
    model.load_state_dict(torch.load(info["checkpoint"], map_location="cpu", weights_only=True), strict=True)
    return model, info["checkpoint_sha256"]


@torch.inference_mode()
def evaluate_plain(model, digest, root, lane, target, seed, physical):
    dev = torch.device("cuda:0")
    inv = bind(root, seed, create=True)
    arm = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
    native.load_trained_model = lambda _arm, _dev, allow_untrained=False: (model, digest)

    class StrictPlain(PolicyTracker):
        def __init__(self, m, calibration, strict):
            super().__init__(m, calibration, True)

    native.PolicyTracker = StrictPlain
    native.calibrate(arm, physical)
    actual_cal_frames = sum(b - a + 1 for a, b in inv["train40_calibration_suffixes"].values())
    if actual_cal_frames != 402:
        raise RuntimeError(f"Expected 402 MOT17 train-tail calibration frames, got {actual_cal_frames}")
    rec = read(root / "calibration" / arm / "summary.json")
    rec.update(
        scope="MOT17_train_half_last15percent_all7",
        actual_frames=actual_cal_frames,
        target_domain_calibration_GT=True,
        console_note="s26_trackers.calibrate prints hardcoded 640 train40 string; actual evaluated MOT17 calibration frames = 402.",
    )
    write(root / "calibration" / arm / "summary.json", rec)

    val_seqs = sorted(inv["sequences"]["val"])
    native.eval_val(arm, physical, val_seqs)

    # Physical 200-frame truncated prefix causality check on first val sequence.
    seq0 = val_seqs[0]
    full_reader = native.FeatureReader("val", seq0)
    short, _ = native.rollout_sequence(arm, model, rec["selected"], full_reader, dict(frames=200), dev, collect=False)
    expected = [r for r in (root / "val_trackers" / arm / f"{seq0}.txt").read_text().splitlines(keepends=True) if int(r.split(",")[0]) <= 200]
    if short != expected or not short:
        raise RuntimeError("MOT17 plain 200-frame causal prefix mismatch")

    write(
        root / "receipt.json",
        dict(
            status="COMPLETED",
            lane=lane,
            target=target,
            seed=seed,
            mode="plain",
            tracker="PolicyTracker_STRICT_HIGH_EMIT",
            hybrid_oc_used=False,
            checkpoint_sha256=digest,
            gt_read=False,
            target_domain_train_tail_calibration=True,
            calibration_selected=rec["selected"],
            calibration_frames=actual_cal_frames,
            sequences={s: read(root / "val_trackers" / arm / f"{s}.json") for s in val_seqs},
            prefix=dict(
                status="PASS",
                sequence=seq0,
                frames=200,
                rows=len(short),
                sha256=hashlib.sha256("".join(short).encode()).hexdigest(),
            ),
        ),
    )


def head(lane, target, seed, physical):
    dev = worker_device(physical)
    root = RUN / "mot17_heads" / lane / target / f"seed{seed}"
    arm = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
    if lane == "indomain":
        fitroot = root / "fit"
        bind(fitroot, seed, create=True)
        native.train_pair(arm, physical)
        model, digest = native.load_trained_model(arm, dev)
        eval_root = root / "plain"
    else:
        model, digest = load_dance_head(target, seed, dev)
        eval_root = root / "plain"
    evaluate_plain(model, digest, eval_root, lane, target, seed, physical)


@torch.inference_mode()
def controls(physical):
    dev = worker_device(physical)
    lock = read(RUN / "preflight.json")["mot17_lock"]
    meta = lock["sequences"]["val"]
    native.feature_folder = lambda split, seq: S31 / "mot17_features" / split / seq
    root = RUN / "mot17_controls"
    for condition in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED"):
        dest = root / condition
        if (dest / "receipt.json").exists():
            continue
        if dest.exists():
            import shutil as _shutil
            _shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=False)
        records = {}
        for seq, item in sorted(meta.items()):
            reader = native.FeatureReader("val", seq, kind=None)
            if condition == "B0_OCSORT_USEBYTE":
                lines, _ = native.native_rollout(reader.boxes, reader.offsets, item)
            else:
                tracker = PolicyTracker(None, (0.0, 0.35, 0.30), True)
                lines = []
                for frame in range(1, item["frames"] + 1):
                    raw = reader.get_boxes(reader.slice_indices(frame, frame))
                    box = torch.as_tensor(raw[:, :4], device=dev)
                    emitted, _, _ = tracker.step(frame, raw, (box, box.new_zeros((len(raw), 1)), box.new_ones(len(raw))), False)
                    lines.extend(emitted)
            path = dest / f"{seq}.txt"
            path.write_text("".join(lines))
            records[seq] = dict(frames=item["frames"], sha256=sha(path), rows=len(lines))
        # Physical 200-frame truncated prefix check on first val sequence for both controls.
        seq0 = min(meta)
        reader0 = native.FeatureReader("val", seq0, kind=None)
        if condition == "B0_OCSORT_USEBYTE":
            off200 = reader0.offsets[:201]
            short, _ = native.native_rollout(reader0.boxes[: int(off200[-1])].copy(), off200, dict(meta[seq0], frames=200))
        else:
            tr0 = PolicyTracker(None, (0.0, 0.35, 0.30), True)
            short = []
            for frame in range(1, 201):
                raw = reader0.get_boxes(reader0.slice_indices(frame, frame))
                box = torch.as_tensor(raw[:, :4], device=dev)
                emitted, _, _ = tr0.step(frame, raw, (box, box.new_zeros((len(raw), 1)), box.new_ones(len(raw))), False)
                short.extend(emitted)
        expected = [r for r in (dest / f"{seq0}.txt").read_text().splitlines(keepends=True) if int(r.split(",")[0]) <= 200]
        if short != expected or not short:
            raise RuntimeError(f"MOT17 control prefix mismatch: {condition}")
        write(
            dest / "receipt.json",
            dict(
                status="COMPLETED",
                condition=condition,
                seed=0,
                gt_read=False,
                hybrid_oc_used=False,
                sequences=records,
                prefix=dict(status="PASS", sequence=seq0, frames=200, rows=len(short), sha256=hashlib.sha256("".join(short).encode()).hexdigest()),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["head", "controls"])
    p.add_argument("--lane", choices=["transfer", "indomain"])
    p.add_argument("--target", choices=["B1", "Y2"])
    p.add_argument("--seed", type=int)
    p.add_argument("--physical", type=int, required=True)
    a = p.parse_args()
    if a.action == "head":
        head(a.lane, a.target, a.seed, a.physical)
    else:
        controls(a.physical)
