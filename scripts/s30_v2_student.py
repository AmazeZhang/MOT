"""S30 v2 native S26/S27 student recipe: only the visibility target changes."""
import argparse
import copy
import hashlib
import random

import numpy as np
import torch

import s26_detector as detector
import s26_trackers as native
from s24_track import PolicyTracker
from s30_v2_common import RUN, S26, now, read, sha, worker_device, write

NATIVE_DATASET = native.PairTrainDataset
DOMAIN = TARGET = None
ALIASES = {}


class DistillDataset(NATIVE_DATASET):
    def __init__(self, kind):
        super().__init__(kind)
        self.teacher = {}
        if TARGET != "SAM2":
            return
        scope = "dance_train" if DOMAIN == "dance" else "sports_train"
        for alias in self.data:
            seq = ALIASES[alias]
            path = RUN / "masks" / scope / seq / "masks.npz"
            record = read(path.with_name("summary.json"))
            if sha(path) != record["mask_sha256"]:
                raise RuntimeError("Teacher target hash changed")
            with np.load(path, allow_pickle=False) as a:
                rows = a["det_targets"]
            self.teacher[alias] = {int(r[1]): (int(r[0]), int(r[2]), r[3:].astype(np.float32)) for r in rows}

    def sample(self, seq, frame, epoch):
        sample = super().sample(seq, frame, epoch)
        if TARGET != "SAM2":
            return sample
        reader, _ = self.data[seq]
        for j, ident in enumerate(sample["labels"]):
            if ident < 0:
                continue
            global_index = int(reader.offsets[frame - 1]) + j
            f, g, target = self.teacher[seq][global_index]
            if f != frame or g != ident or not np.isfinite(target).all() or target.min() < 0 or target.max() > 1:
                raise RuntimeError("SAM2 target/detection/GT one-to-one match mismatch")
            sample["visibility"][j] = target
        return sample


def root_for(domain, target, seed):
    return RUN / "students" / domain / target / f"seed{seed}"


def bind(domain, target, seed, create=False):
    global DOMAIN, TARGET, ALIASES
    DOMAIN, TARGET = domain, target
    pre = read(RUN / "preflight.json")
    tr, va = ("dance_train", "dance_val") if domain == "dance" else ("sports_train", "sports_val")
    names = sorted(pre["sequences"][tr])
    ALIASES = {s: s for s in names} if domain == "dance" else {f"sports_{i:04d}": s for i, s in enumerate(names)}
    root = root_for(domain, target, seed)
    inventory = {a: pre["sequences"][tr][s] for a, s in ALIASES.items()}
    hold = set(sorted(inventory)[:: (8 if domain == "dance" else 9)])
    suffix = {a: [inventory[a]["frames"] - 127, inventory[a]["frames"]] for a in hold}
    if create:
        root.mkdir(parents=True, exist_ok=False)
        write(
            root / "input_inventory.json",
            dict(
                sequences={"train": inventory, "val": pre["sequences"][va]},
                train40_calibration_suffixes=suffix,
                note="historical field name; Sports uses every9th train45, Dance every8th train40",
            ),
        )

    def folder(split, seq):
        original = ALIASES[seq] if split == "train" else seq
        if domain == "dance":
            return S26 / "detector_features" / split / original
        return RUN / "sports_features" / (tr if split == "train" else va) / original

    native.RUN = root
    native.SEED = seed
    detector.SEED = seed
    native.feature_folder = folder
    native.PairTrainDataset = DistillDataset

    class StrictCalibration(PolicyTracker):
        def __init__(self, model, calibration, strict):
            super().__init__(model, calibration, True)

    native.PolicyTracker = StrictCalibration
    return root, pre["sequences"][va]


def internal_arm(target):
    return native.B1_PAFPN if target == "B1" else native.B2_PAFPN


def cpu_accept():
    """Verify exact 356353/356482 params and 1 finite CPU backward step on cached S26 dancetrack0001 frame 13."""
    b1 = native.build_pair_model(native.B1_PAFPN)
    b2 = native.build_pair_model(native.B2_PAFPN)
    p1 = sum(p.numel() for p in b1.parameters() if p.requires_grad)
    p2 = sum(p.numel() for p in b2.parameters() if p.requires_grad)
    if p1 != 356353 or p2 != 356482:
        raise RuntimeError(f"Unexpected trainable param counts: B1={p1}, B2={p2}")

    # Test real single-frame forward+backward using S26 cache directly via temporary bind.
    tmp_root = RUN / "_cpu_accept_tmp"
    if tmp_root.exists():
        import shutil

        shutil.rmtree(tmp_root)
    pre = read(RUN / "preflight.json")
    seq0 = sorted(pre["sequences"]["dance_train"])[0]
    hold = set(sorted(pre["sequences"]["dance_train"])[::8])
    suffix = {a: [pre["sequences"]["dance_train"][a]["frames"] - 127, pre["sequences"]["dance_train"][a]["frames"]] for a in hold}
    tmp_root.mkdir(parents=True)
    write(tmp_root / "input_inventory.json", dict(sequences={"train": pre["sequences"]["dance_train"], "val": pre["sequences"]["dance_val"]}, train40_calibration_suffixes=suffix))
    native.RUN = tmp_root
    native.SEED = 13
    native.feature_folder = lambda split, seq: S26 / "detector_features" / split / seq
    ds = native.PairTrainDataset("pafpn")
    sample = ds.sample(seq0, 13, 0)
    gen = random.Random(13)
    loss, pieces = native.pair_objective(b2, sample, gen, torch.device("cpu"))
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite CPU student acceptance loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in b2.parameters()):
        raise RuntimeError("Nonfinite CPU student acceptance gradients")
    import shutil

    shutil.rmtree(tmp_root)
    out = dict(
        status="PASS",
        b1_params=p1,
        b2_params=p2,
        sample_seq=seq0,
        sample_frame=13,
        loss=float(loss.item()),
        pieces={k: float(v.item()) for k, v in pieces.items()},
        at=now(),
    )
    write(RUN / "student_cpu_acceptance.json", out)
    print(f"Student CPU acceptance PASS: B1={p1} B2={p2} loss={out['loss']:.4f}", flush=True)


def train_and_eval(domain, target, seed, physical):
    worker_device(physical)
    root, val = bind(domain, target, seed, create=True)
    arm = internal_arm(target)
    native.train_pair(arm, physical)
    native.calibrate(arm, physical)
    native.eval_val(arm, physical, sorted(val))
    dev = detector.device_for((physical,))
    model, digest = native.load_trained_model(arm, dev)
    cfg = read(root / "calibration" / arm / "summary.json")["selected"]
    first = min(val)
    reader = native.FeatureReader("val", first)
    n = int(reader.offsets[200])
    short = copy.copy(reader)
    short.boxes = np.array(reader.boxes[:n], copy=True)
    short.roi = np.array(reader.roi[:n], copy=True)
    short.offsets = reader.offsets[:201].copy()
    short.frames = 200
    with torch.inference_mode():
        lines, _ = native.rollout_sequence(arm, model, cfg, short, dict(val[first], frames=200), dev, collect=False)
    path = root / "val_trackers" / arm / f"{first}.txt"
    expected = [x for x in path.read_text().splitlines(keepends=True) if int(x.split(",")[0]) <= 200]
    if lines != expected:
        raise RuntimeError("Physical prefix mismatch")
    receipts = {s: read(root / "val_trackers" / arm / f"{s}.json") for s in sorted(val)}
    write(
        root / "evaluation_receipt.json",
        dict(
            status="COMPLETED",
            domain=domain,
            target=target,
            seed=seed,
            checkpoint_sha256=digest,
            calibration=cfg,
            sequences=receipts,
            gt_read=False,
            sam2_runtime_calls=0,
            physical_prefix=dict(status="PASS", frames=200, sha256=hashlib.sha256("".join(lines).encode()).hexdigest()),
            detector_provenance="CROSS_TRACKING_DETECTOR_TRANSFER" if domain == "sports" else "S26_TRAIN40_ONLY",
        ),
    )


@torch.inference_mode()
def controls(physical):
    worker_device(physical)
    _, val = bind("sports", "B0", 0, create=True)
    dev = torch.device("cuda:0")
    for arm in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED"):
        dest = RUN / "sports_controls" / arm
        dest.mkdir(parents=True, exist_ok=False)
        receipts = {}
        for seq, meta in sorted(val.items()):
            reader = native.FeatureReader("val", seq, kind=None)
            if arm == "B0_OCSORT_USEBYTE":
                lines, _ = native.native_rollout(reader.boxes, reader.offsets, meta)
            else:
                tracker = PolicyTracker(None, (0.0, 0.35, 0.30), True)
                lines = []
                for frame in range(1, meta["frames"] + 1):
                    raw = reader.get_boxes(reader.slice_indices(frame, frame))
                    box = torch.as_tensor(raw[:, :4], device=dev)
                    emitted, _, _ = tracker.step(frame, raw, (box, box.new_zeros((len(raw), 1)), box.new_ones(len(raw))), False)
                    lines.extend(emitted)
            path = dest / f"{seq}.txt"
            path.write_text("".join(lines))
            receipts[seq] = dict(frames=meta["frames"], rows=len(lines), sha256=sha(path))
        write(
            dest / "receipt.json",
            dict(
                status="COMPLETED",
                gt_read=False,
                sam2_runtime_calls=0,
                sequences=receipts,
                seed=0,
                reused_across_seeds=True,
                detector_provenance="CROSS_TRACKING_DETECTOR_TRANSFER",
            ),
        )


def profile(seed, physical):
    if physical != 1:
        raise RuntimeError("Online profiles only physical GPU1")
    worker_device(physical)
    bind("dance", "SAM2", seed)
    native.profile_arm(native.B2_PAFPN, physical)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["cpu_accept", "fit_eval", "controls", "profile"])
    p.add_argument("--domain", choices=["dance", "sports"])
    p.add_argument("--target", choices=["B1", "Y2", "SAM2"])
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--physical", type=int, default=1)
    a = p.parse_args()
    if a.action == "cpu_accept":
        cpu_accept()
    elif a.action == "controls":
        controls(a.physical)
    elif a.action == "profile":
        profile(a.seed, a.physical)
    else:
        train_and_eval(a.domain, a.target, a.seed, a.physical)
