"""Conditional no-GT test35 rollouts and local ZIPs for S30 v2; no upload capability."""
import argparse
import hashlib
import zipfile

import torch

import s26_trackers as native
from s30_v2_common import RUN, SUBMISSIONS, read, sha, worker_device, write
from s30_v2_student import bind, root_for


@torch.inference_mode()
def rollout(seed, physical):
    worker_device(physical)
    if not read(RUN / "decision.json")["test35_packaging_trigger"]:
        raise RuntimeError("Test35 not enabled by frozen gate")
    bind("dance", "SAM2", seed)
    import s27_test
    from s27_pair import truncated

    meta = s27_test.inventory()
    source = root_for("dance", "SAM2", seed)
    model, digest = native.load_trained_model(native.B2_PAFPN, torch.device("cuda:0"))
    cfg = read(source / "calibration/B2_PAFPN_RT/summary.json")["selected"]
    dest = RUN / "test_trackers" / f"SAM2_s{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    records = {}
    for seq, item in meta.items():
        folder = s27_test.folder(seq)
        rec = read(folder / "summary.json")
        if rec["gt_read"] or rec["frames"] != item["frames"]:
            raise RuntimeError("Test35 cache boundary mismatch")
        for name, wanted in rec["sha256"].items():
            if sha(folder / name) != wanted:
                raise RuntimeError("Reused S27 test cache changed")
        reader = s27_test.reader(seq)
        lines, _ = native.rollout_sequence(native.B2_PAFPN, model, cfg, reader, item, torch.device("cuda:0"), collect=False)
        prefix = None
        if seq == min(meta):
            short, _ = native.rollout_sequence(native.B2_PAFPN, model, cfg, truncated(reader, 200), dict(item, frames=200), torch.device("cuda:0"), collect=False)
            if short != [x for x in lines if int(x.split(",")[0]) <= 200]:
                raise RuntimeError("Test35 physical 200 prefix mismatch")
            prefix = dict(status="PASS", frames=200, sha256=hashlib.sha256("".join(short).encode()).hexdigest())
        path = dest / f"{seq}.txt"
        path.write_text("".join(lines))
        records[seq] = dict(frames=item["frames"], sha256=sha(path), rows=len(lines), prefix=prefix)
    write(
        dest / "receipt.json",
        dict(status="COMPLETED", seed=seed, sequences=records, gt_read=False, sam2_runtime_calls=0, checkpoint_sha256=digest, calibration=cfg),
    )


def package():
    import s27_test

    metas = s27_test.inventory()
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    bundles = {}
    for seed in (13, 37, 73):
        root = RUN / "test_trackers" / f"SAM2_s{seed}"
        receipt = read(root / "receipt.json")
        if set(receipt["sequences"]) != set(metas) or receipt["gt_read"]:
            raise RuntimeError("Test35 receipt incomplete")
        path = SUBMISSIONS / f"B2_PAFPN_RT_SAM2_DISTILL_s{seed}.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for seq, meta in metas.items():
                payload = (root / f"{seq}.txt").read_bytes()
                s27_test.validate_text(payload, meta)
                if hashlib.sha256(payload).hexdigest() != receipt["sequences"][seq]["sha256"]:
                    raise RuntimeError("Test35 source changed")
                archive.writestr(zipfile.ZipInfo(f"{seq}.txt", date_time=(1980, 1, 1, 0, 0, 0)), payload, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None or sorted(archive.namelist()) != [f"{s}.txt" for s in sorted(metas)]:
                raise RuntimeError("ZIP CRC/coverage failed")
            for seq, meta in metas.items():
                s27_test.validate_text(archive.read(f"{seq}.txt"), meta)
        bundles[str(seed)] = dict(
            status="READY_NOT_SUBMITTED",
            path=str(path),
            bytes=path.stat().st_size,
            sha256=sha(path),
            sequences=35,
            frames=38551,
            gt_read=False,
            prefix=receipt["sequences"][min(metas)]["prefix"],
        )
    write(RUN / "test35_submissions.json", dict(status="READY_NOT_SUBMITTED", bundles=bundles, uploaded=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["rollout", "package"])
    p.add_argument("--seed", type=int)
    p.add_argument("--physical", type=int)
    a = p.parse_args()
    if a.action == "package":
        package()
    else:
        rollout(a.seed, a.physical)
