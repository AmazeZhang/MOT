"""S33 Stage D: Conditional blind DanceTrack test35 CodaBench ZIP packaging (never auto-uploaded)."""

import argparse
import hashlib
import os
from pathlib import Path
import time
import zipfile

from s33_common import FDTA_DANCE_CKPT, PROTOCOL, ROOT, RUN, S26, S27, SUBMISSIONS, UUID, dancetrack_test_inventory, guard, now, read, sha, spec, write


def test35_inventory():
    return dancetrack_test_inventory()


def package_zip(arm: str, txt_dir: Path, zip_name: str, inv: dict):
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    zip_path = SUBMISSIONS / zip_name
    missing = []
    file_hashes = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for seq in sorted(inv):
            txt = txt_dir / f"{seq}.txt"
            if not txt.is_file():
                missing.append(seq)
                continue
            zf.write(txt, arcname=f"{seq}.txt")
            file_hashes[seq] = sha(txt)
    if missing:
        raise RuntimeError(f"Incomplete test35 submission {arm}: missing {missing}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
    expected_names = sorted(f"{seq}.txt" for seq in inv)
    if names != expected_names:
        raise RuntimeError(f"ZIP entry mismatch in {zip_path}: {len(names)} vs {len(expected_names)}")
    return dict(
        arm=arm,
        zip_path=str(zip_path),
        bytes=zip_path.stat().st_size,
        sha256=sha(zip_path),
        sequence_count=len(names),
        total_frames=sum(v["frames"] for v in inv.values()),
        dancetrack0003_prefix=read(txt_dir / "dancetrack0003.json").get("prefix"),
        gt_read=False,
        uploaded=False,
    )


def run_fdta_test35(arm: str, cal_path: str):
    g = guard()
    inv = test35_inventory()
    shards = g.distribute(sorted(inv), weight_fn=lambda s: int(inv[s]["frames"]))
    args_cal = ["--cal", cal_path] if cal_path else []
    jobs = []
    for card, seqs in sorted(shards.items()):
        # Ensure dancetrack0003 checks 200-frame prefix parity.
        has_prefix = "dancetrack0003" in seqs
        argv = [
            str(Path(os.environ.get("FDTA_PY_OVERRIDE", str(Path("/media/imc/data/mot-data/envs/fdta/bin/python"))))),
            str(ROOT / "scripts/s33_fdta.py"),
            "eval_shard",
            str(card),
            "--dataset",
            "DanceTrack",
            "--split",
            "test",
            "--arm",
            arm,
            "--out-subdir",
            "test35/fdta",
            *(["--check-prefix"] if has_prefix else []),
            *args_cal,
            "--seqs",
            *seqs,
        ]
        jobs.append((f"s33_d_fdta_{arm}_g{card}", (card,), argv, None))
    g.parallel(jobs)
    return package_zip(arm, RUN / "test35/fdta/trackers" / arm, f"{arm}_test35.zip", inv)


def run_part_a_test35(arm: str, budget_tag: str = "15"):
    g = guard()
    inv = test35_inventory()
    # Part A FeatureReader must run on test35 PAFPN cache from S26.
    raise_if_missing_s26_test_cache(inv)
    # Build eval using s33_part_a helper on test split.
    from s33_common import MOT

    shards = g.distribute(sorted(inv), weight_fn=lambda s: int(inv[s]["frames"]))
    jobs = [
        (
            f"s33_d_parta_{arm}_g{card}",
            (card,),
            [
                str(MOT),
                str(ROOT / "scripts/s33_part_a.py"),
                "eval_shard",
                str(card),
                "--arm",
                arm,
                "--budget",
                budget_tag,
                "--split",
                "test",
                "--out-subdir",
                "test35/part_a",
                "--seqs",
                *seqs,
            ],
            None,
        )
        for card, seqs in sorted(shards.items())
    ]
    g.parallel(jobs)
    return package_zip(arm, RUN / "test35/part_a/trackers" / arm, f"{arm}_test35.zip", inv)


def raise_if_missing_s26_test_cache(inv):
    for seq in inv:
        if not (S27 / "test_features" / seq / "summary.json").is_file():
            raise RuntimeError(f"Missing S27 test35 PAFPN cache for {seq}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part-a-winner", default="")
    p.add_argument("--part-b1-arms", nargs="*", default=[])
    p.add_argument("--part-b1-cal", default="")
    args = p.parse_args()

    inv = test35_inventory()
    packages = []
    if args.part_a_winner:
        packages.append(run_part_a_test35(args.part_a_winner))
    for arm in args.part_b1_arms:
        packages.append(run_fdta_test35(arm, args.part_b1_cal))

    out = dict(
        at=now(),
        status="PACKAGED_NOT_UPLOADED" if packages else "NOT_TRIGGERED",
        uploaded=False,
        packages=packages,
    )
    write(RUN / "test35_submissions.json", out)
    print(f"Stage D test35 result: {out['status']} ({len(packages)} zips)", flush=True)
