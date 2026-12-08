#!/usr/bin/env python3
"""Fetch the pinned public S24 image splits and record verifiable acquisition receipts."""

import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import time
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs/s24_recal_test35_and_sportsmot_20261208"
GIB = 1024**3
HOST = "https://huggingface.co"
DANCE = "noahcao/dancetrack"
DANCE_REV = "a0ba42ac690c41e9850a20e76a0b9450a6fb6a47"
SPORT = "MCG-NJU/SportsMOT"
SPORTS = ("basketball", "volleyball", "football")


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    pending.replace(path)


def get_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def entries(repo, revision, directory=""):
    url = f"{HOST}/api/datasets/{repo}/tree/{revision}{directory}?recursive=false&expand=true"
    return {row["path"]: row for row in get_json(url)}


def fetch(destination, repo, revision, member, metadata=None):
    url = f"{HOST}/datasets/{repo}/resolve/{revision}/{quote(member)}"
    expected_bytes = 2**20 if metadata is None else metadata["size"]
    if shutil.disk_usage(DATA).free - expected_bytes < 50 * GIB:
        raise RuntimeError("disk reserve below 50 GiB after projected download")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "20",
                    "--max-time", "5400", "--speed-limit", "32768", "--speed-time", "90",
                    "--output", str(destination), url], check=True)
    digest = sha(destination)
    size = destination.stat().st_size
    if metadata is not None and (size != expected_bytes or digest != metadata.get("lfs", {}).get("oid")):
        raise RuntimeError(f"public asset length or LFS SHA-256 mismatch: {member}")
    return dict(url=url, bytes=size, sha256=digest, revision=revision)


def split_inventory(directory, count, labels):
    data = {}
    for item in sorted(directory.iterdir()):
        if not item.is_dir():
            continue
        if labels is not None and item.name not in labels:
            raise RuntimeError(f"unexpected video directory for locked split: {item.name}")
        parser = configparser.ConfigParser()
        f = item / "seqinfo.ini"
        if not parser.read(f):
            raise RuntimeError(f"missing sequence metadata: {item}")
        row = parser["Sequence"]
        names = sorted(path for path in (item / "img1").glob("*.jpg") if path.stem.isdecimal())
        n = row.getint("seqLength")
        if len(names) != n or any(int(frame.stem) != j for j, frame in enumerate(names, 1)):
            raise RuntimeError(f"non-contiguous image inventory: {item}")
        width = len(names[0].stem)
        if any(name.stem != f"{j:0{width}d}" for j, name in enumerate(names, 1)):
            raise RuntimeError(f"unexpected image naming within sequence: {item}")
        data[item.name] = dict(path=str(item.resolve()), frames=n, width=row.getint("imWidth"), height=row.getint("imHeight"),
                               seqinfo_sha256=sha(f), digits=width)
    if len(data) != count or (labels is not None and set(data) != set(labels)):
        raise RuntimeError("sequence scope does not match frozen membership")
    return data


def safe_member(name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("invalid archive member path")
    return relative


def unpack_dance(path, work):
    with zipfile.ZipFile(path) as source:
        if source.testzip() is not None:
            raise RuntimeError("DanceTrack archive CRC check failed")
        for item in source.infolist():
            relative = safe_member(item.filename)
            parts = relative.parts
            seq = next((index for index, word in enumerate(parts) if word.startswith("dancetrack")), None)
            if seq is None or item.is_dir():
                continue
            sub = parts[seq:]
            if not (len(sub) == 2 and sub[1] == "seqinfo.ini" or
                    len(sub) == 3 and sub[1] == "img1" and sub[2].endswith(".jpg") and Path(sub[2]).stem.isdecimal()):
                continue
            out = work.joinpath(*sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as f, out.open("xb") as o:
                shutil.copyfileobj(f, o)


def dance(work):
    destination = DATA / "datasets/dancetrack/test"
    archives = []
    if not destination.exists():
        scratch = work / "test"
        scratch.mkdir()
        meta = entries(DANCE, DANCE_REV)
        for name in ("test1.zip", "test2.zip"):
            src = work / name
            archives.append(fetch(src, DANCE, DANCE_REV, name, meta[name]))
            if shutil.disk_usage(DATA).free - src.stat().st_size < 50 * GIB:
                raise RuntimeError("disk reserve below threshold for DanceTrack unzip")
            unpack_dance(src, scratch)
            src.unlink()  # Retain the CRC-checked extraction and immutable source receipt.
        split_inventory(scratch, 35, None)
        scratch.rename(destination)
    rows = split_inventory(destination, 35, None)
    ancestor = destination.parent
    if set(rows) & {f.name for scope in ("train", "val") for f in (ancestor/scope).iterdir() if f.is_dir()}:
        raise RuntimeError("DanceTrack test overlap with train/val")
    return dict(sequences={"test":rows}, root=str(destination), archives=archives, public_gt=False,
                source=f"{HOST}/datasets/{DANCE}/tree/{DANCE_REV}")


def unpack_sport(path, destination, names):
    with tarfile.open(path, "r:") as archive:
        for item in archive:
            parts = safe_member(item.name).parts
            if not item.isfile():
                if not item.isdir():
                    raise RuntimeError("unexpected special file in SportsMOT archive")
                continue
            seq = next((i for i, name in enumerate(parts) if name in names), None)
            if seq is None:
                continue
            sub = parts[seq:]
            if not (len(sub) == 2 and sub[1] == "seqinfo.ini" or
                    len(sub) == 3 and sub[1:] == ("gt", "gt.txt") or
                    len(sub) == 3 and sub[1] == "img1" and sub[2].endswith(".jpg") and Path(sub[2]).stem.isdecimal()):
                continue
            target = destination.joinpath(*sub)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as f, target.open("xb") as out:
                shutil.copyfileobj(f, out)


def sports(work):
    revision = get_json(f"{HOST}/api/datasets/{SPORT}")["sha"]
    pinned = entries(SPORT, revision, "/dataset")
    destination = DATA / "datasets/sportsmot"
    names, category = {}, {}
    for key in ("train", "val", *SPORTS):
        mapping = work / f"{key}.txt"
        fetch(mapping, SPORT, revision, f"splits_txt/{key}.txt")
        values = mapping.read_text().split()
        if len(set(values)) != len(values):
            raise RuntimeError(f"duplicated SportsMOT sequence in official {key}.txt")
        if key in SPORTS:
            if set(values) & category.keys():
                raise RuntimeError("multiple sport assignments")
            category.update({seq:key for seq in values})
        else:
            names[key] = set(values)
    if len(names["train"]) != 45 or len(names["val"]) != 45 or names["train"] & names["val"]:
        raise RuntimeError("SportsMOT official split differs from frozen 45+45")
    if not (names["train"] | names["val"]) <= set(category):
        raise RuntimeError("SportsMOT sport membership incomplete")
    archives = []
    destination.mkdir(exist_ok=True)
    sequences = {}
    for scope in names:
        target = destination / scope
        if not target.exists():
            raw = f"dataset/{scope}.tar"
            saved = work / f"{scope}.tar"
            intermediate = work / scope
            if saved.exists() and intermediate.is_dir():
                want = pinned[raw]
                if saved.stat().st_size != want["size"] or sha(saved) != want["lfs"]["oid"]:
                    raise RuntimeError("saved SportsMOT archive does not match its pinned SHA")
                archives.append(dict(url=f"{HOST}/datasets/{SPORT}/resolve/{revision}/{raw}",
                                     bytes=want["size"],sha256=want["lfs"]["oid"],revision=revision,reused_download=True))
            else:
                archives.append(fetch(saved, SPORT, revision, raw, pinned[raw]))
                intermediate.mkdir()
                if shutil.disk_usage(DATA).free - saved.stat().st_size < 50 * GIB:
                    raise RuntimeError("disk reserve too low for SportsMOT unpack")
                unpack_sport(saved, intermediate, names[scope])
            split_inventory(intermediate, 45, names[scope])
            intermediate.rename(target)
            saved.unlink()
        rows = split_inventory(target, 45, names[scope])
        for seq, row in rows.items():
            gt = Path(row["path"]) / "gt/gt.txt"
            if not gt.is_file():
                raise RuntimeError(f"missing official SportsMOT annotations: {seq}")
            row.update(sport=category[seq], gt_sha256=sha(gt))
        sequences[f"sports_{scope}"] = rows
    return dict(sequences=sequences, root=str(destination), archives=archives, revision=revision,
                source=f"{HOST}/datasets/{SPORT}/tree/{revision}",
                license="CC-BY-NC-4.0", split_hashes={key:sha(work/f"{key}.txt") for key in (*names,*SPORTS)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("dancetrack","sportsmot"))
    parser.add_argument("--resume-appledouble", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("acquisition runs with CUDA disabled")
    work = RUN / "acquisition" / args.dataset
    if args.resume_appledouble:
        if args.dataset != "sportsmot" or not (RUN/"failed_attempts/sports_acquisition_v1/result.json").exists():
            raise RuntimeError("missing initial SportsMOT metadata attempt")
        sidecars = sorted(str(f.relative_to(work)) for f in (work/"train").rglob("._*") if f.is_file())
        write(work/"compatibility_repair.json",dict(reason="AppleDouble metadata has .jpg suffix but is not a submitted image",
              ignored_members=sidecars,scientific_inputs_changed=False,reuse="verified existing original archive and extracted numeric frames"))
    else:
        work.mkdir(parents=True)
    start = time.monotonic()
    try:
        value = (dance if args.dataset == "dancetrack" else sports)(work)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, tarfile.TarError, zipfile.BadZipFile) as error:
        value = dict(status="BLOCKED_UNAVAILABLE_DATASET", reason=f"{type(error).__name__}: {error}")
    else:
        value["status"] = "AVAILABLE"
    value["elapsed_seconds"] = time.monotonic() - start
    write(work / "result.json", value)
    print(args.dataset, value["status"], value.get("reason",""), flush=True)
