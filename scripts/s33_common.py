"""Frozen S33 paths, UUID-only GPU safety wrappers, and SportsMOT/DanceTrack helpers."""

import configparser
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml

ID = "s33_vg_fsca_fast_slow_and_fdta_sota_20261211"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/media/imc/data/mot-data")
RUN = DATA / "runs" / ID
REPORT = ROOT / "reports/feasibility" / ID
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
SUBMISSIONS = DATA / "submissions/s33"

MOT = Path("/home/imc/anaconda3/envs/mot-det/bin/python")
SAM = DATA / "envs/sam2/bin/python"
FDTA_PY = DATA / "envs/fdta/bin/python"
SCORER = DATA / "envs/s01-motip/bin/python"

FDTA_REPO = DATA / "third_party/FDTA"
FDTA_DANCE_CKPT = DATA / "weights/fdta/DanceTrack.pth"
FDTA_SPORTS_CKPT = DATA / "weights/fdta/SportsMOT.pth"
SAM2_WEIGHT = DATA / "weights/sam2/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

S26 = DATA / "runs/s26_yolox_train40_realtime_and_motip_20261209"
S27 = DATA / "runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209"
S31 = DATA / "runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210"
S32 = DATA / "runs/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211"

GPU = (1, 2, 3, 4, 6, 7)
UUID = {
    1: "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e",
    2: "GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d",
    3: "GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b",
    4: "GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05",
    6: "GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d",
    7: "GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c",
}


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def spec():
    return yaml.safe_load(PROTOCOL.read_text())


def command(module, *args, mode="mot"):
    exe = {"mot": MOT, "sam": SAM, "fdta": FDTA_PY, "scorer": SCORER}[mode]
    return [str(exe), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]


def freeze(label, choices=None):
    dest = RUN / "sources" / label
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for path in sorted((ROOT / "scripts").glob("s33_*.py")):
        shutil.copyfile(path, dest / path.name)
        sources[str(path.relative_to(ROOT))] = sha(path)
    lock = dict(
        at=now(),
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        protocol_sha256=sha(PROTOCOL),
        sources=sources,
        choices=choices or {},
    )
    write(RUN / f"{label}_lock.json", lock)
    return lock


def guard():
    import s26_guard as g

    s = spec()
    limits = s["resource_limits"]
    s["budgets"] = dict(
        hard_stop_wall_hours=limits["max_wall_clock_hours"],
        hard_stop_gpu_hours=limits["max_total_gpu_hours"],
        extra_storage_gib_max=limits["max_extra_data_disk_gib"],
        minimum_remaining_free_gib=50.0,
    )
    g.RUN = RUN
    g.SPEC = s
    g.GPU = GPU
    g.UUID = dict(UUID)
    old_env = g.env_for
    old_disk = g.disk_usage

    def s33_env(cards=(), extra=None):
        env = old_env(cards, extra)
        if not cards:
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            for c in cards:
                if c in (0, 5) or c not in UUID:
                    raise RuntimeError(f"Forbidden physical GPU requested: {c}")
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(UUID[int(c)] for c in cards)
        env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{FDTA_REPO}:{S26 / 'python_deps'}:{env.get('PYTHONPATH', '')}".rstrip(":")
        return env

    def s33_disk(fresh=False):
        res = dict(old_disk(fresh=fresh))
        sub_bytes = sum(p.stat().st_size for p in SUBMISSIONS.rglob("*") if p.is_file()) if SUBMISSIONS.exists() else 0
        res["used_bytes"] += sub_bytes
        return res

    g.env_for = s33_env
    g.disk_usage = s33_disk
    return g


def sportsmot_inventory():
    base = DATA / "datasets/sportsmot"
    out = {}
    for split in ("train", "val"):
        split_dir = base / split
        seqs = {}
        for seq_dir in sorted(split_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            conf = configparser.ConfigParser()
            with (seq_dir / "seqinfo.ini").open() as f:
                conf.read_file(f)
            info = conf["Sequence"]
            frames = info.getint("seqLength")
            img_dir = seq_dir / info["imDir"]
            imgs = sorted(p.name for p in img_dir.glob("*.jpg") if not p.name.startswith("._"))
            if not imgs or len(imgs) != frames:
                raise RuntimeError(f"SportsMOT image count mismatch in {seq_dir}: {len(imgs)} != {frames}")
            digits = len(Path(imgs[0]).stem)
            if imgs != [f"{i:0{digits}d}.jpg" for i in range(1, frames + 1)]:
                raise RuntimeError(f"SportsMOT contiguous frame naming mismatch in {seq_dir}")
            gt_path = seq_dir / "gt/gt.txt"
            seqs[seq_dir.name] = dict(
                path=str(seq_dir.resolve()),
                image_dir=str(img_dir.resolve()),
                frames=frames,
                digits=digits,
                width=info.getint("imWidth"),
                height=info.getint("imHeight"),
                fps=info.getint("frameRate"),
                gt_sha256=sha(gt_path) if gt_path.is_file() else None,
            )
        out[split] = seqs
    return out


def dancetrack_test_inventory():
    frozen = read(S27 / "preflight_v3.json")["test_inventory"]["sequences"]
    base = DATA / "datasets/dancetrack/test"
    result = {}
    for seq, row in sorted(frozen.items()):
        seq_dir = base / seq
        if (seq_dir / "gt").exists():
            raise RuntimeError(f"Unexpected GT folder in blind DanceTrack test seq: {seq}")
        conf = configparser.ConfigParser()
        with (seq_dir / "seqinfo.ini").open() as f:
            conf.read_file(f)
        info = conf["Sequence"]
        img_dir = seq_dir / info["imDir"]
        frames = info.getint("seqLength")
        if frames != int(row["frames"]):
            raise RuntimeError(f"test35 frame count mismatch for {seq}")
        result[seq] = dict(
            path=str(seq_dir.resolve()),
            image_dir=str(img_dir.resolve()),
            frames=frames,
            digits=8,
            width=info.getint("imWidth"),
            height=info.getint("imHeight"),
            seqinfo_sha256=row["seqinfo_sha256"],
        )
    if len(result) != 35 or sum(m["frames"] for m in result.values()) != 38551:
        raise RuntimeError("DanceTrack test35 coverage mismatch")
    return result

