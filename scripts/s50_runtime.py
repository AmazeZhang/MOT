"""Paths, input scopes, and immutable artifact helpers for the S50 dispatch."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import yaml

from s47r_common import DATA, DANCE_TRAIN_ROOT, ROOT, TRACKEVAL_ROOT, now, read_json, sha256_file, write_csv, write_json
from s47v2_runtime import cpu_env

ID = 's50_source_v1_20261218'
PROTOCOL = ROOT / f'manifests/protocols/{ID}.yaml'
RUN = DATA / 'runs' / ID
REPORT = ROOT / 'reports/feasibility' / ID
REPO = 'e6439ff'
SPEC_SHA = 'f3442f031ce5c13d0e00ac27ba453a842faf327e082c19f87f82172b36a610f5'
DET_PY = Path('/home/imc/anaconda3/envs/mot-det/bin/python')
from s47r_common import SCORE_PY


def spec():
    if sha256_file(PROTOCOL) != SPEC_SHA:
        raise RuntimeError('Frozen S50 YAML changed')
    return yaml.safe_load(PROTOCOL.read_text())


SOURCE = DATA / spec()['paths']['source']


def inventory(root, paths):
    return {str(p.relative_to(root)): {'sha256': sha256_file(p), 'bytes': p.stat().st_size} for p in paths}


def rehash(root, records):
    for rel, receipt in records.items():
        p = root / rel
        if not p.is_file() or p.stat().st_size != receipt['bytes'] or sha256_file(p) != receipt['sha256']:
            raise RuntimeError(f'Immutable artifact mismatch: {p}')
    return len(records)


def cpu_summary():
    import platform
    import cv2
    import numpy as np
    import scipy
    import torch
    import torchvision

    return dict(python=platform.python_version(), executable=sys.executable, torch=torch.__version__,
                torchvision=torchvision.__version__, cuda_build=torch.version.cuda, numpy=np.__version__,
                scipy=scipy.__version__, cv2=cv2.__version__, pyyaml=yaml.__version__, visible=os.environ.get('CUDA_VISIBLE_DEVICES'))


def restrict_opens(phase, fit_videos, output):
    """Deny labels outside the explicit phase and data outside frozen train inputs."""
    allowed = {DANCE_TRAIN_ROOT / seq / 'gt/gt.txt' for seq in fit_videos}
    if phase in ('infer', 'profile'):
        allowed.clear()
    ds = DANCE_TRAIN_ROOT.parent
    forbidden_roots = [SOURCE / 'pair_fit', SOURCE / 'pair_smoke', SOURCE / 'calibration',
                       SOURCE / 'val_trackers', SOURCE / 'official', DATA / 'runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209']

    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0]))
        if str(ds) in str(p) and not p.is_relative_to(DANCE_TRAIN_ROOT):
            raise PermissionError(f'S50 {phase}: path outside frozen train split: {p}')
        if p.name == 'gt.txt' or 'gt' in p.parts:
            if p not in allowed:
                raise PermissionError(f'S50 {phase}: unreadable annotation: {p}')
        if any(p.is_relative_to(bad) for bad in forbidden_roots):
            raise PermissionError(f'S50 {phase}: historical tracker artifact: {p}')
        if p.is_relative_to(SOURCE) and len(args) >= 3 and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            raise PermissionError(f'S50 {phase}: frozen S26 input is read-only: {p}')
    sys.addaudithook(guard)


def raw_digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()
