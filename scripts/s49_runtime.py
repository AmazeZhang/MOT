"""Frozen S49 paths and integrity identities."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import subprocess

import yaml

from s47r_common import DATA, ROOT, SAM_PY, SCORE_PY, now, read_json, sha256_file, write_json
from s47v2_runtime import cpu_env, worker_env, bytes_in

ID='s49_ownership_v1_20261217'
RUN=DATA/'runs'/ID
REPORT=ROOT/'reports/feasibility'/ID
OLD=DATA/'runs/s47_online_lifecycle_v2_20261217'
OLD_REPORT=ROOT/'reports/feasibility/s47_online_lifecycle_v2_20261217'
SPEC=ROOT/f'manifests/protocols/{ID}.yaml'
SPEC_SHA='04016fd88a294ce484ac9bb484e0e96bbd2b41d84b67d162f6f3c154247d1057'


def config():
    assert sha256_file(SPEC)==SPEC_SHA
    return yaml.safe_load(SPEC.read_bytes())


def inv(folder, paths):
    return {str(p.relative_to(folder)):{'sha256':sha256_file(p),'bytes':p.stat().st_size} for p in paths}


def rehash(root, records):
    for rel,row in records.items():
        f=root/rel
        assert f.is_file() and f.stat().st_size==row['bytes'] and sha256_file(f)==row['sha256'], rel
    return len(records)


def csv_rows(path):
    with open(path,encoding='utf-8',newline='') as h:
        return list(csv.DictReader(h))


def read_gzip(path):
    with gzip.open(path,'rt',encoding='utf-8') as h:
        return json.load(h)


def freeze_sources(output, commands):
    entries=sorted((ROOT/'scripts').glob('s49_*.py'))
    snapshot=output/'source_snapshot'
    snapshot.mkdir(exist_ok=False)
    for path in entries:
        (snapshot/path.name).write_bytes(path.read_bytes())
    diff=subprocess.check_output(['git','diff','HEAD','--','scripts'],cwd=ROOT)
    (output/'tracked_source.diff').write_bytes(diff)
    lock={'at':now(),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'protocol_sha256':SPEC_SHA,'commands':commands,'sources':inv(ROOT,entries),
          'known_before_run':config()['prior']}
    write_json(output/'source_lock.json',lock)
    return lock
