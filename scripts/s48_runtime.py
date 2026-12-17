"""S48 frozen paths, evidence locks and report-safe serialization."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Iterable

from s47r_common import DATA, ROOT, now, read_json, sha256_file, write_json
from s47v2_runtime import cpu_env, bytes_in
from s48_identity_contract import FRAMES
import yaml

ID = 's48_identity_diagnostics_v1_20261217'
PARENT_ID = 's47_online_lifecycle_v2_20261217'
RUN = DATA / 'runs' / ID
OLD = DATA / 'runs' / PARENT_ID
REPORT = ROOT / 'reports/diagnostics' / ID
OLD_REPORT = ROOT / 'reports/feasibility' / PARENT_ID
PROTOCOL = ROOT / f'manifests/protocols/{ID}.yaml'
EXPECTED = '3ee41fb8b4fdf38f245fba65c003cf9841cc67b5d5b5c189ec63129a3c87adf2'
STAGES = ('A', 'B', 'G0', 'G1', 'D')
GIB = 2**30


def protocol() -> dict:
    assert sha256_file(PROTOCOL) == EXPECTED, 'S48 frozen protocol digest changed'
    data = yaml.safe_load(PROTOCOL.read_text())
    assert list(data['data']['frame_counts'].items()) == list(FRAMES.items())
    return data


def safe_new(root: Path, path: Path) -> Path:
    """Allow writes only below the selected new attempt."""
    assert root.is_relative_to(RUN) and root.resolve() == root
    target = root / path
    assert target.resolve().is_relative_to(root) and not target.exists()
    return target


def save_rows(path: Path, rows: list[dict], *, fieldnames=None) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    opener = gzip.open if path.suffix == '.gz' else open
    assert not path.exists() and not tmp.exists()
    with opener(tmp, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_jsonl(path: Path, rows: Iterable[dict]) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    opener = gzip.open if path.suffix == '.gz' else open
    assert not path.exists() and not tmp.exists()
    with opener(tmp, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def inventory(folder: Path, paths: Iterable[Path]) -> dict:
    return {str(p.relative_to(folder)): {'bytes': p.stat().st_size, 'sha256': sha256_file(p)} for p in paths}


def check_inventory(folder: Path, expected: dict) -> int:
    for rel, info in expected.items():
        p = folder / rel
        assert p.is_file() and p.stat().st_size == info['bytes'] and sha256_file(p) == info['sha256'], rel
    return len(expected)


def lock_repo() -> dict:
    result = {}
    for rel, expected in protocol()['locks'].items():
        blob = subprocess.check_output(['git', 'show', f'HEAD:{rel}'], cwd=ROOT)
        actual = (ROOT / rel).read_bytes()
        head = hashlib.sha256(blob).hexdigest()
        disk = hashlib.sha256(actual).hexdigest()
        assert head == expected and (disk == expected or actual.replace(b'\r\n', b'\n') == blob), rel
        result[rel] = {'git_sha256': head, 'disk_sha256': disk}
    return result


def source_snapshot(output: Path, stems: Iterable[str], commands: dict) -> dict:
    paths = [ROOT / 'scripts' / stem for stem in stems]
    source = inventory(ROOT, paths)
    target = output / 'source_snapshot'
    target.mkdir(exist_ok=False)
    for path in paths:
        (target / path.name).write_bytes(path.read_bytes())
    diff = subprocess.check_output(['git', 'diff', 'HEAD', '--', 'scripts'], cwd=ROOT)
    (output / 'tracked_source.diff').write_bytes(diff)
    doc = {'at': now(), 'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
           'protocol_sha256': EXPECTED, 'sources': source, 'commands': commands,
           'tracked_source_diff_sha256': sha256_file(output / 'tracked_source.diff'),
           'known_results': protocol()['lineage']['prior']}
    write_json(output / 'source_lock.json', doc)
    return doc
