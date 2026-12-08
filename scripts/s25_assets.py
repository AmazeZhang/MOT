#!/usr/bin/env python3
"""Lock the official S25 detector source and verify DanceTrack training inputs."""

import argparse
from configparser import ConfigParser
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

import yaml

from s25_backup import DATA, ROOT, RUN, S24, read, sha


PROTOCOL = ROOT / 'manifests/protocols/s25_deim_vda_motip_e2e_20261208.yaml'
SPEC = yaml.safe_load(PROTOCOL.read_text())
DEIM = Path(SPEC['upstream']['deim_local_checkout'])
DATASET = DATA / 'datasets/dancetrack'
DOWNLOADS = DATA / 'downloads/dancetrack'
CHOICES = (
    ('deim_dfine_l_coco_640', 'configs/deim_dfine/deim_hgnetv2_l_coco.yml', 'deim_dfine_hgnetv2_l_coco_50e.pth'),
    ('deim_dfine_m_coco_640', 'configs/deim_dfine/deim_hgnetv2_m_coco.yml', 'deim_dfine_hgnetv2_m_coco_90e.pth'),
    ('deim_rtdetrv2_r50vd_coco_640', 'configs/deim_rtdetrv2/deim_r50vd_60e_coco.yml', 'deim_rtdetrv2_r50vd_coco_60e.pth'),
)


def write(path, data):
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.rename(path)


def git(project, *args):
    return subprocess.check_output(['git', '-C', str(project), *args], text=True).strip()


def metadata(path):
    conf = ConfigParser()
    with (path / 'seqinfo.ini').open() as handle:
        conf.read_file(handle)
    info = conf['Sequence']
    count = info.getint('seqLength')
    height, width = info.getint('imHeight'), info.getint('imWidth')
    images = path / info['imDir']
    found = sorted(p.name for p in images.glob('*.jpg'))
    if found != [f'{i:08d}.jpg' for i in range(1, count + 1)]:
        raise RuntimeError(f'frame roster differs in {path}')
    return dict(path=str(path), image_dir=str(images), frames=count, width=width, height=height,
                gt_sha256=sha(path / 'gt/gt.txt'), seqinfo_sha256=sha(path / 'seqinfo.ini'))


def inventory():
    manifest = yaml.safe_load((ROOT / SPEC['data']['manifest']).read_text())
    source = {scope: {p.name: metadata(p) for p in sorted((DATASET / scope).glob('dancetrack*'))}
              for scope in ('train', 'val')}
    if [(len(rows), sum(x['frames'] for x in rows.values())) for rows in source.values()] != [(40, 41796), (25, 25508)]:
        raise RuntimeError('official train40/val25 counts differ from frozen protocol')
    forbidden = (S24 / 'acquisition/dancetrack/official_test_seqmap.txt').read_text().split()[1:]
    train, val = (set(source[key]) for key in ('train', 'val'))
    if train & val or (train | val) & set(forbidden) or len(forbidden) != 35:
        raise RuntimeError('DanceTrack split overlap or official roster differs')

    known = {key: {} for key in source}
    for name, spec in manifest['archives'].items():
        file = DOWNLOADS / name
        if sha(file) != spec['sha256']:
            raise RuntimeError(f'DanceTrack source ZIP changed: {name}')
        scope = 'val' if name.startswith('val') else 'train'
        with zipfile.ZipFile(file) as archive:
            for member in archive.namelist():
                path = Path(member)
                if path.name != 'gt.txt' or path.parent.name != 'gt' or path.parent.parent.name not in source[scope]:
                    continue
                seq = path.parent.parent.name
                if seq in known[scope]:
                    raise RuntimeError(f'duplicate archive GT {seq}')
                with archive.open(member) as stream:
                    known[scope][seq] = hashlib.file_digest(stream, 'sha256').hexdigest()
        print(name, 'verified', flush=True)
    for scope in source:
        if known[scope] != {name: row['gt_sha256'] for name, row in source[scope].items()}:
            raise RuntimeError(f'extracted GT differs from the pinned {scope} archive')

    fit = sorted(train)[::8]
    suffixes = {name: [source['train'][name]['frames'] - 127, source['train'][name]['frames']] for name in fit}
    write(RUN / 'input_inventory.json', dict(sequences=source, official_source=manifest['source'],
        source_archives=manifest['archives'], gt_digests_verified=65, train_val_test_roster_disjoint=True,
        test_inputs_read=False, train40_calibration_suffixes=suffixes, expected_eval_prefix='dancetrack0004'))


def annotations():
    rows = read(RUN / 'input_inventory.json')['sequences']['train']
    images, instances = [], []
    for name, seq in rows.items():
        offset = len(images)
        for frame in range(1, seq['frames'] + 1):
            image_path = Path(seq['image_dir']) / f'{frame:08d}.jpg'
            images.append(dict(id=offset + frame, file_name=str(image_path.relative_to(DATASET / 'train')),
                               width=seq['width'], height=seq['height']))
        with (Path(seq['path']) / 'gt/gt.txt').open() as source:
            for row in csv.reader(source):
                frame = int(row[0])
                if not 1 <= frame <= seq['frames']:
                    raise RuntimeError(f'annotation frame outside train40: {name}')
                if len(row) >= 8 and (float(row[6]) != 1 or float(row[7]) != 1):
                    continue
                x, y, w, h = map(float, row[2:6])
                if w <= 0 or h <= 0:
                    raise RuntimeError(f'nonpositive annotation in {name}/{frame}')
                instances.append(dict(id=len(instances) + 1, image_id=offset + frame, category_id=0,
                                      bbox=[x, y, w, h], area=w*h, iscrowd=0))
    path = RUN / 'train40_coco.json'
    with path.open('x') as handle:
        json.dump(dict(images=images, annotations=instances, categories=[dict(id=0, name='person')]), handle,
                  allow_nan=False, separators=(',', ':'))
    print('Train-only COCO annotations', len(images), len(instances), sha(path), flush=True)


def official_weight_urls():
    readme = (DEIM / 'README.md').read_text()
    urls = []
    for variant, config, filename in CHOICES:
        line = next((line for line in readme.splitlines() if f'](./{config})' in line), None)
        if line is None:
            raise RuntimeError(f'variant absent from the official Model Zoo: {variant}')
        links = re.findall(r'https://drive\.google\.com/file/d/([A-Za-z0-9_-]+)[^\s)]+', line)
        if len(links) != 1 or '| COCO |' not in line:
            raise RuntimeError(f'official COCO Model Zoo link differs: {line}')
        urls.append(dict(variant=variant, config=config, filename=filename, drive_id=links[0], official_zoo_row=line))
    return urls


def obtain_weights():
    if not DEIM.exists():
        subprocess.run(['git', 'clone', '--depth', '1', SPEC['upstream']['deim_repo'], str(DEIM)], check=True)
    if git(DEIM, 'status', '--porcelain', '-uno'):
        raise RuntimeError('official DEIM checkout contains tracked edits')
    version = git(DEIM, 'rev-parse', 'HEAD')
    rows = official_weight_urls()
    work = RUN / 'official_weights'
    work.mkdir()
    attempts = []
    for row in rows:
        path = work / row['filename']
        url = f'https://drive.usercontent.google.com/download?id={row["drive_id"]}&export=download&confirm=t'
        candidate = path.with_suffix('.part')
        command = ['curl', '--fail', '--location', '--silent', '--show-error', '--connect-timeout', '15',
                   '--max-time', '180', '--output', str(candidate), url]
        response = subprocess.run(command, text=True, capture_output=True)
        size = candidate.stat().st_size if candidate.is_file() else 0
        magic = b''
        if size:
            with candidate.open('rb') as handle:
                magic = handle.read(4)
        if response.returncode == 0 and size > 10_000_000 and magic[:2] in (b'PK', b'\x80\x02'):
            candidate.rename(path)
            result = dict(row, status='AVAILABLE', checkout_commit=version, checkpoint_path=str(path),
                          checkpoint_url=url, checkpoint_sha256=sha(path), checkpoint_bytes=size,
                          training_data='official Model Zoo COCO detector weights', previous_attempts=attempts)
            write(RUN / 'upstream_receipt.json', result)
            print(result['variant'], result['checkpoint_sha256'], flush=True)
            return
        attempts.append(dict(row, checkpoint_url=url, returncode=response.returncode, bytes=size,
                             reason=response.stderr.strip() or 'not an accessible binary checkpoint'))
        print(row['variant'], attempts[-1]['reason'], flush=True)
    write(RUN / 'upstream_receipt.json', dict(status='BLOCKED_OFFICIAL_WEIGHTS_UNAVAILABLE',
                                             attempts=attempts, checkout_commit=version))
    raise RuntimeError('all three official COCO checkpoints were unavailable')


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(RUN / 'stage_a0.json')['status'] != 'COMPLETED':
        raise RuntimeError('Stage A asset preparation is CPU-only and requires verified A0')
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('data', 'upstream'))
    if parser.parse_args().action == 'data':
        inventory()
        annotations()
    else:
        obtain_weights()
