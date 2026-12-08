#!/usr/bin/env python3
"""Build and verify the frozen S25 CPU-only archives without moving source files."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/media/imc/data/mot-data')
RUN = DATA / 'runs/s25_deim_vda_motip_e2e_20261208'
OUT = DATA / 'backups/mot_thesis_archive_20261208'
S21, S22B, S23, S24 = (DATA / 'runs' / name for name in (
    's21_clean_yolox_foundation_v2_20261207', 's22b_scheme_x_vit_vda_v2_20261207',
    's23_b2_confirm_and_scale_20261208', 's24_recal_test35_and_sportsmot_20261208'))
GIB = 1024 ** 3


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def core_files():
    files = {}
    def add(dest, source, want=None):
        if dest in files:
            raise RuntimeError(f'duplicate archive member {dest}')
        files[dest] = (source, want)

    add('02_detector_weights/s21_yolox_mot17ch_train32_clean_final.pth',
        S21 / 'attempts/s21_b_mot17ch_v1/final.pth', 'fdc735fba619')
    group = '03_association_weights/dancetrack_core_3seeds'
    for name, run, trial, digest in (
        ('B1_WHOLEBOX_VIT_s13', S22B, 's22b_b_train1_v1', '02fb1f22579e'),
        ('B2_VDA_MASK_ONLY_s13', S22B, 's22b_b_train2_v1', '71481188d15e'),
        ('B1_WHOLEBOX_VIT_s37', S23, 's23_b_train00_v1', 'fa2f5cd86ef3'),
        ('B2_VDA_MASK_ONLY_s37', S23, 's23_b_train01_v1', 'aa3212a722f7'),
        ('B1_WHOLEBOX_VIT_s73', S23, 's23_b_train02_v1', '954c22b61815'),
        ('B2_VDA_MASK_ONLY_s73', S23, 's23_b_train03_v1', 'a88b541b57c1'),
    ):
        add(f'{group}/{name}.pt', run / 'train' / trial / 'final.pt', digest)
    group = '03_association_weights/dancetrack_s23_ablations_and_long'
    for index, (name, digest) in enumerate((
        ('B2_MASK_POOL_UNIFORM_MEM_s13', '7d52960c1a1f'),
        ('B2_QMEM_ONLY_WHOLEBOX_s13', '15894d9a1749'),
        ('B1_LONG_s13', '5c9e6315d1ae'), ('B2_LONG_s13', '4efaf67c70bf'),
    ), 4):
        add(f'{group}/{name}.pt', S23 / f'train/s23_b_train{index:02d}_v1/final.pt', digest)
    group = '03_association_weights/sportsmot_indomain_3seeds'
    for name, digest in (
        ('B1_WHOLEBOX_VIT_s13', 'b7b16ad4192c'), ('B1_WHOLEBOX_VIT_s37', '74888e7bcb11'),
        ('B1_WHOLEBOX_VIT_s73', 'ab13073ffcfc'), ('B2_VDA_MASK_ONLY_s13', '47295471f561'),
        ('B2_VDA_MASK_ONLY_s37', '78a954a971d7'), ('B2_VDA_MASK_ONLY_s73', '3ae593a0bf2a'),
    ):
        add(f'{group}/{name}.pt', S24 / 'sports_training' / name / 'final.pt', digest)

    plan = (ROOT / 'docs/backup_archive_plan_20261208.md').read_text()
    zips = dict(re.findall(r'([A-Za-z0-9_]+_STRICT_HIGH_EMIT\.zip)\s+# ([a-f0-9]{12})', plan))
    if len(zips) != 9:
        raise RuntimeError('backup must contain the nine named test35 ZIPs')
    for name, digest in zips.items():
        add(f'04_test35_codabench_submissions/{name}', DATA / 'submissions/s24' / name, digest)

    group = '05_final_trajectories_and_locks'
    for run, label, globs in (
        (S23, 's23_runtime_and_calibration_jsons', ('runtime_lock.json', 'calibration/*/summary.json', 'official_*/score_bundle.json')),
        (S24, 's24_runtime_and_calibration_jsons', ('phase_b_gate.json', 'phase2_runtime_lock.json',
         'sports_storage_v2_lock.json', 'calibration/*/summary.json', 'sports_calibration/*/summary.json', 'official/*/bundle.json')),
    ):
        for pattern in globs:
            paths = sorted(run.glob(pattern))
            if not paths:
                raise RuntimeError(f'missing backup source {run}/{pattern}')
            for source in paths:
                add(f'{group}/{label}/{source.relative_to(run)}', source)
    tracks = sorted(S24.glob('trackers/val/s24_b_val_strict_high_emit_*/*.txt'))
    tracks += sorted(S24.glob('trackers/sports_val/s24_sports_*/*.txt'))
    if len(tracks) != 8 * 25 + 15 * 45:
        raise RuntimeError(f'unexpected S24 final trajectory count: {len(tracks)}')
    for source in tracks:
        add(f'{group}/s24_val25_and_sportsmot_trackers/{source.relative_to(S24 / "trackers")}', source)
    return files


def optional_files():
    files = {
        'weights/s21_yolox_coco_ext24_clean_final.pth': (S21 / 'attempts/s21_b_cocoext_v1/final.pth', '9453d19f9622'),
        'weights/yolox_x_coco.pth': (DATA / 'weights/yolox/yolox_x_coco.pth', '6ad4cc404c04'),
        'weights/bytetrack_x_mot17.pth.tar': (DATA / 'weights/yolox/bytetrack_x_mot17.pth.tar', 'e3945f3523fd'),
        'weights/vit_b_16-c867db91.pth': (DATA / 'weights/s22b/vit_b_16-c867db91.pth', 'c867db91d3e1'),
    }
    for run, patterns in (
        (S21, ('attempts/s21_c_*/cache/*/detections.csv', 'attempts/s21_c_*/cache/*/summary.json')),
        (S23, ('detections/*/detections.csv', 'detections/*/summary.json')),
        (S24, ('external/*/*/detections/*/detections.csv', 'external/*/*/detections/*/summary.json')),
    ):
        for pattern in patterns:
            for source in sorted(run.glob(pattern)):
                files[f'detector_caches/{run.name}/{source.relative_to(run)}'] = (source, None)
    return files


def inspect(files):
    digests = {}
    for dest, (source, want) in files.items():
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f'missing regular archive source: {source}')
        actual = sha(source)
        if want is not None and not actual.startswith(want):
            raise RuntimeError(f'backup prefix mismatch {source}: expected {want}, observed {actual}')
        digests[dest] = actual
    return digests


def verify_tar(path, root, manifest):
    matched = set()
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if member.isdir():
                continue
            name = Path(member.name)
            key = str(name.relative_to(root))
            if not member.isfile() or key not in manifest or key in matched:
                raise RuntimeError(f'unexpected archive member: {name}')
            record = manifest[key]
            payload = archive.extractfile(member)
            if member.size != record['bytes'] or hashlib.file_digest(payload, 'sha256').hexdigest() != record['sha256']:
                raise RuntimeError(f'archived member differs: {key}')
            matched.add(key)
    if matched != set(manifest):
        raise RuntimeError('archive member roster incomplete')


def build(staging, name, files, commit, repository=False):
    verified = inspect(files)
    work = staging / name
    work.mkdir()
    records = {}
    for key, (source, _) in files.items():
        target = work / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        records[key] = dict(source=str(source), bytes=target.stat().st_size, sha256=verified[key])
    if repository:
        key = '01_repo_snapshot/MOT_repo_head.tar'
        target = work / key
        target.parent.mkdir()
        subprocess.run(['git', 'archive', '--format=tar', f'--output={target}', commit], cwd=ROOT, check=True)
        records[key] = dict(source=f'git archive {commit}', bytes=target.stat().st_size, sha256=sha(target))
    manifest = work / '00_MANIFEST_AND_SHA256.txt'
    lines = [f'Git HEAD {commit}', f'Archive date {datetime.now().astimezone().isoformat()}', 'sha256\tbytes\tmember\tsource']
    lines.extend(f"{row['sha256']}\t{row['bytes']}\t{key}\t{row['source']}" for key, row in sorted(records.items()))
    manifest.write_text('\n'.join(lines) + '\n')
    records[manifest.name] = dict(bytes=manifest.stat().st_size, sha256=sha(manifest))
    archive = OUT / f'{name}.tar.gz'
    pending = staging / archive.name
    subprocess.run(['tar', '-I', 'gzip -3', '-cf', str(pending), '-C', str(staging), name], check=True)
    verify_tar(pending, name, records)
    if shutil.disk_usage(DATA).free < 50 * GIB:
        raise RuntimeError('free disk below frozen Stage A0 minimum')
    pending.rename(archive)
    result = dict(path=str(archive), bytes=archive.stat().st_size, sha256=sha(archive), validated_members=len(records))
    print(json.dumps(result), flush=True)
    return result


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Stage A0 requires explicit CPU-only visibility')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if shutil.disk_usage(DATA).free < 52 * GIB:
        raise RuntimeError('insufficient room for Stage A0 staging and frozen free space')
    RUN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True)
    staging = OUT / '.stage_a0_v1_staging'
    staging.mkdir()
    begin = datetime.now().astimezone().isoformat()
    results = [build(staging, 'mot_core_thesis_bundle_20261208', core_files(), commit, repository=True)]
    if shutil.disk_usage(DATA).free >= 65 * GIB:
        results.append(build(staging, 'mot_optional_aux_weights_and_dets_20261208', optional_files(), commit))
    sums = OUT / 'SHA256SUMS.txt'
    sums.write_text(''.join(f"{record['sha256']}  {Path(record['path']).name}\n" for record in results))
    subprocess.run(['sha256sum', '--check', sums.name], cwd=OUT, check=True)
    shutil.rmtree(staging)
    (RUN / 'stage_a0.json').write_text(json.dumps(dict(status='COMPLETED', begin=begin,
        end=datetime.now().astimezone().isoformat(), gpu_used=False, git_head=commit, archives=results,
        checksums=str(sums), free_bytes=shutil.disk_usage(DATA).free), indent=2) + '\n')


if __name__ == '__main__':
    main()
