"""Frozen S27 identities, UUID-scoped guard, and immutable run helpers."""

from datetime import datetime
import os
import shutil

from s27_prepare import ROOT, PROTOCOL, S26, SPEC, read as read, sha
from s26_assets import write
import s26_guard as guard

RUN = S26.parent / SPEC['protocol_id']
REPORT = ROOT / SPEC['report_directory']
PART1 = ('B1_PAFPN_RT', 'B2_PAFPN_RT')
PART2 = ('YOLOX_MOTIP_BASE_V2', 'YOLOX_VDA_MOTIP_OUR_V2')
B0 = 'B0_OCSORT_USEBYTE'
MOTION = 'B0_KALMAN_MATCHED'
SEEDS = (13, 37, 73)
GPU = (1, 2, 3, 4, 6, 7)
ENV = guard.ENV
SCORER = guard.SCORER

# Bind the existing monitor to this run only. Detector/cache modules retain S26 paths.
guard.RUN = RUN
guard.SPEC = SPEC
old_environment = guard.env_for


def environment(cards=(), extra=None):
    env = old_environment(cards)
    env['PYTHONPATH'] = f"{ROOT / 'scripts'}:{S26 / 'python_deps'}:{env['PYTHONPATH']}"
    if extra:
        env.update(extra)
    return env


guard.env_for = environment
original_disk_usage = guard.disk_usage


def disk_usage(fresh=False):
    result = dict(original_disk_usage(fresh=fresh))
    from pathlib import Path
    submission = Path(SPEC['model_and_training_policy']['part1_pafpn_rt_multiseed']['test35_submissions_dir'])
    result['used_bytes'] += sum(p.stat().st_size for p in submission.glob('*') if p.is_file())
    return result


guard.disk_usage = disk_usage
command = guard.command
launch = guard.launch
parallel = guard.parallel
cpu = guard.cpu
resources = guard.resources
distribute = guard.distribute


def now():
    return datetime.now().astimezone().isoformat()


def key(arm, seed):
    return f'{arm}_s{seed}'


def condition_root(seed):
    return RUN / 'conditions' / f'seed{seed}'


def initialize():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('controller and input audit require CUDA disabled')
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'stage_a0.json').exists():
        raise RuntimeError('S27 attempt already initialized')
    write(RUN / 'stage_a0.json', dict(begin=now(), status='RUNNING', protocol_sha256=sha(PROTOCOL)))
    shutil.copyfile(PROTOCOL, RUN / 'protocol_runtime.yaml')
    for seed in SEEDS:
        dest = condition_root(seed)
        dest.mkdir(parents=True)
        for name in ('input_inventory.json', 'stage_b_detector_gate.json'):
            shutil.copyfile(S26 / name, dest / name)
    write(RUN / 'amendment_v2.json', dict(test_frames=38551, previous_frames=38448,
          authorized='user instructed official frame coverage and disclosure', changed_before_s27_cuda=True))


def freeze(label, names, extras=None):
    dest = RUN / 'sources' / label
    records = {}
    for name in names:
        source = ROOT / 'scripts' / f'{name}.py'
        target = dest / 'scripts' / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        records[str(source.relative_to(ROOT))] = sha(target)
    write(RUN / f'{label}_lock.json', dict(at=now(), sources=records, extra=extras or {},
                                          protocol_sha256=sha(PROTOCOL)))
    return records
