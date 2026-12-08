#!/usr/bin/env python3
"""S25 UUID-scoped execution with kernel, disk and total compute monitoring."""

from contextlib import ExitStack
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from run_s16_guarded import terminate_group
from run_s16_stage_a import kernel_gpu_errors
from s22_guard import BOOT_ID, hardware_mapping, target_state
from s25_assets import ROOT, RUN, SPEC, read, sha, write


ENV = '/home/imc/anaconda3/envs/mot-det/bin/python'
SCORER = '/media/imc/data/mot-data/envs/s01-motip/bin/python'
GPU = tuple(SPEC['gpu_safety']['physical_gpu_allowed'])
UUID = SPEC['gpu_safety']['six_gpu_uuids']
GIB = 1024 ** 3


def now():
    return datetime.now().astimezone().isoformat()


def started():
    return datetime.fromisoformat(read(RUN / 'stage_a0.json')['begin']).timestamp()


def resources():
    elapsed = time.time() - started()
    seconds = 0
    for attempt in (RUN / 'guards').glob('*/launch.json'):
        data = read(attempt)
        end = attempt.with_name('result.json')
        cost = read(end)['gpu_seconds'] if end.exists() else (time.time() - data['started_epoch']) * len(data['physical'])
        seconds += cost
    return dict(wall_hours=elapsed / 3600, gpu_hours=seconds / 3600)


def assert_budget():
    budget = SPEC['budgets']
    usage = resources()
    if usage['wall_hours'] >= budget['hard_stop_wall_hours'] or usage['gpu_hours'] >= budget['hard_stop_gpu_hours']:
        raise RuntimeError(f'S25 hard compute budget exceeded: {usage}')
    used = int(subprocess.check_output(['du', '-sb', str(RUN)], text=True).split()[0])
    free = shutil.disk_usage(RUN).free
    if used >= budget['extra_storage_gib_max'] * GIB or free < budget['minimum_remaining_free_gib'] * GIB:
        raise RuntimeError('S25 new run storage budget exceeded')


def env_for(cards=()):
    deps = RUN / 'python_deps'
    return os.environ | dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=','.join(UUID[i] for i in cards),
                             OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONPATH=str(deps))


def command(module, *args, ddp=None, python=ENV):
    torchrun = ['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node', str(ddp)] if ddp else []
    return [python, *torchrun, str(ROOT / 'scripts' / f'{module}.py'), *map(str, args)]


def healthy(mapping, boot):
    if BOOT_ID.read_text().strip() != boot or hardware_mapping() != mapping:
        raise RuntimeError('system boot or GPU PCI/UUID mapping changed during S25')
    issues = kernel_gpu_errors(started())
    if issues:
        raise RuntimeError(f'new kernel GPU events: {issues[-6:]}')


def idle(index, check_utilization=True):
    card = target_state(index)
    if card['compute_apps'] or card['memory_used_mib'] > 256 or (check_utilization and card['utilization_percent']):
        raise RuntimeError(f'physical GPU {index} is busy: {card}')
    return card


def launch(run_id, cards, argv):
    cards = tuple(cards)
    if not cards or tuple(sorted(set(cards))) != cards or any(i not in GPU for i in cards):
        raise RuntimeError(f'GPU attempt outside S25 fixed whitelist: {cards}')
    if GPU != (1, 2, 3, 4, 6, 7) or SPEC['gpu_safety']['physical_gpu_forbidden'] != [0, 5]:
        raise RuntimeError('S25 visibility protocol differs from the quarantined-node configuration')
    base = RUN / 'guards'
    base.mkdir(exist_ok=True)
    record = base / run_id
    record.mkdir()
    worker, launched = None, None
    status, reason = 'FAILED', None
    with ExitStack() as locks:
        try:
            for card in cards:
                mutex = locks.enter_context((base / f'.gpu{card}.lock').open('a'))
                fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
            boot = BOOT_ID.read_text().strip()
            mapping = hardware_mapping()
            healthy(mapping, boot)
            assert_budget()
            states = [idle(index) for index in cards]
            if any(card['uuid'] != UUID[index] for card, index in zip(states, cards)):
                raise RuntimeError('recorded GPU UUID differs from the frozen allowlist')
            env = env_for(cards)
            launched = time.time()
            write(record / 'launch.json', dict(run_id=run_id, physical=cards, command=argv, gpu_states=states,
                CUDA_VISIBLE_DEVICES=env['CUDA_VISIBLE_DEVICES'], CUDA_DEVICE_ORDER='PCI_BUS_ID', started_epoch=launched,
                logical_to_physical=list(enumerate(cards)), checked_at=now(), boot=boot,
                source_sha256={arg:sha(Path(arg)) for arg in argv if arg.endswith('.py') and Path(arg).is_file()}))
            with (record / 'stdout.log').open('xb') as out:
                worker = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                while worker.poll() is None:
                    healthy(mapping, boot)
                    assert_budget()
                    time.sleep(4)
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, argv)
            healthy(mapping, boot)
            deadline = time.monotonic() + SPEC['gpu_safety']['postflight_utilization_only_retry_seconds']
            while True:
                post = [idle(i, check_utilization=False) for i in cards]
                if not any(row['utilization_percent'] for row in post):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('GPU-only utilization did not settle after S25 attempt')
                time.sleep(2)
            write(record / 'postflight.json', dict(status='PASS', states=post, checked_at=now()))
            status = 'COMPLETED'
        except BaseException as error:
            reason = str(error)
            if worker is not None and worker.poll() is None:
                terminate_group(worker)
            raise
        finally:
            elapsed = time.time() - launched if launched else 0.
            write(record / 'result.json', dict(status=status, reason=reason, physical=cards, ended_at=now(),
                gpu_seconds=elapsed * len(cards), elapsed_seconds=elapsed, exit_code=worker.poll() if worker else None))


def cpu(label, argv):
    with (RUN / f'{label}.log').open('xb') as out:
        subprocess.run(argv, env=env_for(), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)
