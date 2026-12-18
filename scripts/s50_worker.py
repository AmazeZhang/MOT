"""One isolated CPU initializer or UUID-bound S50 worker."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from s50_runtime import DET_PY, RUN, now, read_json, restrict_opens, sha256_file, spec, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('operation', choices=['init','smoke_fit','smoke_parity','fit','cal','dev','profile'])
    ap.add_argument('attempt', type=Path)
    ap.add_argument('--arm')
    ap.add_argument('--physical', type=int)
    ap.add_argument('--uuid')
    ap.add_argument('--profile_path', type=Path)
    a = ap.parse_args()
    assert Path(__import__('sys').executable) == DET_PY and a.attempt.is_relative_to(RUN)
    a0 = a.attempt / 'stage_a0'
    if a.operation == 'init':
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        from s50_fit import freeze_inits
        freeze_inits(a0)
        return

    def audit_scope():
        nonlocal a0
        if a.operation in ('fit','smoke_fit','cal'):
            train = read_json(a0 / 'train_inventory.json')
            allowed = train['train40_calibration_suffixes'] if a.operation == 'cal' else train['sequences']['train']
            restrict_opens(a.operation, allowed, a.attempt)
        else:
            restrict_opens('profile' if a.operation=='profile' else 'infer', (), a.attempt)
    audit_scope()
    from s47v2_runtime import verify_cuda_mapping
    import torch
    from s50_fit import fit, reset
    from s50_online import calibrate, evaluate, profile, smoke_parity

    props = verify_cuda_mapping(a.physical, a.uuid)
    reset()
    device = torch.device('cuda:0')
    record_path = a.attempt / 'device_receipts' / f'{a.operation}_{a.arm or "all"}_gpu{a.physical}.json'
    assert not record_path.exists()
    write_json(record_path, {'at': now(), 'physical_index': a.physical, 'uuid': a.uuid, 'name': props.name,
        'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'logical': 'cuda:0',
        'cuda_device_order': os.environ['CUDA_DEVICE_ORDER'], 'total_memory_bytes': props.total_memory})
    if a.operation == 'smoke_fit':
        for arm in spec()['model']['train']:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            result = fit(arm, a.attempt / 'stage_a1' / 'fits' / arm, a0, device, True)
            print('SMOKE', arm, result['steps'], result['steady_seconds_per_step'], flush=True)
    elif a.operation == 'smoke_parity':
        write_json(a.attempt / 'stage_a1' / 'prefix_parity.json', smoke_parity(a.attempt / 'stage_a1' / 'fits', device))
    elif a.operation == 'fit':
        fit(a.arm, a.attempt / 'stage_b' / 'fits' / a.arm, a0, device, False)
    elif a.operation == 'cal':
        calibrate(a.arm, a.attempt / 'stage_c' / 'calibration' / a.arm, a0, a.attempt / 'stage_b' / 'fits', device)
    elif a.operation == 'dev':
        evaluate(a.arm, a.attempt / 'stage_c' / 'rollouts' / a.arm, a0, a.attempt / 'stage_b' / 'fits',
                 a.attempt / 'stage_c' / 'calibration', device)
    else:
        profile(a.arm, a.profile_path, a0, a.attempt / 'stage_b' / 'fits', a.attempt / 'stage_c' / 'calibration', device)


if __name__ == '__main__':
    main()
