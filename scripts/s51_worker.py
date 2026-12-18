"""S51 GPU worker using the frozen S26 and S34 implementations."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import math
import random
import shutil
import time

import numpy as np
import torch

import s26_detector as detector
import s26_trackers as previous
from s34_ablation_model import AblationTemporalAssociation
from s34_common import worker_device
from s34_worker_b import _physical_prefix_check, _setup_strict_calibration
from s51_common import (
    ARM_CONFIG, LEARNED, PROTOCOL_SHA, S26, gt_boundary, now, read_json, sha,
    validate_attempt, write_json,
)
from s51_preflight_inputs import separated_smoke_boxes


K0 = 'PAFPN_B2_K0'


def configure(root, seed):
    root.mkdir(parents=True, exist_ok=False)
    for name in ('input_inventory.json', 'stage_b_detector_gate.json'):
        shutil.copyfile(S26 / name, root / name)
    previous.RUN = root
    previous.SEED = detector.SEED = seed
    previous.PAIR_ARMS = (*previous.PAIR_ARMS, *ARM_CONFIG)
    previous.ALL_LEARNED = (*previous.ALL_LEARNED, *ARM_CONFIG)
    previous.ALL_ARMS = (previous.B0, *previous.ALL_LEARNED)
    native_build = previous.build_pair_model

    def model(name):
        if name in ARM_CONFIG:
            return AblationTemporalAssociation(256, **ARM_CONFIG[name])
        return native_build(name)
    previous.build_pair_model = model
    _setup_strict_calibration(previous)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert len(previous.CALIBRATION_GRID) == 27 and previous.PAIR_EPOCHS == 6 and previous.BATCH == 3


def compare(left, right):
    return max(float((a-b).abs().max()) for a, b in zip(left, right) if a.numel())


def smoke(root, physical, dev):
    started = time.monotonic()
    original = previous.build_pair_model(previous.B2_PAFPN).to(dev)
    wide = AblationTemporalAssociation(256, True, True, 3).to(dev)
    small = previous.build_pair_model(K0).to(dev)
    for model in (wide, small):
        model.load_state_dict(original.state_dict(), strict=True)
    assert sum(p.numel() for p in small.parameters() if p.requires_grad) == 356482
    layout = []
    counter = small.spatial_attention.register_forward_pre_hook(lambda _, args: layout.append(args[1].shape[1]))
    toks = torch.randn(5, 49, 256, device=dev)
    boxes = torch.tensor([[0,0,10,10], [2,2,12,12], [3,4,10,12], [30,30,45,45], [32,32,44,44]], device=dev, dtype=torch.float32)
    groups = torch.zeros(5, device=dev, dtype=torch.long)
    separated = separated_smoke_boxes(boxes)
    with torch.no_grad():
        parity = compare(original.encode(toks, boxes, groups), wide.encode(toks, boxes, groups))
        isolated = compare(small.encode(toks, separated, groups), wide.encode(toks, separated, groups))
    train = previous.PairTrainDataset('pafpn')
    order = list(train.fit)
    random.Random(74).shuffle(order)
    sample = train.sample(*order[0], 1)
    with torch.no_grad():
        a, aparts = previous.pair_objective(original,sample,random.Random(92),dev)
        b, bparts = previous.pair_objective(wide,sample,random.Random(92),dev)
        parity_loss = compare([a, *aparts.values()],[b, *bparts.values()])
    active = {n: torch.zeros_like(p,dtype=torch.bool) for n,p in small.named_parameters()}
    optim = torch.optim.AdamW(small.parameters(),lr=previous.LR,weight_decay=.01)
    generator = random.Random(92)
    values = []
    fit_began = time.monotonic()
    for step in range(12):
        optim.zero_grad(set_to_none=True)
        batch = [previous.pair_objective(small,train.sample(*key,1),generator,dev)[0]
                 for key in order[3*step:3*step+3]]
        loss = torch.stack(batch).mean()
        assert torch.isfinite(loss).item(), 'non-finite smoke training loss'
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(small.parameters(),2.,error_if_nonfinite=True)
        for name, param in small.named_parameters():
            if param.grad is not None:
                active[name].logical_or_(param.grad != 0)
        optim.step()
        optim.param_groups[0]['lr'] = previous.LR * (0.1 + 0.9*0.5*(1+math.cos(math.pi*(step+1)/12)))
        values.append(dict(step=step+1, loss=float(loss.detach()), grad_norm=float(grad_norm)))
    torch.cuda.synchronize(dev)
    fit_seconds = time.monotonic()-fit_began
    counter.remove()
    modules = defaultdict(lambda: dict(trainable=0,nonzero_finite_union=0))
    for name,tensor in active.items():
        block = modules[name.split('.')[0]]
        block['trainable'] += tensor.numel()
        block['nonzero_finite_union'] += int(tensor.sum())
    passed = max(parity, isolated, parity_loss) <= 1e-6 and set(layout) == {4} and all(
        counts['nonzero_finite_union'] > 0 for counts in modules.values())
    write_json(root/'smoke.json', dict(status='PASS' if passed else 'FAIL', at=now(), physical_gpu=physical,
        seed=73, trainable=356482, key_lengths=sorted(set(layout)), gradient_union=modules,
        k3_b2_encode_max=parity,k3_b2_loss_max=parity_loss,no_overlap_k0_k3_max=isolated,
        steps=values, fit_items=len(train.fit), fit_seconds=fit_seconds, elapsed_seconds=time.monotonic()-started,
        estimated_fit_steps=6*math.ceil(len(train.fit)/3), peak_bytes=torch.cuda.max_memory_allocated(dev)))
    if not passed:
        raise RuntimeError('S51 frozen smoke parity/gradient gate failed')


def fit_cal_infer(root,arm,seed,physical,dev):
    previous.train_pair(arm,physical)
    fit = read_json(root/'pair_fit'/arm/'summary.json')
    assert fit['epoch' if 'epoch' in fit else 'epochs'] == 6 and fit['seed'] == seed and fit['reload'] == 'EXACT'
    assert fit['steps'] == 6*math.ceil(fit['fit_items_per_epoch']/3) and fit['samples'] == 6*fit['fit_items_per_epoch']
    previous.calibrate(arm,physical)
    calibration_path=root/'calibration'/arm/'summary.json'
    cal=read_json(calibration_path)
    assert len(cal['candidates']) == 27 and {item['frames'] for item in cal['candidates']} == {640}
    assert cal['checkpoint_sha256'] == fit['checkpoint_sha256'] and not cal['val25_read']
    gt_boundary()
    seqs=sorted(read_json(root/'input_inventory.json')['sequences']['val'])
    previous.eval_val(arm,physical,seqs)
    model, digest=previous.load_trained_model(arm,dev)
    dest=root/'val_trackers'/arm
    prefix=_physical_prefix_check(previous,arm,model,cal['selected'],seqs[0],dest,dev)
    records={seq:read_json(dest/f'{seq}.json') for seq in seqs}
    assert all(rec['gt_read'] is False and rec['checkpoint_sha256'] == digest
               and sha(dest/f'{seq}.txt') == rec['sha256'] for seq,rec in records.items())
    write_json(root/'receipt.json', dict(status='COMPLETED',arm=arm,seed=seed,physical_gpu=physical,at=now(),
        trackers=str(dest),fit=fit,calibration_sha256=sha(calibration_path),calibration=cal['selected'],
        calibration_policy='STRICT_HIGH_EMIT',prefix=prefix,sequences=records,gt_read=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('smoke','fit'))
    parser.add_argument('attempt',type=Path)
    parser.add_argument('arm',choices=ARM_CONFIG)
    parser.add_argument('seed',type=int)
    parser.add_argument('physical',type=int)
    args=parser.parse_args()
    assert (args.arm,args.seed) in LEARNED
    validate_attempt(args.attempt)
    folder = args.attempt / 'stage_a0'
    receipt = read_json(folder / 'preflight.json')
    if (not __debug__ or receipt['status'] != 'PASS_ASSET_LOCKS'
            or receipt['protocol_sha256'] != PROTOCOL_SHA
            or receipt['asset_locks_sha256'] != sha(folder / 'asset_locks.json')):
        raise RuntimeError('Missing or invalid S51 v1.2 A0 evidence')
    if args.action == 'smoke':
        assert (args.arm, args.seed, args.physical) == (K0, 73, 1)
    else:
        smoke_result = read_json(args.attempt / 'stage_a1' / K0 / 'seed_73' / 'smoke.json')
        if smoke_result['status'] != 'PASS' or len(smoke_result['steps']) != 12:
            raise RuntimeError('S51 fit requires a successful 12-step smoke check')
    gpu=worker_device(args.physical)
    gt_boundary('train')
    work=args.attempt/'stage_a1'/args.arm/f'seed_{args.seed}' if args.action=='smoke' else args.attempt/args.arm/f'seed_{args.seed}'
    configure(work,args.seed)
    if args.action=='smoke':
        smoke(work,args.physical,gpu)
    else:
        fit_cal_infer(work,args.arm,args.seed,args.physical,gpu)
