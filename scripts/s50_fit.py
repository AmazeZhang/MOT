"""Isolated S50 pairs, shared initialization, and exact six-epoch fitting."""
from __future__ import annotations

from collections import Counter
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

import s26_detector as detector
import s26_trackers as native
import s50_source as source
from s50_runtime import raw_digest, read_json, sha256_file, spec, write_json

SEED = 73
AUX_ARMS = ('POOL', 'BAG', 'LOCAL', 'FULL')


def reset():
    native.SEED = detector.SEED = SEED
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)


class PairModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.b2 = native.build_pair_model(native.B2_PAFPN)
        self.head = source.SourceHead(arm) if arm in source.ARMS else None


class TrainPairs(native.PairTrainDataset):
    def __init__(self, folder):
        inv = read_json(folder / 'train_inventory.json')
        tails = inv['train40_calibration_suffixes']
        assert tails == spec()['data']['calibration']
        self.kind = 'pafpn'
        self.data, self.fit, self.calibration = {}, [], {}
        for seq, meta in sorted(inv['sequences']['train'].items()):
            gt = Path(meta['path']) / 'gt/gt.txt'
            assert sha256_file(gt) == meta['gt_sha256'], gt
            reader = native.FeatureReader('train', seq, kind=self.kind, min_conf=None)
            self.data[seq] = (reader, native.gts(gt))
            frames = reader.frames
            end = tails[seq][0] - 1 if seq in tails else frames
            self.fit.extend((seq, frame) for frame in range(native.MAX_GAP + 1, end + 1, native.FRAME_STRIDE)
                            if reader.offsets[frame] > reader.offsets[frame - 1])
            if seq in tails:
                self.calibration[seq] = tuple(tails[seq])
        assert self.fit == [tuple(row) for row in read_json(folder / 'fit_index.json')]
        assert self.calibration == {s: tuple(pair) for s, pair in tails.items()}
        assert len(self.data) == 32 and not set(self.data) & set(spec()['data']['dev'])


def initialization():
    b2, heads = {}, {}
    row = {}
    for arm in spec()['model']['train']:
        reset()
        m = PairModel(arm)
        b2[arm] = raw_digest(*(v.detach().contiguous().numpy() for v in m.b2.state_dict().values()))
        if m.head is not None:
            heads[arm] = raw_digest(*(v.detach().contiguous().numpy() for v in m.head.state_dict().values()))
        row[arm] = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert len(set(b2.values())) == len(set(heads.values())) == 1
    assert row == {a: 356482 if a == 'B2' else 372866 for a in b2}
    return {'b2_digests': b2, 'head_digests': heads, 'parameters': row}


def derived_objective():
    """Patch three local points of frozen pair_objective, retaining all base loss lines."""
    text = inspect.getsource(native.pair_objective)

    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new, 1)

    replace('def pair_objective(model, sample, generator, dev):',
            'def s50_pair_objective(model, sample, generator, dev, head, twins):')
    replace('    feat, logits, _ = model.encode(ex["tokens"], boxes, ex["groups"])',
            '    spatial, feat, logits = encode_spatial(model, ex["tokens"], boxes, ex["groups"])')
    replace('        score = combine_scores(*parts, DEFAULT_CALIBRATION[0])',
            '        additive = head(spatial[query], feat[query], logits[query], mem)\n'
            '        score = combine_scores(*parts, DEFAULT_CALIBRATION[0]) + additive\n'
            '        losses["additive_abs"] = additive.abs().mean().detach()')
    replace('    return sum(PAIR_WEIGHTS[k] * v for k, v in losses.items()), losses',
            '    base = sum(PAIR_WEIGHTS[k] * losses[k] for k in PAIR_WEIGHTS)\n'
            '    auxiliary, response = auxiliary_parts(head, model, ex["tokens"][query], boxes[query], mem, twins)\n'
            '    losses["source_ce_weighted"] = (auxiliary - 0.10 * response).detach()\n'
            '    losses["paired_mse"] = response.detach()\n'
            '    losses.setdefault("additive_abs", zero.detach())\n'
            '    return base + auxiliary, losses')
    return text


def auxiliary_parts(head, model, tokens, boxes, memory, twins):
    if head.arm != 'FULL' or twins is None:
        return source.paired_training_loss(head, model, tokens, boxes, memory, twins), memory.new_zeros(())
    called = []
    original = source.intervention_loss

    def record(*args):
        result = original(*args)
        called.append(result)
        return result

    source.intervention_loss = record
    try:
        loss = source.paired_training_loss(head, model, tokens, boxes, memory, twins)
    finally:
        source.intervention_loss = original
    result, = called
    return loss, result


def patched_objective(folder):
    derived = derived_objective()
    p = folder / 's50_pair_objective_effective.py'
    assert p.read_text() == derived
    ns = {**native.__dict__, 'encode_spatial': source.encode_spatial, 'auxiliary_parts': auxiliary_parts}
    exec(compile(derived, str(p), 'exec'), ns)
    return ns['s50_pair_objective']


def freeze_inits(folder):
    write_json(folder / 'initialization.json', initialization())
    (folder / 's50_pair_objective_effective.py').write_text(derived_objective(), encoding='utf-8')


def load_model(arm, dest, dev):
    parent = spec()['model']['reuse'].get(arm, arm)
    record = read_json(dest / parent / 'summary.json')
    path = dest / parent / 'final.pt'
    assert sha256_file(path) == record['checkpoint_sha256']
    model = PairModel(parent)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.to(dev).eval(), record['checkpoint_sha256']


def check_probe(m, data, objective, dev):
    for seq, f in data.fit:
        sample = data.sample(seq, f, 1)
        twins = source.make_twins(sample['positives'], SEED, 1, int(seq[-4:]), f)
        if twins is not None:
            break
    else:
        raise RuntimeError('No eligible FULL paired sample in sorted fit index')
    loss, bits = objective(m.b2, sample, random.Random(SEED + 19), dev, m.head, twins)
    g = torch.autograd.grad(loss, list(m.parameters()), allow_unused=True)
    buckets = {}
    for (name, _), grad in zip(m.named_parameters(), g):
        group = 'b2' if name.startswith('b2.') else name
        value = 0.0 if grad is None else float(grad.norm().detach())
        assert math.isfinite(value)
        buckets[group] = buckets.get(group, 0.0) + value ** 2
    assert all(value > 0 for value in buckets.values()) and len(buckets) == 3
    observed = {k: float(v.detach()) for k, v in bits.items()}
    assert all(math.isfinite(v) for v in observed.values())
    assert all(observed[k] > 0 for k in ('source_ce_weighted', 'paired_mse', 'additive_abs')), observed
    return {'sequence': seq, 'frame': f, 'control': 'first eligible fit sample in lexical order at epoch 1',
            'views': len(twins.mask) * 2, 'components': observed,
            'grad_norms': {k: math.sqrt(v) for k, v in buckets.items()}}


def fit(arm, dest, a0, device, smoke):
    assert arm in spec()['model']['train']
    dest.mkdir(parents=True, exist_ok=False)
    lock = read_json(a0 / 'input_lock.json')
    assert sha256_file(a0 / 'train_inventory.json') == lock['train_inventory_sha256']
    assert sha256_file(a0 / 'fit_index.json') == lock['fit_index_sha256']
    reset()
    dataset = TrainPairs(a0)
    model = PairModel(arm)
    initial = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    digests = read_json(a0 / 'initialization.json')
    assert raw_digest(*(v.detach().contiguous().numpy() for v in model.b2.state_dict().values())) == digests['b2_digests'][arm]
    if model.head is not None:
        assert raw_digest(*(v.detach().contiguous().numpy() for v in model.head.state_dict().values())) == digests['head_digests'][arm]
    model.to(device).train()
    objective = patched_objective(a0) if model.head is not None else native.pair_objective
    probe = check_probe(model, dataset, objective, device) if arm == 'FULL' and smoke else None
    order = list(dataset.fit)
    if native.BATCH != 3 or native.LR != 3e-4 or native.PAIR_EPOCHS != 6:
        raise RuntimeError('Inherited training recipe conflicts with frozen S50')
    epochs = 1 if smoke else native.PAIR_EPOCHS
    total = 12 if smoke else epochs * math.ceil(len(order) / 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=native.LR, weight_decay=.01)
    augmentation_rng = random.Random(SEED + 19)
    step = samples = 0
    first_times = []
    curves = []
    gaps = Counter()
    t0 = time.monotonic()
    with (dest / 'steps.jsonl').open('x', buffering=1) as stream:
        for epoch in range(1, epochs + 1):
            span = time.monotonic()
            epoch_start, sample_start = step, samples
            rng_start = hashlib.sha256(repr(augmentation_rng.getstate()).encode()).hexdigest()
            original_stream, twins_stream = hashlib.sha256(), hashlib.sha256()
            totals = Counter()
            auxiliary_samples = view_count = copied_tokens = 0
            random.Random(SEED + epoch).shuffle(order)
            for first in range(0, len(order), 3):
                batch = order[first:first + 3]
                optimizer.zero_grad(set_to_none=True)
                step_parts = []
                for seq, frame in batch:
                    ex = dataset.sample(seq, frame, epoch)
                    gaps.update(ex['sampled_gaps'])
                    original_stream.update(f'{seq}/{frame}/{ex["sampled_gaps"]}/'.encode())
                    original_stream.update(ex['predictions'].tobytes())
                    original_stream.update(ex['positives'].tobytes())
                    twins = None
                    if arm in AUX_ARMS:
                        twins = source.make_twins(ex['positives'], SEED, epoch, int(seq[-4:]), frame)
                        twins_stream.update(f'{seq}/{frame}/'.encode())
                        if twins is not None:
                            twins_stream.update(raw_digest(*(x.numpy() for x in twins)).encode())
                            auxiliary_samples += 1
                            view_count += 2 * len(twins.mask)
                            copied_tokens += 2 * int(twins.mask.sum())
                    if model.head is None:
                        loss, pieces = objective(model.b2, ex, augmentation_rng, device)
                    else:
                        loss, pieces = objective(model.b2, ex, augmentation_rng, device, model.head, twins)
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError(f'Nonfinite {arm} loss at step {step + 1}')
                    (loss / len(batch)).backward()
                    step_parts.append({'loss': float(loss.detach()), **{k: float(v.detach()) for k, v in pieces.items()}})
                grad = float(nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True))
                optimizer.step()
                step += 1
                samples += len(batch)
                lr = native.LR * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / total)))
                optimizer.param_groups[0]['lr'] = lr
                means = {k: sum(p[k] for p in step_parts) / len(step_parts) for k in step_parts[0]}
                totals.update(means)
                totals['grad_norm'] += grad
                dt = time.monotonic() - t0
                stream.write(json.dumps({'epoch': epoch, 'step': step, 'samples': samples, 'lr': lr, 'grad_norm': grad,
                                         'elapsed_seconds': dt, **means}, allow_nan=False) + '\n')
                if step <= 12:
                    first_times.append(dt)
                if step % 400 == 0:
                    write_json(dest / 'heartbeat.json', {'at': __import__('s50_runtime').now(), 'epoch': epoch,
                        'step': step, 'planned_steps': total, 'samples': samples, 'last_grad_norm': grad})
                    print(f'{arm} epoch {epoch} step {step}/{total}', flush=True)
                if smoke and step == total:
                    break
            steps = step - epoch_start
            curves.append({'epoch': epoch, 'optimizer_steps': steps, 'cumulative_steps': step,
                'samples': samples - sample_start, 'cumulative_samples': samples, 'lr_after': lr,
                'raw_sample_stream_sha256': original_stream.hexdigest(),
                'augmentation_rng_before_sha256': rng_start,
                'augmentation_rng_after_sha256': hashlib.sha256(repr(augmentation_rng.getstate()).encode()).hexdigest(),
                'auxiliary_stream_sha256': twins_stream.hexdigest() if arm in AUX_ARMS else None,
                'auxiliary_samples': auxiliary_samples, 'views': view_count, 'copied_tokens': copied_tokens,
                'elapsed_seconds': time.monotonic() - span, **{k: v / steps for k, v in totals.items()}})
            write_json(dest / f'epoch_{epoch}.json', curves[-1])
    assert step == total
    if not smoke:
        assert samples == len(order) * epochs and set(gaps) == set(range(1, 13))
    torch.cuda.synchronize(device)
    peak = int(torch.cuda.max_memory_allocated(device))
    reserved = int(torch.cuda.max_memory_reserved(device))
    elapsed = time.monotonic() - t0
    model.cpu()
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    update_by_name = {k: int((v.detach() != initial[k]).sum()) for k, v in model.named_parameters()}
    cp = dest / 'final.pt'
    torch.save(model.state_dict(), cp)
    mirror = PairModel(arm)
    mirror.load_state_dict(torch.load(cp, weights_only=True, map_location='cpu'), strict=True)
    assert all(torch.equal(v, mirror.state_dict()[k]) for k, v in model.state_dict().items())
    receipt = {'status': 'COMPLETED', 'arm': arm, 'smoke': smoke, 'epochs': epochs, 'steps': step, 'samples': samples,
        'fit_items': len(order), 'checkpoint_sha256': sha256_file(cp), 'steps_log_sha256': sha256_file(dest / 'steps.jsonl'),
        'reload_exact': True, 'selection': '12-step engineering only' if smoke else 'fixed epoch 6',
        'training_seconds': elapsed, 'peak_vram_allocated_bytes': peak, 'peak_vram_reserved_bytes': reserved,
        'sampled_gaps': gaps, 'b2_initial_digest': digests['b2_digests'][arm],
        'head_initial_digest': digests['head_digests'].get(arm), 'parameters': digests['parameters'][arm],
        'parameters_with_changed_values': sum(update_by_name.values()), 'changed_values_by_parameter': update_by_name,
        'steady_seconds_per_step': (first_times[-1] - first_times[3]) / 8,
        'gradient_probe': probe, 'curves': curves}
    write_json(dest / 'summary.json', receipt)
    return receipt
