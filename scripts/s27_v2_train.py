"""Train and gate the single S27 MOTIP v2 attempt on real contiguous train40 clips."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from s27_common import RUN, S26, PART2, read, sha, write
from s27_motip import MOTIPv2, OnlineV2, DIM, SLOTS
from s26_trackers import FeatureReader, EMPTY_GT
from s22_train import gts, one_to_one
from s22_model import numpy_iou
from s22b_train import cut_paste
from s26_detector import device_for

LENGTH = 18
ANCHOR_STRIDE = 32
EPOCHS = 16
LR = 3e-4
LOSS_WEIGHTS = dict(identity=1., visibility=.35, separation=.10)


def seed():
    random.seed(13)
    np.random.seed(13)
    torch.manual_seed(13)
    torch.cuda.manual_seed_all(13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False


class Clips:
    def __init__(self):
        self.inventory = read(S26 / 'input_inventory.json')
        self.meta = self.inventory['sequences']['train']
        self.readers, self.truth, self.fit = {}, {}, []
        for seq, meta in sorted(self.meta.items()):
            gt = Path(meta['path']) / 'gt/gt.txt'
            if sha(gt) != meta['gt_sha256']:
                raise RuntimeError('train40 GT changed before MOTIP fitting')
            self.readers[seq] = FeatureReader('train', seq, min_conf=.45)
            self.truth[seq] = gts(gt)
            cutoff = self.inventory['train40_calibration_suffixes'].get(seq, [meta['frames']+1])[0]-1
            self.fit.extend((seq, start) for start in range(1, cutoff-2*(LENGTH-1)+1, ANCHOR_STRIDE))

    def sample(self, item, epoch):
        seq, first = self.fit[item]
        generator = np.random.default_rng([13, epoch, item])
        stride = int(generator.choice([1, 2]))
        frames = []
        reader = self.readers[seq]
        for frame in range(first, first+stride*LENGTH, stride):
            selection = reader.slice_indices(frame, frame)
            boxes = reader.get_boxes(selection)
            roi, query = reader.get_roi_and_query(selection)
            truth = self.truth[seq].get(frame, EMPTY_GT)
            labels = np.full(len(boxes), -1, dtype=np.int64)
            visibility = np.ones((len(boxes), 49), dtype=np.float32)
            cx, cy = np.meshgrid((np.arange(7)+.5)/7, (np.arange(7)+.5)/7)
            for i, j in one_to_one(numpy_iou(boxes[:, :4], truth[:, 1:]), .50):
                labels[i] = int(truth[j, 0])
                x, y, xx, yy = boxes[i, :4]
                px, py = x+(xx-x)*cx, y+(yy-y)*cy
                front = truth[truth[:, 4] > truth[j, 4]]
                hidden = ((px[..., None] >= front[:, 1]) & (px[..., None] < front[:, 3]) &
                          (py[..., None] >= front[:, 2]) & (py[..., None] < front[:, 4])).any(-1)
                visibility[i] = (~hidden).reshape(-1)
            frames.append((boxes, roi, query, labels, visibility))
        return frames, (self.meta[seq]['width'], self.meta[seq]['height']), generator


def objective(model, sample, size, rng):
    device = next(model.parameters()).device
    max_n = max(1, max(len(frame[0]) for frame in sample))
    all_ids = sorted({int(x) for frame in sample for x in frame[3] if x >= 0})[:SLOTS]
    slot_map = dict(zip(all_ids, rng.permutation(SLOTS)))
    features, qualities, coordinates = [], [], []
    visibility_terms, separation_terms = [], []
    target = np.full((LENGTH, max_n), SLOTS, dtype=np.int64)
    padding = np.ones((LENGTH, max_n), dtype=bool)
    known = np.zeros((LENGTH, max_n), dtype=bool)
    for t, (raw, roi, query, labels, vis) in enumerate(sample):
        n = len(raw)
        boxes = torch.as_tensor(raw[:, :4], device=device)
        tensor = torch.from_numpy(roi).to(device, dtype=torch.float32)
        q = torch.from_numpy(query).to(device, dtype=torch.float32)
        feature, quality, logits, _, coords = model.encode(tensor, q, boxes, size)
        features.append(F.pad(feature, (0, 0, 0, max_n-n)))
        qualities.append(F.pad(quality, (0, max_n-n), value=1.))
        coordinates.append(F.pad(coords, (0, 0, 0, max_n-n)))
        padding[t, :n] = False
        for i, label in enumerate(labels):
            if label in slot_map:
                target[t, i] = slot_map[label]
                known[t, i] = True
        valid = torch.as_tensor(labels >= 0, device=device)
        if model.arm == PART2[1] and valid.any():
            visibility_terms.append(F.binary_cross_entropy_with_logits(logits[valid], torch.as_tensor(vis, device=device)[valid]))
            same = torch.as_tensor(labels[:, None] == labels[None, :], device=device)
            overlap = torch.as_tensor(numpy_iou(raw[:, :4], raw[:, :4]), device=device)
            hard = ~same & valid[:, None] & valid[None, :] & (overlap >= .30)
            if hard.any():
                normalized = F.normalize(feature, dim=-1)
                separation_terms.append(F.relu((normalized @ normalized.T)[hard]-.30).mean())
            # One frame in each clip receives a real neighbor token-strip augmentation.
            if t == LENGTH//2:
                pasted, partial, mask, _, ids = cut_paste(tensor.flatten(2).transpose(1, 2), boxes,
                    torch.as_tensor(vis, device=device), torch.as_tensor(labels, device=device), random.Random(13000+t))
                if ids:
                    _, _, augmented, _, _ = model.encode(pasted.transpose(1, 2).reshape(n, DIM, 7, 7), q, partial, size)
                    visibility_terms.append(F.binary_cross_entropy_with_logits(augmented[ids], mask[ids]))
    feat, quality, coords = torch.stack(features), torch.stack(qualities), torch.stack(coordinates)
    hist_pad = padding[:-1] | ~known[:-1]
    dropped = rng.random(LENGTH-1) < .10
    dropped[0] = False
    hist_pad[dropped] = True
    hist_labels = target[:-1].copy()
    hist_labels[hist_pad] = SLOTS
    targets = target[1:].copy()
    seen = set()
    for t in range(LENGTH-1):
        seen.update(int(x) for x in hist_labels[t] if x < SLOTS)
        targets[t] = np.array([x if x in seen else SLOTS for x in targets[t]])
    out = model.decode_sequence(feat[:-1], feat[1:], torch.as_tensor(hist_labels, device=device),
        torch.arange(LENGTH-1, device=device)[:, None].expand(-1, max_n),
        torch.arange(1, LENGTH, device=device)[:, None].expand(-1, max_n),
        torch.as_tensor(hist_pad, device=device), torch.as_tensor(padding[1:], device=device),
        coords[:-1], coords[1:], quality[:-1])
    supervised = torch.as_tensor(known[1:] & ~padding[1:], device=device)
    zero = out.sum()*0
    ce = F.cross_entropy(out[supervised], torch.as_tensor(targets, device=device)[supervised]) if supervised.any() else zero
    vis = torch.stack(visibility_terms).mean() if visibility_terms else zero
    sep = torch.stack(separation_terms).mean() if separation_terms else zero
    return ce+.35*vis+.10*sep, dict(identity=ce, visibility=vis, separation=sep), int(supervised.sum())


def train(arm, physical, smoke=False, cards=None):
    seed()
    if cards:
        import os
        from torch.nn.parallel import DistributedDataParallel
        from s26_guard import UUID
        if os.environ['CUDA_VISIBLE_DEVICES'] != ','.join(UUID[i] for i in cards):
            raise RuntimeError('MOTIP DDP physical/UUID intent mismatch')
        rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(rank)
        device = torch.device('cuda', rank)
        torch.distributed.init_process_group('nccl')
    else:
        rank = 0
        device = device_for((physical,))
    model = MOTIPv2(arm).to(device)
    data = Clips()
    order = list(range(len(data.fit)))
    sampler = torch.utils.data.DistributedSampler(order, seed=13, shuffle=True) if cards else None
    # A wrapper makes the entire multi-frame objective one DDP forward invocation.
    class Wrapped(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
        def forward(self, frames, size, rng):
            return objective(self.net, frames, size, rng)
    wrapper = Wrapped(model)
    forward = DistributedDataParallel(wrapper, device_ids=[rank], find_unused_parameters=True) if cards else wrapper
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    steps = 100 if smoke else len(sampler)*EPOCHS
    folder = RUN / ('v2_smoke' if smoke else 'v2_fit') / arm
    folder.mkdir(parents=True, exist_ok=True)
    gradients = {prefix: 0. for prefix in ('box_encoder', 'roi_projection', 'trajectory_modeling', 'id_decoder')}
    if arm == PART2[1]:
        gradients.update(context=0., visible=0.)
    tick = time.monotonic()
    step = 0
    ce_values = []
    exposed = 0
    with (folder / f'rank{rank}.jsonl').open('x', buffering=1) as stream:
        for epoch in range(1 if smoke else EPOCHS):
            if sampler:
                sampler.set_epoch(epoch)
                indexes = list(sampler)
            else:
                indexes = random.Random(13).sample(order, min(100, len(order)))
            for index in indexes:
                frames, size, rng = data.sample(index, epoch)
                optimizer.zero_grad(set_to_none=True)
                loss, components, count = forward(frames, size, rng)
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite MOTIP multi-frame loss')
                loss.backward()
                for prefix in gradients:
                    gradients[prefix] += sum(float(p.grad.detach().abs().sum()) for n,p in model.named_parameters()
                        if n.startswith(prefix+'.') and p.grad is not None)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                optimizer.step()
                step += 1
                exposed += count
                optimizer.param_groups[0]['lr'] = LR*(.1+.9*.5*(1+math.cos(math.pi*step/steps)))
                ce_values.append(float(components['identity'].detach()))
                row = dict(step=step, epoch=epoch+1, loss=float(loss.detach()), grad_norm=float(norm),
                    identity=ce_values[-1], identity_targets=count, seconds=time.monotonic()-tick,
                    visibility=float(components['visibility'].detach()), separation=float(components['separation'].detach()))
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                if step%10 == 0:
                    print(arm, step, 'identity', round(row['identity'],4), flush=True)
                if smoke and step == 100:
                    break
    if step != steps:
        raise RuntimeError('MOTIP update count differs from frozen plan')
    if cards:
        torch.distributed.barrier()
    cp = folder / 'final.pt'
    if rank == 0:
        torch.save(model.cpu().state_dict(), cp)
        check = MOTIPv2(arm)
        check.load_state_dict(torch.load(cp, weights_only=True, map_location='cpu'), strict=True)
        if any(not torch.equal(v, check.state_dict()[n]) for n,v in model.state_dict().items()):
            raise RuntimeError('MOTIP CPU reload differs')
    write(folder / f'rank{rank}_summary.json', dict(status='COMPLETED', steps=step, clips_per_epoch=len(data.fit),
          epochs=1 if smoke else EPOCHS, sampled_clip_frames=LENGTH, identity_targets=exposed,
          identity_last20_mean=float(np.mean(ce_values[-20:])), identity_first20_mean=float(np.mean(ce_values[:20])),
          gradients=gradients, checkpoint=str(cp), checkpoint_sha256=sha(cp) if rank==0 else None,
          seconds=time.monotonic()-tick, smoke=smoke))
    if cards:
        torch.distributed.destroy_process_group()


@torch.inference_mode()
def prefix(arm, physical):
    seed()
    device = device_for((physical,))
    folder = RUN / 'v2_smoke' / arm
    model = MOTIPv2(arm).to(device).eval()
    model.load_state_dict(torch.load(folder/'final.pt', weights_only=True, map_location='cpu'))
    reader = FeatureReader('val', 'dancetrack0004', min_conf=.45)
    meta = read(S26 / 'input_inventory.json')['sequences']['val']['dancetrack0004']
    def run(count):
        stop = int(reader.offsets[count])
        boxes = reader.boxes[reader.keep[:stop]].copy() if reader.keep is not None else np.array(reader.boxes[:stop], copy=True)
        roi = np.array(reader.roi[reader.keep[:stop]], copy=True) if reader.keep is not None else np.array(reader.roi[:stop], copy=True)
        offsets = reader.offsets[:count+1].copy()
        online = OnlineV2(model, .20, (meta['width'], meta['height']))
        rows = []
        from s25_association import mot_row
        for f,(a,b) in enumerate(zip(offsets, offsets[1:]),1):
            tensor = torch.from_numpy(roi[a:b]).to(device, dtype=torch.float32)
            identities = online.step(f, boxes[a:b], tensor, tensor.mean((2,3)))
            rows.extend(mot_row(f,identity,boxes[a+i]) for i,identity in identities.items())
        return rows
    full, short = run(220), run(200)
    if short != [row for row in full if int(row.split(',',1)[0])<=200]:
        raise RuntimeError('MOTIP v2 physically truncated prefix differs')
    write(folder/'prefix.json',dict(status='PASS',full_frames=220,prefix_frames=200,rows=len(short),
          sha256=hashlib.sha256(''.join(short).encode()).hexdigest(),gt_read=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('smoke','train','prefix'))
    p.add_argument('arm', choices=PART2)
    p.add_argument('physical', type=int)
    p.add_argument('--cards')
    args = p.parse_args()
    if args.action == 'prefix':
        prefix(args.arm, args.physical)
    else:
        train(args.arm,args.physical,args.action=='smoke',tuple(map(int,args.cards.split(','))) if args.cards else None)
