"""Run the exact S26 PAFPN recipe with isolated S27 seed and output bindings."""

import argparse
import copy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from s27_common import RUN, S26, PART1, MOTION, condition_root, read, sha, write
import s26_trackers as previous
import s26_detector as detector_code
from s24_track import PolicyTracker


def bind(seed):
    root = condition_root(seed)
    previous.RUN = root
    previous.SEED = seed
    detector_code.SEED = seed
    return root


def load(arm, seed, device):
    if seed == 13:
        record = read(S26 / 'pair_fit' / arm / 'summary.json')
        calibration = read(S26 / 'calibration' / arm / 'summary.json')['selected']
    else:
        root = condition_root(seed)
        record = read(root / 'pair_fit' / arm / 'summary.json')
        calibration = read(root / 'calibration' / arm / 'summary.json')['selected']
    path = Path(record['checkpoint'])
    if sha(path) != record['checkpoint_sha256']:
        raise RuntimeError('frozen PAFPN checkpoint changed')
    model = previous.build_pair_model(arm).to(device).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model, calibration, record['checkpoint_sha256']


def encoded_motion(raw, device):
    boxes = torch.as_tensor(raw[:, :4], device=device)
    return boxes, boxes.new_zeros((len(raw), 1)), boxes.new_ones(len(raw))


def truncated(reader, count):
    result = copy.copy(reader)
    n = int(reader.offsets[count])
    selection = slice(0, n) if reader.keep is None else reader.keep[:n]
    result.boxes = np.array(reader.boxes[selection], copy=True)
    result.roi = np.array(reader.roi[selection], copy=True) if reader.roi is not None else None
    result.tokens = np.array(reader.tokens[selection], copy=True) if reader.tokens is not None else None
    result.offsets = reader.offsets[:count+1].copy()
    result.frames, result.keep = count, None
    return result


@torch.inference_mode()
def motion_rollout(reader, device, stop=None):
    end = reader.frames if stop is None else stop
    tracker = PolicyTracker(None, (0., .35, .30), True)
    rows = []
    for frame in range(1, end + 1):
        raw = reader.get_boxes(reader.slice_indices(frame, frame))
        emitted, _, _ = tracker.step(frame, raw, encoded_motion(raw, device), False)
        rows.extend(emitted)
    return rows


@torch.inference_mode()
def motion(physical):
    device = detector_code.device_for((physical,))
    torch.set_num_threads(2)
    val = read(S26 / 'input_inventory.json')['sequences']['val']
    root = RUN / 'motion' / MOTION
    root.mkdir(parents=True)
    records = {}
    for seq in sorted(val):
        reader = previous.FeatureReader('val', seq, kind=None)
        lines = motion_rollout(reader, device)
        prefix = None
        if seq == min(val):
            shortened = motion_rollout(truncated(reader, 200), device)
            if shortened != [x for x in lines if int(x.split(',', 1)[0]) <= 200]:
                raise RuntimeError('matched motion prefix differs')
            prefix = dict(frames=200, sha256=hashlib.sha256(''.join(shortened).encode()).hexdigest())
        file = root / f'{seq}.txt'
        with file.open('x') as stream:
            stream.writelines(lines)
        records[seq] = dict(rows=len(lines), frames=val[seq]['frames'], sha256=sha(file), prefix=prefix)
    write(root / 'receipt.json', dict(arm=MOTION, seed=0, gt_read=False, sequences=records,
          trackers=str(root), calibration=[0., .35, .30], emission='STRICT_HIGH_EMIT'))


@torch.inference_mode()
def profile_motion(physical):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = detector_code.device_for((physical,))
    meta = read(S26 / 'input_inventory.json')['sequences']['val']['dancetrack0004']
    detector = detector_code.StageBDetector(device, detector_code.final_checkpoint(), extract_roi=False)
    reader = previous.FeatureReader('val', 'dancetrack0004', kind=None)
    tracker = PolicyTracker(None, (0., .35, .30), True)
    times = []
    torch.cuda.reset_peak_memory_stats(device)
    for frame in range(1, meta['frames'] + 1):
        image = cv2.imread(str(Path(meta['image_dir']) / f'{frame:08d}.jpg'))
        raw, _, (det_time, _) = detector(image, profile=True)
        expected = reader.get_boxes(reader.slice_indices(frame, frame))
        if raw.shape != expected.shape or not np.allclose(raw, expected, atol=1e-4, rtol=1e-4):
            raise RuntimeError('motion profiling detector stream differs from S26')
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        tracker.step(frame, raw, encoded_motion(raw, device), False)
        torch.cuda.synchronize(device)
        if frame > 20:
            times.append((det_time, time.perf_counter() - start))
    sums = np.asarray(times).sum(0)
    ms = sums.sum() * 1000 / len(times)
    write(RUN / 'motion_profile.json', dict(arm=MOTION, physical_gpu=physical, measured_frames=len(times),
          warmup=20, detector_ms=sums[0]*1000/len(times), association_ms=sums[1]*1000/len(times),
          feature_ms=0., ms_per_frame=ms, fps=1000/ms, peak_vram_gib=torch.cuda.max_memory_allocated(device)/2**30,
          timing_boundary='S26 synchronized compute timing, image file decoding excluded'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('train', 'calibrate', 'eval', 'motion', 'profile_motion'))
    parser.add_argument('physical', type=int)
    parser.add_argument('--arm', choices=PART1)
    parser.add_argument('--seed', type=int, choices=(37, 73))
    args = parser.parse_args()
    if args.action in ('motion', 'profile_motion'):
        {'motion':motion, 'profile_motion':profile_motion}[args.action](args.physical)
    else:
        root = bind(args.seed)
        if args.action == 'train':
            previous.train_pair(args.arm, args.physical)
        elif args.action == 'calibrate':
            # S27 explicitly requires STRICT_HIGH_EMIT during suffix calibration.
            # S26 used the non-strict proxy here; its seed13 records stay untouched.
            class StrictCalibrationTracker(PolicyTracker):
                def __init__(self, model, calibration, strict_high_emit):
                    super().__init__(model, calibration, True)
            previous.PolicyTracker = StrictCalibrationTracker
            write(root/f'{args.arm}_calibration_policy.json',dict(
                policy='STRICT_HIGH_EMIT',split='train40_suffixes',frames=640,
                inherited_seed13_proxy='S26 non-strict calibration reused without recalibration',
                scientific_basis='S27 Stage B explicit STRICT_HIGH_EMIT instruction'))
            previous.calibrate(args.arm, args.physical)
        else:
            names = sorted(read(S26 / 'input_inventory.json')['sequences']['val'])
            previous.eval_val(args.arm, args.physical, names)
            folder = root / 'val_trackers' / args.arm
            device = detector_code.device_for((args.physical,))
            model, cfg, _ = load(args.arm, args.seed, device)
            reader = truncated(previous.FeatureReader('val', names[0]), 200)
            lines, _ = previous.rollout_sequence(args.arm, model, cfg, reader, dict(frames=200), device, collect=False)
            expected = [r for r in (folder/f'{names[0]}.txt').read_text().splitlines(keepends=True) if int(r.split(',',1)[0])<=200]
            if lines != expected:
                raise RuntimeError('physically copied 200-frame PAFPN prefix differs')
            write(root/f'{args.arm}_physical_prefix.json',dict(status='PASS',frames=200,
                  sha256=hashlib.sha256(''.join(lines).encode()).hexdigest(),gt_read=False))
            write(root / f'{args.arm}_val_receipt.json', dict(arm=args.arm, seed=args.seed, trackers=str(folder),
                  gt_read=False, sequences={seq:read(folder/f'{seq}.json') for seq in names}))
