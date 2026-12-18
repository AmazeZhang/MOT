"""Replay the locked detection stream with upstream CPU ByteTrack and OC-SORT."""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import hashlib
import math
import os
import sys
import time

import numpy as np

from s47v2_runtime import check_kernel
from s51_common import OC, PUBLIC, RUN, S26, SPEC, gt_boundary, now, read_json, sha, validate_attempt, write_json, git


def upstream():
    def load(name, path):
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # NumPy 1.26 removed this alias. Upstream ByteTrack used exactly builtin float.
    legacy_float_alias = 'float' not in np.__dict__
    if legacy_float_alias:
        np.float = float
    if np.float is not float:
        raise RuntimeError('Unexpected legacy numpy.float behavior')
    sys.path.insert(0,str(OC))
    from trackers.byte_tracker.basetrack import BaseTrack
    from trackers.byte_tracker.byte_tracker import BYTETracker
    from trackers.ocsort_tracker.ocsort import OCSort
    opts = load('s51_ocs_args', OC/'utils/args.py').make_parser().parse_args([])
    writer = load('s51_ocs_writers', OC/'utils/utils.py')
    return opts, BaseTrack, BYTETracker, OCSort, writer, legacy_float_alias


def tracker_for(arm, opts, counter, byte, sort):
    if arm == 'PUB_BYTETRACK':
        # IDs are evaluated independently per video. Reset the counter for the prefix replay.
        counter._count = 0
        return byte(opts)
    return sort(det_thresh=opts.track_thresh, iou_threshold=opts.iou_thresh,
                asso_func=opts.asso, delta_t=opts.deltat, inertia=opts.inertia, use_byte=False)


def run_arrays(arm, boxes, offsets, img_hw, runtime):
    opts, counter, byte, sort, _, _ = runtime
    tracker = tracker_for(arm,opts,counter,byte,sort)
    output = []
    for frame, (first,last) in enumerate(zip(offsets[:-1],offsets[1:]),1):
        fresh = np.array(boxes[first:last],copy=True)
        tracks = tracker.update(fresh,img_hw,img_hw)
        if arm == 'PUB_BYTETRACK':
            processed = [(t.tlwh,int(t.track_id),t.score) for t in tracks]
        else:
            processed = [([x,y,x2-x,y2-y],int(tid),None) for x,y,x2,y2,tid in tracks]
        records = [(box,tid,score) for box,tid,score in processed if box[2]*box[3] > opts.min_box_area]
        if arm == 'PUB_BYTETRACK':
            output.append((frame,[r[0] for r in records],[r[1] for r in records],[r[2] for r in records]))
        else:
            output.append((frame,[r[0] for r in records],[r[1] for r in records]))
    return output


def validate_rows(path, frames):
    seen = set()
    prev = 0
    for line in path.read_text().splitlines():
        fields = line.split(',')
        assert len(fields) == 10, (path,line)
        frame, track = int(fields[0]),int(fields[1])
        assert 1 <= frame <= frames and frame >= prev and track > 0 and (frame,track) not in seen
        assert all(math.isfinite(float(value)) for value in fields[2:])
        assert float(fields[4]) > 0 and float(fields[5]) > 0
        prev = frame
        seen.add((frame,track))
    return len(seen)


def replay(arm, meta, seq, output, runtime, cache_lock, stop=None):
    folder = S26/'detector_features/val'/seq
    expected = cache_lock[f'val/{seq}']
    assert all(sha(folder/f) == expected['files'][f] for f in ('boxes.bin','index.npz'))
    with np.load(folder/'index.npz',allow_pickle=False) as data:
        length = stop if stop is not None else int(meta['frames'])
        offsets = data['offsets'][:length+1].copy()
    amount = int(offsets[-1])
    boxes = np.memmap(folder/'boxes.bin',dtype=np.float32,mode='r',shape=(amount,5)) if amount else np.empty((0,5),np.float32)
    dimensions = (int(meta['height']),int(meta['width']))
    results = run_arrays(arm,boxes,offsets,dimensions,runtime)
    save = runtime[4].write_results if arm=='PUB_BYTETRACK' else runtime[4].write_results_no_score
    save(output,results)
    rows = validate_rows(output,length)
    return dict(sequence=seq,frames=length,boxes=amount,rows=rows,sha256=sha(output),gt_read=False)


def stage_c(attempt):
    validate_attempt(attempt)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    gt_boundary()
    started = time.monotonic()
    out = attempt/'stage_c'
    out.mkdir(exist_ok=False)
    input_lock = read_json(attempt/'stage_a0/asset_locks.json')
    previous = read_json(attempt/'stage_b/blind_lock_b.json')
    assert previous['closed_loops']==175 and len(previous['arms'])==7 and not previous['gt_read']
    dispatch_at = datetime.fromisoformat(read_json(RUN/'dispatch.json')['dispatch_at'])
    write_json(out/'post_gpu_kernel_check.json',check_kernel(dispatch_at.strftime('%Y-%m-%d %H:%M:%S')))
    inventory = read_json(S26/'input_inventory.json')['sequences']['val']
    assert len(inventory)==25
    assert git('rev-parse','HEAD',cwd=OC)==input_lock['ocsort_commit']
    upstream_files = [*sorted((OC/'trackers/byte_tracker').glob('*.py')), *sorted((OC/'trackers/ocsort_tracker').glob('*.py')),
                      OC/'utils/args.py',OC/'utils/utils.py',OC/'yolox/evaluators/mot_evaluator_dance.py']
    assert not git('diff','HEAD','--',*(str(p.relative_to(OC)) for p in upstream_files),cwd=OC)
    runtime = upstream()
    opts = runtime[0]
    deep = Path(SPEC['paths']['root'])/'third_party/Deep-OC-SORT'
    weights = Path(SPEC['paths']['root'])/'weights/deep_oc_sort/dance_sbs_S50.pth'
    embedding = deep/'trackers/integrated_ocsort_embedding/embedding.py'
    optional = dict(arm='PUB_REID_TBD',status='NOT_AVAILABLE_OFFLINE_OMITTED', local_weight_found=weights.is_file(),
        local_code_found=embedding.is_file(), reason='Local Deep-OC-SORT embedding implementation requires CUDA; stage is CPU-only')
    if embedding.is_file():
        optional['source_sha256'] = sha(embedding)
        assert '.cuda()' in embedding.read_text()
    write_json(out/'public_baselines_config.json',dict(ocsort_commit=input_lock['ocsort_commit'],
        source_hashes={str(p.relative_to(OC)):sha(p) for p in upstream_files}, numpy_version=np.__version__,
        np_float_compatibility_alias=runtime[-1], detection_conf_min=.1, detection_nms_iou=.7,
        track_thresh=opts.track_thresh, byte_birth_thresh=opts.track_thresh+.1, byte_low_thresh_strict=.1,
        byte_decay_frame_rate=30, byte_match_thresh=opts.match_thresh, byte_track_buffer=opts.track_buffer,
        byte_score_fusion=not opts.mot20, ocsort_iou_threshold=opts.iou_thresh, ocsort_association=opts.asso,
        ocsort_inertia=opts.inertia, ocsort_delta_t=opts.deltat, ocsort_use_byte=False, ocsort_min_hits=3,
        min_area_strict=opts.min_box_area, upstream_writer_precision='0.1 px; ByteTrack scores 0.01, OC-SORT -1',
        coordinates='S26 xyxy pixels in original image; scale=1, upstream emits xywh', optional=optional, val_tuning=False))
    public = {}
    for arm in PUBLIC:
        dest = out/'trackers'/arm
        dest.mkdir(parents=True,exist_ok=False)
        records = {seq:replay(arm,meta,seq,dest/f'{seq}.txt',runtime,input_lock['cache'])
                   for seq,meta in sorted(inventory.items())}
        seq = min(inventory)
        prefix_path = dest/f'{seq}_prefix200.mot'
        prefix = replay(arm,inventory[seq],seq,prefix_path,runtime,input_lock['cache'],stop=200)
        whole_prefix = ''.join(line for line in (dest/f'{seq}.txt').read_text().splitlines(keepends=True)
                               if int(line.split(',',1)[0]) <= 200).encode()
        assert whole_prefix == prefix_path.read_bytes() and prefix['sha256']==hashlib.sha256(whole_prefix).hexdigest()
        public[arm] = dict(trackers=str(dest),prefix=dict(prefix,status='PASS'),sequences=records,gt_read=False)
    conditions = dict(public)
    for label, row in previous['arms'].items():
        p = Path(row['receipt'])
        assert sha(p)==row['sha256']
        rec=read_json(p)
        assert rec['gt_read'] is False and rec['prefix']['status']=='PASS' and set(rec['sequences'])==set(inventory)
        conditions[label] = dict(trackers=rec['trackers'],prefix=rec['prefix'],sequences=rec['sequences'],gt_read=False)
    for condition, rec in conditions.items():
        for seq, row in rec['sequences'].items():
            f=Path(rec['trackers'])/f'{seq}.txt'
            assert sha(f)==row['sha256'] and validate_rows(f,row['frames'])==row['rows'], (condition,seq)
    assert len(conditions)==9 and sum(len(r['sequences']) for r in conditions.values())==225
    write_json(out/'blind_lock_all.json',dict(at=now(),conditions=conditions,total_predictions=225,gt_read=False,
        new_learned=7,public_baselines=2,elapsed_seconds=time.monotonic()-started,optional=optional,
        detector_inventory_sha256=input_lock['inventory_sha256'], blind_lock_b_sha256=sha(attempt/'stage_b/blind_lock_b.json')))
    print('Sealed 225 predictions and nine physical prefixes',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt',type=Path)
    stage_c(parser.parse_args().attempt)
