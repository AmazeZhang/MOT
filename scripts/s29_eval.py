#!/usr/bin/env python3
"""GPU1 fixed dual-policy online inference, prefix verification, and compute-boundary profiles."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from s29_common import RUN, ZERO, BASE, OURS, UUID, read, sha, write
from s29_adapter import build_model


class CachedForward(torch.nn.Module):
    """Validate shared-DETR replay against the untouched RuntimeTracker.update path."""
    def __init__(self,native):
        super().__init__()
        self.native=native
        self.num_id_vocabulary=native.num_id_vocabulary
        self.current=None
    def forward(self,**kwargs):
        return self.current if kwargs['part']=='detr' else self.native(**kwargs)


def resolution():
    path=RUN/'evaluation_resolution.json'
    if not path.exists(): raise RuntimeError('scientific inference-policy conflict is not resolved')
    record=read(path)
    if not record['user_authorized']: raise RuntimeError('requires user-resolved scientific policy')
    return record


def load(arm):
    model,_=build_model(OURS if arm==OURS else BASE)
    if arm!=ZERO:
        record=read(RUN/'full_fit'/f'{arm}.json')
        path=Path(record['checkpoint'])
        if sha(path)!=record['sha256']: raise RuntimeError('fixed final checkpoint checksum changed')
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    model.s29_detection_threshold=resolution()['det_thresh']
    return model.to('cuda:0').eval()


def tracker_for(model,meta,protocol):
    from models.runtime_tracker import RuntimeTracker
    cfg=resolution()
    assignment,threshold={'hungarian_030':('hungarian',.30),'objectmax_020':('object-max',.20)}[protocol]
    return RuntimeTracker(model,(meta['height'],meta['width']),assignment_protocol=assignment,
        id_thresh=threshold,det_thresh=cfg['det_thresh'],newborn_thresh=cfg['newborn_thresh'],
        miss_tolerance=30,dtype=torch.float32)


def rows_for(frame,tracker,output,trace=None):
    from s15_motip_core import advance_with_predictions
    scores,categories,boxes,features=tracker._get_activate_detections(output)
    record=None
    capture=[]
    handle=None
    if trace is not None and len(boxes)>1:
        from torchvision.ops import box_iou,box_convert
        pair=box_iou(box_convert(boxes,'cxcywh','xyxy'),box_convert(boxes,'cxcywh','xyxy'))
        pair.fill_diagonal_(0.)
        if float(pair.max())>=.30:
            words=tracker.trajectory_id_labels[0].tolist() if len(tracker.trajectory_id_labels) else []
            record=dict(frame=frame,boxes_cxcywh_normalized=boxes.cpu().tolist(),detector_scores=scores.cpu().tolist(),
                prediction_overlap_max=float(pair.max()),active_words_before=words,
                word_to_permanent_identity_before=dict(tracker.id_label_to_id),gt_read=False)
            handle=tracker.model.id_decoder.register_forward_hook(
                lambda _,args,out:capture.append(out[0][0,0,0].detach().float().softmax(-1).cpu()))
    labels=(tracker._get_id_pred_labels(boxes,features) if len(boxes) else
            torch.empty(0,dtype=torch.long,device=boxes.device))
    if handle is not None: handle.remove()
    applied=advance_with_predictions(tracker,scores,categories,boxes,features,labels)
    if record is not None:
        probabilities=capture[0] if capture else None
        legal=None
        if probabilities is not None:
            legal=(probabilities[:,:tracker.num_id_vocabulary]>=tracker.id_thresh)
            active=torch.zeros(tracker.num_id_vocabulary,dtype=torch.bool)
            active[record['active_words_before']]=True
            legal &= active[None]
        record.update(probabilities=None if probabilities is None else probabilities.tolist(),
            post_assignment_existing_word_legal_mask=None if legal is None else legal.tolist(),
            legal_mask_semantics='diagnostic post-assignment legality; native Hungarian also considers inactive and repeated-newborn columns before rejection',
            native_predicted_words=labels.cpu().tolist(),kept_detection_indices=applied.kept_detection_indices.cpu().tolist(),
            emitted_permanent_ids=tracker.current_track_results['id'].tolist(),id_thresh=tracker.id_thresh)
        trace.write(json.dumps(record,allow_nan=False)+'\n')
    result=tracker.get_track_results()
    return [f'{frame},{identity},{",".join(map(str,box))},1,-1,-1,-1\n'
            for identity,box in zip(result['id'].tolist(),result['bbox'].tolist())]


def dataset_for(meta,count=None):
    from data.seq_dataset import SeqDataset
    length=meta['frames'] if count is None else count
    images=[str(Path(meta['image_dir'])/f'{frame:08d}.jpg') for frame in range(1,length+1)]
    info=dict(height=meta['height'],width=meta['width'],length=length,frame_rate=20)
    return SeqDataset(info,images,800,1440,dtype=torch.float32)


@torch.inference_mode()
def evaluate(arm):
    model=load(arm)
    metas=read(RUN/'input_inventory.json')['sequences']['val']
    policies=('hungarian_030','objectmax_020')
    roots={p:RUN/'val_trackers'/f'{arm}_{p}' for p in policies}
    for root in roots.values(): root.mkdir(parents=True,exist_ok=False)
    receipts={p:{} for p in policies}
    for seq,meta in sorted(metas.items()):
        trackers={p:tracker_for(model,meta,p) for p in policies}
        reference_model=CachedForward(model) if seq=='dancetrack0004' else None
        references={p:tracker_for(reference_model,meta,p) for p in policies} if reference_model is not None else {}
        output_rows={p:[] for p in policies}
        trace_path=RUN/'decision_traces'/arm/f'{seq}.jsonl'
        trace=None
        if arm!=ZERO:
            trace_path.parent.mkdir(parents=True,exist_ok=True)
            trace=trace_path.open('x',buffering=1)
        data=dataset_for(meta)
        loader=DataLoader(data,batch_size=1,shuffle=False,num_workers=2,pin_memory=True,collate_fn=lambda x:x[0])
        for frame,(image,_) in enumerate(loader,1):
            output=model(frames=image.to('cuda:0'),part='detr')
            for p in policies:
                current=rows_for(frame,trackers[p],output,trace=trace if p=='hungarian_030' else None)
                output_rows[p].extend(current)
                if reference_model is not None and frame<=220:
                    reference_model.current=output
                    references[p].update(image)
                    native=references[p].get_track_results()
                    expected=[f'{frame},{identity},{",".join(map(str,box))},1,-1,-1,-1\n'
                              for identity,box in zip(native['id'].tolist(),native['bbox'].tolist())]
                    if current!=expected:
                        raise RuntimeError('shared-DETR replay differs from native RuntimeTracker.update')
        if trace is not None: trace.close()
        for p in policies:
            path=roots[p]/f'{seq}.txt'
            with path.open('x') as stream: stream.writelines(output_rows[p])
            receipts[p][seq]=dict(frames=meta['frames'],rows=len(output_rows[p]),sha256=sha(path),gt_read=False)
        if seq=='dancetrack0004':
            short_trackers={p:tracker_for(model,meta,p) for p in policies}
            short_rows={p:[] for p in policies}
            loader=DataLoader(dataset_for(meta,200),batch_size=1,shuffle=False,num_workers=2,collate_fn=lambda x:x[0])
            for frame,(image,_) in enumerate(loader,1):
                output=model(frames=image.to('cuda:0'),part='detr')
                for p in policies: short_rows[p].extend(rows_for(frame,short_trackers[p],output))
            for p in policies:
                if short_rows[p]!=[r for r in output_rows[p] if int(r.split(',',1)[0])<=200]:
                    raise RuntimeError('physically truncated dual-policy prefix differs')
                receipts[p][seq]['prefix']=dict(status='PASS',frames=200,
                    sha256=hashlib.sha256(''.join(short_rows[p]).encode()).hexdigest())
        print('val',arm,seq,'frames',meta['frames'],flush=True)
    for p in policies:
        write(RUN/'eval_receipts'/f'{arm}_{p}.json',dict(status='COMPLETED',arm=arm,policy=p,
            sequences=receipts[p],frames=25508,gt_read=False,detector_reused_between_policies=True,
            thresholds=resolution()))


@torch.inference_mode()
def profile(arm):
    from PIL import Image
    from utils.nested_tensor import nested_tensor_from_tensor_list
    model=load(arm)
    model.s29_profile=arm==OURS
    meta=read(RUN/'input_inventory.json')['sequences']['val']['dancetrack0004']
    tracker=tracker_for(model,meta,'hungarian_030')
    transform=dataset_for(meta).transform
    timings=[]
    torch.cuda.reset_peak_memory_stats()
    for frame in range(1,meta['frames']+1):
        image=Image.open(Path(meta['image_dir'])/f'{frame:08d}.jpg')
        image.load()  # image file decode is outside the timed deployment-compute boundary
        torch.cuda.synchronize()
        start=time.perf_counter()
        tensor=nested_tensor_from_tensor_list([transform(image)],0).to('cuda:0')
        torch.cuda.synchronize()
        prepared=time.perf_counter()
        output=model(frames=tensor,part='detr')
        torch.cuda.synchronize()
        detected=time.perf_counter()
        rows_for(frame,tracker,output)
        torch.cuda.synchronize()
        end=time.perf_counter()
        if frame>20:
            native,adapter=model.s29_last_timing if arm==OURS else (detected-prepared,0.)
            timings.append((prepared-start,native,adapter,end-detected,end-start))
    values=np.asarray(timings,dtype=np.float64)*1000
    means=values.mean(0)
    write(RUN/'profiles'/f'{arm}.json',dict(status='COMPLETED',arm=arm,physical_gpu=1,policy='hungarian_030',
        measured_frames=len(values),warmup_frames=20,batch=1,preprocessing_ms=float(means[0]),
        detr_ms=float(means[1]),roi_adapter_ms=float(means[2]),trajectory_id_assignment_ms=float(means[3]),
        ms_per_frame=float(means[4]),fps=1000/float(means[4]),p50_ms=float(np.median(values[:,4])),
        p95_ms=float(np.percentile(values[:,4],95)),peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
        timing_boundary='synchronized CPU resize/normalize+H2D+DETR+VDA+trajectory/ID/assignment; image-file decode excluded'))


if __name__=='__main__':
    import os
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('eval','profile'))
    parser.add_argument('arm',choices=(ZERO,BASE,OURS))
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID[1]: raise RuntimeError('evaluation/profile requires verified GPU1 UUID only')
    torch.set_num_threads(2)
    torch.manual_seed(13)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    {'eval':evaluate,'profile':profile}[args.action](args.arm)
