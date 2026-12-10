#!/usr/bin/env python3
"""Real-image step0 identity and physically truncated causal-prefix checks on allowed GPU1."""

import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from s29_common import RUN, BASE, OURS, UUID, read, write
from s29_adapter import build_model


def digest(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    import os
    from data.seq_dataset import SeqDataset
    from models.runtime_tracker import RuntimeTracker
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID[1]: raise RuntimeError('GPU1 only')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0')
    meta=read(RUN/'input_inventory.json')['sequences']['val']['dancetrack0004']
    info=dict(name='dancetrack0004',height=meta['height'],width=meta['width'],length=meta['frames'],frame_rate=20)
    outputs={}
    for arm,count in ((BASE,220),(OURS,220),(OURS,200)):
        torch.manual_seed(13)
        model,_=build_model(arm)
        model.to(device).eval()
        images=[str(Path(meta['image_dir'])/f'{f:08d}.jpg') for f in range(1,count+1)]
        dataset=SeqDataset(dict(info,length=count),images,800,1440,dtype=torch.float32)
        loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=2,pin_memory=True,collate_fn=lambda x:x[0])
        tracker=RuntimeTracker(model,(meta['height'],meta['width']),assignment_protocol='hungarian',
            det_thresh=.50,newborn_thresh=.50,id_thresh=.30,miss_tolerance=30,dtype=torch.float32)
        captures=[]
        handle=model.detr.register_forward_hook(lambda _,args,out:captures.append(
            {k:digest(out[k]) for k in ('outputs','pred_boxes','pred_logits')}))
        id_hash=[]
        decoder_handle=model.id_decoder.register_forward_hook(lambda _,args,out:id_hash.append(digest(out[0])))
        rows=[]
        for frame,(image,_) in enumerate(loader,1):
            tracker.update(image.to(device))
            result=tracker.get_track_results()
            for identity,box in zip(result['id'].tolist(),result['bbox'].tolist()):
                rows.append(f'{frame},{identity},{",".join(map(str,box))},1,-1,-1,-1\n')
        handle.remove();decoder_handle.remove()
        outputs[(arm,count)]=dict(rows=rows,embeddings_and_boxes=captures,id_logits=id_hash)
        del tracker,model
        torch.cuda.empty_cache()
    if outputs[(BASE,220)]!=outputs[(OURS,220)]:
        raise RuntimeError('step0 real outputs/ID logits/online predictions differ')
    full=outputs[(OURS,220)]
    short=outputs[(OURS,200)]
    if (short['rows']!=[r for r in full['rows'] if int(r.split(',',1)[0])<=200]
            or short['embeddings_and_boxes']!=full['embeddings_and_boxes'][:200]):
        raise RuntimeError('physical input truncation changed step0 prefix')
    write(RUN/'step0_gate.json',dict(status='PASS',physical_gpu=1,sequence='dancetrack0004',
        full_frames=220,physical_prefix_frames=200,embeddings_equal=True,pred_boxes_equal=True,
        id_logits_equal=True,online_mot_equal=True,prefix_sha256=hashlib.sha256(''.join(short['rows']).encode()).hexdigest(),
        gt_read=False,research_metrics=False,policy=dict(assignment='hungarian',id=.30,det=.50,newborn=.50)))
    print('PASS: Step0 real-image embeddings, boxes, logits and predictions exact; physical200-frame prefix exact')


if __name__=='__main__':main()
