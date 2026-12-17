"""UUID-bound sequential rollout worker. Hardware and historical validation stay outside."""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from s47r_common import DANCE_TRAIN_ROOT, now, read_json, sha256_file, write_json
from s47v2_runtime import verify_cuda_mapping
from s49_runtime import OLD, OLD_REPORT, ROOT, RUN, config


def deny_noncausal_inputs(sequences):
    old_roots=(OLD,OLD_REPORT)
    allowed=tuple(DANCE_TRAIN_ROOT/s for s in sequences)
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        filename=os.fsdecode(args[0]); path=Path(filename)
        if any(str(root) in filename for root in old_roots) or '/gt/' in filename or path.name in ('gt.txt','dev8_gt.npz'):
            raise PermissionError(f'S49 blind worker cannot open {path}')
        dataset=DANCE_TRAIN_ROOT.parent
        if str(dataset) in filename and not (any(path.is_relative_to(s) for s in allowed) and
           ('img1' in path.parts or path.name=='seqinfo.ini')):
            raise PermissionError(f'S49 worker path outside planned image inputs: {path}')
    sys.addaudithook(audit)


def run(output,plan,phys,uuid):
    assert __debug__ and output.resolve()==output and output.is_relative_to(RUN)
    jobs=read_json(plan)
    deny_noncausal_inputs([j['sequence'] for j in jobs])
    import torch
    from s36_engine import CleanSamModels
    from s49_engine_hooks import Ownership,bind

    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    dev=verify_cuda_mapping(phys,uuid)
    device=torch.device('cuda:0')
    seed=config()['data']['seed']
    init=time.monotonic()
    models=CleanSamModels(device=device,amodal_ckpt='')
    torch.cuda.synchronize(device)
    write_json(output/'init.json',{'seconds':time.monotonic()-init,'physical':phys,'uuid':uuid,
        'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'logical':'cuda:0','cuda_device_order':os.environ['CUDA_DEVICE_ORDER'],
        'gpu_name':dev.name,'sam_encoder_applies_nonoverlap':bool(models.sam.non_overlap_masks_for_mem_enc)})
    for job in jobs:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed(seed)
        policy,seq,frames=job['policy'],job['sequence'],job['frames']
        directory=output/f'{policy}__{seq}'
        directory.mkdir(exist_ok=False)
        started=now()
        inference_t0=time.monotonic()
        def heartbeat(frame):
            if frame==1 or frame%12==0:
                write_json(output/'heartbeat.json',{'policy':policy,'sequence':seq,'next_frame':frame,'frames':frames,'at':now()})
        ctx=Ownership(policy,is_a1=policy=='A1',heartbeat=heartbeat)
        rollout=bind(ctx,RUN/'stage_a0')
        cache=directory/'cache.npz'; ledger=directory/'ledger.json.gz'
        res=rollout(models,seq,arm='S4',max_frame=frames,save_cache_path=cache,save_ledger_path=ledger)
        torch.cuda.synchronize(device)
        inference_s=time.monotonic()-inference_t0
        assert res['frames']==frames
        assert torch.cuda.max_memory_allocated(0)/2**30<=18 and torch.cuda.max_memory_reserved(0)/2**30<=18
        write_json(directory/'ownership.json',ctx.summary())
        files={p.name:{'sha256':sha256_file(p),'bytes':p.stat().st_size} for p in (cache,ledger,directory/'ownership.json')}
        write_json(directory/'job.json',{**res,'policy':policy,'status':'COMPLETED','started_at':started,'ended_at':now(),
            'worker_job_s':time.monotonic()-inference_t0,'full_pipeline_seconds':inference_s,'seed':seed,
            'physical':phys,'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'gpu_uuid':uuid,'files':files,'gt_read':False})
        print(f'{policy} {seq} {frames} frames {inference_s:.3f}s gpu{phys}',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
