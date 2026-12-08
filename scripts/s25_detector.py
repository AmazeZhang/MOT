#!/usr/bin/env python3
"""Train a one-class DEIM using its own matcher and loss; expose its online features."""

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

# Stage S25 uses JPEG frames only. The installed optional PyAV lacks av.logging.
sys.modules['av'] = None
from torchvision.ops import box_convert, roi_align

from s25_assets import DATASET, DEIM, RUN, read, sha, write
from s25_guard import GPU, UUID


SIZE = 640
SEED = 13
CONFOUNDS = (.30, .45, .60)
LOCAL_BATCH = 4


def device_for(cards):
    expected = ','.join(UUID[i] for i in cards)
    if not cards or os.environ.get('CUDA_VISIBLE_DEVICES') != expected or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise RuntimeError('worker visibility differs from the S25 launch UUID intent')
    if torch.cuda.device_count() != len(cards):
        raise RuntimeError('logical CUDA device count differs from S25 launch')
    rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('S25 requires a BF16 capable GPU')
    return torch.device('cuda', rank)


def detector_config():
    sys.path.insert(0, str(DEIM))
    from engine.core import YAMLConfig
    from engine.data.transforms._transforms import ConvertBoxes, ConvertPILImage
    from torchvision.transforms.v2 import Transform

    # TorchVision 0.21 calls transform; these upstream classes implement the old name.
    if hasattr(Transform, 'transform'):
        ConvertBoxes.transform = ConvertBoxes._transform
        ConvertPILImage.transform = ConvertPILImage._transform
    receipt = read(RUN / 'upstream_receipt.json')
    config = YAMLConfig(str(DEIM / receipt['config']), num_classes=1, remap_mscoco_category=False,
        HGNetv2={'pretrained':False}, PResNet={'pretrained':False}, eval_spatial_size=[SIZE,SIZE])
    train = config.yaml_cfg['train_dataloader']
    train.update(total_batch_size=LOCAL_BATCH*len(GPU), num_workers=4, drop_last=False)
    train['dataset'].update(img_folder=str(DATASET/'train'), ann_file=str(RUN/'train40_coco.json'))
    train['dataset']['transforms']['policy']['epoch'] = [1, 6, 10]
    train['collate_fn'].update(base_size=SIZE, base_size_repeat=None, stop_epoch=10, mixup_epochs=[1, 6])
    return config


def load_coco_person(model, checkpoint):
    contents = torch.load(checkpoint, weights_only=True, map_location='cpu')
    source = contents['ema']['module'] if 'ema' in contents else contents['model']
    wanted = model.state_dict()
    changed = []
    exact = OrderedDict()
    for name, replacement in wanted.items():
        old = source[name]
        if old.shape == replacement.shape:
            exact[name] = old
        elif name == 'decoder.denoising_class_embed.weight' and old.shape[0] == 81 and replacement.shape[0] == 2:
            exact[name] = torch.cat((old[:1], old[-1:]), dim=0)
            changed.append(name)
        elif name.startswith(('decoder.enc_score_head.', 'decoder.dec_score_head.')) and old.shape[0] == 80 and replacement.shape[0] == 1:
            exact[name] = old[:1]
            changed.append(name)
        else:
            raise RuntimeError(f'DEIM COCO state mismatch: {name} {tuple(old.shape)} -> {tuple(replacement.shape)}')
    if not changed:
        raise RuntimeError('official checkpoint did not need COCO person-class projection')
    model.load_state_dict(exact, strict=True)
    return changed


def seeds(rank=0):
    torch.manual_seed(SEED + rank)
    np.random.seed(SEED + rank)
    random.seed(SEED + rank)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def fp32(data):
    if isinstance(data, torch.Tensor) and torch.is_floating_point(data):
        return data.float()
    if isinstance(data, dict):
        return {key:fp32(value) for key,value in data.items()}
    if isinstance(data, list):
        return [fp32(item) for item in data]
    return data


def finite_all(loss, device):
    ok = torch.isfinite(loss).to(dtype=torch.int32,device=device)
    torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
    if not ok.item():
        raise RuntimeError('nonfinite loss on a S25 rank')


def train(run_id, smoke, epochs):
    device = device_for(GPU)
    torch.distributed.init_process_group('nccl')
    rank = torch.distributed.get_rank()
    seeds()
    receipt = read(RUN / 'upstream_receipt.json')
    path = Path(receipt['checkpoint_path'])
    if sha(path) != receipt['checkpoint_sha256']:
        raise RuntimeError('DEIM official weight checksum changed')
    config = detector_config()
    network = config.model
    projected = load_coco_person(network,path)
    network = torch.nn.SyncBatchNorm.convert_sync_batchnorm(network).to(device)
    engine = DistributedDataParallel(network, device_ids=[device.index], find_unused_parameters=True)
    config._model = network
    optim = config.optimizer
    loss_fn = config.criterion.to(device).train()
    data = config.train_dataloader
    samples = torch.utils.data.DistributedSampler(data.dataset, shuffle=True, seed=SEED, drop_last=False)
    dataloader = torch.utils.data.DataLoader(data.dataset, batch_size=LOCAL_BATCH, sampler=samples,
        num_workers=data.num_workers, collate_fn=data.collate_fn, pin_memory=True)
    seeds(rank)
    if len(data.dataset) != 41796:
        raise RuntimeError('detector training was not attached to all train40 frames')
    total = smoke or epochs*len(dataloader)
    peak = [group['lr'] for group in optim.param_groups]
    warmup = 500
    finish = RUN/'detector_training'/run_id
    finish.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    step = 0
    samples_seen = 0
    ema = config.ema
    for name, module in [('EMA', ema.module if ema is not None else network)]:
        if not next(module.parameters()).is_cuda:
            raise RuntimeError(f'{name} in wrong device')
    with (finish/f'rank{rank}.jsonl').open('x',buffering=1) as trace:
        for epoch in range(1 if smoke else epochs):
            data.set_epoch(epoch)
            samples.set_epoch(epoch)
            for index,(images,targets) in enumerate(dataloader):
                factor = min((step+1)/warmup, 1.)
                if step >= warmup and total>warmup:
                    factor = .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))
                for group, lr in zip(optim.param_groups,peak):
                    group['lr'] = lr*factor
                images = images.to(device,non_blocking=True)
                if tuple(images.shape[-2:]) != (SIZE,SIZE):
                    raise RuntimeError('fixed 640×640 input was changed by the collator')
                targets = [{k:v.to(device,non_blocking=True) for k,v in t.items()} for t in targets]
                optim.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    outputs = engine(images,targets=targets)
                components = loss_fn(fp32(outputs),targets,epoch=epoch,step=index,global_step=step,epoch_step=len(dataloader))
                loss = sum(components.values())
                finite_all(loss,device)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(engine.parameters(),.1,error_if_nonfinite=True)
                optim.step()
                if ema is not None:
                    ema.update(network)
                step += 1
                samples_seen += len(images)
                trace.write(json.dumps(dict(step=step,epoch=epoch+1,loss=float(loss.detach()),grad_norm=float(grad),
                    frames_seen=samples_seen,lr=optim.param_groups[0]['lr'],seconds=time.monotonic()-start),allow_nan=False)+'\n')
                if step % 100 == 0 and rank==0:
                    print(run_id,'epoch',epoch+1,'step',step,'/',total,'sec',round(time.monotonic()-start,1),flush=True)
                if smoke and step==smoke:
                    break
    if step!=total:
        raise RuntimeError('detector optimizer step coverage differs')
    write(finish/f'rank{rank}_summary.json',dict(rank=rank,steps=step,frames=samples_seen,
        elapsed_seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(device),
        projected_person_head_weights=projected,physical=GPU[rank],epochs=None if smoke else epochs))
    torch.distributed.barrier()
    if rank==0 and not smoke:
        candidate = finish/'final.pth'
        values = ema.module.state_dict() if ema is not None else network.state_dict()
        torch.save({'model':values},candidate)
        final = torch.load(candidate,weights_only=True,map_location='cpu')['model']
        if any(not torch.equal(t.cpu(), final[n]) for n,t in values.items()):
            raise RuntimeError('final DEIM CPU reload differs')
        write(finish/'final.json',dict(checkpoint=str(candidate),sha256=sha(candidate),epochs=epochs,
            steps=step,parameters=sum(p.numel() for p in network.parameters()), ema=ema is not None))
    torch.distributed.destroy_process_group()


class FrameDetector:
    def __init__(self,device,checkpoint=None,features=False):
        self.device=device
        cfg=detector_config()
        self.model=cfg.model
        if checkpoint:
            self.model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu')['model'],strict=True)
        else:
            load_coco_person(self.model, Path(read(RUN/'upstream_receipt.json')['checkpoint_path']))
        self.model.to(device).eval()
        self.roi = features
        if features:
            self.model.encoder.register_forward_hook(self.capture_encoder)
            self.model.decoder.dec_score_head[self.model.decoder.eval_idx].register_forward_pre_hook(self.capture_query)

    def capture_encoder(self, _module, _args, value):
        self.encoder_map = value[0]

    def capture_query(self, _module, args):
        self.query = args[0]

    @torch.inference_mode()
    def __call__(self, image, threshold):
        import cv2
        rgb = cv2.resize(image,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)[:,:,::-1].copy()
        inputs = torch.as_tensor(rgb,device=self.device).permute(2,0,1).float().div_(255).unsqueeze(0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw = self.model(inputs)
        score = raw['pred_logits'][0,:,0].float().sigmoid()
        keep = (score >= threshold).nonzero().flatten()
        boxes = box_convert(raw['pred_boxes'][0,keep].float(),'cxcywh','xyxy').clamp(0,1)
        valid = (boxes[:,2:] > boxes[:,:2]).all(dim=1)
        keep, boxes = keep[valid], boxes[valid]
        if not torch.isfinite(score).all().item() or not torch.isfinite(raw['pred_boxes']).all().item():
            raise RuntimeError('nonfinite DEIM inference result')
        h,w = image.shape[:2]
        records = torch.cat((boxes * boxes.new_tensor([w,h,w,h]),score[keep,None]),dim=1)
        if not self.roi:
            return records.cpu().numpy()
        grid = self.encoder_map
        gh,gw = grid.shape[-2:]
        roi = roi_align(grid.float(),[(boxes*boxes.new_tensor([gw,gh,gw,gh])).contiguous()],(7,7),1.,2,True)
        return records.cpu().numpy(),roi,self.query[0,keep].float()


def final_path():
    path=Path(read(RUN/'detector_training'/'s25_stage_b_v1'/'final.json')['checkpoint'])
    if sha(path)!=read(path.with_name('final.json'))['sha256']:
        raise RuntimeError('frozen Stage B checkpoint hash changed')
    return path


def detect(physical, action, names):
    import cv2
    cv2.setNumThreads(1)
    seeds()
    device=device_for((physical,))
    worker=FrameDetector(device,final_path())
    data=read(RUN/'input_inventory.json')['sequences']['val']
    for name in names:
        meta=data[name]
        folder=Path(meta['image_dir'])
        output=RUN/'val_detections'/f'{name}.npz'
        output.parent.mkdir(exist_ok=True)
        boxes=[]
        counts=[]
        timing=[]
        torch.cuda.reset_peak_memory_stats(device)
        for frame in range(1,meta['frames']+1):
            img=cv2.imread(str(folder/f'{frame:08d}.jpg'))
            if img is None:
                raise RuntimeError(f'could not read {name}/{frame}')
            if action=='profile':
                torch.cuda.synchronize(device)
                start=time.perf_counter()
            result=worker(img,min(CONFOUNDS))
            if action=='profile':
                torch.cuda.synchronize(device)
                if frame>20:
                    timing.append(time.perf_counter()-start)
            else:
                boxes.append(result)
                counts.append(len(result))
        if action=='profile':
            write(RUN/'detector_gpu1_profile.json',dict(sequence=name,measured_frames=len(timing),
                fps=len(timing)/sum(timing),ms_per_frame=sum(timing)*1000/len(timing),
                peak_bytes=torch.cuda.max_memory_allocated(device),physical=physical,gt_read=False))
        else:
            with output.open('xb') as handle:
                np.savez(handle,boxes=np.concatenate(boxes),offsets=np.r_[0,np.cumsum(counts)])
            write(output.with_suffix('.json'),dict(sequence=name,frames=len(counts),boxes=sum(counts),
                sha256=sha(output),gt_read=False,physical=physical))
        print(name,'complete',flush=True)


if __name__=='__main__':
    parse=argparse.ArgumentParser()
    sub=parse.add_subparsers(dest='action',required=True)
    training=sub.add_parser('train')
    training.add_argument('run_id')
    training.add_argument('--smoke',type=int,default=0)
    training.add_argument('--epochs',type=int,default=12)
    inputs=sub.add_parser('detect')
    inputs.add_argument('physical',type=int)
    inputs.add_argument('mode',choices=('cache','profile'))
    inputs.add_argument('names',nargs='+')
    args=parse.parse_args()
    if args.action=='train':
        train(args.run_id,args.smoke,args.epochs)
    else:
        detect(args.physical,args.mode,args.names)
