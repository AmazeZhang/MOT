#!/usr/bin/env python3
"""Audit inputs and train the frozen S21 YOLOX-X variants."""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

import run_s20 as s20
from run_s16_stage_a import (
    GPU_UUID_VISIBILITY, PHYSICAL_GPUS, ROOT, SPLIT_PATH, git_output, json_dump, now, sha256_file,
)

PROTOCOL = ROOT/"manifests/protocols/s21_clean_yolox_foundation_v2_20261207.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN = s20.RUN.parent/SPEC["protocol_id"]
MOT, COCO = "arm_mot17ch_clean", "arm_coco_ext_clean"
POLICY = SPEC["training_and_schedule_policy"]
CANDIDATES = POLICY["precision_and_batch_resolution_in_stage_a"]["ladder"]
WORLD = SPEC["gpu_safety"]["world_size"]
ENV = s20.ENV
SCORER = RUN.parents[1]/"envs/s01-motip/bin/python"
STARTED = RUN/"started_epoch"


def resolve(arm, epochs, candidate):
    recipe = POLICY["arms"][arm]
    exp = experiment()
    batch = candidate["batch_global"]
    steps = math.ceil((SPEC["data"]["train_frames"]//WORLD)/(batch//WORLD))
    return dict(arm=arm,condition=recipe["condition_id"],epochs=epochs,precision=candidate["precision"],
                batch_global=batch,batch_per_rank=batch//WORLD,workers_per_rank=exp.data_num_workers,
                seed=POLICY["seed"],base_lr=exp.basic_lr_per_img*batch,basic_lr_per_img=exp.basic_lr_per_img,
                min_lr_ratio=POLICY["min_lr_ratio_override"],min_lr=exp.basic_lr_per_img*batch*POLICY["min_lr_ratio_override"],
                warmup_epochs=recipe["warmup_epochs"],no_aug_epochs=recipe["no_aug_epochs"],
                native_mosaic_close_epoch=epochs-recipe["no_aug_epochs"],input_size=list(exp.input_size),
                random_resize=list(exp.random_size),steps_per_epoch=steps,ema=True)


def experiment():
    if str(s20.UPSTREAM) not in sys.path:
        sys.path.insert(0,str(s20.UPSTREAM))
    from yolox.exp import get_exp

    return get_exp(str(s20.EXP),None)


def forbid(path, digest):
    forbidden = SPEC["upstream"]["forbidden_init_ckpts"]
    if path.name in forbidden or f"sha256:{digest}" in forbidden:
        raise RuntimeError("forbidden DanceTrack weight")


def audited_mot17(model):
    upstream = SPEC["upstream"]["mot17_crowd_init_source"]
    candidate = RUN/"mot17_candidate.download"
    target = Path(upstream["expected_storage"])
    download_log = RUN/"mot17_gdown.log"
    source = {"official_repo":upstream["repo"],"drive_id":upstream["google_drive_id"],
              "official_url":f"https://drive.google.com/file/d/{upstream['google_drive_id']}/view",
              "documented_datasets":upstream["training_datasets_documented"],
              "overlap_provenance":upstream["provenance_caveat"],"download_log":str(download_log)}
    try:
        deadline = float(STARTED.read_text())+60*SPEC["budgets"]["stage_a_external_download_minutes_max"]
        status = RUN/"mot17_gdown_exit"
        while not status.exists() and time.time()<deadline-10:
            time.sleep(1)
        if not status.exists() or status.read_text().strip()!="0":
            raise RuntimeError("official MOT17 download did not finish successfully within the window")
        checksum = sha256_file(candidate)
        forbid(candidate,checksum)
        state = torch.load(candidate,map_location="cpu",weights_only=True)["model"]
        model.load_state_dict(state,strict=True)
        if time.time()>deadline:
            raise RuntimeError("official MOT17 download plus strict CPU audit exceeded 15 minutes")
        if target.exists():
            if sha256_file(target)!=checksum:
                raise RuntimeError("existing MOT17 file differs from the official download")
        else:
            candidate.replace(target)
        return dict(source,status="PASS",path=str(target),sha256=checksum,bytes=target.stat().st_size,
                    documented_dancetrack_frames=0,strict_load=True,skipped_tensors=0)
    except (OSError,RuntimeError,KeyError,ValueError) as error:
        return dict(source,status="UNAVAILABLE",reason=str(error))


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU audit requires empty CUDA visibility")
    cpu_start = now()
    torch.set_num_threads(3)
    spec = SPEC["upstream"]
    gpu = SPEC["gpu_safety"]
    if (gpu["six_gpu_visibility"] != GPU_UUID_VISIBILITY or gpu["physical_gpu_allowed"] != PHYSICAL_GPUS
            or gpu["physical_gpu_forbidden"] != [0,5] or gpu["eval_physical_gpu"] != 1):
        raise RuntimeError("GPU rules do not match the verified allowlist")
    if (git_output(s20.UPSTREAM,"rev-parse","HEAD")!=spec["detector_code_commit"]
            or git_output(s20.UPSTREAM,"status","--porcelain","-uno")):
        raise RuntimeError("upstream checkout changed")
    if sha256_file(SPLIT_PATH)!=SPEC["data"]["split_sha256"]:
        raise RuntimeError("split changed")
    prior = s20.read(s20.RUN/"source_audit.json")
    cfg = yaml.safe_load(SPLIT_PATH.read_text())
    train = s20.sequence_inventory(cfg["motion_train"]["sequences"])
    dev = s20.sequence_inventory(cfg["motion_dev"]["sequences"])
    if train!=prior["train"] or dev!=prior["dev"] or train.keys() & dev.keys():
        raise RuntimeError("raw split inventory differs from S20 evidence")
    if sha256_file(s20.ANNOTATIONS)!=prior["train_coco"]["sha256"]:
        raise RuntimeError("S20 train COCO JSON changed")
    coco = s20.read(s20.ANNOTATIONS)
    files = {row["file_name"] for row in coco["images"]}
    if len(files)!=34231 or {name.split("/")[0] for name in files}!=set(train):
        raise RuntimeError("unexpected COCO train scope")
    local = s20.DATA/"train"
    if {p.name for p in local.iterdir()}!=set(train) or any(
        (local/seq).resolve()!=Path(info["path"]) for seq,info in train.items()
    ):
        raise RuntimeError("training image mappings changed")
    del coco
    checksum = sha256_file(s20.WEIGHTS)
    forbid(s20.WEIGHTS,checksum)
    if checksum!=spec["coco_init_sha256"] or checksum!=prior["coco"]["sha256"]:
        raise RuntimeError("frozen official COCO weight changed")
    exp = experiment()
    if (exp.depth,exp.width,exp.num_classes,exp.input_size,exp.test_size,exp.test_conf,exp.nmsthre)!=(1.33,1.25,1,(800,1440),(800,1440),.10,.70):
        raise RuntimeError("unexpected YOLOX-X upstream config")
    model = exp.get_model()
    mot = audited_mot17(model)
    checkpoints = {COCO:dict(status="PASS",path=str(s20.WEIGHTS),sha256=checksum,
                             cls_head_policy="six COCO 80-class classifier weight/bias tensors use fresh 1-class init")}
    if mot["status"]=="PASS":
        checkpoints[MOT] = mot
    evidence = dict(status="PASS",audit_started=cpu_start,audited_at=now(),project_commit=git_output(ROOT,"rev-parse","HEAD"),
                    upstream_commit=spec["detector_code_commit"],upstream_source_sha256=prior["upstream_files_sha256"],
                    protocol_sha256=sha256_file(PROTOCOL),split_sha256=sha256_file(SPLIT_PATH),
                    s20_source_audit_sha256=sha256_file(s20.RUN/"source_audit.json"),train=train,dev=dev,
                    train_coco=prior["train_coco"],checkpoint_audit=checkpoints,mot17_acquisition=mot,
                    training_environment=s20.environment())
    json_dump(RUN/"source_audit.json",evidence)
    print("S21 source audit passed; official MOT17 checkpoint:",mot["status"],mot.get("sha256",mot.get("reason")),flush=True)


def train(run_id, params, short_steps):
    s20.require_visibility(PHYSICAL_GPUS)
    import torch.distributed as dist

    audited = s20.read(RUN/"source_audit.json")
    condition = params["condition"]
    init = audited["checkpoint_audit"][params["arm"]]
    if sha256_file(Path(init["path"]))!=init["sha256"] or sha256_file(s20.ANNOTATIONS)!=audited["train_coco"]["sha256"]:
        raise RuntimeError("training inputs differ from the audit")
    if not short_steps:
        runtime = s20.read(RUN/"runtime_lock.json")
        if runtime["status"]!="PASS" or params!=runtime["arms"][condition]["training_config"]:
            raise RuntimeError("Stage B config differs from the runtime lock")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(params["seed"])
    random.seed(params["seed"]+rank)
    np.random.seed(params["seed"]+rank)
    os.environ["YOLOX_DATADIR"] = str(s20.DATA.parent)
    mode = params["precision"]
    fp16 = mode=="fp16_grad_scaler"
    autocast = mode!="fp32_tf32_matmul_and_cudnn"
    dtype = torch.float16 if fp16 else torch.bfloat16
    if mode=="bf16_autocast" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unsupported on this rank")
    exp = experiment()
    from yolox.core import Trainer
    from yolox.utils import load_ckpt

    dist.init_process_group("nccl")
    if dist.get_world_size()!=WORLD:
        raise RuntimeError("incorrect DDP world size")
    attempt = RUN/"attempts"/run_id
    if rank==0:
        attempt.mkdir(parents=True)
        json_dump(attempt/"training_config.json",params)
    dist.barrier()
    exp.output_dir = str(attempt.parent)
    exp.train_ann = s20.ANNOTATIONS.name
    exp.seed = params["seed"]
    exp.max_epoch = params["epochs"]
    exp.warmup_epochs = params["warmup_epochs"]
    exp.no_aug_epochs = params["no_aug_epochs"]
    exp.min_lr_ratio = params["min_lr_ratio"]
    exp.get_evaluator = lambda **kwargs: None
    args = SimpleNamespace(local_rank=rank,experiment_name=run_id,fp16=fp16,batch_size=params["batch_global"],
                           resume=False,ckpt=init["path"],occupy=False,start_epoch=None)

    class AuditedTrainer(Trainer):
        def resume_train(self,model):
            state = torch.load(init["path"],map_location="cpu",weights_only=True)["model"]
            self.start_epoch = 0
            if params["arm"]==MOT:
                model.load_state_dict(state,strict=True)
                return model
            mismatches = sorted(k for k,v in model.state_dict().items()
                                if k not in state or state[k].shape!=v.shape)
            expected = sorted(f"head.cls_preds.{i}.{p}" for i in range(3) for p in ("weight","bias"))
            if mismatches!=expected or any(state[k].shape[0]!=80 for k in expected):
                raise RuntimeError("unexpected COCO single-class head transfer")
            return load_ckpt(model,state)

        def before_epoch(self):
            if self.epoch+1==params["native_mosaic_close_epoch"]:
                self.train_loader.close_mosaic()
                self.model.module.head.use_l1 = True

        def after_epoch(self):
            self.ema_model.update_attr(self.model)

        def train_one_iter(self):
            began = time.monotonic()
            inputs,targets = self.prefetcher.next()
            with torch.autocast("cuda",dtype=dtype,enabled=autocast):
                outputs = self.model(inputs.float(),targets.float())
            loss = outputs["total_loss"]
            check_finite(loss,"loss")
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
            norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads,2)))
            check_finite(norm,"gradient norm")
            lr = self.optimizer.param_groups[0]["lr"]
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.ema_model.update(self.model)
            new_lr = self.lr_scheduler.update_lr(self.progress_in_iter+1)
            for group in self.optimizer.param_groups:
                group["lr"] = new_lr
            torch.cuda.synchronize()
            losses = {k:float(v.detach()) if torch.is_tensor(v) else float(v)
                      for k,v in outputs.items()}
            record = dict(rank=rank,epoch=self.epoch+1,step=self.progress_in_iter+1,loss=losses["total_loss"],
                          grad_norm=float(norm),lr=lr,seconds=time.monotonic()-began,
                          elapsed_seconds=time.monotonic()-start,input_size=list(inputs.shape[-2:]),
                          mosaic_closed=self.epoch+1>=params["native_mosaic_close_epoch"],**losses)
            history.write(json.dumps(record,allow_nan=False)+"\n")
            self.meter.update(iter_time=record["seconds"],data_time=0.0,lr=new_lr,**losses)

    def check_finite(value,label):
        finite = torch.isfinite(value.detach()).all().int()
        dist.all_reduce(finite,op=dist.ReduceOp.MIN)
        if not finite.item():
            raise RuntimeError(f"nonfinite {label} on at least one rank")

    trainer = AuditedTrainer(exp,args)
    trainer.before_train()
    if trainer.max_iter!=params["steps_per_epoch"] or not trainer.use_model_ema:
        raise RuntimeError("unexpected sampler length or disabled EMA")
    start = time.monotonic()
    with (attempt/f"rank{rank}.jsonl").open("x",buffering=1) as history:
        for epoch in range(1 if short_steps else params["epochs"]):
            trainer.epoch = epoch
            trainer.before_epoch()
            for i in range(short_steps or trainer.max_iter):
                trainer.iter = i
                trainer.train_one_iter()
                trainer.after_iter()
            trainer.after_epoch()
    steps = short_steps or params["epochs"]*trainer.max_iter
    json_dump(attempt/f"rank{rank}_summary.json",dict(status="COMPLETED",rank=rank,steps=steps,
              train_seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/1024**2,
              peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))
    dist.barrier()
    if rank==0 and not short_steps:
        torch.save(dict(model=trainer.ema_model.ema.cpu().state_dict(),epoch=params["epochs"],step=steps),
                   attempt/"final.pth")
    dist.destroy_process_group()


def train_command(run_id, config_path, steps):
    return [str(ENV/"bin/python"),"-m","torch.distributed.run","--standalone",f"--nproc-per-node={WORLD}",
            str(ROOT/"scripts/run_s21.py"),"train",run_id,str(config_path),str(steps)]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action",required=True)
    actions.add_parser("audit")
    cmd = actions.add_parser("train")
    cmd.add_argument("run_id")
    cmd.add_argument("config",type=Path)
    cmd.add_argument("steps",type=int,choices=(0,10,100))
    args = parser.parse_args()
    if args.action=="audit":
        audit()
    else:
        train(args.run_id,s20.read(args.config),args.steps)
