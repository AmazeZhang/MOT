#!/usr/bin/env python3
"""S16-C v3 training, acceptance, and single-pass closed-loop evaluation."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import yaml

from run_s16_stage_a import (
    COCO_WEIGHT, CONFIG_PATH, DATA_ROOT, EXPECTED_COCO_SHA, EXPECTED_MOTIP_COMMIT, GPU_UUID_VISIBILITY,
    MOTIP_ROOT, ROOT, RUN_ROOT, SPLIT_PATH, git_output, json_dump, now, sequence_inventory, sha256_file,
)
from s16_c_core import DualScaleContext, detector_attributes, occlusion_choices, occlusion_loss


PROTOCOL = ROOT / "manifests/protocols/s16_c_runtime_v3_20261202.yaml"
CONDITIONS = ["M_BASE_CLEAN", "M_OUR_TIER1"]
STEPS_PER_EPOCH = 5551
SMOKE_STEPS = 20


def common_config(stage):
    config = yaml.safe_load(CONFIG_PATH.read_text())
    config.update(
        SEED=13, DATA_ROOT=str(DATA_ROOT), DATASETS=["DanceTrack"], DATASET_SPLITS=["train"],
        DETR_PRETRAIN=str(COCO_WEIGHT), NUM_WORKERS=2, PREFETCH_FACTOR=2, EPOCHS=3,
        SCHEDULER_MILESTONES=[2], SCHEDULER_GAMMA=0.1, LR_WARMUP_EPOCHS=min(1, config["LR_WARMUP_EPOCHS"]),
        INFERENCE_DATASET=None, USE_WANDB=False, OUTPUTS_DIR=str(stage), EXP_NAME=stage.name,
    )
    if config["DETR_NUM_TRAIN_FRAMES"] <= 0 or config["BATCH_SIZE"] != 1 or config["ACCUMULATE_STEPS"] != 1:
        raise RuntimeError("incompatible upstream recipe")
    return config


def model_config(config, condition, enabled=True):
    from models.misc import load_detr_pretrain
    from models.motip import build

    model, detr_criterion = build(config=config)
    load_detr_pretrain(model, str(COCO_WEIGHT), config["NUM_CLASSES"])
    if condition == CONDITIONS[1]:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(106013)
            model.trajectory_modeling = DualScaleContext(model.trajectory_modeling, enabled=enabled)
    return model, detr_criterion


def shared_parameter_sha(model):
    digest = hashlib.sha256()
    shared = {}
    for key, value in model.named_parameters():
        if key.startswith("trajectory_modeling.") and isinstance(model.trajectory_modeling, DualScaleContext):
            if not key.startswith("trajectory_modeling.native."):
                continue
            key = key.replace("trajectory_modeling.native.", "trajectory_modeling.", 1)
        shared[key] = value.detach().cpu().contiguous()
    for name, value in sorted(shared.items()):
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def sampler_for(config):
    from data import build_dataset
    from data.naive_sampler import NaiveSampler

    dataset = build_dataset(config=config)
    sampler = NaiveSampler(
        dataset, config["SAMPLE_STEPS"], config["SAMPLE_LENGTHS"],
        config["SAMPLE_INTERVALS"], config["LENGTH_PER_ITERATION"],
    )
    return dataset, sampler


def sample_identity(sampler):
    digest = hashlib.sha256()
    for clip in sampler.sample_infos:
        digest.update(clip["sequence"].encode() + torch.as_tensor(clip["frame_idxs"], dtype=torch.int64).numpy().tobytes())
    return digest.hexdigest()


def validate_assets():
    if sha256_file(COCO_WEIGHT) != EXPECTED_COCO_SHA:
        raise RuntimeError("COCO checkpoint SHA-256 mismatch")
    if git_output(MOTIP_ROOT, "rev-parse", "HEAD") != EXPECTED_MOTIP_COMMIT or git_output(MOTIP_ROOT, "status", "--porcelain", "-uno"):
        raise RuntimeError("upstream MOTIP source changed")
    manifest = yaml.safe_load(SPLIT_PATH.read_text())
    for split, key in (("train", "motion_train"), ("dev8", "motion_dev")):
        inventory = sequence_inventory(split)
        if set(inventory["sequences"]) != set(manifest[key]["sequences"]) or inventory["frame_count"] != manifest[key]["frame_count"]:
            raise RuntimeError(f"{split} inventory changed")
    expected_visibility = yaml.safe_load(PROTOCOL.read_text())["gpu_safety"]["six_gpu_visibility"]
    if expected_visibility != GPU_UUID_VISIBILITY:
        raise RuntimeError("approved UUID visibility does not match the launcher")


class Tier1Hooks:
    """Adapt native detector matches and the ID loss while keeping the native training loop."""

    def __init__(self, upstream_prepare, native_id_loss, model, rank, *, capture_context=None):
        self.upstream_prepare = upstream_prepare
        self.native_id_loss = native_id_loss
        self.model = model
        self.weight = native_id_loss.weight
        self.rng = torch.Generator().manual_seed(9130613 + rank)
        self.supervision = None
        self.step_totals = None
        self.capture_context = capture_context

    def prepare(self, detr_outputs, annotations, detr_indices):
        info = self.upstream_prepare(detr_outputs, annotations, detr_indices)
        scores = detr_outputs["pred_logits"].detach().sigmoid().amax(-1)
        active = scores > 0.3
        attributes = detector_attributes(detr_outputs["pred_boxes"].detach(), scores, active)
        shape = info["trajectory_masks"].shape
        batch, groups, length, slots = shape
        device = attributes.device
        frame_attributes = attributes.new_zeros((*shape, 2))
        true_ids = torch.full(shape, -1, device=device, dtype=torch.long)
        trajectory_idxs = torch.full_like(true_ids, -1)
        unknown_idxs = torch.full_like(true_ids, -1)
        for b in range(batch):
            for t in range(length):
                frame = b * length + t
                annotation = annotations[b][t]
                detection_indices, target_indices = detr_indices[frame]
                sorted_dets = detection_indices[target_indices.argsort()].to(device)
                if len(sorted_dets) != len(annotation["id"]):
                    raise RuntimeError("upstream match does not cover all training annotations")
                for name, target in (("trajectory", trajectory_idxs), ("unknown", unknown_idxs)):
                    indices = annotation[f"{name}_ann_idxs"][:, 0, :].to(device)
                    valid = ~info[f"{name}_masks"][b, :, t]
                    target[b, :, t] = indices.masked_fill(~valid, -1)
                    if not len(sorted_dets):
                        continue
                    safe = indices.clamp_min(0)
                    if name == "trajectory":
                        frame_attributes[b, :, t] = attributes[frame, sorted_dets[safe]] * valid[..., None]
                    else:
                        true_ids[b, :, t] = annotation["id"].to(device)[safe].masked_fill(~valid, -1)

        # Upstream unknown columns bind the same native ID word across sampled time.
        # GT IDs here are used solely by the contrastive target and never by the memory features.
        words = info["trajectory_id_labels"]
        dropped, trajectory_mask, edges = occlusion_choices(
            info["unknown_boxes"], info["unknown_masks"], unknown_idxs, info["trajectory_masks"],
            trajectory_idxs, words, self.rng,
        )
        info["trajectory_masks"] = trajectory_mask
        info["unknown_masks"] = info["unknown_masks"] | dropped
        valid_history = ~trajectory_mask
        present_before = (valid_history.cumsum(2) - valid_history.to(torch.int64)) > 0
        info["unknown_id_labels"] = info["unknown_id_labels"].masked_fill(~present_before, self.model.num_id_vocabulary)
        info["trajectory_detector_attrs"] = frame_attributes
        self.supervision = {
            "true_ids": true_ids, "edges": edges.transpose(-1, -2), "words": words, "drop_count": dropped.sum().detach(),
        }
        info["s16_supervision"] = self.supervision
        if self.capture_context is not None:
            self.capture_context(attributes[..., 0], active, info)
        return info

    def __call__(self, id_logits, id_labels, id_masks):
        base = self.native_id_loss(id_logits, id_labels, id_masks)
        supervision = self.supervision
        if supervision is None:
            raise RuntimeError("missing training supervision")
        context = self.model.trajectory_modeling
        if context.auxiliary is None:
            raise RuntimeError("tracking context did not return the step's NCE supervision")
        nce, nce_count, *skip_count = context.auxiliary
        context.auxiliary = None
        occ = occlusion_loss(id_logits, id_labels, ~id_masks, supervision["edges"], supervision["words"])
        self.step_totals = torch.stack((nce.detach(), occ.detach(), nce_count, supervision["drop_count"],
                                       supervision["edges"].sum(), *skip_count))
        return base + 0.25 * nce + 0.20 * occ


class RankRecorder:
    def __init__(self, accelerator, output, smoke, model, hooks):
        self.accelerator = accelerator
        self.handle = (output / f"rank{accelerator.process_index}.jsonl").open("x", buffering=1)
        self.optimizer_step = 0
        self.backward = accelerator.backward
        self.clip = accelerator.clip_grad_norm_
        self.model = model
        self.hooks = hooks
        self.smoke = smoke
        self.started = time.monotonic()
        self.epoch = 0
        self.norms = []
        self.last_loss = None
        self.lr = None
        accelerator.backward = self.checked_backward
        accelerator.clip_grad_norm_ = self.checked_clip

    def require_finite(self, value, label):
        finite = torch.isfinite(value.detach()).all().to(torch.int32)
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not finite.item():
            raise RuntimeError(f"non-finite {label}, rank={self.accelerator.process_index}, step={self.optimizer_step}")

    def checked_backward(self, loss, **kwargs):
        self.require_finite(loss, "loss")
        self.last_loss = loss.detach()
        return self.backward(loss, **kwargs)

    def checked_clip(self, parameters, *args, **kwargs):
        norm = self.clip(parameters, *args, **kwargs)
        self.require_finite(norm, "gradient norm")
        self.norms.append(norm.detach())
        return norm

    def before_update(self, optimizer, *_):
        if len(self.norms) != 2 or self.last_loss is None:
            raise RuntimeError("optimizer did not receive both native gradient checks")
        row = {
            "step": self.optimizer_step + 1, "epoch": self.epoch + 1, "elapsed_seconds": time.monotonic() - self.started,
            "loss": float(self.last_loss), "detr_grad_norm": float(self.norms[0]), "tracking_grad_norm": float(self.norms[1]),
            "lr": optimizer.param_groups[-1]["lr"],
        }
        if self.hooks is not None:
            values = self.hooks.step_totals.tolist()
            row.update(zip(("nce_loss", "occ_loss", "nce_anchors", "drops", "suppress_edges", "nce_skipped"), values))
            if self.smoke:
                context = self.model.trajectory_modeling
                modules = {
                    "memory": [*context.conflict_gate.parameters(), *context.fuse.parameters()],
                    "projection": list(context.projection.parameters()),
                    "id_decoder": list(self.model.id_decoder.parameters()),
                }
                for name, parameters in modules.items():
                    norms = torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in parameters if p.grad is not None])
                    self.require_finite(norms, name)
                    row[f"{name}_max_grad"] = float(norms.max())
        self.handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.norms.clear()
        self.optimizer_step += 1

    def close(self):
        self.handle.close()


class QuietLogger:
    def metrics(self, **_):
        pass


def train(
    args, *, run_root=RUN_ROOT, protocol=PROTOCOL, conditions=CONDITIONS,
    config_for=common_config, create_model=model_config, check_assets=validate_assets,
    hook_factory=Tier1Hooks, init_evidence=None, verify_final_reload=False, checkpoint_epochs=None,
):
    from accelerate import Accelerator
    from data.util import collate_fn
    from models.motip.id_criterion import build as build_id_criterion
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import MultiStepLR
    from torch.utils.data import DataLoader
    import train as upstream
    from utils.misc import set_seed

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID_VISIBILITY or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("use guarded launcher with all six allowed UUIDs")
    stage = run_root / "attempts" / args.run_id
    accelerator = Accelerator(mixed_precision="no")
    if accelerator.num_processes != 6 or torch.cuda.device_count() != 6:
        raise RuntimeError("Stage C requires six ranks and six visible devices")
    if accelerator.is_main_process:
        check_assets()
        stage.mkdir(parents=True, exist_ok=False)
    accelerator.wait_for_everyone()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.multiprocessing.set_sharing_strategy("file_system")
    set_seed(13)
    config = config_for(stage)
    dataset, sampler = sampler_for(config)
    sampler.prepare_for_epoch(0)
    loader = DataLoader(
        dataset, sampler=sampler, batch_size=1, collate_fn=collate_fn, pin_memory=True,
        num_workers=config["NUM_WORKERS"], prefetch_factor=config["PREFETCH_FACTOR"],
    )
    model, detr_criterion = create_model(config, args.condition)
    if accelerator.is_main_process:
        json_dump(stage / "launch_config.json", {
            "config": config, "condition": args.condition, "protocol_sha256": sha256_file(protocol),
            **(init_evidence if init_evidence is not None else {"coco_sha256": EXPECTED_COCO_SHA}),
            "shared_initial_parameter_sha256": shared_parameter_sha(model),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total": sum(p.numel() for p in model.parameters()), "started_at": now(),
        })
    native_id_loss = build_id_criterion(config=config)
    hooks = None
    if args.condition == conditions[1]:
        hooks = hook_factory(upstream.prepare_for_motip, native_id_loss, model, accelerator.process_index)
        upstream.prepare_for_motip = hooks.prepare
    optimizer = AdamW(upstream.get_param_groups(model, config), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = MultiStepLR(optimizer, milestones=config["SCHEDULER_MILESTONES"], gamma=config["SCHEDULER_GAMMA"])
    recorder = RankRecorder(accelerator, stage, args.smoke, model, hooks)
    optimizer.register_step_pre_hook(recorder.before_update)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    states = {"start_epoch": 0, "global_step": 0}
    epoch_rows = []
    epochs = 1 if args.smoke else config["EPOCHS"]
    for epoch in range(epochs):
        recorder.epoch = epoch
        sampler.prepare_for_epoch(epoch)
        if len(sampler) != 33303 or len(loader) != STEPS_PER_EPOCH:
            raise RuntimeError(f"unexpected sampler exposure at epoch {epoch}: {len(sampler)}, {len(loader)}")
        sampler_sha = sample_identity(sampler)
        if args.smoke:
            sampler.sample_infos = sampler.sample_infos[: SMOKE_STEPS * 6]
            if len(loader) != SMOKE_STEPS:
                raise RuntimeError("unexpected smoke length")
        torch.cuda.reset_peak_memory_stats()
        accelerator.wait_for_everyone()
        started = time.monotonic()
        upstream.train_one_epoch(
            accelerator=accelerator, logger=QuietLogger(), states=states, epoch=epoch, dataloader=loader,
            model=model, detr_criterion=detr_criterion, id_criterion=hooks or native_id_loss, optimizer=optimizer,
            only_detr=False, lr_warmup_epochs=config["LR_WARMUP_EPOCHS"], lr_warmup_tgt_lr=config["LR"],
            detr_num_train_frames=config["DETR_NUM_TRAIN_FRAMES"],
            detr_num_checkpoint_frames=config["DETR_NUM_CHECKPOINT_FRAMES"],
            detr_criterion_batch_len=config["DETR_CRITERION_BATCH_LEN"], use_decoder_checkpoint=config["USE_DECODER_CHECKPOINT"],
            accumulate_steps=1, separate_clip_norm=config["SEPARATE_CLIP_NORM"],
            max_clip_norm=config["MAX_CLIP_NORM"], use_accelerate_clip_norm=config["USE_ACCELERATE_CLIP_NORM"],
        )
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        resource = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 2**20], device=accelerator.device)
        resources = accelerator.gather(resource[None]).cpu().tolist()
        rows = {
            "epoch": epoch + 1, "global_step_per_rank": recorder.optimizer_step,
            "unsharded_sample_sha256": sampler_sha, "gpu_seconds_per_rank": [r[0] for r in resources],
            "peak_allocated_mib_per_rank": [r[1] for r in resources],
            "lr_groups": [group["lr"] for group in optimizer.param_groups],
        }
        epoch_rows.append(rows)
        scheduler.step()
        if accelerator.is_main_process:
            print(json.dumps(rows), flush=True)
            if not args.smoke and (checkpoint_epochs is None or epoch + 1 in checkpoint_epochs):
                path = stage / f"epoch{epoch + 1}.pth"
                temporary = path.with_suffix(".partial")
                state = accelerator.unwrap_model(model).state_dict()
                if verify_final_reload and epoch + 1 == epochs:
                    state = {name: tensor.detach().cpu() for name, tensor in state.items()}
                torch.save({
                    "model": state, "condition": args.condition,
                    "epoch": epoch + 1, "global_step": recorder.optimizer_step, "protocol": sha256_file(protocol),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                }, temporary)
                temporary.replace(path)
                evidence = rows | {"checkpoint_sha256": sha256_file(path)}
                if verify_final_reload and epoch + 1 == epochs:
                    saved = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)["model"]
                    if saved.keys() != state.keys() or not all(torch.equal(saved[name], tensor) for name, tensor in state.items()):
                        raise RuntimeError("final checkpoint CPU reload mismatch")
                    evidence["cpu_reload_max_abs_difference"] = 0
                json_dump(stage / f"epoch{epoch + 1}.json", evidence)
        accelerator.wait_for_everyone()
    recorder.close()
    if recorder.optimizer_step != (SMOKE_STEPS if args.smoke else epochs * STEPS_PER_EPOCH):
        raise RuntimeError(f"unexpected optimizer steps: {recorder.optimizer_step}")
    if accelerator.is_main_process:
        json_dump(stage / "summary.json", {
            "status": "COMPLETED", "condition": args.condition, "epochs": epoch_rows,
            "finished_at": now(), "steps": recorder.optimizer_step, "smoke": args.smoke,
            "projection_excludes_short_smoke_warmup": False,
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.run_id.startswith("s16_c_") or Path(args.run_id).name != args.run_id:
        parser.error("provide an immutable S16 C attempt ID")
    train(args)


if __name__ == "__main__":
    main()
