#!/usr/bin/env python3
"""Warm-started MOTIP with an explicitly trajectory-side S18 intervention."""

import argparse
import json
import os

import torch

from run_s16_c import Tier1Hooks, common_config as native_config, shared_parameter_sha, train
from s16_c_core import DualScaleContext, instance_nce
from s18_protocol import (
    CHECKPOINT, CHECKPOINT_SHA, CONDITIONS, PROTOCOL, ROOT, RUN_ROOT, SMOKE_IDS, TRAIN_IDS,
    check_storage, json_dump, read, sha256_file, validate_assets,
)


class CleanTrajectoryContext(DualScaleContext):
    """The current query receives only its learned detector-feature projection."""

    def __init__(self, native, enabled=True, *, count_nce_skips=False):
        super().__init__(native, enabled=enabled)
        self.count_nce_skips = count_nce_skips

    def forward(self, info):
        self.auxiliary = None
        if not self.enabled:
            return self.native(info)
        info = dict(info)
        track = self.project(info["trajectory_features"])
        query = self.project(info["unknown_features"])
        if track.shape[2] and track.shape[3]:
            boxes, valid = info["trajectory_boxes"], ~info["trajectory_masks"]
            ages = torch.arange(track.shape[2], device=track.device)
            own, _, _ = self.history(track, boxes, info["trajectory_detector_attrs"], valid, ages)
            info["trajectory_features"] = track + own
        else:
            # Keep the memory parameters in the DDP graph for clips with zero observations.
            zero = sum(parameter.reshape(-1)[0] * 0 for name, parameter in self.named_parameters()
                       if not name.startswith("native."))
            info["trajectory_features"] = track + zero
        info["unknown_features"] = query
        if self.training and "s16_supervision" in info:
            if query.shape[-2] and query.shape[2]:
                self.auxiliary = instance_nce(
                    query, info["unknown_boxes"], ~info["unknown_masks"], info["s16_supervision"]["true_ids"],
                    count_skips=self.count_nce_skips,
                )
            else:
                zero = query.sum() * 0
                self.auxiliary = zero, zero.detach()
                if self.count_nce_skips:
                    self.auxiliary = (*self.auxiliary, zero.detach())
        return self.native(info)


def config_for(stage):
    return native_config(stage) | {"DETR_PRETRAIN": str(CHECKPOINT)}


def create_model(config, condition, enabled=True, *, count_nce_skips=False):
    from models.misc import load_detr_pretrain
    from models.motip import build

    model, criterion = build(config=config)
    load_detr_pretrain(model, str(CHECKPOINT), config["NUM_CLASSES"])
    if condition == CONDITIONS[1]:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(106013)
            model.trajectory_modeling = CleanTrajectoryContext(
                model.trajectory_modeling, enabled=enabled, count_nce_skips=count_nce_skips,
            )
    return model, criterion


class ObservationCapture:
    """Store conflict inputs from the real training probe for subsequent CPU scoring."""

    def __init__(self, path):
        self.path = path
        self.step = 0

    def __call__(self, frame_conflicts, active, info):
        self.step += 1
        conflicts = frame_conflicts.cpu()
        active = active.cpu()
        slots = info["trajectory_detector_attrs"][..., 0].cpu()
        valid = ~info["trajectory_masks"].cpu()
        has_query = (~info["unknown_masks"].cpu()).any(dim=-1).to(torch.int64)
        later_query = has_query.flip((2,)).cumsum(2).flip((2,)) - has_query
        usable = valid & (later_query[..., None] > 0)
        batch, _, frames, _ = slots.shape
        with self.path.open("a") as out:
            for b in range(batch):
                for t in range(frames):
                    frame = b*frames+t
                    out.write(json.dumps({
                        "step": self.step, "frame_in_clip": t, "reference": conflicts[frame, active[frame]].tolist(),
                        "observations": slots[b, :, t][usable[b, :, t]].tolist(),
                    }, allow_nan=False)+"\n")


def cpu_acceptance(
    *, run_root=RUN_ROOT, check_assets=validate_assets,
    training_config=config_for, model_factory=create_model, extra_evidence=None,
):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU acceptance requires CUDA hidden")
    # Reuse the sequence-info fixture, with the real S18 warm start and clean module.
    import sys

    sys.path.insert(0, str(ROOT/"tests"))
    from test_s16_c import synthetic, torch_copy

    torch.set_num_threads(2)
    assets = check_assets()
    cfg = training_config(run_root/"cpu_acceptance")
    torch.manual_seed(13)
    base, _ = model_factory(cfg, CONDITIONS[0])
    torch.manual_seed(13)
    ours, _ = model_factory(cfg, CONDITIONS[1], enabled=False)
    shared = shared_parameter_sha(base)
    if shared != shared_parameter_sha(ours):
        raise RuntimeError("shared parameter initialization differs")
    sample = synthetic()

    def decode(model, inputs):
        encoded = model(seq_info=inputs, part="trajectory_modeling")
        return model(seq_info=encoded, part="id_decoder")[0]

    with torch.no_grad():
        base.eval()
        ours.eval()
        expected = decode(base, torch_copy(sample))
        disabled = decode(ours, torch_copy(sample))
        assert torch.isfinite(expected[:, :, 1:]).all()
        assert torch.equal(expected[:, :, 1:], disabled[:, :, 1:])
        context = ours.trajectory_modeling
        context.enabled = True
        ours.train()
        captures = []
        hook = context.native.register_forward_pre_hook(lambda _, arg: captures.append(arg[0]["unknown_features"]))
        first = decode(ours, torch_copy(sample))
        changed = torch_copy(sample)
        for name in ("trajectory_features", "trajectory_boxes", "trajectory_detector_attrs", "unknown_features", "unknown_boxes"):
            changed[name][:, :, 3:] += 0.75
        second = decode(ours, changed)
        assert torch.equal(first[:, :, 1:3], second[:, :, 1:3])
        assert torch.equal(captures[0], context.project(sample["unknown_features"]))
        assert torch.equal(captures[1], context.project(changed["unknown_features"]))
        history_changed = torch_copy(sample)
        history_changed["trajectory_boxes"] += .2
        history_changed["trajectory_features"] -= .4
        decode(ours, history_changed)
        assert torch.equal(captures[0], captures[-1])
        hook.remove()
        ours.eval()
        tracker_inputs = {k: v[:, :, -1:].clone() if k.startswith("unknown_") else v.clone()
                          for k,v in sample.items() if k != "unknown_id_labels"}
        tracker_inputs["unknown_times"].fill_(5)
        prediction = decode(ours, torch_copy(tracker_inputs))
        assert torch.isfinite(prediction).all()
        bogus = torch_copy(tracker_inputs)
        bogus["s16_supervision"] = {"true_ids": torch.full_like(bogus["unknown_times"], 123456)}
        assert torch.equal(prediction, decode(ours, bogus))
    output = run_root/"cpu_acceptance"
    output.mkdir()
    assets.update(shared_initial_parameter_sha256=shared, disabled_decoder_max_abs_diff=0,
                  future_perturbation_max_past_difference=0, unknown_projection_only=True,
                  inference_annotation_payload_max_abs_diff=0)
    if extra_evidence is not None:
        assets.update(extra_evidence)
    json_dump(output/"summary.json", assets)
    print(assets["status"], shared, flush=True)


def run_training(args):
    expected = dict(zip(CONDITIONS, SMOKE_IDS if args.smoke else TRAIN_IDS))
    if expected[args.condition] != args.run_id:
        raise RuntimeError("unauthorized S18 training attempt ID")
    sweep = read(RUN_ROOT/"a1_sweep/summary.json")
    if sweep["status"] != "COMPLETED":
        raise RuntimeError("A1 must finish before A2 and training")
    acceptance = read(RUN_ROOT/"cpu_acceptance/summary.json")
    if acceptance["status"] != "PASS":
        raise RuntimeError("missing CPU acceptance")

    def validate():
        validate_assets()
        check_storage()
        if not args.smoke:
            lock = read(RUN_ROOT/"runtime_lock.json")
            if lock["status"] != "PASS" or lock["training_configs"][args.run_id] != config_for(RUN_ROOT/"attempts"/args.run_id):
                raise RuntimeError("long training must use the locked recipe")

    def hooks(prepare, criterion, model, rank):
        capture = ObservationCapture(RUN_ROOT/"attempts"/args.run_id/f"conflicts_rank{rank}.jsonl") if args.smoke else None
        return Tier1Hooks(prepare, criterion, model, rank, capture_context=capture)

    train(args, run_root=RUN_ROOT, protocol=PROTOCOL, conditions=CONDITIONS, config_for=config_for,
          create_model=create_model, check_assets=validate, hook_factory=hooks,
          init_evidence={"detector_init_sha256": CHECKPOINT_SHA}, verify_final_reload=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--cpu-acceptance", action="store_true")
    cli.add_argument("--condition", choices=CONDITIONS)
    cli.add_argument("--run-id")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.cpu_acceptance:
        cpu_acceptance()
    elif args.condition and args.run_id:
        run_training(args)
    else:
        cli.error("provide --cpu-acceptance or --condition and --run-id")
