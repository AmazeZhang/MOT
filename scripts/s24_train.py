#!/usr/bin/env python3
"""Six-epoch SportsMOT-only counterpart to the frozen S23 association recipe."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch

from s22_train import FRAME_STRIDE, LR, gts
from s23_assets import POLICY
from s23_model import Association
from s23_train import WEIGHTS, TrainSequences, objective, training_size
from s24_assets import (
    B1,
    B2,
    RUN,
    SEEDS,
    key,
    metadata,
    read,
    require_gpu,
    sequence_data,
    sha256_file,
)


class SportsTraining(TrainSequences):
    def __init__(self, condition, seed, detector):
        self.config = POLICY[condition]
        self.seed = seed
        self.history = self.config["history"]
        self.gap = self.config["max_gap"]
        self.data, self.calibration = {}, {}
        self.fit = []
        self.sequence_ids = {}
        source = metadata("sports_train")
        reserve = set(sorted(source)[::9])
        for index, (seq, item) in enumerate(sorted(source.items())):
            # The inherited sampler consumes a numeric video identifier for its RNG.
            stable_id = f"sports_train_{index:04d}"
            self.sequence_ids[stable_id] = seq
            path = Path(item["path"]) / "gt/gt.txt"
            if sha256_file(path) != item["gt_sha256"]:
                raise RuntimeError("frozen SportsMOT train GT hash changed")
            boxes, offsets, tokens = sequence_data("sports_train", seq, detector)
            self.data[stable_id] = (boxes, offsets, tokens, gts(path))
            end = len(offsets) - 1 - (128 if seq in reserve else 0)
            self.fit.extend(
                (stable_id, frame)
                for frame in range(self.gap + 1, end + 1, FRAME_STRIDE)
                if offsets[frame] > offsets[frame - 1]
            )
            if seq in reserve:
                self.calibration[seq] = (end + 1, len(offsets) - 1)
        if len(self.calibration) != 5 or len(self.data) != 45 or not self.fit:
            raise RuntimeError("SportsMOT leave-tail coverage differs")


def train(condition, seed, detector, physical, smoke):
    require_gpu(physical)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if seed not in SEEDS:
        raise RuntimeError("seed outside the frozen condition matrix")
    data = SportsTraining(condition, seed, detector)
    arm = key(condition, seed)
    if not smoke:
        row = read(RUN / "sports_training_plan.json")[arm]
        if (row["detector"], row["physical_gpu"]) != (detector, physical):
            raise RuntimeError("worker differs from locked training attempt")
    epochs, batch_size, steps = training_size(condition, data)
    if smoke:
        epochs, steps = 1, smoke
    model = Association(condition).cuda().train()
    config = POLICY[condition]
    rate = config.get("lr", LR)
    floor = config.get("min_lr_ratio", 0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    destination = RUN / ("sports_training_smoke" if smoke else "sports_training") / arm
    destination.mkdir(parents=True)
    began = time.monotonic()
    order = list(data.fit)
    generator = random.Random(seed + 19)
    step = samples = 0
    gaps = dict.fromkeys(range(1, data.gap + 1), 0)
    parameters = dict(model.named_parameters())
    trainable = {name for name, p in parameters.items() if p.requires_grad}
    with_gradients = set()
    epoch_totals = {}
    with (destination / "steps.jsonl").open("x", buffering=1) as stream:
        for epoch in range(1, epochs + 1):
            random.Random(seed + epoch).shuffle(order)
            start_step = step
            totals = dict.fromkeys(("loss", "grad_norm", *WEIGHTS), 0.0)
            for first in range(0, len(order), batch_size):
                batch = order[first : first + batch_size]
                optimizer.zero_grad(set_to_none=True)
                parts = []
                for seq, frame in batch:
                    example = data.sample(seq, frame, epoch)
                    for gap in example["sampled_gaps"]:
                        gaps[gap] += 1
                    loss, pieces = objective(model, example, generator)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError("nonfinite training loss")
                    (loss / len(batch)).backward()
                    parts.append(
                        dict(
                            loss=float(loss.detach()),
                            **{k: float(v.detach()) for k, v in pieces.items()},
                        )
                    )
                with_gradients.update(
                    name
                    for name in trainable - with_gradients
                    if parameters[name].grad is not None
                )
                grad = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 2.0, error_if_nonfinite=True
                    )
                )
                optimizer.step()
                step += 1
                samples += len(batch)
                lr = rate * (
                    floor
                    + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * step / steps))
                )
                optimizer.param_groups[0]["lr"] = lr
                row = dict(
                    epoch=epoch,
                    step=step,
                    samples=samples,
                    lr=lr,
                    grad_norm=grad,
                    elapsed=time.monotonic() - began,
                    **{
                        key: sum(item[key] for item in parts) / len(parts)
                        for key in parts[0]
                    },
                )
                for metric in totals:
                    totals[metric] += row[metric]
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if step % 100 == 0:
                    print(arm, row, flush=True)
                if smoke and step == steps:
                    break
            epoch_totals[epoch] = dict(
                steps=step - start_step,
                end_step=step,
                samples=samples,
                elapsed_seconds=time.monotonic() - began,
                lr_end=lr,
                **{key: value / (step - start_step) for key, value in totals.items()},
            )
    if step != steps or not all(gaps.values()):
        raise RuntimeError("optimizer-step or variable-gap coverage differs")
    out = dict(
        status="COMPLETED",
        condition=condition,
        seed=seed,
        epochs=epochs,
        steps=step,
        samples=samples,
        parameters=sum(p.numel() for p in parameters.values()),
        fit_items_per_epoch=len(data.fit),
        trainable_parameters=sum(parameters[name].numel() for name in trainable),
        parameters_receiving_gradients=sum(
            parameters[name].numel() for name in with_gradients
        ),
        training_recipe=dict(
            batch_size=batch_size,
            frame_stride=FRAME_STRIDE,
            width=config["width"],
            history=config["history"],
            max_gap=config["max_gap"],
            max_age=config["max_age"],
            optimizer="AdamW",
            weight_decay=0.01,
            initial_lr=rate,
            min_lr_ratio=floor,
            schedule="cosine",
            grad_clip_norm=2.0,
            precision="float32",
            tf32=False,
        ),
        max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        gap_counts=gaps,
        epoch_totals=epoch_totals,
        elapsed_seconds=time.monotonic() - began,
        detector=detector,
        training_scope="sports_train45",
        calibration_suffixes=data.calibration,
        sequence_ids=data.sequence_ids,
    )
    if not smoke:
        path = destination / "final.pt"
        model.cpu()
        torch.save(model.state_dict(), path)
        reloaded = Association(condition)
        reloaded.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        if any(
            not torch.equal(value, reloaded.state_dict()[key])
            for key, value in model.state_dict().items()
        ):
            raise RuntimeError("fixed final checkpoint CPU reload differs")
        out.update(
            checkpoint=str(path),
            checkpoint_sha256=sha256_file(path),
            cpu_reload_difference=0.0,
        )
    (destination / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=(B1, B2))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("detector", choices=("coco", "s21"))
    parser.add_argument("physical", type=int)
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    train(args.condition, args.seed, args.detector, args.physical, args.smoke)
