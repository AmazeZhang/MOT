#!/usr/bin/env python3
"""Single GT-free closed loop from each verified S18 final checkpoint."""

import argparse

import torch

from run_s16_c_eval import evaluate
from run_s18 import CleanTrajectoryContext, config_for
from s18_protocol import (
    CONDITIONS, EVAL_IDS, PHYSICAL_GPUS, PROTOCOL, RUN_ROOT, STEPS, TRAIN_IDS, guarded_result, read, sha256_file,
)


def load_final(condition, train_id, config):
    from models.motip import build

    if train_id != TRAIN_IDS[CONDITIONS.index(condition)]:
        raise RuntimeError("incorrect S18 condition checkpoint")
    guarded_result(train_id, PHYSICAL_GPUS)
    attempt = RUN_ROOT/"attempts"/train_id
    evidence = read(attempt/"epoch3.json")
    checkpoint = attempt/"epoch3.pth"
    expected = evidence["checkpoint_sha256"]
    if evidence["cpu_reload_max_abs_difference"] != 0 or sha256_file(checkpoint) != expected:
        raise RuntimeError("S18 final checkpoint reload or SHA gate failed")
    # Inputs are this experiment's completed guarded output, checked by SHA above.
    saved = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    if (saved["condition"], saved["epoch"], saved["global_step"], saved["protocol"]) != (
        condition, 3, STEPS, sha256_file(PROTOCOL),
    ):
        raise RuntimeError("checkpoint metadata differs from S18")
    model, _ = build(config)
    if condition == CONDITIONS[1]:
        model.trajectory_modeling = CleanTrajectoryContext(model.trajectory_modeling)
    model.load_state_dict(saved["model"], strict=True)
    if not all(torch.equal(value, saved["model"][name]) for name,value in model.state_dict().items()):
        raise RuntimeError("evaluation model differs from its checkpoint")
    return model.eval(), expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("eval_id", choices=EVAL_IDS)
    args = parser.parse_args()
    arm = CONDITIONS.index(args.condition)
    if args.eval_id != EVAL_IDS[arm]:
        parser.error("S18 attempt ID and condition must correspond")
    evaluate(args.condition, TRAIN_IDS[arm], args.eval_id, run_root=RUN_ROOT, conditions=CONDITIONS,
             config_for=config_for, checkpoint_loader=load_final, export_conflicts=True)
