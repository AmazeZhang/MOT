#!/usr/bin/env python3
"""Run S19's only closed loop per arm and preserve pre-assignment score samples."""

import argparse
from functools import partial

import numpy as np

from run_s16_c_eval import evaluate
from run_s18_eval import load_final
from run_s19 import (
    CONDITIONS, EPOCHS, EVAL_IDS, PROTOCOL, RUN_ROOT, STEPS, TRAIN_IDS, check_environment,
    config_for, guarded_result, read, sha256_file,
)


SCORE_FIELDS = ("detector_all", "detector_active", "id_top_posterior", "id_newborn_posterior")


class ScoreCapture:
    def __init__(self):
        self.values = {name: [] for name in SCORE_FIELDS}
        self.active_without_decoder = 0
        self.frames = 0

    def append(self, name, values):
        self.values[name].append(values.detach().float().cpu().numpy())

    def observe(self, detections, scores, id_scores):
        self.frames += 1
        self.append("detector_all", detections["pred_logits"][0].sigmoid().amax(-1))
        self.append("detector_active", scores)
        if id_scores is None:
            self.active_without_decoder += scores.numel()
        else:
            if id_scores.shape[0] != scores.numel():
                raise RuntimeError("decoder posterior coverage does not match active detections")
            self.append("id_top_posterior", id_scores.amax(-1))
            self.append("id_newborn_posterior", id_scores[:, -1])

    def save(self, path):
        arrays = {name: np.concatenate(values) if values else np.empty(0, dtype=np.float32)
                  for name, values in self.values.items()}
        for name, array in arrays.items():
            if not np.isfinite(array).all() or not ((0 <= array) & (array <= 1)).all():
                raise RuntimeError(f"invalid probability in {name}")
        if (arrays["id_top_posterior"].size != arrays["id_newborn_posterior"].size
                or arrays["id_top_posterior"].size+self.active_without_decoder != arrays["detector_active"].size):
            raise RuntimeError("unaccounted active detections in score capture")
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as out:
            np.savez_compressed(out, **arrays)
        return {"sha256": sha256_file(path), "frames": self.frames,
                "active_without_decoder": self.active_without_decoder,
                "counts": {key: int(value.size) for key,value in arrays.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("eval_id", choices=EVAL_IDS)
    args = parser.parse_args()
    arm = CONDITIONS.index(args.condition)
    if args.eval_id != EVAL_IDS[arm]:
        parser.error("condition and evaluation attempt must match")
    check_environment()
    lock = read(RUN_ROOT/"runtime_lock.json")
    if lock["status"] != "PASS" or lock["protocol_sha256"] != sha256_file(PROTOCOL):
        raise RuntimeError("S19 evaluation requires its frozen accepted runtime")
    load_epoch6 = partial(load_final, run_root=RUN_ROOT, conditions=CONDITIONS, train_ids=TRAIN_IDS,
                         protocol=PROTOCOL, final_epoch=EPOCHS, steps=STEPS, guard=guarded_result)
    evaluate(args.condition, TRAIN_IDS[arm], args.eval_id, run_root=RUN_ROOT, conditions=CONDITIONS,
             config_for=config_for, checkpoint_loader=load_epoch6, export_conflicts=True, score_capture=ScoreCapture)
