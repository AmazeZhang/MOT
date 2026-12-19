"""S52 dataset scoping, shared initialization, and exact six-epoch fitting."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn

import s26_trackers as native
from s52_common import (
    SPEC,
    PartitionCounter,
    attach_partition_audit,
    build_s52_model,
    now,
    raw_digest,
    read_json,
    reset_seeds,
    sha256_file,
    write_json,
)


def scope_fit_config(scope: str, inv_doc: dict[str, Any], split_doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[int]], int]:
    """Return (train_meta_by_seq, tails_by_seq, expected_fit_queries) for D or PF."""
    train_all = inv_doc["train"]
    if scope == "D":
        fit_seqs = set(split_doc["motion_train"]["sequences"])
        tails = {k: list(v) for k, v in SPEC["data"]["dev_training_tails"].items()}
        expected_q = int(SPEC["matrix"]["dev8"]["queries"])
        return {s: train_all[s] for s in sorted(fit_seqs)}, tails, expected_q
    if scope == "PF":
        tails = {k: list(v) for k, v in inv_doc["calibration"].items()}
        expected_q = int(SPEC["matrix"]["bridge"]["queries"])
        return {s: train_all[s] for s in sorted(train_all)}, tails, expected_q
    raise ValueError(f"Unsupported fit scope: {scope}")


class S52TrainDataset(native.PairTrainDataset):
    """Scoped training dataset reading only the authorized split's GT and frozen S26 features."""

    def __init__(self, scope: str, inv_doc: dict[str, Any], split_doc: dict[str, Any]) -> None:
        self.kind = "pafpn"
        train_meta, tails, expected_q = scope_fit_config(scope, inv_doc, split_doc)
        self.data, self.fit, self.calibration = {}, [], {}
        for seq, meta in sorted(train_meta.items()):
            gt = Path(meta["path"]) / "gt/gt.txt"
            if sha256_file(gt) != meta["gt_sha256"]:
                raise RuntimeError(f"Train GT SHA-256 mismatch: {gt}")
            reader = native.FeatureReader("train", seq, kind=self.kind, min_conf=None)
            self.data[seq] = (reader, native.gts(gt))
            frames = reader.frames
            end = tails[seq][0] - 1 if seq in tails else frames
            self.fit.extend(
                (seq, frame)
                for frame in range(native.MAX_GAP + 1, end + 1, native.FRAME_STRIDE)
                if reader.offsets[frame] > reader.offsets[frame - 1]
            )
            if seq in tails:
                self.calibration[seq] = tuple(tails[seq])
        if len(self.fit) != expected_q:
            raise RuntimeError(f"Fit query count mismatch for {scope}: {len(self.fit)} != {expected_q}")


def init_model_for_arm(arm: str, seed: int):
    """Reset seeds, build BASE reference init, then rebuild arm and strict-load state_dict."""
    reset_seeds(seed)
    base_state = build_s52_model("BASE").state_dict()
    reset_seeds(seed)
    model = build_s52_model(arm)
    model.load_state_dict(base_state, strict=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != 356482:
        raise RuntimeError(f"Unexpected trainable parameter count for {arm}: {trainable}")
    return model


def _run_pair_objective_with_audit(model, ex, aug_rng, dev, counter: PartitionCounter | None):
    if counter is None or not hasattr(model, "audit"):
        return native.pair_objective(model, ex, aug_rng, dev)
    orig_cut_paste = native.cut_paste
    counter.mode = "real"

    def wrapped_cut_paste(*args, **kwargs):
        counter.mode = "synthetic"
        return orig_cut_paste(*args, **kwargs)

    native.cut_paste = wrapped_cut_paste
    try:
        return native.pair_objective(model, ex, aug_rng, dev)
    finally:
        native.cut_paste = orig_cut_paste
        counter.mode = "real"


def fit_arm(
    scope: str,
    arm: str,
    seed: int,
    dest: Path,
    inv_doc: dict[str, Any],
    split_doc: dict[str, Any],
    device: torch.device,
    physical: int,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=False)
    model = init_model_for_arm(arm, seed)
    initial = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    init_digest = raw_digest(*(v.detach().contiguous().numpy() for v in model.state_dict().values()))
    model.to(device).train()

    dataset = S52TrainDataset(scope, inv_doc, split_doc)
    order = list(dataset.fit)
    if native.BATCH != 3 or native.LR != 3e-4 or native.PAIR_EPOCHS != 6:
        raise RuntimeError("Inherited S26 training recipe mismatch")

    epochs = 1 if smoke else native.PAIR_EPOCHS
    total_steps = 12 if smoke else epochs * math.ceil(len(order) / 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=native.LR, weight_decay=0.01)
    augmentation_rng = random.Random(seed + 19)

    counter = PartitionCounter() if hasattr(model, "audit") else None
    attach_partition_audit(model, counter)

    active_grad = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in model.named_parameters()}
    step = 0
    samples = 0
    first_times: list[float] = []
    curves: list[dict[str, Any]] = []
    gaps: Counter[int] = Counter()
    t0 = time.monotonic()

    with (dest / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for epoch in range(1, epochs + 1):
            span = time.monotonic()
            epoch_start_step = step
            epoch_start_samples = samples
            rng_before = hashlib.sha256(repr(augmentation_rng.getstate()).encode("utf-8")).hexdigest()
            stream_hash = hashlib.sha256()
            totals: Counter[str] = Counter()
            grad_norm_max = 0.0
            random.Random(seed + epoch).shuffle(order)

            for first in range(0, len(order), 3):
                batch = order[first : first + 3]
                optimizer.zero_grad(set_to_none=True)
                step_parts: list[dict[str, float]] = []
                for seq, frame in batch:
                    ex = dataset.sample(seq, frame, epoch)
                    gaps.update(ex["sampled_gaps"])
                    stream_hash.update(f"{seq}/{frame}/{ex['sampled_gaps']}/".encode("utf-8"))
                    stream_hash.update(ex["predictions"].tobytes())
                    stream_hash.update(ex["positives"].tobytes())
                    loss, pieces = _run_pair_objective_with_audit(model, ex, augmentation_rng, device, counter)
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError(f"Non-finite training loss in {scope}/{arm}/s{seed} at step {step + 1}")
                    (loss / len(batch)).backward()
                    step_parts.append({"loss": float(loss.detach()), **{k: float(v.detach()) for k, v in pieces.items()}})

                grad = float(nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True))
                grad_norm_max = max(grad_norm_max, grad)
                if smoke:
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            active_grad[name].logical_or_(param.grad != 0)
                optimizer.step()
                step += 1
                samples += len(batch)
                lr = native.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
                optimizer.param_groups[0]["lr"] = lr
                means = {k: sum(p[k] for p in step_parts) / len(step_parts) for k in step_parts[0]}
                totals.update(means)
                totals["grad_norm"] += grad
                dt = time.monotonic() - t0
                stream.write(
                    f'{{"epoch":{epoch},"step":{step},"samples":{samples},"lr":{lr},"grad_norm":{grad},"elapsed_seconds":{dt},'
                    + ",".join(f'"{k}":{v}' for k, v in means.items())
                    + "}\n"
                )
                if step <= 12:
                    first_times.append(dt)
                if step % 400 == 0:
                    write_json(
                        dest / "heartbeat.json",
                        {"at": now(), "epoch": epoch, "step": step, "planned_steps": total_steps, "samples": samples, "last_grad_norm": grad},
                    )
                if smoke and step == total_steps:
                    break

            epoch_steps = step - epoch_start_step
            epoch_rec = {
                "epoch": epoch,
                "optimizer_steps": epoch_steps,
                "cumulative_steps": step,
                "samples": samples - epoch_start_samples,
                "cumulative_samples": samples,
                "lr_after": lr,
                "grad_norm_max": grad_norm_max,
                "raw_sample_stream_sha256": stream_hash.hexdigest(),
                "augmentation_rng_before_sha256": rng_before,
                "augmentation_rng_after_sha256": hashlib.sha256(repr(augmentation_rng.getstate()).encode("utf-8")).hexdigest(),
                "elapsed_seconds": time.monotonic() - span,
                "cumulative_wall_seconds": time.monotonic() - t0,
                **{k: v / epoch_steps for k, v in totals.items()},
            }
            curves.append(epoch_rec)
            write_json(dest / f"epoch_{epoch}.json", epoch_rec)
            if smoke and step == total_steps:
                break

    if step != total_steps:
        raise RuntimeError(f"Step count mismatch for {arm}: {step} != {total_steps}")
    if not smoke and (samples != len(order) * epochs or set(gaps) != set(range(1, 13))):
        raise RuntimeError(f"Coverage/gap mismatch for {arm}: samples={samples}, gaps={sorted(gaps)}")

    attach_partition_audit(model, None)
    torch.cuda.synchronize(device)
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_res = int(torch.cuda.max_memory_reserved(device))
    elapsed = time.monotonic() - t0

    model.cpu()
    if not all(bool(torch.isfinite(v).all().item()) for v in model.state_dict().values()):
        raise RuntimeError(f"Non-finite weights after training {scope}/{arm}/s{seed}")

    changed_by_param = {k: int((v.detach() != initial[k]).sum().item()) for k, v in model.named_parameters()}
    cp_path = None
    cp_sha = None
    if not smoke:
        cp_path = dest / "final.pt"
        torch.save(model.state_dict(), cp_path)
        mirror = build_s52_model(arm)
        mirror.load_state_dict(torch.load(cp_path, map_location="cpu", weights_only=True), strict=True)
        if not all(torch.equal(v, mirror.state_dict()[k]) for k, v in model.state_dict().items()):
            raise RuntimeError(f"Checkpoint exact CPU reload failed for {scope}/{arm}/s{seed}")
        cp_sha = sha256_file(cp_path)

    grad_union = None
    if smoke:
        grad_union = {}
        for name, mask in active_grad.items():
            blk = name.split(".", 1)[0]
            entry = grad_union.setdefault(blk, {"trainable": 0, "nonzero_finite_union": 0})
            entry["trainable"] += int(mask.numel())
            entry["nonzero_finite_union"] += int(mask.sum().item())

    steady_s = (first_times[11] - first_times[3]) / 8.0 if len(first_times) >= 12 else elapsed / max(1, step)
    receipt = {
        "status": "COMPLETED",
        "scope": scope,
        "arm": arm,
        "seed": int(seed),
        "physical_gpu": int(physical),
        "smoke": bool(smoke),
        "epochs": epochs,
        "steps": int(step),
        "samples": int(samples),
        "fit_items_per_epoch": len(order),
        "checkpoint": str(cp_path) if cp_path else None,
        "checkpoint_sha256": cp_sha,
        "steps_log_sha256": sha256_file(dest / "steps.jsonl"),
        "reload": "EXACT" if not smoke else "SMOKE_NOT_SAVED",
        "selection": "12-step engineering only" if smoke else "fixed epoch 6",
        "elapsed_seconds": float(elapsed),
        "steady_seconds_per_step": float(steady_s),
        "peak_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "sampled_gaps": {str(k): int(v) for k, v in sorted(gaps.items())},
        "initial_digest": init_digest,
        "parameters": 356482,
        "parameters_with_changed_values": sum(changed_by_param.values()),
        "changed_values_by_parameter": changed_by_param,
        "gradient_union": grad_union,
        "partition_stats": counter.summary() if counter is not None else None,
        "curves": curves,
    }
    write_json(dest / "summary.json", receipt)
    return receipt


def load_trained_s52_model(arm: str, fit_dir: Path, device: torch.device):
    summary = read_json(fit_dir / "summary.json")
    cp = Path(summary["checkpoint"])
    expected = summary["checkpoint_sha256"]
    if sha256_file(cp) != expected:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {cp}")
    model = build_s52_model(arm)
    model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), expected
