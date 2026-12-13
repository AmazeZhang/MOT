#!/usr/bin/env python3
"""S37 Stage A1 (Pillar 2): Zero-leakage D-FINE-X detector shootout on motion_dev8 (D0 vs D1 vs D2_640 [+ fallback 960])."""

import json
from pathlib import Path

from s37_common import DANCE_ROOT, DFINE_WEIGHTS, GPU, RUN, S26, command, freeze, guard, next_guard_id, now, read, split_sequences, write


def frame_weight_dance_train(seq: str) -> int:
    return int(read(S26 / "detector_features/train" / seq / "summary.json")["frames"])


def frame_weight_dance_val(seq: str) -> int:
    return int(read(S26 / "detector_features/val" / seq / "summary.json")["frames"])


def run_parallel_dfine_infer(g, prefix: str, model_dir: Path, img_root: Path, seqs: list[str], out_dir: Path, resolution: int, weight_fn):
    if all((out_dir / s / "summary.json").exists() and (out_dir / s / "boxes.bin").exists() for s in seqs):
        return
    shards = g.distribute(seqs, weight_fn=weight_fn)
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"{prefix}_g{card}")
        args = [
            "s37_dfine_infer",
            "--physical-gpu", str(card),
            "--model-dir", str(model_dir),
            "--img-root", str(img_root),
            "--seqs", ",".join(sub_seqs),
            "--out-dir", str(out_dir),
            "--resolution", str(resolution),
            "--conf-min", "0.15",
            "--batch-size", "16",
            "--skip-existing",
        ]
        jobs.append((rid, (card,), command(*args, mode="dfine"), None))
    g.parallel(jobs)


def main():
    g = guard()
    proto = read(RUN / "stage_a0.json")
    assert proto.get("status") == "PASS", "Stage A0 must PASS before Stage A1."

    splits = split_sequences()
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]
    train40 = splits["train40"]
    val25 = splits["val25"]
    img_train = DANCE_ROOT / "train"
    img_val = DANCE_ROOT / "val"

    freeze("stage_a1", choices={"dev8_seqs": len(dev8), "train32_seqs": len(train32), "zero_val25_access": True})
    a1_dir = RUN / "stage_a1"

    # 1. Baseline D0_YOLOX_TRAIN40 static DetA on motion_dev8
    d0_eval_dir = a1_dir / "eval_d0_yolox_dev8"
    if not (d0_eval_dir / "detector_static_eval.json").exists():
        g.cpu(
            "a1_d0_yolox_dev8_deta",
            command(
                "s37_score", "--mode", "detector", "--gt-root", str(img_train),
                "--det-root", str(S26 / "detector_features/train"),
                "--seqs", ",".join(dev8), "--out-dir", str(d0_eval_dir), mode="scorer",
            ),
        )
    d0_res = read(d0_eval_dir / "detector_static_eval.json")
    d0_deta = float(d0_res["best_static_DetA"])

    # 2. D1_DFINE_X_ZEROSHOT (640x640) on train40 -> static DetA on motion_dev8
    d1_t40_det = RUN / "dfine_det/dance_train40_d1_zeroshot"
    run_parallel_dfine_infer(g, "a1_d1_zs_t40", DFINE_WEIGHTS, img_train, train40, d1_t40_det, 640, frame_weight_dance_train)
    d1_eval_dir = a1_dir / "eval_d1_zeroshot_dev8"
    if not (d1_eval_dir / "detector_static_eval.json").exists():
        g.cpu(
            "a1_d1_dev8_deta",
            command(
                "s37_score", "--mode", "detector", "--gt-root", str(img_train),
                "--det-root", str(d1_t40_det),
                "--seqs", ",".join(dev8), "--out-dir", str(d1_eval_dir), mode="scorer",
            ),
        )
    d1_res = read(d1_eval_dir / "detector_static_eval.json")
    d1_deta = float(d1_res["best_static_DetA"])

    # 3. D2_DFINE_X_M32_FT (640x640, 6 ep, stride=2, 6x4090D DDP, strictly motion_train32!) -> static DetA on motion_dev8
    d2_m32_640_dir = RUN / "models/dfine/d2_dance_m32_640"
    if not (d2_m32_640_dir / "model.safetensors").exists():
        g.launch(
            next_guard_id("a1_d2_m32_ft_640"),
            GPU,
            command(
                "s37_dfine_train",
                "--init-dir", str(DFINE_WEIGHTS), "--img-root", str(img_train), "--gt-root", str(img_train),
                "--seqs", ",".join(train32), "--out-dir", str(d2_m32_640_dir),
                "--curve-csv", str(d2_m32_640_dir / "curve.csv"), "--summary-json", str(d2_m32_640_dir / "train_summary.json"),
                "--resolution", "640", "--epochs", "6", "--stride", "2", "--batch-size", "4", "--grad-accum", "1", "--seed", "73",
                mode="dfine",
            ),
        )
    d2_m32_640_det = RUN / "dfine_det/dance_dev8_d2_m32_640"
    run_parallel_dfine_infer(g, "a1_d2_640_dev8", d2_m32_640_dir, img_train, dev8, d2_m32_640_det, 640, frame_weight_dance_train)
    d2_640_eval_dir = a1_dir / "eval_d2_m32_640_dev8"
    if not (d2_640_eval_dir / "detector_static_eval.json").exists():
        g.cpu(
            "a1_d2_640_dev8_deta",
            command(
                "s37_score", "--mode", "detector", "--gt-root", str(img_train),
                "--det-root", str(d2_m32_640_det),
                "--seqs", ",".join(dev8), "--out-dir", str(d2_640_eval_dir), mode="scorer",
            ),
        )
    d2_640_res = read(d2_640_eval_dir / "detector_static_eval.json")
    d2_640_deta = float(d2_640_res["best_static_DetA"])

    candidates = {
        "D1_DFINE_X_ZEROSHOT": {"deta": d1_deta, "threshold": d1_res["best_threshold"], "res": 640, "family": "D1", "model_m32": str(DFINE_WEIGHTS)},
        "D2_DFINE_X_M32_FT_640": {"deta": d2_640_deta, "threshold": d2_640_res["best_threshold"], "res": 640, "family": "D2", "model_m32": str(d2_m32_640_dir)},
    }

    # 4. At most ONE 960x960 fallback if max(D1, D2_640) < D0 + 0.50
    fallback_triggered = max(d1_deta, d2_640_deta) < (d0_deta + 0.50)
    if fallback_triggered:
        d2_m32_960_dir = RUN / "models/dfine/d2_dance_m32_960"
        if not (d2_m32_960_dir / "model.safetensors").exists():
            g.launch(
                next_guard_id("a1_d2_m32_ft_960"),
                GPU,
                command(
                    "s37_dfine_train",
                    "--init-dir", str(DFINE_WEIGHTS), "--img-root", str(img_train), "--gt-root", str(img_train),
                    "--seqs", ",".join(train32), "--out-dir", str(d2_m32_960_dir),
                    "--curve-csv", str(d2_m32_960_dir / "curve.csv"), "--summary-json", str(d2_m32_960_dir / "train_summary.json"),
                    "--resolution", "960", "--epochs", "6", "--stride", "2", "--batch-size", "2", "--grad-accum", "2", "--seed", "73",
                    mode="dfine",
                ),
            )
        d2_m32_960_det = RUN / "dfine_det/dance_dev8_d2_m32_960"
        run_parallel_dfine_infer(g, "a1_d2_960_dev8", d2_m32_960_dir, img_train, dev8, d2_m32_960_det, 960, frame_weight_dance_train)
        d2_960_eval_dir = a1_dir / "eval_d2_m32_960_dev8"
        if not (d2_960_eval_dir / "detector_static_eval.json").exists():
            g.cpu(
                "a1_d2_960_dev8_deta",
                command(
                    "s37_score", "--mode", "detector", "--gt-root", str(img_train),
                    "--det-root", str(d2_m32_960_det),
                    "--seqs", ",".join(dev8), "--out-dir", str(d2_960_eval_dir), mode="scorer",
                ),
            )
        d2_960_res = read(d2_960_eval_dir / "detector_static_eval.json")
        candidates["D2_DFINE_X_M32_FT_960"] = {
            "deta": float(d2_960_res["best_static_DetA"]),
            "threshold": d2_960_res["best_threshold"],
            "res": 960,
            "family": "D2",
            "model_m32": str(d2_m32_960_dir),
        }

    winner_name = max(candidates, key=lambda k: candidates[k]["deta"])
    winner = candidates[winner_name]
    gate_passed = float(winner["deta"]) >= (d0_deta + 0.50)

    # 5. If gate passed, materialize final winner train40 + val25 detection caches (gt_read=false)
    winner_model_final = None
    winner_train40_det = None
    winner_val25_det = None
    winner_dev8_cal_det = None

    if gate_passed:
        win_res = int(winner["res"])
        if winner["family"] == "D1":
            winner_model_final = str(DFINE_WEIGHTS)
            winner_train40_det = str(d1_t40_det)
            winner_dev8_cal_det = str(d1_t40_det)
            winner_val25_det = str(RUN / "dfine_det/dance_val25_winner")
            run_parallel_dfine_infer(g, "a1_win_v25", DFINE_WEIGHTS, img_val, val25, Path(winner_val25_det), win_res, frame_weight_dance_val)
        else:
            # Fine-tune final D2 on full train40 with exact locked recipe (zero val25/test35 overlap)
            bs, ga = (4, 1) if win_res == 640 else (2, 2)
            d2_t40_dir = RUN / f"models/dfine/d2_dance_train40_{win_res}"
            if not (d2_t40_dir / "model.safetensors").exists():
                g.launch(
                    next_guard_id(f"a1_d2_t40_ft_{win_res}"),
                    GPU,
                    command(
                        "s37_dfine_train",
                        "--init-dir", str(DFINE_WEIGHTS), "--img-root", str(img_train), "--gt-root", str(img_train),
                        "--seqs", ",".join(train40), "--out-dir", str(d2_t40_dir),
                        "--curve-csv", str(d2_t40_dir / "curve.csv"), "--summary-json", str(d2_t40_dir / "train_summary.json"),
                        "--resolution", str(win_res), "--epochs", "6", "--stride", "2", "--batch-size", str(bs), "--grad-accum", str(ga), "--seed", "73",
                        mode="dfine",
                    ),
                )
            winner_model_final = str(d2_t40_dir)
            winner_dev8_cal_det = str(RUN / f"dfine_det/dance_dev8_d2_m32_{win_res}")
            winner_train40_det = str(RUN / "dfine_det/dance_train40_winner")
            winner_val25_det = str(RUN / "dfine_det/dance_val25_winner")
            run_parallel_dfine_infer(g, "a1_win_t40", d2_t40_dir, img_train, train40, Path(winner_train40_det), win_res, frame_weight_dance_train)
            run_parallel_dfine_infer(g, "a1_win_v25", d2_t40_dir, img_val, val25, Path(winner_val25_det), win_res, frame_weight_dance_val)

    shootout = {
        "at": now(),
        "scope": "motion_dev8_static_DetA",
        "d0_yolox_train40": {"best_static_DetA": d0_deta, "best_threshold": d0_res["best_threshold"], "overall": d0_res["best_overall"]},
        "candidates": candidates,
        "fallback_960_triggered": fallback_triggered,
        "winner_name": winner_name,
        "winner": winner,
        "delta_over_d0_yolox": float(winner["deta"] - d0_deta),
        "gate_required_min_delta": 0.50,
        "passed": gate_passed,
        "winner_model_final": winner_model_final,
        "winner_dev8_cal_det": winner_dev8_cal_det,
        "winner_train40_det": winner_train40_det,
        "winner_val25_det": winner_val25_det,
    }
    write(RUN / "dfine_detector_shootout_dev8.json", shootout)
    write(RUN / "stage_a1.json", shootout)
    print("S37 STAGE A1 SHOOTOUT:", json.dumps({
        "d0_yolox": d0_deta,
        "candidates": {k: v["deta"] for k, v in candidates.items()},
        "winner": winner_name,
        "passed": gate_passed,
    }, indent=2))


if __name__ == "__main__":
    main()
