#!/usr/bin/env python3
"""S39-rev2 Stage A1: Dense-crowd VRAM stress test (GPU 1) + 6-GPU motion_dev8 prob_thresh calibration."""

import csv
import json
from pathlib import Path
import time

import numpy as np

from s39r2_common import (
    DANCE_ROOT,
    RUN,
    S26,
    S36_M3_TRAIN40_S73_CKPT,
    command,
    freeze,
    guard,
    next_guard_id,
    now,
    read,
    spec,
    split_sequences,
    write,
)
from s39r2_sam31_engine import emit_arm_from_cache, write_mot_txt


def _find_densest_train40(train40: list[str]) -> tuple[str, int]:
    best_seq, best_conc = "dancetrack0020", 0
    for seq in train40:
        gt = DANCE_ROOT / "train" / seq / "gt/gt.txt"
        pf: dict[int, set[int]] = {}
        for line in gt.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split(",")
            pf.setdefault(int(parts[0]), set()).add(int(parts[1]))
        mx = max(len(v) for v in pf.values()) if pf else 0
        if mx > best_conc:
            best_conc, best_seq = mx, seq
    return best_seq, best_conc


def main():
    g = guard()
    assert read(RUN / "stage_a0.json").get("passed") is True, "Stage A0 must PASS before Stage A1"
    proto = spec()
    splits = split_sequences()
    train40 = splits["train40"]
    dev8 = splits["motion_dev8"]
    img_train = DANCE_ROOT / "train"
    det_train = S26 / "detector_features/train"
    w_train = lambda s: int(read(det_train / s / "summary.json")["frames"])

    densest_seq, densest_conc = _find_densest_train40(train40)
    stress_seqs = ["dancetrack0020"] if densest_seq == "dancetrack0020" else ["dancetrack0020", densest_seq]

    freeze("stage_a1", choices={
        "stress_seqs": stress_seqs,
        "densest_train40_concurrent_gt": densest_conc,
        "prob_thresh_grid": proto["sam31_runtime_config"]["prob_thresh_calibration_grid_dev8"],
        "zero_val25_access": True,
    })

    # 1. Dense-crowd VRAM stress test on GPU 1 (batch_size=2, fallback batch_size=1 if >21.0 GiB or OOM)
    a1_dir = RUN / "stage_a1"
    stress_attempts = []
    safe_batch_size = None
    stress_vram_max = None
    stress_oom_count = 0
    stress_metas = {}

    for bs in (2, 1):
        sdir = a1_dir / f"dense_stress_bs{bs}"
        attempt_ok = True
        metas_bs = {}
        try:
            for seq in stress_seqs:
                meta_p = sdir / "meta/M31_A0_NATIVE_SAM31" / f"{seq}.json"
                if not meta_p.exists():
                    g.launch(
                        next_guard_id(f"a1_stress_bs{bs}_{seq[-4:]}_g1"),
                        (1,),
                        command(
                            "s39r2_worker", "--physical-gpu", "1",
                            "--img-root", str(img_train), "--det-root", str(det_train),
                            "--arm", "M31_A0_NATIVE_SAM31", "--seqs", seq,
                            "--out-dir", str(sdir), "--prob-thresh", "0.50",
                            "--batch-size", str(bs), "--skip-existing", mode="sam31",
                        ),
                    )
                metas_bs[seq] = read(meta_p)
        except Exception as exc:
            attempt_ok = False
            stress_oom_count += 1
            stress_attempts.append({"batch_size": bs, "status": "FAILED", "error": str(exc)})
            continue

        max_vram_bs = max(float(m["peak_vram_gib"]) for m in metas_bs.values())
        non_fin = sum(int(m["telemetry"]["non_finite_events"]) for m in metas_bs.values())
        zero_ptrs = sum(int(m["telemetry"]["obj_ptr_zero_padded_count"]) for m in metas_bs.values())
        found_ptrs = sum(int(m["telemetry"]["obj_ptr_found_count"]) for m in metas_bs.values())
        dropped = sum(int(m["telemetry"]["num_obj_dropped_total"]) for m in metas_bs.values())

        stress_attempts.append({
            "batch_size": bs,
            "status": "HIGH_VRAM_FALLBACK" if (bs == 2 and max_vram_bs > 21.0) else "OK",
            "max_peak_vram_gib": max_vram_bs,
            "non_finite_events": non_fin,
            "obj_ptr_found_count": found_ptrs,
            "obj_ptr_zero_padded_count": zero_ptrs,
            "num_obj_dropped_total": dropped,
            "per_seq": {s: {"frames": m["frames"], "peak_vram_gib": m["peak_vram_gib"], "fps": m["fps"], "max_obj_tracked_frame": m["telemetry"]["max_obj_tracked_frame"]} for s, m in metas_bs.items()},
        })
        if attempt_ok and non_fin == 0 and zero_ptrs == 0 and found_ptrs > 0:
            if bs == 2 and max_vram_bs > 21.0:
                continue
            safe_batch_size = bs
            stress_vram_max = max_vram_bs
            stress_metas = metas_bs
            break

    if safe_batch_size is None:
        # Both bs=2 (>21 GiB or OOM) and bs=1 failed or bs=1 > 22 GiB
        if stress_attempts and stress_attempts[-1].get("status") == "OK":
            safe_batch_size = stress_attempts[-1]["batch_size"]
            stress_vram_max = stress_attempts[-1]["max_peak_vram_gib"]
        else:
            stress_vram_max = max((a.get("max_peak_vram_gib", 99.0) for a in stress_attempts), default=99.0)

    stress_payload = {
        "at": now(),
        "stress_sequences": stress_seqs,
        "densest_train40_seq": densest_seq,
        "densest_train40_concurrent_gt": densest_conc,
        "locked_safe_batch_size": safe_batch_size,
        "dense_crowd_peak_vram_gib": stress_vram_max,
        "dense_crowd_oom_or_fail_attempts": stress_oom_count,
        "attempts": stress_attempts,
    }
    write(RUN / "dense_vram_stress.json", stress_payload)

    if safe_batch_size is None or stress_vram_max > 22.0:
        fail_a1 = {
            "at": now(), "status": "GATE_FAIL_DENSE_VRAM", "passed": False,
            "dense_crowd_peak_vram_gib": stress_vram_max, "safe_batch_size": safe_batch_size,
            "stress": stress_payload,
        }
        write(RUN / "stage_a1.json", fail_a1)
        print("S39-REV2 STAGE A1 GATE FAIL (VRAM):", json.dumps(fail_a1, indent=2))
        return

    # 2. 6-GPU parallel motion_dev8 sweep over default_output_prob_thresh in {0.50, 0.60, 0.70}
    thresh_grid = [float(x) for x in proto["sam31_runtime_config"]["prob_thresh_calibration_grid_dev8"]]
    dev8_frames = sum(w_train(s) for s in dev8)
    tr_root = a1_dir / "dev8_tracks"
    eval_conds = []
    sweep_meta = {}

    for th in thresh_grid:
        tag = f"th_{int(round(th * 100)):03d}"
        ro_dir = a1_dir / "dev8_rollouts" / tag
        c_dir = RUN / "cache/dev8_cal" / tag
        t_sw0 = time.perf_counter()
        missing = [s for s in dev8 if not (c_dir / f"{s}.npz").exists()]
        if missing:
            shards = g.distribute(missing, weight_fn=w_train)
            jobs = []
            for card, sub in shards.items():
                rid = next_guard_id(f"a1_{tag}_g{card}")
                jobs.append((
                    rid, (card,),
                    command(
                        "s39r2_worker", "--physical-gpu", str(card),
                        "--img-root", str(img_train), "--det-root", str(det_train),
                        "--arm", "M31_A0_NATIVE_SAM31", "--seqs", ",".join(sub),
                        "--out-dir", str(ro_dir), "--cache-dir", str(c_dir),
                        "--prob-thresh", f"{th:.2f}", "--batch-size", str(safe_batch_size),
                        "--skip-existing", mode="sam31",
                    ),
                    None,
                ))
            g.parallel(jobs)
        sw_wall = time.perf_counter() - t_sw0

        a0_cond = f"M31_A0_{tag}"
        zs_cond = f"M31_A2_ZS_{tag}"
        eval_conds.extend([a0_cond, zs_cond])
        vram_th = 0.0
        fps_list = []
        tot_rows = 0
        for seq in dev8:
            cnpz = c_dir / f"{seq}.npz"
            assert cnpz.exists()
            m = read(ro_dir / "meta/M31_A0_NATIVE_SAM31" / f"{seq}.json")
            assert m.get("gt_read") is False
            vram_th = max(vram_th, float(m["peak_vram_gib"]))
            fps_list.append(float(m["fps"]))
            tot_rows += int(m["row_count"])
            write_mot_txt(emit_arm_from_cache(cnpz, "M31_A0_NATIVE_SAM31"), tr_root / a0_cond / f"{seq}.txt")
            write_mot_txt(emit_arm_from_cache(cnpz, "M31_A2_M3_ZERO_SHOT_SAM2", amodal_ckpt=str(S36_M3_TRAIN40_S73_CKPT)), tr_root / zs_cond / f"{seq}.txt")
        sweep_meta[tag] = {
            "prob_thresh": th, "wall_seconds": sw_wall, "mean_seq_fps": float(np.mean(fps_list)),
            "max_peak_vram_gib": vram_th, "total_rows": tot_rows, "cache_dir": str(c_dir),
        }

    if not (a1_dir / "dev8_official/metrics_summary.json").exists():
        g.cpu(
            "a1_dev8_thresh_score",
            command(
                "s39r2_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "train",
                "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
                "--seqs", ",".join(dev8), "--out-dir", str(a1_dir / "dev8_official"), "--with-clear", mode="scorer",
            ),
        )
    sc = read(a1_dir / "dev8_official/metrics_summary.json")["scores"]

    cal_rows = []
    for th in thresh_grid:
        tag = f"th_{int(round(th * 100)):03d}"
        for arm_lbl, cname in (("M31_A0_NATIVE_SAM31", f"M31_A0_{tag}"), ("M31_A2_M3_ZERO_SHOT_SAM2", f"M31_A2_ZS_{tag}")):
            m = sc[cname]["COMBINED_SEQ"]
            cal_rows.append({
                "prob_thresh": th,
                "tag": tag,
                "arm": arm_lbl,
                "frames": dev8_frames,
                **{k: m[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
                "max_peak_vram_gib": sweep_meta[tag]["max_peak_vram_gib"],
                "mean_seq_fps": sweep_meta[tag]["mean_seq_fps"],
            })

    cal_csv = RUN / "dev8_prob_thresh_calibration.csv"
    with cal_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cal_rows[0].keys()))
        w.writeheader()
        w.writerows(cal_rows)

    win_th = max(
        thresh_grid,
        key=lambda t: (
            float(sc[f"M31_A0_th_{int(round(t * 100)):03d}"]["COMBINED_SEQ"]["HOTA"]),
            float(sc[f"M31_A0_th_{int(round(t * 100)):03d}"]["COMBINED_SEQ"]["AssA"]),
            -float(sc[f"M31_A0_th_{int(round(t * 100)):03d}"]["COMBINED_SEQ"]["FP"]),
        ),
    )
    win_tag = f"th_{int(round(win_th * 100)):03d}"
    win_a0 = sc[f"M31_A0_{win_tag}"]["COMBINED_SEQ"]
    win_zs = sc[f"M31_A2_ZS_{win_tag}"]["COMBINED_SEQ"]

    # Conservative 6-GPU runtime projection from dev8 FPS (41,796 train40 + 25,508 val25 = 67,304 frames)
    mean_fps = sweep_meta[win_tag]["mean_seq_fps"]
    proj_hours = (67304.0 / max(mean_fps, 0.1)) / 6.0 / 3600.0
    max_vram_all = max(stress_vram_max, *(v["max_peak_vram_gib"] for v in sweep_meta.values()))

    passed = (
        (max_vram_all <= 22.0)
        and (stress_oom_count == 0 or safe_batch_size == 1)
        and (proj_hours <= 4.0)
        and (float(win_a0["HOTA"]) >= 57.827)
    )

    payload = {
        "at": now(),
        "status": "PASS" if passed else "GATE_FAIL",
        "passed": passed,
        "locked_safe_batch_size": safe_batch_size,
        "dense_crowd_peak_vram_gib": stress_vram_max,
        "dev8_max_peak_vram_gib": max(v["max_peak_vram_gib"] for v in sweep_meta.values()),
        "max_peak_vram_gib": max_vram_all,
        "projected_6gpu_train40_val25_hours": proj_hours,
        "winning_prob_thresh": win_th,
        "winning_tag": win_tag,
        "winning_cache_dir": sweep_meta[win_tag]["cache_dir"],
        "winning_dev8_M31_A0": win_a0,
        "winning_dev8_M31_A2_ZS": win_zs,
        "s36_dev8_a0_anchor": 56.827,
        "delta_over_s36_dev8_a0": float(win_a0["HOTA"]) - 56.827,
        "sweep_rows": cal_rows,
        "stress": stress_payload,
    }
    write(RUN / "stage_a1.json", payload)
    print("S39-REV2 STAGE A1:", json.dumps({
        "passed": passed, "safe_bs": safe_batch_size, "dense_vram": stress_vram_max,
        "proj_h": proj_hours, "win_th": win_th, "win_a0_HOTA": win_a0["HOTA"], "win_zs_HOTA": win_zs["HOTA"],
    }, indent=2))


if __name__ == "__main__":
    main()
