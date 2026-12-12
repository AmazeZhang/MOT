#!/usr/bin/env python3
"""S35 Stage A1: Engineering & constant-VRAM smoke on crowded sequence dancetrack0020 (GPU 1)."""

import json
import time

from s35_common import RUN, command, freeze, guard, next_guard_id, now, read, spec, write


def main():
    g = guard()
    proto = spec()
    gate = proto["gates"]["stage_a1_smoke"]
    seq = "dancetrack0020"
    stage_dir = RUN / "stage_a1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    freeze("stage_a1", choices={"sequence": seq, "physical_gpu": 1})

    arm_metas = {}
    for arm in ("S0_SAM2_NATIVE_BASE", "S1_CA_MEM_ONLINE"):
        run_id = next_guard_id(f"a1_{arm.lower()}")
        argv = command(
            "s35_worker",
            "--physical-gpu", "1",
            "--split", "train",
            "--arm", arm,
            "--seqs", seq,
            "--out-dir", str(stage_dir),
            mode="sam",
        )
        g.launch(run_id, (1,), argv)
        arm_metas[arm] = read(stage_dir / "meta" / arm / f"{seq}.json")

    score_dir = stage_dir / "official"
    g.cpu(
        "stage_a1_score",
        command(
            "s35_score",
            "--tracker-root", str(stage_dir / "tracks"),
            "--conditions", "S0_SAM2_NATIVE_BASE,S1_CA_MEM_ONLINE",
            "--seqs", seq,
            "--gt-split", "train",
            "--out-dir", str(score_dir),
            "--with-clear",
            mode="scorer",
        ),
    )
    scores = read(score_dir / "metrics_summary.json")

    val25_frames = 25508
    results = {}
    for arm, meta in arm_metas.items():
        fps = float(meta["fps"])
        proj_val25_hours_6gpu = (val25_frames / max(fps, 1e-6)) / 6.0 / 3600.0
        sc = scores["scores"][arm]["COMBINED_SEQ"]
        results[arm] = dict(
            frames=meta["frames"],
            elapsed_seconds=meta["elapsed_seconds"],
            fps=fps,
            peak_vram_gib=meta["peak_vram_gib"],
            projected_6gpu_val25_hours=proj_val25_hours_6gpu,
            telemetry=meta["telemetry"],
            metrics=sc,
        )

    max_vram = max(r["peak_vram_gib"] for r in results.values())
    max_proj_h = max(r["projected_6gpu_val25_hours"] for r in results.values())
    best_hota = max(r["metrics"]["HOTA"] for r in results.values())
    non_finite = sum(r["telemetry"]["non_finite_events"] for r in results.values())

    passed = (
        max_vram <= float(gate["max_peak_vram_gib"])
        and max_proj_h <= float(gate["max_projected_6gpu_val25_hours_per_arm"])
        and best_hota >= float(gate["min_hota_s0_or_s1"])
        and non_finite == 0
    )

    out = dict(
        at=now(),
        sequence=seq,
        physical_gpu=1,
        gate=gate,
        max_peak_vram_gib=max_vram,
        max_projected_6gpu_val25_hours=max_proj_h,
        best_hota=best_hota,
        non_finite_events=non_finite,
        passed=passed,
        arms=results,
    )
    write(RUN / "stage_a1.json", out)
    print("STAGE A1 RESULT:", json.dumps(out, indent=2))
    if not passed:
        raise RuntimeError(f"Stage A1 gate FAILED: vram={max_vram:.2f}, proj_h={max_proj_h:.3f}, best_hota={best_hota:.2f}")


if __name__ == "__main__":
    main()
