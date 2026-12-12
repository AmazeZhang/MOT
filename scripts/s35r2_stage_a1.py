#!/usr/bin/env python3
"""S35-rev2 Stage A1: Engineering & persistence smoke on dancetrack0020 (GPU 1, S0 + S1 + S2)."""

import json

from s35r2_common import RUN, command, freeze, guard, next_guard_id, now, read, spec, write


def main():
    g = guard()
    proto = spec()
    gate = proto["gates"]["stage_a1_smoke"]
    seq = "dancetrack0020"
    stage_dir = RUN / "stage_a1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    freeze("stage_a1", choices={"sequence": seq, "physical_gpu": 1, "arms": ["S0", "S1", "S2"]})

    arm_metas = {}
    for arm in ("S0_SAM2_NATIVE_BASE", "S1_CA_MEM_ONLINE", "S2_CA_BI_ISLAND"):
        meta_file = stage_dir / "meta" / arm / f"{seq}.json"
        txt_file = stage_dir / "tracks" / arm / f"{seq}.txt"
        if arm in ("S0_SAM2_NATIVE_BASE", "S1_CA_MEM_ONLINE") and meta_file.exists() and txt_file.exists():
            arm_metas[arm] = read(meta_file)
            continue
        rid = next_guard_id(f"a1_{arm.lower()}")
        argv = command(
            "s35r2_worker",
            "--physical-gpu", "1",
            "--split", "train",
            "--arm", arm,
            "--seqs", seq,
            "--out-dir", str(stage_dir),
            mode="sam",
        )
        g.launch(rid, (1,), argv)
        arm_metas[arm] = read(stage_dir / "meta" / arm / f"{seq}.json")

    score_dir = stage_dir / "official"
    g.cpu(
        "stage_a1_score",
        command(
            "s35r2_score",
            "--tracker-root", str(stage_dir / "tracks"),
            "--conditions", "S0_SAM2_NATIVE_BASE,S1_CA_MEM_ONLINE,S2_CA_BI_ISLAND",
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
        proj_h = (val25_frames / max(fps, 1e-6)) / 6.0 / 3600.0
        results[arm] = dict(
            frames=meta["frames"],
            elapsed_seconds=meta["elapsed_seconds"],
            fps=fps,
            peak_vram_gib=meta["peak_vram_gib"],
            projected_6gpu_val25_hours=proj_h,
            telemetry=meta["telemetry"],
            metrics=scores["scores"][arm]["COMBINED_SEQ"],
        )

    max_vram = max(r["peak_vram_gib"] for r in results.values())
    max_proj_h = max(r["projected_6gpu_val25_hours"] for r in results.values())
    best_s0_s1 = max(results["S0_SAM2_NATIVE_BASE"]["metrics"]["HOTA"], results["S1_CA_MEM_ONLINE"]["metrics"]["HOTA"])
    m2_t = results["S2_CA_BI_ISLAND"]["telemetry"]
    m2_actions = int(m2_t["islands_swapped"] + m2_t["islands_stitched"])
    non_finite = sum(r["telemetry"]["non_finite_events"] for r in results.values())

    passed = (
        max_vram <= float(gate["max_peak_vram_gib"])
        and max_proj_h <= float(gate["max_projected_6gpu_val25_hours_per_arm"])
        and best_s0_s1 >= float(gate["min_hota_s0_or_s1"])
        and m2_actions > 0
        and non_finite == 0
    )

    out = dict(
        at=now(),
        sequence=seq,
        physical_gpu=1,
        gate=gate,
        max_peak_vram_gib=max_vram,
        max_projected_6gpu_val25_hours=max_proj_h,
        best_hota_s0_or_s1=best_s0_s1,
        m2_nonzero_interventions=m2_actions,
        non_finite_events=non_finite,
        passed=passed,
        arms=results,
    )
    write(RUN / "stage_a1.json", out)
    print("STAGE A1 RESULT:", json.dumps(out, indent=2))
    if not passed:
        raise RuntimeError(
            f"Stage A1 gate FAILED: vram={max_vram:.2f}, proj_h={max_proj_h:.3f}, "
            f"best_s0_s1={best_s0_s1:.2f}, m2_actions={m2_actions}"
        )


if __name__ == "__main__":
    main()
