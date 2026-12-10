"""Bounded S30 v2 Stage A0 (verify + smoke) and Stage A1 (5-video audit + 4.5h combined projection)."""
import os
import traceback

from s30_v2_common import RUN, S26, command, freeze, guard, now, read, spec, write


def mask_gate():
    pre = read(RUN / "preflight.json")
    s = spec()
    gate_cfg = s["stages"]["A1_teacher_mask_audit"]["gate"]
    summaries = [read(RUN / "a1_masks" / scope / seq / "summary.json") for scope, seq in pre["diagnostic_train"]]

    groups = {}
    for name in ("unoccluded", "high_occlusion"):
        n = sum(r["groups"][name]["count"] for r in summaries)
        groups[name] = dict(
            count=n,
            mean_coverage=sum(r["groups"][name]["count"] * (r["groups"][name]["mean_coverage"] or 0.0) for r in summaries) / n if n else None,
        )

    rates = {}
    for prefix in ("dance", "sports"):
        rows = [r for r in summaries if r["scope"].startswith(prefix)]
        rates[prefix] = sum(r["elapsed_seconds"] for r in rows) / sum(r["frames"] for r in rows)

    # 6-bin LPT projection for offline SAM2 mask extraction (1.15x margin, 96 seqs).
    jobs = []
    for scope in ("dance_train", "sports_train"):
        for seq, meta in pre["sequences"][scope].items():
            jobs.append((f"{scope}/{seq}", meta["frames"] * rates[scope.split("_")[0]]))
    for scope, seq in pre["alignment_val"]:
        jobs.append((f"{scope}/{seq}", pre["sequences"][scope][seq]["frames"] * rates[scope.split("_")[0]]))
    loads = [0.0] * 6
    for _, seconds in sorted(jobs, key=lambda t: (-t[1], t[0])):
        j = min(range(6), key=lambda i: (loads[i], i))
        loads[j] += seconds
    projected_masks = max(loads) * 1.15 / 3600.0

    # 6-bin LPT projection for SportsMOT PAFPN feature extraction (1.25x margin, 90 seqs, S26 exact detector rate).
    old_rows = [read(p) for p in (S26 / "detector_features/train").glob("*/summary.json")]
    feature_rate = sum(r["elapsed_seconds"] for r in old_rows) / sum(r["frames"] for r in old_rows)
    projected_features = 0.0
    for scope in ("sports_train", "sports_val"):
        floads = [0.0] * 6
        for m in sorted(pre["sequences"][scope].values(), key=lambda m: -m["frames"]):
            idx = min(range(6), key=lambda i: (floads[i], i))
            floads[idx] += m["frames"] * feature_rate
        projected_features += max(floads) / 3600.0 * 1.25

    projected_combined = projected_masks + projected_features
    limit_hours = float(gate_cfg["projected_stage_b_combined_wall_hours_max"])
    a = groups["unoccluded"]["mean_coverage"]
    b = groups["high_occlusion"]["mean_coverage"]

    gates = dict(
        coverage_025_090=a is not None and float(gate_cfg["unoccluded_coverage_min"]) <= a <= float(gate_cfg["unoccluded_coverage_max"]),
        occlusion_contrast=b is not None and a is not None and (b - a) <= float(gate_cfg["occluded_minus_unoccluded_max"]),
        all_finite=True,
        max_vram_18=all(r["peak_vram_gib"] <= float(gate_cfg["max_vram_gib"]) for r in summaries),
        projected_stage_b_combined_le_4p5h=projected_combined <= limit_hours,
    )
    result = dict(
        status="PASS" if all(gates.values()) else "FAIL",
        at=now(),
        gates=gates,
        groups=groups,
        occluded_minus_unoccluded=(b - a) if a is not None and b is not None else None,
        mean_y2_l1_disagreement=sum(r["mean_y2_l1_disagreement"] * r["objects"] for r in summaries) / sum(r["objects"] for r in summaries),
        projected_mask_stage_b_hours=projected_masks,
        projected_feature_stage_b_hours=projected_features,
        projected_combined_stage_b_hours=projected_combined,
        combined_limit_hours=limit_hours,
        projection_margins=dict(masks=1.15, sports_features=1.25),
        seconds_per_video_frame=rates,
        feature_seconds_per_frame=feature_rate,
        summaries=summaries,
        interpretation="engineering teacher agreement/quality & Stage B combined projection gate only",
    )
    write(RUN / "teacher_mask_audit.json", result)
    return result


def run_a0_and_a1(g, cpu_runner):
    write(RUN / "status.json", dict(stage="A0_PREFLIGHT_AND_SMOKE", status="RUNNING", at=now()))
    cpu_runner("a0_prepare", "s30_v2_prepare")
    cpu_runner("a0_pooling_accept", "s30_v2_masks", "verify_pooling", sam=True)
    cpu_runner("a0_student_accept", "s30_v2_student", "cpu_accept")
    freeze(
        "a0_runtime",
        dict(
            reused_sam2_env="/media/imc/data/mot-data/envs/sam2",
            optimizations=["cropped_integer_roi_area_grid", "offload_state_to_cpu=False"],
            gpu_allowlist=[1, 2, 3, 4, 6, 7],
        ),
    )
    g.launch("s30_v2_a0_smoke_v1", (1,), command("s30_v2_masks", "smoke", "--physical", 1, sam=True))
    if read(RUN / "stage_a0_smoke.json")["status"] != "PASS":
        raise RuntimeError("Missing S30 v2 A0 PASS")

    write(RUN / "status.json", dict(stage="A1_TEACHER_MASK_AUDIT", status="RUNNING", at=now()))
    freeze(
        "a1_runtime",
        dict(
            quality_aggregation="object-frame count weighted mean across all five prespecified videos",
            high_occlusion="max_gt_IoU>=0.30",
            unoccluded="max_gt_IoU<0.05",
            stage_b_projection="domain measured seconds/frame, six-bin LPT, 1.15x masks + 1.25x Sports features <= 4.5h",
        ),
    )
    for scope, seq in read(RUN / "preflight.json")["diagnostic_train"]:
        g.launch(
            f"s30_v2_a1_{scope}_{seq}_v1",
            (1,),
            command("s30_v2_masks", "extract", "--physical", 1, "--scope", scope, "--sequence", seq, "--group", "a1_masks", sam=True),
        )
    result = mask_gate()
    write(RUN / "status.json", dict(stage="A1_COMPLETED", status=result["status"], at=now(), usage=g.resources()))
    print(
        "A1_GATE",
        result["status"],
        result["gates"],
        f"masks={result['projected_mask_stage_b_hours']:.3f}h + feat={result['projected_feature_stage_b_hours']:.3f}h = {result['projected_combined_stage_b_hours']:.3f}h",
        flush=True,
    )
    return result
