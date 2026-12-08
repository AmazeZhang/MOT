#!/usr/bin/env python3
"""Export S23's archived TrackEval comparisons and frozen gate decisions."""

from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import sys

from export_s20 import write_csv
from run_s16_stage_a import RAW_DANCE_ROOT, git_output
from s23_assets import (
    B0, B1, B2, LONG, MASK, PROTOCOL, QMEM, REFERENCE, ROOT, RUN, S22B, SPEC, STATIC,
    json_dump, now, read, sha256_file,
)
from s23_train import arm_name

REPORT = ROOT / SPEC["report_directory"]
SEEDS = tuple(SPEC["model_and_training_policy"]["confirmation_seeds"])
PRIMARY = ("HOTA", "AssA", "IDF1", "DetA", "MOTA", "IDSW")
CROWD = ("dancetrack0012", "dancetrack0020", "dancetrack0044")
DEV_REUSED = {arm_name(B0,0): B0, arm_name(STATIC,0): STATIC, arm_name(B1,13): B1, arm_name(B2,13): B2}


def approved_rows(scope, lock):
    planned = lock["evaluation"][scope]
    if scope == "dev":
        return planned
    promoted = read(RUN / "stage_c_gate.json")["long_status"] == "LONG_PROMOTED_TO_VAL25"
    return {key: item for key, item in planned.items() if promoted or not item["conditional"]}


def official(scope):
    from run_s15_motip import evaluate_trackers
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    lock = read(RUN / "runtime_lock.json")
    source = read(RUN / "source_audit.json")
    rows = approved_rows(scope, lock)
    data = source["sequences"][scope]
    tracker = RUN / "trackers" / scope
    data_root = RAW_DANCE_ROOT / ("train" if scope == "dev" else "val")
    scorer = RUN.parents[1] / "third_party/MOTIP"
    if (git_output(scorer, "rev-parse", "HEAD:TrackEval") != lock["source_software"]["trackeval_tree"]
            or git_output(scorer, "status", "--porcelain", "-uno", "--", "TrackEval")):
        raise RuntimeError("TrackEval tree changed since Stage A")
    checked = {}
    for key, item in rows.items():
        path = RUN / "rollouts" / item["run_id"] / "summary.json"
        run = read(path)
        got = run["sequence_results"]
        if (run["gt_read"] or run["status"] != "COMPLETED" or run["scope"] != scope
                or set(got) != set(data) or len(got) != (8 if scope == "dev" else 25)
                or sum(r["frames"] for r in got.values()) != (7565 if scope == "dev" else 25508)):
            raise RuntimeError(f"incomplete official output: {scope}/{key}")
        for seq, row in got.items():
            output = tracker / key / f"{seq}.txt"
            if row["gt_read"] or sha256_file(output) != row["output_sha256"]:
                raise RuntimeError(f"trajectory hash or online GT gate failed: {scope}/{key}/{seq}")
            if seq == min(data):
                proof = row["prefix"]
                with output.open() as stream:
                    prefix = [line for line in stream if int(line.split(",", 1)[0]) <= 200]
                if (proof["frames"] != 200 or proof["rows"] != len(prefix)
                        or hashlib.sha256("".join(prefix).encode()).hexdigest() != proof["sha256"]):
                    raise RuntimeError("archived trajectory prefix differs")
        checked[key] = run
    gt_hashes = {}
    for seq, item in data.items():
        p = data_root / seq / "gt/gt.txt"
        gt_hashes[seq] = sha256_file(p)
        if scope == "dev" and gt_hashes[seq] != item["image"]["gt_sha256"]:
            raise RuntimeError("official development GT has changed")
    output = RUN / f"official_{scope}"
    strata = dict(crowd_three=list(CROWD), other_five=sorted(data.keys() - set(CROWD))) if scope == "dev" else None
    score = evaluate_trackers(tracker, list(rows), sorted(data), output, data_root=data_root, strata=strata)
    json_dump(output / "summary.json", score)
    dataset = trackeval_dataset(tracker, output, data_root=data_root, conditions=list(rows))
    clear, events = {}, {}
    for key in rows:
        tallies = {}
        events[key] = {}
        for seq in sorted(data):
            raw = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(key, seq), "pedestrian")
            trace = clear_event_trace(raw)
            switches = trace["idsw_events"]
            if len(switches) != score[key]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR disagrees with official counts: {scope}/{key}/{seq}")
            count = Counter(idsw=len(switches), reacquisitions=len(trace["reacquisition_events"]),
                            high_overlap=0, after_gap=0, newborn_after_gap=0, both=0)
            for switch in switches:
                gap = switch["gap_unmatched_frames"] > 0
                new = gap and switch["tracker_first_seen_this_frame"]
                overlap = switch["heavy_gt_overlap_iou030"]
                count.update(high_overlap=int(overlap), after_gap=int(gap), newborn_after_gap=int(new),
                             both=int(new and overlap))
                events[key][seq, switch["frame"], switch["gt_internal_id"]] = switch
            tallies[seq] = dict(count)
        clear[key] = dict(per_sequence=tallies, combined={metric: sum(x[metric] for x in tallies.values())
                           for metric in tallies[min(tallies)]})
    archive = dict(scores=score, clear=clear, gt_hashes=gt_hashes, runs=checked, scope=scope)
    if scope == "dev":
        previous = read(Path(source["inherited_source_paths"]["dev8"]))
        prior_clear = read((ROOT / SPEC["predecessors"]["s22b_report"]).parent / "diagnostics.json")["clear"]
        b0 = read(Path(source["inherited_source_paths"]["b0"]))[REFERENCE]
        for key, original in DEV_REUSED.items():
            score[key] = b0 if original == B0 else previous[original]
            clear[key] = prior_clear[original]
            if set(score[key]["per_sequence"]) != set(data):
                raise RuntimeError("inherited official scope differs")
        archive["reused"] = DEV_REUSED
    cases = case_samples(scope, events)
    with (output / "cases.jsonl").open("x") as stream:
        for case in cases:
            stream.write(json.dumps(case, allow_nan=False) + "\n")
    json_dump(output / "score_bundle.json", archive)
    stage_c(archive) if scope == "dev" else stage_d(archive)


def case_samples(scope, events):
    cases = []
    for seed in SEEDS:
        primary, control = arm_name(B2, seed), arm_name(B1, seed)
        if primary not in events or control not in events:
            continue
        sampled = {}
        a, b = events[primary], events[control]
        for key in a.keys() | b.keys():
            left, right = a.get(key), b.get(key)
            category = "shared_switch" if left and right else ("b2_only_switch" if left else "b1_only_switch")
            seq, frame, gt = key
            identity = hashlib.sha256(f"{scope}:{seed}:{category}:{seq}:{frame}:{gt}".encode()).hexdigest()
            sampled.setdefault(category, []).append(dict(case_id=identity, scope=scope, seed=seed, category=category,
                sequence=seq, frame=frame, gt_internal_id=gt, control=right, candidate=left,
                interpretation="independent rollouts at the same frame and annotated identity"))
        for group in sorted(sampled):
            cases.extend(sorted(sampled[group], key=lambda x: x["case_id"])[:3])
    return cases


def combined(bundle, key):
    return bundle["scores"][key]["COMBINED_SEQ"] | {
        "high_overlap_idsw": bundle["clear"][key]["combined"]["high_overlap"]}


def differences(bundle, first, second):
    a, b = combined(bundle, first), combined(bundle, second)
    return {key: a[key] - b[key] for key in a}


def seed_evidence(bundle):
    combined_b1, combined_b2, delta = [], [], []
    for seed in SEEDS:
        b1, b2 = arm_name(B1, seed), arm_name(B2, seed)
        combined_b1.append(combined(bundle, b1))
        combined_b2.append(combined(bundle, b2))
        delta.append(differences(bundle, b2, b1))
    return combined_b1, combined_b2, delta


def stage_c(bundle):
    spec = SPEC["evaluation_and_gates"]["dev8_3seed_confirmation_gate"]
    left, right, deltas = seed_evidence(bundle)
    averages = {metric: mean(d[metric] for d in deltas) for metric in deltas[0]}
    positives = sum(row["HOTA"] > 0 for row in deltas)
    checks = dict(
        positive_hota_seeds=positives >= spec["required_positive_seeds_b2_over_b1"],
        mean_hota=averages["HOTA"] >= spec["mean_hota_gain_b2_over_b1_min"],
        mean_assa=averages["AssA"] >= spec["mean_assa_gain_b2_over_b1_min"],
        mean_deta=averages["DetA"] >= -spec["mean_deta_max_drop_vs_b1"],
        mean_high_overlap_idsw=averages["high_overlap_idsw"] < 0,
        exceeds_fixed_reference_hota=mean(x["HOTA"] for x in right) > max(
            combined(bundle, arm_name(ref,0))["HOTA"] for ref in (B0, STATIC)),
    )
    rule = SPEC["evaluation_and_gates"]["stage_c_long_promotion_gate_to_val25"]
    a, b = (arm_name(condition, 13) for condition in LONG)
    value = combined(bundle, b)
    delta = differences(bundle, b, a)
    long = dict(hota=delta["HOTA"] >= rule["b2_long_minus_b1_long_hota_min"],
                assa=delta["AssA"] >= rule["b2_long_minus_b1_long_assa_min"],
                absolute_hota=value["HOTA"] >= rule["b2_long_min_hota_dev8"],
                deta=delta["DetA"] >= -rule["b2_long_deta_max_drop_vs_b1_long"])
    json_dump(RUN / "stage_c_gate.json", dict(
        status="DEV8_CONFIRMATION_MET" if all(checks.values()) else "DEV8_CONFIRMATION_NOT_MET",
        checks=checks, paired_seed_deltas=dict(zip(SEEDS, deltas)), mean_deltas=averages, positive_hota_seeds=positives,
        positive_both_hota_and_assa_seeds=sum(x["HOTA"] > 0 and x["AssA"] > 0 for x in deltas),
        long_status="LONG_PROMOTED_TO_VAL25" if all(long.values()) else "LONG_NOT_PROMOTED",
        long_checks=long, long_delta=delta, long_candidate=value,
        notes="Stage D evaluates the core matrix regardless of the dev8 confirmation result.",
    ))
    print("S23 Stage C", checks, long, flush=True)


def stage_d(bundle):
    left, right, deltas = seed_evidence(bundle)
    averaged = {metric: mean(d[metric] for d in deltas) for metric in deltas[0]}
    b2 = {metric: mean(row[metric] for row in right) for metric in right[0]}
    refs = {"paired_B1_mean": averaged}
    for condition in (B0, STATIC):
        ref = combined(bundle, arm_name(condition,0))
        refs[condition] = {metric: b2[metric] - ref[metric] for metric in b2}
    seqs = sorted(bundle["scores"][arm_name(B2,13)]["per_sequence"])
    pairing = {}
    for seq in seqs:
        pairing[seq] = {metric: mean(
            bundle["scores"][arm_name(B2, seed)]["per_sequence"][seq][metric]
            - bundle["scores"][arm_name(B1, seed)]["per_sequence"][seq][metric] for seed in SEEDS)
            for metric in PRIMARY}
    wins = sum(v["HOTA"] > 0 for v in pairing.values())
    checks = dict(hota_all_comparators=all(row["HOTA"] >= 1.5 for row in refs.values()),
                  assa_all_comparators=all(row["AssA"] >= 2.0 for row in refs.values()),
                  paired_sequence_wins=wins >= 18,
                  deta_all_comparators=all(row["DetA"] >= -.5 for row in refs.values()),
                  high_overlap_idsw_all_comparators=all(row["high_overlap_idsw"] < 0 for row in refs.values()))
    paired_checks = dict(hota=averaged["HOTA"] >= 1.5, assa=averaged["AssA"] >= 2.,
                         deta=averaged["DetA"] >= -.5, high_overlap_idsw=averaged["high_overlap_idsw"] < 0,
                         sequence_wins=wins >= 18)
    json_dump(RUN / "stage_d_gate.json", dict(
        status="VAL25_CLAIM_GATE_MET" if all(checks.values()) else "VAL25_CLAIM_GATE_NOT_MET",
        checks=checks, mean_b2=b2, b2_mean_vs_controls=refs, paired_sequence_hota_wins=wins,
        paired_checks_descriptive=paired_checks, mean_per_sequence_deltas=pairing, paired_seed_deltas=dict(zip(SEEDS, deltas)),
        interpretation="Compare B2 mean against all three stated comparators. A sequence win is positive mean "
                       "paired B2−B1 HOTA across three seeds. Also retain paired-only checks.",
        val_project_history="G1 and S16 evaluated previous policies on full val25; S23 used no val25 tuning.",
    ))
    print("S23 Stage D", checks, flush=True)


def tables(bundles, source, lock):
    aggregate, per_sequence, clear, seeds = [], [], [], []
    for scope, bundle in bundles.items():
        scope_id = "motion_dev8" if scope == "dev" else "dancetrack_val25"
        evaluated = approved_rows(scope, lock)
        for key, result in bundle["scores"].items():
            condition, seed = key.rsplit("_s", 1)
            inherited = key not in evaluated
            spec = evaluated.get(key, {})
            origin = spec.get("run_id", source["seed13"].get(condition, {}).get("inherited_eval",
                               "s21_c_mot17ch_dev8_v1" if condition == B0 else "s22b_c_rollout0_v1"))
            prefix = dict(condition=condition, seed="NA" if seed == "0" else seed, scope_id=scope_id,
                          run_id=origin, status="COMPLETED", reused=inherited, missing_reason="")
            combined_frames = 7565 if scope == "dev" else 25508
            artifact = ("inherited_s21_b0" if condition == B0 else "inherited_s22b_dev8") if inherited else f"official_{scope}"
            locator = (REFERENCE if condition == B0 else condition) if inherited else key
            aggregate.append(dict(prefix, sequence="COMBINED_SEQ", num_frames=combined_frames,
                                  source_artifact_id=artifact, source_locator=f"{locator}/COMBINED_SEQ",
                                  **result["COMBINED_SEQ"]))
            for seq, metrics in result["per_sequence"].items():
                meta = source["sequences"][scope][seq]
                frames = (meta["image"] if scope == "dev" else meta)["frames"]
                per_sequence.append(dict(prefix, sequence=seq, num_frames=frames, source_artifact_id=artifact,
                                         source_locator=f"{locator}/per_sequence/{seq}", **metrics))
            taxonomy = bundle["clear"][key]
            for seq, counts in {"COMBINED_SEQ":taxonomy["combined"], **taxonomy["per_sequence"]}.items():
                clear.append(dict(prefix, sequence=seq, **counts))
        a, b, delta = seed_evidence(bundle)
        for condition, items in ((B1, a), (B2, b), ("B2_MINUS_B1_PAIRED", delta)):
            for metric in items[0]:
                raw = [row[metric] for row in items]
                seeds.append(dict(scope_id=scope_id, condition=condition, metric=metric,
                                  seed13=raw[0], seed37=raw[1], seed73=raw[2], mean=mean(raw),
                                  sample_std=stdev(raw), minimum=min(raw), maximum=max(raw)))
    for name, rows in (("aggregate_metrics.csv", aggregate), ("per_sequence_metrics.csv", per_sequence),
                       ("clear_breakdown.csv", clear), ("seed_summary.csv", seeds)):
        write_csv(REPORT / name, rows)
    return len(aggregate), len(per_sequence)


def ablation(bundle):
    roles = [(B1,0,0), (MASK,1,0), (QMEM,0,1), (B2,1,1)]
    values = [combined(bundle, arm_name(name, 13)) for name, _, _ in roles]
    short = [dict(row_type="condition", condition=name, spatial_mask=space, quality_memory=memory, **row)
             for (name, space, memory), row in zip(roles, values)]
    plain, space, memory, both = values
    for label, terms in (
        ("spatial_effect_without_quality", ((1,space),(-1,plain))),
        ("quality_effect_without_spatial", ((1,memory),(-1,plain))),
        ("spatial_effect_with_quality", ((1,both),(-1,memory))),
        ("quality_effect_with_spatial", ((1,both),(-1,space))),
        ("interaction_difference_of_differences", ((1,both),(-1,space),(-1,memory),(1,plain))),
    ):
        short.append(dict(row_type="contrast", condition=label, spatial_mask="", quality_memory="",
                          **{k:sum(sign * metrics[k] for sign,metrics in terms) for k in plain}))
    write_csv(REPORT / "ablation_decomposition.csv", short)


def learning_calibration(lock):
    curves = {}
    calibrations = []
    step_count = 0
    for key, item in lock["training"].items():
        folder = RUN / "train" / item["run_id"]
        summary = read(folder / "summary.json")
        if sha256_file(Path(summary["checkpoint"])) != summary["checkpoint_sha256"]:
            raise RuntimeError("training checkpoint hash mismatch")
        n = 0
        with (folder / "steps.jsonl").open() as stream:
            for n, row in enumerate(map(json.loads, stream), 1):
                if row["step"] != n or not all(math.isfinite(x) for x in row.values()):
                    raise RuntimeError("nonfinite or missing training step")
        if n != item["optimizer_steps"] or summary["samples"] != item["training_sample_exposure"]:
            raise RuntimeError("incomplete training coverage")
        step_count += n
        curves[key] = summary
        cal = read(RUN / "calibration" / lock["calibration"][key]["run_id"] / "summary.json")
        for row in cal["candidates"]:
            w, hi, lo = row["parameters"]
            calibrations.append(dict(condition=item["condition"], seed=item["seed"], run_id=cal["run_id"], w_app=w,
                high_min=hi, low_min=lo, frames=row["frames"], gt=row["gt"], predictions=row["predicted"],
                idtp_proxy=row["idtp_proxy"], matches_idf1_proxy=row["matched_idf1_proxy"],
                switches_proxy=row["switches_proxy"], chosen=row["parameters"] == cal["selected"]))
    for name, seed in ((STATIC,0), (B1,13), (B2,13)):
        w, hi, lo = (.25, .35, .30)
        calibrations.append(dict(condition=name, seed=seed, run_id="S22b_reused", w_app=w, high_min=hi, low_min=lo,
            frames="", gt="", predictions="", idtp_proxy="", matches_idf1_proxy="", switches_proxy="", chosen=True))
    write_csv(REPORT / "calibration.csv", calibrations)
    json_dump(REPORT / "learning_curves.json", dict(finite_steps_verified=step_count, training=curves,
              inherited_learning_curves=SPEC["predecessors"]["s22b_report"].replace("README.md","learning_curves.csv")))
    return step_count


def index():
    rows = []
    excluded = {"stage_e_export.log", "stage_partial_export.log"}
    for value in sorted(RUN.rglob("*")):
        if value.is_file() and not value.name.startswith(".") and not value.name.endswith((".partial.npy", ".tmp")):
            if value.name in excluded:
                continue
            relative = str(value.relative_to(RUN))
            artifact_id = {
                "official_dev/summary.json": "official_dev", "official_val/summary.json": "official_val",
            }.get(relative, relative)
            rows.append(dict(artifact_id=artifact_id, location="server", path=str(value),
                             role="S23 archived evidence", bytes=value.stat().st_size, sha256=sha256_file(value)))
    inputs = read(RUN / "source_audit.json")
    for key, path in inputs["inherited_source_paths"].items():
        value = Path(path)
        ident = "inherited_s21_b0" if key == "b0" else "inherited_s22b_dev8"
        rows.append(dict(artifact_id=ident, location="server", path=str(value), role="Reused official TrackEval summary",
                         bytes=value.stat().st_size, sha256=sha256_file(value)))
    for value in sorted(REPORT.iterdir()):
        if value.is_file() and value.name != "artifacts.json":
            rows.append(dict(artifact_id=value.name, location="git", path=value.name, role="Handoff summary",
                             bytes=value.stat().st_size, sha256=sha256_file(value)))
    json_dump(REPORT / "artifacts.json", dict(files=rows))


def handoff(status, summary, next_step):
    relative = Path(SPEC["report_directory"])
    source = ROOT / "docs/a2a/LATEST.md"
    current, archive = source.read_text().split("\n---\n", 1)
    if "S23" not in current:
        raise RuntimeError("the active handoff is no longer S23")
    source.write_text("# Latest Experiment Handoff\n\n" +
                      f"## 当前任务 · S23（`{status}`）\n\n{summary} {next_step} " +
                      f"[报告](../../{relative}/README.md)\n\n---\n" + archive)
    task = ROOT / SPEC["task_document"]
    lines = task.read_text().splitlines(keepends=True)
    lines[2] = f"> 当前状态为 **`{status}`**。[权威报告](../../{relative}/README.md)\n"
    task.write_text("".join(lines))
    with (ROOT / "docs/progress_log.md").open("a") as out:
        out.write(f"\n## {now()[:10]} · S23 {status}\n\n{summary} {next_step} [报告](../{relative}/README.md)\n")
    with (ROOT / "reports/README.md").open("a") as out:
        out.write(f"\n- S23 `{status}`。{summary} [报告]({relative.relative_to('reports')}/README.md)\n")


def finalize():
    REPORT.mkdir(parents=True)
    source = read(RUN / "source_audit.json")
    lock = read(RUN / "runtime_lock.json")
    terminal = read(RUN / "pipeline_result.json")
    bundles = {scope: read(RUN / f"official_{scope}" / "score_bundle.json") for scope in ("dev","val")}
    dev, val = (read(RUN / f"stage_{stage}_gate.json") for stage in ("c","d"))
    aggregate, seq_rows = tables(bundles, source, lock)
    ablation(bundles["dev"])
    checked_steps = learning_calibration(lock)
    with (REPORT / "cases.jsonl").open("x") as stream:
        for scope in bundles:
            stream.write((RUN / f"official_{scope}" / "cases.jsonl").read_text())
    sizes = {scope: len(bundle["scores"]) for scope,bundle in bundles.items()}
    expected_val = 10 if dev["long_status"] == "LONG_PROMOTED_TO_VAL25" else 8
    if sizes != {"dev":12,"val":expected_val} or aggregate != 12+expected_val or seq_rows != 12*8+25*expected_val:
        raise RuntimeError("unexpected stage coverage at Stage E")
    markers = [read(f) for f in (RUN/"guards").glob("*/result.json")]
    good = [row for row in markers if row["status"] == "COMPLETED"]
    if any(row["physical_gpu"] in (0,5) for row in markers):
        raise RuntimeError("GPU guard archive out of scope")
    summary = (f"北京时间 {terminal['ended_at'][:19].replace('T',' ')} 完成 Stage E。"
               f"dev8 三种子 `{dev['status']}`，LONG `{dev['long_status']}`，"
               f"val25 `{val['status']}`。")
    damage = val["b2_mean_vs_controls"]["paired_B1_mean"]
    next_action = "研究端复核冻结门和身份切换代价。任何 test35 或外部评测须另行冻结。"
    (REPORT/"README.md").write_text("# S23 B2 多种子确认与尺度扩展\n\n" + summary + "\n\n" +
        f"val25 上 B2 相对配对 B1 的三种子均值差为 {damage['HOTA']:+.3f} HOTA、"
        f"{damage['AssA']:+.3f} AssA、{damage['IDF1']:+.3f} IDF1。"
        f"按逐段配对均值计 {val['paired_sequence_hota_wins']}/25 段 HOTA 胜出。"
        f"共 {sizes['dev']} 组 dev8 和 {sizes['val']} 组 val25，实际 {terminal['wall_hours']:.3f} 小时、"
        f"{terminal['gpu_hours']:.3f} GPUh。\n\n"
        "复用 seed 13 的 dev8 结果与已验哈希的权重。val25 有 G1 与 S16 历史评测暴露，S23 实施零调参固定策略一次比较。"
        "两组组件消融和 LONG 包含预先定义的联合因素。\n\n" + next_action +
        " [精确指标](aggregate_metrics.csv) · [逐段指标](per_sequence_metrics.csv) · [诊断](diagnostics.json)\n")
    (REPORT/"EXPERIMENT_AUDIT.md").write_text("# S23 完整性检查\n\n"
        "官方源表、逐段 CLEAR、冻结输入与种子覆盖已核对。同家族语义审阅待补。[检查](checks.json)\n")
    (REPORT/"CLAIMS_FROM_RESULTS.md").write_text("# S23 结果范围\n\n"+summary+
        "结果限于固定检测与已冻结模型，研究主张需复核。[诊断](diagnostics.json)\n")
    json_dump(REPORT/"checks.json", dict(status="PASS", aggregate_rows=aggregate, per_sequence_rows=seq_rows,
              evaluation_groups=sizes, finite_step_records=checked_steps, gpu_jobs_passed=len(good),
              prior_val_exposure_disclosed=True, test_or_external_inputs_read=False,
              long_val25_coverage="COMPLETED" if expected_val == 10 else "NOT_RUN_FROZEN_DEV8_GATE",
              independent_reproduction="NOT_RUN"))
    json_dump(REPORT/"diagnostics.json", dict(stage_c=dev, stage_d=val, val_data_prior_use=source["disclosure"],
              paired_case_definition="Same sequence/frame/GT in independent online rollouts; descriptive only."))
    json_dump(REPORT/"audit_summary.json", dict(status="DETERMINISTIC_CHECKS_PASS", software=lock["source_software"],
              sha256=dict(protocol=lock["protocol_sha256"], val_input=lock["val_feature_sha256"]),
              official_gt_hashes={s:b["gt_hashes"] for s,b in bundles.items()}, score_sources=dict(
                  dev="official_dev/summary.json plus inherited verified summaries", val="official_val/summary.json"),
              semantic_review="PENDING", no_independent_reproduction=True))
    json_dump(REPORT/"run_manifest.json", dict(status="COMPLETED", terminal=terminal, lock=lock,
              seed13_reused=source["seed13"], guards=markers, scope_counts=source["counts"], stage_c=dev, stage_d=val))
    shutil.copyfile(PROTOCOL, REPORT/"protocol_snapshot.yaml")
    index()
    handoff("COMPLETED", summary, next_action)


def partial():
    REPORT.mkdir(parents=True, exist_ok=True)
    end = read(RUN/"pipeline_result.json")
    summary = f"S23 在 Stage {end['stop_stage']} 退出。原因保留在运行清单及数据盘原始守卫记录。"
    (REPORT/"README_PARTIAL.md").write_text("# S23 失败或未完整回传\n\n"+summary+"\n")
    if not (REPORT/"README.md").exists():
        shutil.copyfile(REPORT/"README_PARTIAL.md", REPORT/"README.md")
    json_dump(REPORT/"partial_run.json", end)
    if not (REPORT/"protocol_snapshot.yaml").exists():
        shutil.copyfile(PROTOCOL, REPORT/"protocol_snapshot.yaml")
    index()
    handoff("PARTIAL", summary, "先核对记录中已完成和未执行的条件。")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("official evaluation uses CPU only")
    commands = {"dev":lambda: official("dev"), "val":lambda: official("val"), "finalize":finalize, "partial":partial}
    commands[sys.argv[1]]()
