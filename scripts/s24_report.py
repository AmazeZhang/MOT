#!/usr/bin/env python3
"""Export completed S24 stages and explicit exclusions in a small handoff."""

import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median, stdev
import zipfile

from export_s20 import write_csv
from s24_assets import (
    BASE,
    B1,
    B2,
    EXT_ARMS,
    PROTOCOL,
    RECAL,
    ROOT,
    RUN,
    SEEDS,
    SPEC,
    STRICT,
    key,
    metadata,
    now,
    read,
    sha256_file,
)
from s24_guard import write_record

REPORT = ROOT / SPEC["report_directory"]


def add_metric_rows(
    aggregate,
    per_seq,
    clear_rows,
    lane,
    scope,
    preset,
    condition,
    seed,
    detector,
    result,
    clear,
    source,
    source_key,
    reuse,
):
    data = metadata(scope)
    scope_id = {
        "dev": "motion_dev8",
        "val": "dancetrack_val25",
        "sports_val": "sportsmot_val45",
    }[scope]
    source = Path(source)
    artifact = str(source) if reuse else str(source.relative_to(RUN))
    run_id = f"s23_reuse_{scope}_{source_key}" if reuse else source_key
    label = dict(
        run_id=run_id,
        scope_id=scope_id,
        lane=lane,
        preset=preset,
        condition=condition,
        seed=seed or "NA",
        detector=detector,
        status="COMPLETED",
        source=str(source),
        source_key=source_key,
        reused=reuse,
    )

    def locator(group, seq):
        return dict(
            source_artifact_id=artifact,
            source_locator=f"scores/{source_key}/{group}{seq}",
            missing_reason="",
        )

    for group, values in {
        "COMBINED_SEQ": result["COMBINED_SEQ"],
        **result.get("strata", {}),
    }.items():
        members = (
            list(data)
            if group == "COMBINED_SEQ"
            else [seq for seq, item in data.items() if item.get("sport") == group]
        )
        # The inherited Crowd3 and Other5 strata remain in their original S23 export.
        if not members:
            continue
        extra = clear["by_scope"][group]["high_overlap"]
        location = (
            locator("", group) if group == "COMBINED_SEQ" else locator("strata/", group)
        )
        aggregate.append(
            dict(
                label,
                sequence=group,
                num_frames=sum(data[s]["frames"] for s in members),
                high_overlap_idsw=extra,
                **values,
                **location,
            )
        )
    sequences = result["per_sequence"]
    if set(sequences) != set(data):
        raise RuntimeError("final report sequence coverage differs")
    for seq, values in sequences.items():
        tax = clear["per_sequence"][seq]
        if tax["idsw"] != values["IDSW"]:
            raise RuntimeError("CLEAR count differs in final export")
        per_seq.append(
            dict(
                label,
                sequence=seq,
                num_frames=data[seq]["frames"],
                high_overlap_idsw=tax["high_overlap"],
                **values,
                **locator("per_sequence/", seq),
            )
        )
        clear_rows.append(dict(label, sequence=seq, **tax))
    clear_rows.append(
        dict(label, sequence="COMBINED_SEQ", **clear["by_scope"]["COMBINED_SEQ"])
    )


def paired_stats(rows, lane, scope, preset, groups, score):
    names = list(groups)
    for group in names:
        values = []
        for seed in SEEDS:
            lhs, rhs = (score(cond, seed, group) for cond in (B1, B2))
            values.append({m: rhs[m] - lhs[m] for m in lhs})
        for metric in values[0]:
            raw = [d[metric] for d in values]
            rows.append(
                dict(
                    lane=lane,
                    scope_id=scope,
                    preset=preset,
                    group=group,
                    metric=metric,
                    seed13=raw[0],
                    seed37=raw[1],
                    seed73=raw[2],
                    mean=mean(raw),
                    sample_std=stdev(raw),
                    minimum=min(raw),
                    maximum=max(raw),
                    positive_seeds=sum(x > 0 for x in raw),
                )
            )


def tabulate():
    aggregate, per_seq, clear_rows, seed_rows = [], [], [], []
    data_groups = {}
    for scope in ("dev", "val"):
        path = RUN / f"phase_b_{scope}_comparison.json"
        if not path.is_file():
            continue
        policies = read(path)
        for preset, value in policies.items():
            data_groups[f"phase_b_{scope}_{preset}"] = len(value["scores"])
            for name, result in value["scores"].items():
                cond, word = name.rsplit("_s", 1)
                loc = value["locators"][name]
                add_metric_rows(
                    aggregate,
                    per_seq,
                    clear_rows,
                    "phase_b",
                    scope,
                    preset,
                    cond,
                    int(word),
                    "S21_CLEAN",
                    result,
                    value["clear"][name],
                    loc["source"],
                    loc["source_key"],
                    loc["reused"],
                )

            def row(condition, seed, _):
                name = key(condition, seed)
                return value["scores"][name]["COMBINED_SEQ"] | {
                    "high_overlap_idsw": value["clear"][name]["by_scope"][
                        "COMBINED_SEQ"
                    ]["high_overlap"]
                }

            paired_stats(seed_rows, "phase_b", scope, preset, ("COMBINED_SEQ",), row)
    for lane in ("sports_zero", "sports_in"):
        path = RUN / "official" / lane / "bundle.json"
        if not path.is_file():
            continue
        z = read(path)
        data_groups[lane] = len(z["scores"])
        found = {}
        for name, value in z["scores"].items():
            receipt = z["receipts"][name]
            cond, seed = receipt["condition"], receipt["seed"]
            detector = (
                "COCO_ONLY"
                if receipt["detector"] == "coco"
                else "CROSS_TRACKING_DETECTOR_TRANSFER"
            )
            add_metric_rows(
                aggregate,
                per_seq,
                clear_rows,
                lane,
                "sports_val",
                receipt["preset"],
                cond,
                seed,
                detector,
                value,
                z["clear"][name],
                path,
                name,
                False,
            )
            found[cond, seed] = name

        def row(condition, seed, group):
            name = found[condition, seed]
            value = z["scores"][name]
            score = (
                value["COMBINED_SEQ"]
                if group == "COMBINED_SEQ"
                else value["strata"][group]
            )
            return score | {
                "high_overlap_idsw": z["clear"][name]["by_scope"][group]["high_overlap"]
            }

        paired_stats(
            seed_rows,
            lane,
            "sportsmot_val45",
            next(iter(z["receipts"].values()))["preset"],
            ("COMBINED_SEQ", *z["groups"]),
            row,
        )
    for name, data in (
        ("aggregate_metrics.csv", aggregate),
        ("per_sequence_metrics.csv", per_seq),
        ("clear_breakdown.csv", clear_rows),
        ("seed_summary.csv", seed_rows),
    ):
        if data:
            write_csv(REPORT / name, data)
    return data_groups, len(aggregate), len(per_seq)


def pairing_by_sequence():
    out = []

    def summarize(scope, lane, preset, b1, b2):
        if set(b1) != set(b2):
            raise RuntimeError("paired sequence rosters differ")
        diffs = {seq: b2[seq]["HOTA"] - b1[seq]["HOTA"] for seq in b1}
        lowest, highest = min(diffs, key=diffs.get), max(diffs, key=diffs.get)
        return dict(
            scope=scope,
            lane=lane,
            preset=preset,
            n_sequences=len(diffs),
            wins=sum(x > 0 for x in diffs.values()),
            ties=sum(x == 0 for x in diffs.values()),
            losses=sum(x < 0 for x in diffs.values()),
            median_hota_delta=median(diffs.values()),
            lowest_sequence=lowest,
            lowest_delta=diffs[lowest],
            highest_sequence=highest,
            highest_delta=diffs[highest],
        )

    for scope in ("dev", "val"):
        path = RUN / f"phase_b_{scope}_comparison.json"
        if path.exists():
            for preset, data in read(path).items():
                for seed in SEEDS:
                    b1, b2 = (
                        data["scores"][key(arm, seed)]["per_sequence"]
                        for arm in (B1, B2)
                    )
                    out.append(
                        dict(seed=seed, **summarize(scope, "phase_b", preset, b1, b2))
                    )
    for lane in ("sports_zero", "sports_in"):
        path = RUN / "official" / lane / "bundle.json"
        if path.exists():
            data = read(path)
            scores = {
                (row["condition"], row["seed"]): data["scores"][run]["per_sequence"]
                for run, row in data["receipts"].items()
            }
            preset = next(iter(data["receipts"].values()))["preset"]
            for seed in SEEDS:
                out.append(
                    dict(
                        seed=seed,
                        **summarize(
                            "sports_val",
                            lane,
                            preset,
                            scores[B1, seed],
                            scores[B2, seed],
                        ),
                    )
                )
    if out:
        write_csv(REPORT / "paired_sequence_summary.csv", out)


def coverage(groups, test):
    expected = {
        f"phase_b_{scope}_{preset}": len(EXT_ARMS) - (preset != BASE)
        for scope in ("dev", "val")
        for preset in (BASE, RECAL, STRICT)
    }
    expected.update(
        sports_zero=len(EXT_ARMS), sports_in=2 * len(SEEDS), test35=len(EXT_ARMS)
    )
    actual = groups | dict(test35=len(test["packages"]) if test else 0)
    counts = {"dev": 8, "val": 25, "test": 35, "sports_val": 45}
    return {
        name: dict(
            expected_conditions=count,
            completed_conditions=actual.get(name, 0),
            expected_sequences_per_condition=counts[
                "sports_val"
                if name.startswith("sports")
                else "test"
                if name == "test35"
                else name.split("_")[2]
            ],
            status="PASS" if actual.get(name, 0) == count else "INCOMPLETE",
        )
        for name, count in expected.items()
    }


def calibrations():
    lines = []
    for phase in ("calibration", "sports_calibration"):
        for p in sorted((RUN / phase).glob("*/summary.json")):
            data = read(p)
            selected = data["selected"]
            for trial in data["candidates"]:
                w, hi, lo = trial["parameters"]
                lines.append(
                    dict(
                        scope=data["scope"],
                        condition=data["condition"],
                        seed=data["seed"] or "NA",
                        w_app=w,
                        high_min=hi,
                        low_min=lo,
                        selected=trial["parameters"] == selected,
                        **{
                            key: value
                            for key, value in trial.items()
                            if key != "parameters"
                        },
                    )
                )
    if lines:
        write_csv(REPORT / "phase1_and_sportsmot_calibration.csv", lines)
    return len(lines)


def verify_packages():
    path = RUN / "test35_package_manifest.json"
    if not path.is_file():
        return None
    result = read(path)
    map_file = RUN / "acquisition/dancetrack/official_test_seqmap.txt"
    if sha256_file(map_file) != result["sequence_map_sha256"]:
        raise RuntimeError("test35 official seqmap changed")
    required = {f"{s}.txt" for s in map_file.read_text().split()[1:]}
    for row in result["packages"].values():
        path = Path(row["path"])
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError("test35 ZIP hash changed")
        with zipfile.ZipFile(path) as dataset:
            if (
                len(dataset.namelist()) != 35
                or set(dataset.namelist()) != required
                or dataset.testzip() is not None
            ):
                raise RuntimeError("test35 ZIP contents changed")
        events = row.get("assignments")
        if events is not None:
            total = events.get("high", 0) + events.get("low", 0)
            row["match_stage_fractions"] = {
                "denominator": total,
                "high": events.get("high", 0) / total if total else None,
                "low": events.get("low", 0) / total if total else None,
                "meaning": "accepted high/low associations before any output filter, births excluded",
            }
        else:
            row["match_stage_fractions"] = {
                "status": "UNAVAILABLE_NATIVE_OCSORT_ASSIGNMENTS_NOT_ARCHIVED"
            }
    if len(result["packages"]) != 9:
        raise RuntimeError("test35 final arm coverage differs from 8987bc4")
    write_record(REPORT / "test35_submission_manifest.json", result)
    return result


def sports_curves():
    results = {}
    steps = 0
    curves = []
    for path in sorted((RUN / "sports_training").glob("*/summary.json")):
        row = read(path)
        if sha256_file(Path(row["checkpoint"])) != row["checkpoint_sha256"]:
            raise RuntimeError("final sports training checkpoint changed")
        count = 0
        with (path.parent / "steps.jsonl").open() as source:
            for count, line in enumerate(source, 1):
                record = json.loads(line)
                if record["step"] != count or not all(
                    math.isfinite(x) for x in record.values()
                ):
                    raise RuntimeError("nonfinite or missing SportsMOT training step")
        if count != row["steps"]:
            raise RuntimeError("training trace length differs")
        steps += count
        results[path.parent.name] = row
        for epoch, epoch_row in row["epoch_totals"].items():
            for metric, value in epoch_row.items():
                if metric in ("steps", "end_step", "samples", "elapsed_seconds"):
                    continue
                curves.append(
                    dict(
                        run_id=f"s24_d_train_{path.parent.name}_v1",
                        condition=row["condition"],
                        seed=row["seed"],
                        epoch=int(epoch),
                        step=epoch_row["end_step"],
                        scope_id="sportsmot_train45",
                        metric=metric,
                        value=value,
                        unit="optimizer_lr" if metric == "lr_end" else "batch_mean",
                        seen_samples=epoch_row["samples"],
                        elapsed_seconds=epoch_row["elapsed_seconds"],
                        checkpoint_id="final.pt" if int(epoch) == row["epochs"] else "",
                    )
                )
    if results:
        write_record(
            REPORT / "sportsmot_learning_curves.json",
            dict(
                new_training_steps=steps,
                arms=results,
                checkpoint_selection="last epoch fixed by protocol",
                official_dev_metrics_per_epoch=False,
                full_step_logs="sports_training/<arm>/steps.jsonl",
            ),
        )
        write_csv(REPORT / "learning_curves.csv", curves)
    return steps


def artifact_index(test):
    rows = []
    for p in sorted(RUN.rglob("*")):
        if (
            not p.is_file()
            or p.name.startswith(".")
            or p.name.endswith((".tmp", ".partial.npy"))
        ):
            continue
        if p.suffix in (".jpg", ".tar", ".zip") or p.name == "stage_e_report.log":
            continue
        if "acquisition" in p.parts and p.name not in (
            "result.json",
            "compatibility_repair.json",
            "official_test_seqmap.txt",
            "train.txt",
            "val.txt",
            "basketball.txt",
            "volleyball.txt",
            "football.txt",
        ):
            continue
        rows.append(
            dict(
                artifact_id=str(p.relative_to(RUN)),
                location="server",
                path=str(p),
                role="S24 run evidence",
                bytes=p.stat().st_size,
                sha256=sha256_file(p),
            )
        )
    for ref in read(RUN / "source_audit.json")["base_refs"].values():
        path = Path(ref["path"])
        if sha256_file(path) != ref["sha256"]:
            raise RuntimeError("archived S23 scoring reference changed")
        rows.append(
            dict(
                artifact_id=str(path),
                location="server",
                path=str(path),
                role="Reused S23 scoring reference",
                bytes=path.stat().st_size,
                sha256=ref["sha256"],
            )
        )
    if test:
        for run, row in test["packages"].items():
            rows.append(
                dict(
                    artifact_id=f"submission_{run}",
                    location="server",
                    path=row["path"],
                    role="CodaBench-ready ZIP",
                    bytes=row["bytes"],
                    sha256=row["sha256"],
                )
            )
    for p in sorted(REPORT.iterdir()):
        if p.is_file() and p.name != "artifacts.json":
            rows.append(
                dict(
                    artifact_id=p.name,
                    location="git",
                    path=p.name,
                    role="Handoff evidence",
                    bytes=p.stat().st_size,
                    sha256=sha256_file(p),
                )
            )
    if len(rows) != len({x["artifact_id"] for x in rows}):
        raise RuntimeError("duplicate S24 artifact ID")
    write_record(REPORT / "artifacts.json", dict(files=rows))


def handoff(status, summary, next_action):
    relative = Path(SPEC["report_directory"])
    pointer = ROOT / "docs/a2a/LATEST.md"
    header, tail = pointer.read_text().split("\n---\n", 1)
    if "S24" not in header:
        raise RuntimeError("current handoff changed")
    pointer.write_text(
        "# Latest Experiment Handoff\n\n"
        + f"## 当前任务 · S24（`{status}`）\n\n"
        + summary
        + " "
        + next_action
        + f" [权威报告](../../{relative}/README.md)\n\n---\n"
        + tail
    )
    task = ROOT / SPEC["task_document"]
    lines = task.read_text().splitlines(keepends=True)
    lines[2] = f"> 当前状态为 **`{status}`**。[报告](../../{relative}/README.md)\n"
    task.write_text("".join(lines))
    for note, target, rel in (
        (
            f"\n## {now()[:10]} · S24 {status}\n\n",
            "docs/progress_log.md",
            f"../{relative}",
        ),
        (
            f"\n- S24 `{status}`。",
            "reports/README.md",
            str(relative.relative_to("reports")),
        ),
    ):
        with (ROOT / target).open("a") as out:
            out.write(
                note + summary + " " + next_action + f" [报告]({rel}/README.md)\n"
            )


def result_tables(gate, test, detector):
    sections = []
    if gate:
        rows = [
            "## DanceTrack val25 策略门",
            "",
            "| 策略 | B2 HOTA | B2−B1 HOTA | B2−B1 AssA | B2 高交叠 IDSW | 晋级门 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for policy, item in gate["presets"].items():
            b2, delta = item["b2"], item["paired_delta"]
            status = (
                "原策略"
                if policy == BASE
                else "通过"
                if policy in gate["qualifying"]
                else "未通过"
            )
            rows.append(
                f"| `{policy}` | {b2['HOTA']:.3f} | {delta['HOTA']:+.3f} | {delta['AssA']:+.3f} | "
                f"{b2['high_overlap_idsw']:.1f} | {status} |"
            )
        rows += [
            "",
            "高交叠 IDSW 统计切换时与同帧其他 GT 框 IoU ≥ 0.30 的事件。绝对次数随检测匹配覆盖变化。"
            "[逐项门槛](phase1_policy_selection.json) · [完整指标](aggregate_metrics.csv)",
        ]
        sections.append("\n".join(rows))
    if test:
        sections.append(
            "## DanceTrack test35\n\n"
            f"完成 {len(test['packages'])} 份 ZIP，每份覆盖 {test['n_sequences']} 段。"
            "检查包含轨迹行有效性、首段 200 帧截断、序列名和 ZIP 校验。"
            "[提交包清单](test35_submission_manifest.json)"
        )
    if detector:
        rows = [
            "## SportsMOT val45",
            "",
            f"COCO 静态检测 DetA 为 {detector['coco']['DetA']:.3f}，冻结门槛为 {detector['threshold']:.3f}。"
            f"后续标记为 `{detector['provenance']}`。 [检测器门](sportsmot_detector_selection.json)",
        ]
        sports = []
        for lane, label in (
            ("sports_zero", "DanceTrack 权重迁移"),
            ("sports_in", "SportsMOT 同配方复训"),
        ):
            path = RUN / "official" / lane / "bundle.json"
            if not path.is_file():
                continue
            data = read(path)
            teams = {
                condition: [
                    data["scores"][run]["COMBINED_SEQ"]
                    for run, rec in data["receipts"].items()
                    if rec["condition"] == condition
                ]
                for condition in (B1, B2)
            }
            if any(len(team) != len(SEEDS) for team in teams.values()):
                raise RuntimeError("SportsMOT paired summary seed coverage differs")
            for arm, team in teams.items():
                metrics = " | ".join(
                    f"{mean(row[metric] for row in team):.3f}"
                    for metric in ("HOTA", "AssA", "IDF1", "DetA", "IDSW")
                )
                sports.append(f"| {label} | `{arm}` | {metrics} |")
        if sports:
            rows += [
                "",
                "| 路径 | 条件 | HOTA | AssA | IDF1 | DetA | IDSW |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
                *sports,
                "",
                "表内是三个种子的官方聚合均值。指标比例以 0–100 表示。"
                "[逐种子与运动分层](aggregate_metrics.csv) · [配对差值](seed_summary.csv) · [逐段](per_sequence_metrics.csv)",
            ]
        sections.append("\n".join(rows))
    return "\n\n".join(sections)


def finalize():
    end = read(RUN / "pipeline_result.json")
    stages = end["stages"]
    REPORT.mkdir(parents=True)
    groups, combined, detail = tabulate()
    pairing_by_sequence()
    cal = calibrations()
    test = verify_packages()
    expected = coverage(groups, test)
    steps = sports_curves()
    gate_path = RUN / "phase_b_gate.json"
    gate = read(gate_path) if gate_path.exists() else None
    if gate:
        write_record(REPORT / "phase1_policy_selection.json", gate)
    detector = (
        read(RUN / "sports_detector_gate.json")
        if (RUN / "sports_detector_gate.json").exists()
        else None
    )
    if detector:
        write_record(REPORT / "sportsmot_detector_selection.json", detector)
    inputs = {
        name: read(RUN / "acquisition" / name / "result.json")["status"]
        if (RUN / "acquisition" / name / "result.json").is_file()
        else "UNRESOLVED"
        for name in ("dancetrack", "sportsmot")
    }
    archived = [read(p) for p in (RUN / "guards").glob("*/result.json")]
    if any(row["physical_gpu"] in (0, 5) for row in archived):
        raise RuntimeError("forbidden GPU in receipt archive")
    warnings = {
        stage: x.get("reason", x.get("detail", ""))
        for stage, x in stages.items()
        if x["status"] != "COMPLETED"
    }
    write_record(
        REPORT / "diagnostics.json",
        dict(
            preset_selection=gate,
            sportsmot_detector=detector,
            stage_status=stages,
            stage_limitations=warnings,
            phase_b_val25_used_for_preset_choice=True,
            test35_online_scores_available=False,
            prior_val25_exposure="S23 and earlier project baselines",
        ),
    )
    scope_sources = read(RUN / "source_audit.json")["sequences"]
    scopes = {
        scope: {
            seq: dict(
                frames=row["frames"],
                source=row["path"],
                gt_sha256=row.get("gt_sha256"),
                sport=row.get("sport"),
            )
            for seq, row in records.items()
        }
        for scope, records in scope_sources.items()
    }
    for scope, tag in (
        ("test", "dancetrack"),
        ("sports_train", "sportsmot"),
        ("sports_val", "sportsmot"),
    ):
        if inputs[tag] == "AVAILABLE":
            scopes[scope] = {
                seq: dict(
                    frames=row["frames"],
                    source=row["path"],
                    gt_sha256=row.get("gt_sha256"),
                    sport=row.get("sport"),
                )
                for seq, row in metadata(scope).items()
            }
    env_path = ROOT / "local/s24_environment_versions.json"
    environment = read(env_path)["versions"] if env_path.is_file() else None
    manifest = dict(
        terminal=end,
        protocol_sha256=sha256_file(PROTOCOL),
        inputs=inputs,
        scope_sequences=scopes,
        planned_and_completed=expected,
        dependency_versions=environment,
        phase_b_lock=read(RUN / "phase_b_plan.json")
        if (RUN / "phase_b_plan.json").exists()
        else None,
        phase2_lock=read(RUN / "phase2_runtime_lock.json")
        if (RUN / "phase2_runtime_lock.json").exists()
        else None,
        weights=read(RUN / "source_audit.json")["checkpoints"],
        source_software=read(RUN / "source_audit.json")["source_software"],
    )
    write_record(REPORT / "run_manifest.json", manifest)
    write_record(
        REPORT / "checks.json",
        dict(
            status=end["status"],
            groups=groups,
            aggregate_rows=combined,
            per_sequence_rows=detail,
            coverage=expected,
            frozen_checkpoint_count=6,
            dancetrack_weight_updates=0,
            calibration_grid_rows=cal,
            new_sports_finite_training_steps=steps,
            validated_test35_zips=0 if test is None else len(test["packages"]),
            completed_gpu_guards=sum(row["status"] == "COMPLETED" for row in archived),
            official_test35_score="NOT_SUBMITTED",
            independent_reproduction="NOT_RUN",
        ),
    )
    shutil.copyfile(PROTOCOL, REPORT / "protocol_snapshot.yaml")
    summary = (
        f"北京时间 {end['ended_at'][:19].replace('T',' ')} 停在 Stage E。Stage B/C/D 状态为 "
        + "/".join(
            stages.get(stage, {}).get("status", "NOT_RUN") for stage in ("B", "C", "D")
        )
        + "。"
    )
    if gate:
        item = gate["presets"][gate["picked"]]
        summary += f"冻结主策略为 `{gate['picked']}`。val25 的 B2 均值 HOTA {item['b2']['HOTA']:.3f}，高交叠 IDSW {item['b2']['high_overlap_idsw']:.1f}。"
    next_action = "研究端复核全部结果与公开数据范围，再决定是否实际提交 test35 包。"
    (REPORT / "README.md").write_text(
        "# S24 标定与跨数据集验证\n\n"
        + summary
        + "\n\n"
        + f"墙钟 {end['wall_hours']:.3f} 小时、{end['gpu_hours']:.3f} GPUh。DanceTrack 训练更新为 0。"
        "DanceTrack 阈值仅在 train32 尾段标定，val25 用于冻结规则下的策略选择。test35 只打包与核验，未上传评测平台。"
        + (
            "SportsMOT 检测器选择为 `" + detector["provenance"] + "`。"
            if detector
            else ""
        )
        + "\n\n"
        + result_tables(gate, test, detector)
        + "\n\n"
        + next_action
        + " [检查](checks.json) · [诊断](diagnostics.json) · [运行清单](run_manifest.json)\n"
    )
    (REPORT / "EXPERIMENT_AUDIT.md").write_text(
        "# S24 确定性检查\n\n已保留输入哈希、官方轨迹评分、CLEAR 和归档索引。语义审阅待补。[检查](checks.json)\n"
    )
    (REPORT / "CLAIMS_FROM_RESULTS.md").write_text(
        "# S24 结果范围\n\n"
        + summary
        + "正式指标限于本地有标注划分。test35 档案只含无标注提交产物验证。结论审阅待补。[诊断](diagnostics.json)\n"
    )
    artifact_index(test)
    handoff(end["status"], summary, next_action)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("report export runs CPU only")
    finalize()
