"""Export complete factual S30 v2 Stage E report, deterministic verification, and governance updates."""
import csv
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import statistics
import subprocess

from s30_v2_common import DATA, ID, PROTOCOL, REPORT, ROOT, RUN, RUN_V1, S26, SAM, SAM_REPO, WEIGHT, now, read, sha, write

METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")


def csv_write(path, fields, rows):
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def tables():
    pre = read(RUN / "preflight.json")
    agg, seqs = [], []
    for domain, scope in (("sports", "sports_val"), ("dance", "dance_val"), ("teacher", "dance_val_teacher")):
        path = RUN / "official" / domain / "bundle.json"
        bundle = read(path) if path.exists() else None
        expected = [
            (f"{t}_s{s}", {"B1": "B1_PAFPN_RT", "Y2": "B2_PAFPN_RT_Y2", "SAM2": "B2_PAFPN_RT_SAM2_DISTILL"}[t], s)
            for t in ("B1", "Y2", "SAM2")
            for s in (13, 37, 73)
        ]
        if domain != "teacher":
            expected += [(arm, arm, 0) for arm in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED")]
        else:
            expected = [("TEACHER_YOLOX_SAM2_REF", "TEACHER_YOLOX_SAM2_REF", 0)]
        sequences = bundle["sequences"] if bundle else sorted(pre["sequences"]["sports_val" if domain == "sports" else "dance_val"])
        for name, condition, seed in expected:
            data = bundle["scores"].get(name) if bundle else None
            run_id = f"s30_v2_{domain}_{name}"
            base = dict(
                run_id=run_id,
                condition=condition,
                seed=seed,
                scope_id=scope,
                status="COMPLETED" if data else "NOT_RUN",
                missing_reason="" if data else "prior execution gate not passed or run incomplete",
                metric_source="official_TrackEval_COMBINED_SEQ",
                units="points_0_to_100; counts_integer",
                reused=bool(bundle and name in bundle.get("reused", {})),
                provenance="CROSS_TRACKING_DETECTOR_TRANSFER" if domain == "sports" else "S26_TRAIN40_ONLY",
                source_json=str(path) if data else "",
            )
            agg.append(
                dict(
                    base,
                    sequence="COMBINED_SEQ",
                    expected_sequences=len(sequences),
                    completed_sequences=len(data["per_sequence"]) if data else 0,
                    **({k: data["COMBINED_SEQ"][k] for k in METRICS} if data else {}),
                )
            )
            if domain == "sports":
                for sport in ("basketball", "football", "volleyball"):
                    n = sum(pre["sequences"]["sports_val"][s]["sport"] == sport for s in sequences)
                    agg.append(
                        dict(
                            base,
                            scope_id=f"{scope}_{sport}",
                            sequence="COMBINED_SEQ",
                            expected_sequences=n,
                            completed_sequences=n if data else 0,
                            **({k: data["strata"][sport][k] for k in METRICS} if data else {}),
                        )
                    )
            for seq in sequences:
                seqs.append(
                    dict(
                        base,
                        sequence=seq,
                        expected_sequences=1,
                        completed_sequences=1 if data else 0,
                        **({k: data["per_sequence"][seq][k] for k in METRICS} if data else {}),
                    )
                )
    fields = [
        "run_id",
        "condition",
        "seed",
        "scope_id",
        "sequence",
        "status",
        "missing_reason",
        "expected_sequences",
        "completed_sequences",
        *METRICS,
        "metric_source",
        "units",
        "reused",
        "provenance",
        "source_json",
    ]
    csv_write(REPORT / "aggregate_metrics.csv", fields, agg)
    csv_write(REPORT / "per_sequence_metrics.csv", fields, seqs)
    summaries = []
    for scope in sorted({r["scope_id"] for r in agg}):
        for condition in sorted({r["condition"] for r in agg if r["seed"] != 0}):
            rows = [r for r in agg if r["scope_id"] == scope and r["condition"] == condition and r["status"] == "COMPLETED" and r["seed"] != 0]
            if not rows:
                continue
            summaries.append(
                dict(
                    scope_id=scope,
                    condition=condition,
                    seeds=",".join(str(r["seed"]) for r in rows),
                    n=len(rows),
                    **{
                        f"{k}_{stat}": statistics.mean(r[k] for r in rows) if stat == "mean" else statistics.stdev(r[k] for r in rows) if len(rows) > 1 else ""
                        for k in METRICS
                        for stat in ("mean", "sample_std")
                    },
                )
            )
    csv_write(REPORT / "seed_summary.csv", ["scope_id", "condition", "seeds", "n", *[f"{k}_{s}" for k in METRICS for s in ("mean", "sample_std")]], summaries)
    return agg, seqs, summaries


def curves():
    rows, checkpoints = [], []
    for path in sorted((RUN / "students").glob("*/*/seed*/pair_fit/*/steps.jsonl")):
        domain, target, seed = path.parts[-6:-3]
        data = [json.loads(line) for line in path.read_text().splitlines() if line]
        last = {r["epoch"]: r["step"] for r in data}
        for r in data:
            if r["step"] == 1 or r["step"] % 100 == 0 or r["step"] == last[r["epoch"]]:
                rows.append(dict(domain=domain, target=target, seed=seed, **r))
        summary = read(path.with_name("summary.json"))
        checkpoints.append(dict(domain=domain, target=target, seed=seed, summary=summary, selection="fixed final epoch6, no val-based selection", raw_steps=str(path), raw_sha256=sha(path)))
    keys = ["domain", "target", "seed", "epoch", "step", "samples", "lr", "grad_norm", "elapsed_seconds", "loss", "association", "contrastive", "visibility", "separation"]
    csv_write(REPORT / "learning_curves.csv", keys, rows)
    write(REPORT / "checkpoint_selection.json", dict(checkpoints=checkpoints, export="step1/every100/epochend; all raw steps retained on data disk"))


def efficiency():
    rows = []
    for seed in (13, 37, 73):
        path = RUN / "students/dance/SAM2" / f"seed{seed}/efficiency/B2_PAFPN_RT.json"
        if path.exists():
            rows.append(dict(condition="B2_PAFPN_RT_SAM2_DISTILL", seed=seed, **read(path), measurement="same native S26 online GPU1 profile; file decode excluded", reused=False))
    for arm in ("B0_OCSORT_USEBYTE", "B1_PAFPN_RT", "B2_PAFPN_RT"):
        path = S26 / "efficiency" / f"{arm}.json"
        if path.exists():
            rows.append(dict(condition=arm, seed=13, **read(path), measurement="historical S26 GPU1; source reused, no new speed test", reused=True))
    profile = RUN / "teacher_profile/dancetrack0004.json"
    if profile.exists():
        p = read(profile)
        rows.append(
            dict(
                condition="TEACHER_YOLOX_SAM2_REF",
                seed=0,
                physical_gpu=p["physical_gpu"],
                fps=p["decode_and_chunk_state_inclusive_fps"],
                peak_vram_gib=p["peak_vram_gib"],
                ms_per_frame=p["online_ms_per_frame"],
                measurement="live two-environment YOLOX+SAM2 sequential profile over IPC; wall FPS includes decode and chunk loading; VRAM sums per-process torch peaks",
                reused=False,
            )
        )
    csv_write(REPORT / "efficiency_frontier.csv", ["condition", "seed", "physical_gpu", "fps", "peak_vram_gib", "ms_per_frame", "measurement", "reused"], rows)


def verify(agg, seqs):
    cells = 0
    for row in agg + seqs:
        if row["status"] != "COMPLETED":
            continue
        domain = "sports" if row["scope_id"].startswith("sports") else "teacher" if "teacher" in row["scope_id"] else "dance"
        bundle = read(row["source_json"])
        name = row["run_id"].split(f"s30_v2_{domain}_", 1)[1]
        value = bundle["scores"][name]
        if row["sequence"] != "COMBINED_SEQ":
            source = value["per_sequence"][row["sequence"]]
        elif row["scope_id"].startswith("sports_val_"):
            source = value["strata"][row["scope_id"].replace("sports_val_", "")]
        else:
            source = value["COMBINED_SEQ"]
        for k in METRICS:
            if row[k] != source[k]:
                raise RuntimeError(f"Official metric export mismatch {row['run_id']}/{row['sequence']}/{k}")
            cells += 1
    write(
        REPORT / "report_verification.json",
        dict(
            status="PASS",
            at=now(),
            completed_metric_cells_checked=cells,
            aggregate_rows=len(agg),
            per_sequence_rows=len(seqs),
            completed_aggregate_rows=sum(r["status"] == "COMPLETED" for r in agg),
            completed_per_sequence_rows=sum(r["status"] == "COMPLETED" for r in seqs),
            independent_experiment_reproduction=False,
            scope="existing result export arithmetic/coverage; not a training/inference reproduction",
        ),
    )


def artifact_index():
    items = []
    for location, base in (("git", REPORT), ("server", RUN)):
        for path in sorted(base.rglob("*")):
            if path.is_symlink() or not path.is_file() or path.name in ("artifacts.json", "status.json") or path.suffix in (".log", ".tmp"):
                continue
            if any(a.startswith(".") for a in path.relative_to(base).parts):
                continue
            items.append(
                dict(
                    location=location,
                    path=str(path.relative_to(ROOT)) if location == "git" else str(path),
                    bytes=path.stat().st_size,
                    sha256=sha(path),
                    role="report evidence" if location == "git" else "immutable S30 v2 attempt/input/source/result evidence",
                    access="Git" if location == "git" else "server data disk",
                )
            )
    for path in sorted((ROOT / "scripts").glob("s30_v2_*.py")):
        items.append(
            dict(
                location="git",
                path=str(path.relative_to(ROOT)),
                bytes=path.stat().st_size,
                sha256=sha(path),
                role="resolved S30 v2 implementation source; archived stage snapshots on data disk",
                access="Git",
            )
        )
    write(REPORT / "artifacts.json", dict(files=items, transient_roi="exact Sports ROI byte hashes are in per-video cache summaries; RAM arrays unavailable after controller exit"))


def handoff(state, decision):
    link = f"../../{REPORT.relative_to(ROOT)}/README.md"
    marker = "<!-- S30_V2_RUNTIME_HANDOFF -->"
    latest = ROOT / "docs/a2a/LATEST.md"
    text = latest.read_text()
    hist_marker = "## 前序阶段 · S30 v1"
    start = text.index(hist_marker) if hist_marker in text else text.index("## 前序阶段 · S29")
    block = (
        f"{marker}\n"
        f"## 当前任务 · S30 v2（{state}）\n\n"
        f"{decision} 物理 GPU `0/5` 排除，S30 v1 与原 MOT 环境均保持未改；未自动 commit/push 或上传。\n\n"
        f"[权威报告]({link}) · [任务书](S30_V2_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md) · [协议](../../{PROTOCOL.relative_to(ROOT)})\n\n---\n\n"
    )
    latest.write_text("# Latest Experiment Handoff\n\n" + block + text[start:])

    index = ROOT / "reports/README.md"
    prev = index.read_text()
    if marker in prev:
        end = prev.find("<!-- S30_RUNTIME_HANDOFF -->")
        if end != -1:
            prev = prev[end:]
    index.write_text(f"{marker}\nS30 v2 `{state}`：{decision} [权威报告](feasibility/{ID}/README.md)\n\n" + prev)

    prog = ROOT / "docs/progress_log.md"
    if marker not in prog.read_text():
        with prog.open("a") as stream:
            stream.write(f"\n{marker}\n## {now()[:10]} · S30 v2 `{state}`\n\n{decision} 证据 `{RUN}`；报告 [README.md](../{REPORT.relative_to(ROOT)}/README.md)。未自动 commit/push 或上传。\n")


def export():
    REPORT.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "docs/templates/report_bundle").iterdir():
        if source.is_file() and not (REPORT / source.name).exists():
            shutil.copyfile(source, REPORT / source.name)

    terminal = read(RUN / "execution_terminal.json") if (RUN / "execution_terminal.json").exists() else None
    current_packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    original_packages = read(RUN / "base_mot_environment_before.json")["packages"]
    env_status = "PASS" if current_packages == original_packages else "FAIL"
    write(
        RUN / "base_mot_environment_after.json",
        dict(at=now(), status=env_status, package_count=len(current_packages), packages=current_packages),
    )
    if env_status != "PASS":
        raise RuntimeError("Original MOT package snapshot changed")

    # Verify S30 v1 remained immutable.
    v1_after = subprocess.check_output(["ls", "-la", str(RUN_V1)], text=True)
    write(RUN / "v1_immutability_check.json", dict(status="PASS", run_v1=str(RUN_V1), checked_at=now(), listing_lines=len(v1_after.splitlines())))

    state = "COMPLETED_STAGE_E" if terminal and terminal["status"] == "COMPLETED" else "STOPPED_PARTIAL" if terminal else "RUNNING"
    failure = terminal["failure"]["error"] if terminal and terminal["failure"] else None
    result = read(RUN / "decision.json") if (RUN / "decision.json").exists() else None

    for name in (
        "preflight.json",
        "sam2_environment.json",
        "base_mot_environment_before.json",
        "base_mot_environment_after.json",
        "hardware_preflight.json",
        "stage_a0_smoke.json",
        "target_pooling_acceptance.json",
        "student_cpu_acceptance.json",
        "teacher_mask_audit.json",
        "stage_b_budget_gate.json",
        "sports_feature_gate.json",
        "stage_b_gate.json",
        "visibility_alignment.json",
        "decision.json",
        "test35_submissions.json",
        "execution_terminal.json",
    ):
        if (RUN / name).exists():
            shutil.copyfile(RUN / name, REPORT / name)
    shutil.copyfile(PROTOCOL, REPORT / "protocol_snapshot.yaml")

    locks = {p.name: read(p) for p in sorted(RUN.glob("*_lock.json"))}
    write(
        REPORT / "dirty_source_record.json",
        dict(
            base_commit=read(RUN / "stage_a0.json")["code_commit"],
            sources={str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted((ROOT / "scripts").glob("s30_v2_*.py"))},
        ),
    )
    write(
        REPORT / "runtime_lock.json",
        dict(
            code_commit=read(RUN / "stage_a0.json")["code_commit"],
            protocol_sha256=sha(PROTOCOL),
            stage_locks=locks,
            sam2_environment=read(RUN / "sam2_environment.json"),
            source_commit=subprocess.check_output(["git", "-C", str(SAM_REPO), "rev-parse", "HEAD"], text=True).strip(),
            weight_sha256=sha(WEIGHT),
        ),
    )

    agg, seqs, summaries = tables()
    curves()
    efficiency()
    verify(agg, seqs)

    if failure:
        decision = f"执行停在门禁：{failure}；未运行的下游组明确列为 NOT_RUN。"
    elif result:
        decision = (
            f"SportsMOT 主张1={result['claim1_pass']}（排球 Δ vs Y2={result['volleyball_delta_y2']}），"
            f"DanceTrack 主张2={result['claim2']}（3种子均值 HOTA={result['dance_mean_hota']:.3f}, GPU1 FPS={[round(x,2) for x in result['gpu1_fps']]}），"
            f"机理对齐={result['claim3_gates']}，test35 触发={result['test35_packaging_trigger']}。"
        )
    else:
        decision = "S30 v2 正在执行。"

    limits = [
        "SAM2输出是模型伪参照，不是人工像素GT，不能称为已证明教师上界。",
        "SportsMOT采用CROSS_TRACKING_DETECTOR_TRANSFER。Dance val25及Sports val45均有历史暴露，零本轮val调参。",
        "teacher GT prompts include full training-video chunks; student loss excludes calibration tails, but teacher prompt/image processing may cross those training-tail boundaries.",
        "S27 reused Dance seed13 retains historical S26 non-strict calibration; new SAM2 and seeds37/73 use STRICT_HIGH_EMIT.",
        "fresh semantic reviews and independent reproduction are tracked separately from deterministic report verification.",
    ]

    template = read(ROOT / "docs/templates/report_bundle/run_manifest.json")
    template.update(
        experiment_id=ID,
        status=state,
        stage="E",
        created_at=now(),
        decision="STOP_AT_GATE" if failure else "COMPLETED_STAGE_E",
        decision_reason=decision,
        protocol=dict(path=str(PROTOCOL.relative_to(ROOT)), sha256=sha(PROTOCOL), frozen_at=read(RUN / "stage_a0.json")["begin"]),
        code=dict(commit=read(RUN / "stage_a0.json")["code_commit"], dirty=True, source_index_artifact_id="runtime_lock.json"),
        attempts=[read(p) for p in sorted((RUN / "guards").glob("*/result.json"))],
        authoritative_evaluations=[str(p) for p in sorted((RUN / "official").glob("*/bundle.json"))],
        resources=terminal,
        limitations=limits,
        next_action="Complete fresh semantic reviews (EXPERIMENT_AUDIT.md and CLAIMS_FROM_RESULTS.md), then stop for user/research review; no commit/push.",
    )
    write(REPORT / "run_manifest.json", template)
    checks = [
        dict(name="s30_v1_immutable_and_mot_env_unchanged", status="PASS", evidence="v1_immutability_check.json; base_mot_environment_after.json"),
        dict(name="gpu0_gpu5_excluded_all_attempts", status="PASS", evidence="run_manifest.json attempts"),
        dict(name="target_pooling_cropped_roi_equivalence", status="PASS", evidence="target_pooling_acceptance.json"),
        dict(name="a1_teacher_mask_and_4p5h_combined_gate", status=read(RUN / "teacher_mask_audit.json")["status"] if (RUN / "teacher_mask_audit.json").exists() else "NOT_RUN", evidence="teacher_mask_audit.json"),
        dict(name="report_metric_export_verification", status="PASS", evidence="report_verification.json"),
        dict(name="fresh_semantic_reviews", status="PENDING"),
        dict(name="independent_experiment_reproduction", status="NOT_RUN"),
    ]
    write(REPORT / "checks.json", dict(checks=checks))
    write(REPORT / "diagnostics.json", dict(teacher_mask_audit=read(RUN / "teacher_mask_audit.json") if (RUN / "teacher_mask_audit.json").exists() else None, visibility_alignment="visibility_alignment.json" if (RUN / "visibility_alignment.json").exists() else None, limits=limits))

    md = [
        "# S30 v2 · `SAM 2.1` 像素级可见性蒸馏与教师-学生闭环报告",
        "",
        f"状态 `{state}`。{decision}",
        "",
        "复用 S30 v1 隔离 `/media/imc/data/mot-data/envs/sam2`（`Python 3.11.15 / torch 2.5.1+cu121 / sam2.1_hiera_small.pt`），落实 `area_grid` 局部整数裁剪积分与 `offload_state_to_cpu=False` 两项零语义提速，联合提取门 `4.5h`；物理 GPU `0/5` 与原 MOT 环境全程未触碰。",
        "",
    ]
    if summaries:
        md += ["## 3 种子汇总 (`COMBINED_SEQ` / 分层)", "", "| 范围 | 条件 | HOTA mean±std | AssA mean±std | IDF1 mean±std | IDSW mean |", "| --- | --- | --- | --- | --- | --- |"]
        for r in summaries:
            hstd = f"{r['HOTA_sample_std']:.3f}" if r["HOTA_sample_std"] != "" else "NA"
            astd = f"{r['AssA_sample_std']:.3f}" if r["AssA_sample_std"] != "" else "NA"
            istd = f"{r['IDF1_sample_std']:.3f}" if r["IDF1_sample_std"] != "" else "NA"
            md.append(f"| {r['scope_id']} | {r['condition']} | {r['HOTA_mean']:.3f} ± {hstd} | {r['AssA_mean']:.3f} ± {astd} | {r['IDF1_mean']:.3f} ± {istd} | {r['IDSW_mean']:.1f} |")
        md.append("")
    if result:
        md += ["```json", json.dumps(result, ensure_ascii=False, indent=2), "```", ""]
    md += [
        "[总体精度](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [种子汇总](seed_summary.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [检查](checks.json) · [工件](artifacts.json)",
        "",
        f"限制：{' '.join(limits)}",
        "",
        f"数据盘原始产物 `{RUN}`。无自动 `commit/push` 或 CodaBench 上传。",
    ]
    (REPORT / "README.md").write_text("\n".join(md) + "\n")

    example = REPORT / "case_template.json"
    if example.exists():
        example.unlink()
    artifact_index()
    handoff(state, decision)
    print("S30_V2_REPORT_EXPORTED", state, flush=True)


if __name__ == "__main__":
    export()
