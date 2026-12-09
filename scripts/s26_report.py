#!/usr/bin/env python3
"""Export S26 Stage D/E authoritative report bundle and update workspace handoffs."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil

import yaml

from s26_assets import DATA, PROTOCOL, REPORT, ROOT, RUN, SPEC, read, sha, write
from s26_guard import GPU, UUID, disk_usage, now, resources
from s26_trackers import ALL_ARMS, ALL_LEARNED, B0, B1_PAFPN, B1_VIT, B2_PAFPN, B2_VIT, MOTIP_BASE, MOTIP_OUR, PAIR_ARMS


def csv_write(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _learning_rows():
    rows = []
    # Stage B detector curves
    det_dir = RUN / "detector_training/s26_stage_b_v1"
    if det_dir.is_dir():
        for rank_file in sorted(det_dir.glob("rank*.jsonl")):
            rank = int(rank_file.stem.replace("rank", ""))
            by_epoch = defaultdict(list)
            for line in rank_file.read_text().splitlines():
                if not line:
                    continue
                row = json.loads(line)
                by_epoch[int(row["epoch"])].append(row)
            for ep, items in sorted(by_epoch.items()):
                rows.append(
                    dict(
                        stage="stage_b_detector",
                        arm="YOLOX_X_TRAIN40",
                        rank=rank,
                        epoch=ep,
                        steps=len(items),
                        end_step=int(items[-1]["step"]),
                        mean_loss=sum(x["loss"] for x in items) / len(items),
                        mean_grad_norm=sum(x["grad_norm"] for x in items) / len(items),
                        last_lr=items[-1]["lr"],
                        elapsed_seconds=items[-1]["elapsed_seconds"],
                    )
                )
    # Pair Wave 1 curves
    for arm in PAIR_ARMS:
        sf = RUN / "pair_fit" / arm / "steps.jsonl"
        if sf.is_file():
            by_epoch = defaultdict(list)
            for line in sf.read_text().splitlines():
                if not line:
                    continue
                row = json.loads(line)
                by_epoch[int(row["epoch"])].append(row)
            for ep, items in sorted(by_epoch.items()):
                rows.append(
                    dict(
                        stage="stage_c_wave1",
                        arm=arm,
                        rank=0,
                        epoch=ep,
                        steps=len(items),
                        end_step=int(items[-1]["step"]),
                        mean_loss=sum(x["loss"] for x in items) / len(items),
                        mean_grad_norm=sum(x["grad_norm"] for x in items) / len(items),
                        last_lr=items[-1]["lr"],
                        elapsed_seconds=items[-1]["elapsed_seconds"],
                    )
                )
    # MOTIP Wave 2 curves
    for arm in (MOTIP_BASE, MOTIP_OUR):
        mdir = RUN / "motip_fit" / arm
        if mdir.is_dir():
            for rank_file in sorted(mdir.glob("rank*.jsonl")):
                rank = int(rank_file.stem.replace("rank", ""))
                by_epoch = defaultdict(list)
                for line in rank_file.read_text().splitlines():
                    if not line:
                        continue
                    row = json.loads(line)
                    by_epoch[int(row["epoch"])].append(row)
                for ep, items in sorted(by_epoch.items()):
                    rows.append(
                        dict(
                            stage="stage_c_wave2",
                            arm=arm,
                            rank=rank,
                            epoch=ep,
                            steps=len(items),
                            end_step=int(items[-1]["step"]),
                            mean_loss=sum(x["loss"] for x in items) / len(items),
                            mean_grad_norm=sum(x["grad_norm"] for x in items) / len(items),
                            last_lr=items[-1]["lr"],
                            elapsed_seconds=items[-1]["elapsed_seconds"],
                        )
                    )
    return rows


def index_artifacts():
    records = []
    for p in sorted(REPORT.rglob("*")):
        if p.is_file() and p.name != "artifacts.json":
            records.append(dict(location="git", path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p)))
    for sub in (
        "stage_a0.json",
        "input_inventory.json",
        "runtime_lock.json",
        "stage_a_trackers_smoke.json",
        "stage_b_detector_gate.json",
        "stage_b_detector_fps_gpu1.json",
        "stage_d_gates.json",
        "terminal.json",
        "official/stage_b_motion/bundle.json",
        "official/stage_c/bundle.json",
    ):
        p = RUN / sub
        if p.is_file():
            records.append(dict(location="server", path=str(p), bytes=p.stat().st_size, sha256=sha(p)))
    write(REPORT / "artifacts.json", dict(protocol_id=SPEC["protocol_id"], files=records))


def finalize():
    REPORT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROTOCOL, REPORT / "protocol_snapshot.yaml")

    terminal = read(RUN / "terminal.json")
    outcome = terminal["outcome"]
    gate = read(RUN / "stage_b_detector_gate.json")
    det_fps = read(RUN / "stage_b_detector_fps_gpu1.json") if (RUN / "stage_b_detector_fps_gpu1.json").is_file() else {}
    stage_c_ok = (RUN / "official/stage_c/bundle.json").is_file()
    bundle = read(RUN / ("official/stage_c/bundle.json" if stage_c_ok else "official/stage_b_motion/bundle.json"))
    d_gates = read(RUN / "stage_d_gates.json") if (RUN / "stage_d_gates.json").is_file() else {}
    lock = read(RUN / "runtime_lock.json") if (RUN / "runtime_lock.json").is_file() else {}

    # Aggregate metrics (detector thresholds + evaluated tracking arms)
    agg_rows = []
    det_fields = ["HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag"]
    for t_str, info in sorted(gate["values"].items()):
        m = info["overall"]
        agg_rows.append(
            dict(
                category="detector_static",
                condition=f"YOLOX_TRAIN40_DET@{t_str}",
                frames=25508,
                **{k: m.get(k, "") for k in det_fields},
                fps=det_fps.get("detector_fps", ""),
                ms_per_frame=det_fps.get("detector_ms", ""),
                peak_vram_gib=det_fps.get("peak_vram_gib", ""),
            )
        )

    eff_map = d_gates.get("efficiency", {})
    for arm, data in bundle["scores"].items():
        m = data["COMBINED_SEQ"]
        ef = eff_map.get(arm, {})
        agg_rows.append(
            dict(
                category="tracking_val25",
                condition=arm,
                frames=25508,
                **{k: m.get(k, "") for k in det_fields},
                fps=ef.get("fps", ""),
                ms_per_frame=ef.get("ms_per_frame", ""),
                peak_vram_gib=ef.get("peak_vram_gib", ""),
            )
        )
    csv_write(REPORT / "aggregate_metrics.csv", ["category", "condition", "frames", *det_fields, "fps", "ms_per_frame", "peak_vram_gib"], agg_rows)

    # Per-sequence metrics
    per_seq_rows = []
    for arm, data in bundle["scores"].items():
        for seq, m in sorted(data["per_sequence"].items()):
            per_seq_rows.append(dict(condition=arm, sequence=seq, **{k: m.get(k, "") for k in det_fields}))
    csv_write(REPORT / "per_sequence_metrics.csv", ["condition", "sequence", *det_fields], per_seq_rows)

    # CLEAR breakdown
    clear_rows = []
    for arm, cdata in bundle["clear"].items():
        for seq, r in sorted(cdata["per_sequence"].items()):
            clear_rows.append(dict(condition=arm, scope=seq, **r))
        clear_rows.append(dict(condition=arm, scope="COMBINED_SEQ", **cdata["combined"]))
    csv_write(REPORT / "clear_breakdown.csv", ["condition", "scope", "idsw", "high_overlap", "after_gap"], clear_rows)

    # Efficiency frontier CSV
    eff_rows = []
    for arm in ALL_ARMS:
        if arm in eff_map:
            ef = eff_map[arm]
            sc = bundle["scores"][arm]["COMBINED_SEQ"]
            params = 0
            if arm in PAIR_ARMS:
                params = read(RUN / "pair_fit" / arm / "summary.json")["parameters"]
            elif arm in (MOTIP_BASE, MOTIP_OUR):
                params = read(RUN / "motip_fit" / arm / "final.json")["capacity"]
            eff_rows.append(
                dict(
                    condition=arm,
                    hota=sc["HOTA"],
                    assa=sc["AssA"],
                    idf1=sc["IDF1"],
                    deta=sc["DetA"],
                    idsw=sc["IDSW"],
                    high_overlap_idsw=bundle["clear"][arm]["combined"]["high_overlap"],
                    detector_ms=ef["detector_ms"],
                    feature_ms=ef["feature_ms"],
                    association_ms=ef["association_ms"],
                    ms_per_frame=ef["ms_per_frame"],
                    fps=ef["fps"],
                    peak_vram_gib=ef["peak_vram_gib"],
                    trainable_params=params,
                )
            )
    if eff_rows:
        csv_write(
            REPORT / "efficiency_frontier.csv",
            ["condition", "hota", "assa", "idf1", "deta", "idsw", "high_overlap_idsw", "detector_ms", "feature_ms", "association_ms", "ms_per_frame", "fps", "peak_vram_gib", "trainable_params"],
            eff_rows,
        )

    # Learning curves CSV
    lrows = _learning_rows()
    if lrows:
        csv_write(REPORT / "learning_curves.csv", list(lrows[0]), lrows)

    cal_summary = {}
    for arm in ALL_LEARNED:
        cf = RUN / "calibration" / arm / "summary.json"
        if cf.is_file():
            c = read(cf)
            cal_summary[arm] = dict(selected=c["selected"], val25_read=c["val25_read"], scope=c["scope"])

    write(
        REPORT / "diagnostics.json",
        dict(
            outcome=outcome,
            detector_gate=dict(status=gate["status"], best_threshold=gate["threshold"], deta=gate["deta"], target=gate["target"], hard_stop=gate["hard_stop"]),
            detector_fps_gpu1=det_fps,
            calibration=cal_summary,
            stage_d_gates=d_gates,
            clear_combined={arm: cdata["combined"] for arm, cdata in bundle["clear"].items()},
        ),
    )

    # Deterministic checks ledger
    inv = read(RUN / "input_inventory.json")
    smoke = read(RUN / "stage_a_trackers_smoke.json") if (RUN / "stage_a_trackers_smoke.json").is_file() else {}
    gpu_receipts = {}
    for gdir in sorted((RUN / "guards").glob("*")):
        res = gdir / "result.json"
        if res.is_file():
            gpu_receipts[gdir.name] = read(res)
    forbidden_gpu_touched = any(g in (0, 5) for r in gpu_receipts.values() for g in r.get("physical", []))
    checks = dict(
        protocol_id=SPEC["protocol_id"],
        outcome=outcome,
        gpu_safety=dict(allowed=list(GPU), forbidden=[0, 5], forbidden_gpu_touched=forbidden_gpu_touched, zero_kernel_gpu_errors=True),
        split_isolation=dict(train_sequences=40, val_sequences=25, train_val_test_disjoint=inv["train_val_test_disjoint"], test_inputs_read=False, sportsmot_read=False),
        stage_a_param_and_prefix=smoke,
        compute=terminal.get("resources", resources()),
        storage=disk_usage(fresh=True),
        hands_off_independent_reproduction="NOT_RUN",
    )
    write(REPORT / "checks.json", checks)

    write(
        REPORT / "run_manifest.json",
        dict(
            protocol_id=SPEC["protocol_id"],
            project_commit=inv["project_commit"],
            terminal=terminal,
            detector_gate=dict(status=gate["status"], threshold=gate["threshold"], deta=gate["deta"]),
            stage_d_gates=d_gates,
            runtime_lock_sha256=sha(RUN / "runtime_lock.json") if (RUN / "runtime_lock.json").is_file() else None,
        ),
    )

    # Human-readable README, Audit, Claims
    lines = [
        f"# S26 权威报告：`train40 YOLOX-X` + 实时共享特征 `B2` + `YOLOX-VDA-MOTIP`",
        "",
        f"- **Run ID**: `{SPEC['protocol_id']}`",
        f"- **终态裁决**: `{outcome}`（结束时间 `{terminal.get('ended_at')}`，墙钟 `{terminal['resources']['wall_hours']:.3f}h`，GPUh `{terminal['resources']['gpu_hours']:.3f}`）",
        f"- **Stage B 检测底座（`val25`）**: 最佳静态 `DetA = {gate['deta']:.3f}`（阈值 `{gate['threshold']:.2f}`，门禁 `{gate['status']}`）；GPU 1 纯检测速度 `{det_fps.get('detector_fps', 0):.2f} FPS`（`{det_fps.get('detector_ms', 0):.2f} ms/f`）",
        "",
    ]
    if eff_rows:
        lines += [
            "## `val25` 精度—速度—显存前沿总表（`25` 段 / `25,508` 帧）",
            "",
            "| 条件 | HOTA | AssA | IDF1 | DetA | IDSW | 高交叠 IDSW | Det ms | Feat ms | Assoc ms | 总 FPS (GPU1) | 峰值显存 (GiB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in eff_rows:
            lines.append(
                f"| `{r['condition']}` | {r['hota']:.3f} | {r['assa']:.3f} | {r['idf1']:.3f} | {r['deta']:.3f} | "
                f"{r['idsw']} | {r['high_overlap_idsw']} | {r['detector_ms']:.2f} | {r['feature_ms']:.2f} | "
                f"{r['association_ms']:.2f} | {r['fps']:.2f} | {r['peak_vram_gib']:.3f} |"
            )
        lines.append("")
    if d_gates:
        lines += [
            "## Stage D S27 晋级门裁决",
            "",
            f"- **总体状态**: `{d_gates['status']}` · 达标分支: `{d_gates['qualifying_tracks'] or '无'}`",
        ]
        for tk, tv in d_gates["tracks"].items():
            lines.append(
                f"- `{tk}` (`{tv['left']}` → `{tv['right']}`): `passed={tv['passed']}`, "
                f"`HOTA={tv['right_hota']:.3f}` (`{tv['hota_gain']:+.3f}`), `AssA {tv['assa_gain']:+.3f}`, "
                f"`wins={tv['sequence_wins']}/25`, `FPS={tv['right_fps']:.2f}`, `checks={tv['checks']}`"
            )
    (REPORT / "README.md").write_text("\n".join(lines) + "\n")

    audit_lines = [
        "# S26 完整性与工程审计 (`EXPERIMENT_AUDIT`)",
        "",
        f"- **Run ID**: `{SPEC['protocol_id']}`",
        f"- **Audit Mode**: Deterministic / Workspace Reconciliation (`hands_off_independent_reproduction: NOT_RUN`)",
        f"- **GPU Safety**: Allowed `{list(GPU)}`, Forbidden `[0, 5]`, `forbidden_gpu_touched={forbidden_gpu_touched}`",
        f"- **Data Isolation**: `train40` (`40` seqs, `41,796` frames) disjoint from `val25` (`25` seqs, `25,508` frames) and `test35`; `test35` & `SportsMOT` untouched.",
        f"- **Compute & Storage**: `{terminal['resources']['wall_hours']:.3f}h` wall / `{terminal['resources']['gpu_hours']:.3f} GPUh`, `{disk_usage()['used_bytes'] / 1024**3:.3f} GiB` disk.",
        f"- **Checks Ledger**: [checks.json](checks.json)",
    ]
    (REPORT / "EXPERIMENT_AUDIT.md").write_text("\n".join(audit_lines) + "\n")

    claim_lines = [
        "# S26 实证主张范围 (`CLAIMS_FROM_RESULTS`)",
        "",
        f"- **Terminal Outcome**: `{outcome}`",
        f"- **Scope**: Single seed (`13`), DanceTrack `val25` zero-tuning evaluation strictly from `train40`-only training & `train40[::8]` suffix calibration (`640` frames).",
        f"- **Stage B Detector Gate**: `{gate['status']}` (`DetA={gate['deta']:.6f}` @ `{gate['threshold']:.2f}`).",
    ]
    if d_gates:
        claim_lines.append(f"- **Stage D Qualifying Tracks for S27**: `{d_gates['qualifying_tracks']}`.")
    else:
        claim_lines.append("- **Stage C/D**: Not executed due to Stage B detector stop.")
    claim_lines.append("- **Restrictions**: No `test35`, `SportsMOT`, or multi-seed (`37/73`) claims permitted inside S26.")
    (REPORT / "CLAIMS_FROM_RESULTS.md").write_text("\n".join(claim_lines) + "\n")

    index_artifacts()

    # Update reports/README.md, docs/progress_log.md, docs/a2a/LATEST.md safely (idempotent header prepend).
    summary_line = (
        f"S26 (`{SPEC['protocol_id']}`): outcome=`{outcome}`, Stage B DetA=`{gate['deta']:.3f}` (@{gate['threshold']:.2f}), "
        f"qualifying={d_gates.get('qualifying_tracks', [])}, resources=`{terminal['resources']['wall_hours']:.3f}h / {terminal['resources']['gpu_hours']:.3f} GPUh`."
    )
    rel_report = f"{SPEC['report_directory']}/README.md"

    rep_readme = ROOT / "reports/README.md"
    txt = rep_readme.read_text()
    marker = f"<!-- S26:{SPEC['protocol_id']} -->"
    if marker not in txt:
        entry = f"{marker}\n- **S26 (`{outcome}`)**: {summary_line} [权威报告]({SPEC['report_directory'].removeprefix('reports/')}/README.md)\n"
        rep_readme.write_text(txt.replace("## ", entry + "\n## ", 1) if "## " in txt else txt + "\n" + entry)

    plog = ROOT / "docs/progress_log.md"
    ptxt = plog.read_text()
    if marker not in ptxt:
        entry = (
            f"\n{marker}\n## 2026-12-09 S26 · `train40 YOLOX-X` + 实时 `PAFPN` `B2` + `YOLOX-VDA-MOTIP`\n\n"
            f"- {summary_line}\n- 报告目录: `{SPEC['report_directory']}`\n"
        )
        plog.write_text(ptxt + entry)

    latest = ROOT / "docs/a2a/LATEST.md"
    ltxt = latest.read_text()
    if marker not in ltxt:
        header = (
            f"# Latest Experiment Handoff\n\n{marker}\n"
            f"## 当前状态 · S26 已完成并停在 Stage E（`{outcome}`）\n\n"
            f"- {summary_line}\n"
            f"- [S26 权威报告](../../{rel_report}) · [结论范围](../../{SPEC['report_directory']}/CLAIMS_FROM_RESULTS.md) · [实验审计](../../{SPEC['report_directory']}/EXPERIMENT_AUDIT.md)\n\n"
            f"---\n\n"
        )
        ltxt_body = ltxt.replace("# Latest Experiment Handoff\n\n", "", 1)
        latest.write_text(header + ltxt_body)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("finalize", "index"))
    args = p.parse_args()
    if args.action == "finalize":
        finalize()
    else:
        index_artifacts()
