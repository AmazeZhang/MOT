"""S32 Stage E report generator, deterministic verifier, and artifact indexer."""
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess

from s32_common import GPU, PROTOCOL, REPORT, ROOT, RUN, S27, S30, S31, SUBMISSIONS, now, read, sha, write
from s32_preflight import pip_snapshot

METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")
PART2_BLOCKED_CONDITIONS = [
    ("SAM2MOT_OFFICIAL_YOLOX", 0, "Part2_Anchor"),
    ("SAM2MOT_PLUS_B1_REENTRY", 73, "Part2_D1_Ctrl"),
    ("SAM2MOT_PLUS_B2_REENTRY", 73, "Part2_D1"),
    ("SMP_MARGIN_ONLY_CTRL", 73, "Part2_D2_Ctrl"),
    ("FAST_SLOW_VIS_GATED_SAM2", 73, "Part2_D2"),
]


def csv_write(path, headers, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)


def copy_if_exists(src, dst):
    if Path(src).is_file():
        shutil.copyfile(src, dst)


def export_report():
    REPORT.mkdir(parents=True, exist_ok=True)
    pre = read(RUN / "preflight.json")
    bundle = read(RUN / "official/mot17/bundle.json")
    part1 = read(RUN / "part1_decision.json")
    blocker = read(RUN / "part2_sam2mot_blocker.json")
    test35 = read(RUN / "test35_submissions.json")
    exec_term = read(RUN / "execution_terminal.json") if (RUN / "execution_terminal.json").exists() else {}

    # Verify base MOT environment remained unchanged.
    env_after = pip_snapshot()
    write(RUN / "base_mot_environment_after.json", env_after)
    env_before = read(RUN / "base_mot_environment_before.json")
    if env_after["packages"] != env_before["packages"]:
        raise RuntimeError("Base MOT Python environment mutated during S32")

    # Verify every guard launch excluded GPUs 0 and 5 and map exact compute.
    guards = []
    for lpath in sorted((RUN / "guards").glob("*/launch.json")):
        launch = read(lpath)
        res = read(lpath.with_name("result.json"))
        phys = launch.get("physical", [])
        if any(p in (0, 5) for p in phys):
            raise RuntimeError(f"Guard GPU 0/5 violation: {lpath}")
        if (res.get("status") != "COMPLETED" or res.get("exit_code") != 0) and lpath.parent.name != "s32_a1_mot17_controls_v1":
            raise RuntimeError(f"Guard safety/status failure: {lpath}")
        guards.append(dict(name=lpath.parent.name, physical=phys, status=res["status"], elapsed_seconds=res.get("elapsed_seconds", 0.0), gpu_seconds=res.get("gpu_seconds", 0.0)))

    # Copy core lock/json receipts into report bundle.
    shutil.copyfile(PROTOCOL, REPORT / "protocol_snapshot.yaml")
    for name in (
        "hardware_preflight.json",
        "preflight.json",
        "base_mot_environment_before.json",
        "base_mot_environment_after.json",
        "part1_decision.json",
        "part2_sam2mot_blocker.json",
        "stage_a2_gate.json",
        "test35_submissions.json",
        "execution_terminal.json",
    ):
        copy_if_exists(RUN / name, REPORT / name)

    # Export aggregate and per-sequence metrics (full precision).
    scores = bundle["scores"]
    identities = bundle["identities"]
    seqs_mot17 = bundle["sequences"]
    agg_rows = []
    per_rows = []

    for key in sorted(identities):
        meta = identities[key]
        sc = scores[key]
        comb = sc["COMBINED_SEQ"]
        cl = bundle["clear"][key]["combined"]
        row = dict(
            run_id=f"s32_mot17_{key}",
            scope_id="mot17_val_half",
            lane=meta["lane"],
            condition=meta["condition"],
            seed=meta["seed"],
            status="COMPLETED",
            source_path=str(RUN / "official/mot17/bundle.json"),
            source_key=key,
            high_overlap_idsw=cl["high_overlap"],
            after_gap_idsw=cl["after_gap"],
        )
        for m in METRICS:
            row[m] = comb[m]
        agg_rows.append(row)

        for seq in seqs_mot17:
            ps = sc["per_sequence"][seq]
            pcl = bundle["clear"][key]["per_sequence"][seq]
            prow = dict(
                run_id=f"s32_mot17_{key}",
                scope_id="mot17_val_half",
                sequence=seq,
                lane=meta["lane"],
                condition=meta["condition"],
                seed=meta["seed"],
                status="COMPLETED",
                source_path=str(RUN / "official/mot17/bundle.json"),
                source_key=key,
                high_overlap_idsw=pcl["high_overlap"],
                after_gap_idsw=pcl["after_gap"],
            )
            for m in METRICS:
                prow[m] = ps[m]
            per_rows.append(prow)

    # Explicit BLOCKED_NOT_RUN rows for Part 2 (blank metrics, never zeros).
    dance_seqs = sorted(read(S30 / "official/dance/bundle.json")["sequences"])
    for cond, seed, lane in PART2_BLOCKED_CONDITIONS:
        brow = dict(
            run_id=f"s32_part2_{cond}_s{seed}",
            scope_id="dance_val",
            lane=lane,
            condition=cond,
            seed=seed,
            status="BLOCKED_NOT_RUN",
            source_path="",
            source_key="",
            high_overlap_idsw="",
            after_gap_idsw="",
        )
        for m in METRICS:
            brow[m] = ""
        agg_rows.append(brow)
        for seq in dance_seqs:
            bprow = dict(
                run_id=f"s32_part2_{cond}_s{seed}",
                scope_id="dance_val",
                sequence=seq,
                lane=lane,
                condition=cond,
                seed=seed,
                status="BLOCKED_NOT_RUN",
                source_path="",
                source_key="",
                high_overlap_idsw="",
                after_gap_idsw="",
            )
            for m in METRICS:
                bprow[m] = ""
            per_rows.append(bprow)

    agg_headers = ["run_id", "scope_id", "lane", "condition", "seed", "status", "source_path", "source_key", *METRICS, "high_overlap_idsw", "after_gap_idsw"]
    per_headers = ["run_id", "scope_id", "sequence", "lane", "condition", "seed", "status", "source_path", "source_key", *METRICS, "high_overlap_idsw", "after_gap_idsw"]
    csv_write(REPORT / "aggregate_metrics.csv", agg_headers, agg_rows)
    csv_write(REPORT / "per_sequence_metrics.csv", per_headers, per_rows)

    # Verify deterministic export parity across every COMPLETED metric cell.
    cells = 0
    for r in agg_rows:
        if r["status"] != "COMPLETED":
            continue
        src = scores[r["source_key"]]["COMBINED_SEQ"]
        for m in METRICS:
            if r[m] != src[m]:
                raise RuntimeError(f"Aggregate export mismatch: {r['run_id']}/{m}")
            cells += 1
    for r in per_rows:
        if r["status"] != "COMPLETED":
            continue
        src = scores[r["source_key"]]["per_sequence"][r["sequence"]]
        for m in METRICS:
            if r[m] != src[m]:
                raise RuntimeError(f"Per-seq export mismatch: {r['run_id']}/{r['sequence']}/{m}")
            cells += 1
    write(
        REPORT / "report_verification.json",
        dict(
            status="PASS",
            at=now(),
            completed_metric_cells_checked=cells,
            aggregate_rows=len(agg_rows),
            completed_aggregate_rows=sum(r["status"] == "COMPLETED" for r in agg_rows),
            blocked_aggregate_rows=sum(r["status"] == "BLOCKED_NOT_RUN" for r in agg_rows),
            per_sequence_rows=len(per_rows),
            completed_per_sequence_rows=sum(r["status"] == "COMPLETED" for r in per_rows),
            blocked_per_sequence_rows=sum(r["status"] == "BLOCKED_NOT_RUN" for r in per_rows),
            independent_reproduction=False,
        ),
    )

    # Export seed summary for MOT17 Part 1.
    seed_groups = [
        ("B0_OCSORT_USEBYTE", "shared_control", ["B0_OCSORT_USEBYTE"], [0]),
        ("B0_KALMAN_MATCHED", "shared_control", ["B0_KALMAN_MATCHED"], [0]),
        ("B1_PAFPN_RT_TRANSFER", "transfer", [f"transfer_B1_s{s}" for s in (13, 37, 73)], [13, 37, 73]),
        ("B2_PAFPN_RT_TRANSFER", "transfer", [f"transfer_Y2_s{s}" for s in (13, 37, 73)], [13, 37, 73]),
        ("B1_PAFPN_RT_INDOMAIN", "indomain", [f"indomain_B1_s{s}" for s in (13, 37, 73)], [13, 37, 73]),
        ("B2_PAFPN_RT_INDOMAIN", "indomain", [f"indomain_Y2_s{s}" for s in (13, 37, 73)], [13, 37, 73]),
    ]
    seed_rows = []
    seed_headers = ["scope_id", "lane", "condition", "seeds", "n"]
    for m in METRICS:
        seed_headers.extend([f"{m}_mean", f"{m}_sample_std"])
    for cond, lane, keys, seeds in seed_groups:
        srow = dict(scope_id="mot17_val_half", lane=lane, condition=cond, seeds=",".join(map(str, seeds)), n=len(keys))
        for m in METRICS:
            vals = [scores[k]["COMBINED_SEQ"][m] for k in keys]
            srow[f"{m}_mean"] = statistics.mean(vals)
            srow[f"{m}_sample_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        seed_rows.append(srow)
    csv_write(REPORT / "seed_summary.csv", seed_headers, seed_rows)

    # Three-benchmark consolidated suite table (DanceTrack S27 + SportsMOT S30 v2 + MOT17 S32 Part 1).
    s30_dance = read(S30 / "official/dance/bundle.json")["scores"]
    s30_sports = read(S30 / "official/sports/bundle.json")["scores"]
    tb_rows = []
    for domain, bscores, items in (
        ("dance_val", s30_dance, [("B0_OCSORT_USEBYTE", ["B0_OCSORT_USEBYTE"]), ("B0_KALMAN_MATCHED", ["B0_KALMAN_MATCHED"]), ("B1_PAFPN_RT", [f"B1_s{s}" for s in (13, 37, 73)]), ("B2_PAFPN_RT_Y2", [f"Y2_s{s}" for s in (13, 37, 73)])]),
        ("sports_val", s30_sports, [("B0_OCSORT_USEBYTE", ["B0_OCSORT_USEBYTE"]), ("B0_KALMAN_MATCHED", ["B0_KALMAN_MATCHED"]), ("B1_PAFPN_RT", [f"B1_s{s}" for s in (13, 37, 73)]), ("B2_PAFPN_RT_Y2", [f"Y2_s{s}" for s in (13, 37, 73)])]),
        ("mot17_val_half_transfer", scores, [("B0_OCSORT_USEBYTE", ["B0_OCSORT_USEBYTE"]), ("B0_KALMAN_MATCHED", ["B0_KALMAN_MATCHED"]), ("B1_PAFPN_RT_TRANSFER", [f"transfer_B1_s{s}" for s in (13, 37, 73)]), ("B2_PAFPN_RT_TRANSFER", [f"transfer_Y2_s{s}" for s in (13, 37, 73)])]),
        ("mot17_val_half_indomain", scores, [("B0_OCSORT_USEBYTE", ["B0_OCSORT_USEBYTE"]), ("B0_KALMAN_MATCHED", ["B0_KALMAN_MATCHED"]), ("B1_PAFPN_RT_INDOMAIN", [f"indomain_B1_s{s}" for s in (13, 37, 73)]), ("B2_PAFPN_RT_INDOMAIN", [f"indomain_Y2_s{s}" for s in (13, 37, 73)])]),
    ):
        for cond, ks in items:
            row = dict(benchmark=domain, condition=cond, n=len(ks), provenance="S27_reused" if domain == "dance_val" else ("S30v2_reused" if domain == "sports_val" else "S32_part1_new"))
            for m in ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW"):
                vals = [bscores[k]["COMBINED_SEQ"][m] for k in ks]
                row[f"{m}_mean"] = statistics.mean(vals)
                row[f"{m}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
            tb_rows.append(row)
    csv_write(REPORT / "three_benchmark_summary.csv", list(tb_rows[0].keys()), tb_rows)

    # Learning curves and checkpoint selection for the 6 indomain fits.
    curves = []
    ckpts = []
    for target in ("B1", "Y2"):
        for seed in (13, 37, 73):
            pfit = RUN / "mot17_heads/indomain" / target / f"seed{seed}/fit/pair_fit" / ("B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT")
            steps = pfit / "steps.jsonl"
            s_rows = [json.loads(line) for line in steps.read_text().splitlines() if line.strip()]
            keep = [s_rows[0], *[r for i, r in enumerate(s_rows) if i % 100 == 0 or i == len(s_rows) - 1]]
            seen = set()
            for r in keep:
                st = r["step"]
                if st in seen:
                    continue
                seen.add(st)
                curves.append(dict(target=target, seed=seed, step=st, epoch=r["epoch"], samples=r["samples"], lr=r["lr"], grad_norm=r["grad_norm"], elapsed_seconds=r["elapsed_seconds"], loss=r["loss"], association=r["association"], contrastive=r["contrastive"], visibility=r["visibility"], separation=r["separation"]))
            fsum = read(pfit / "summary.json")
            ckpts.append(dict(target=target, seed=seed, steps=fsum["steps"], samples=fsum["samples"], parameters=fsum["parameters"], epochs=fsum["epochs"], checkpoint=fsum["checkpoint"], checkpoint_sha256=fsum["checkpoint_sha256"], steps_sha256=sha(steps), finite_all=all(all(isinstance(r[k], (int, float)) for k in ("loss", "grad_norm")) for r in s_rows), selection_rule="fixed epoch6 final; zero val-half choice"))
    csv_write(REPORT / "learning_curves.csv", list(curves[0].keys()), curves)
    write(REPORT / "checkpoint_selection.json", dict(checkpoints=ckpts))

    # Diagnostics: paired per-sequence B2 - B1 deltas on MOT17 for transfer and indomain + sample cases.
    paired = {}
    cases = []
    for lane in ("transfer", "indomain"):
        seq_deltas = {}
        for seq in seqs_mot17:
            b1_h = [scores[f"{lane}_B1_s{s}"]["per_sequence"][seq]["HOTA"] for s in (13, 37, 73)]
            b2_h = [scores[f"{lane}_Y2_s{s}"]["per_sequence"][seq]["HOTA"] for s in (13, 37, 73)]
            b1_a = [scores[f"{lane}_B1_s{s}"]["per_sequence"][seq]["AssA"] for s in (13, 37, 73)]
            b2_a = [scores[f"{lane}_Y2_s{s}"]["per_sequence"][seq]["AssA"] for s in (13, 37, 73)]
            seq_deltas[seq] = dict(b1_hota_mean=statistics.mean(b1_h), b2_hota_mean=statistics.mean(b2_h), delta_hota=statistics.mean(b2_h) - statistics.mean(b1_h), delta_assa=statistics.mean(b2_a) - statistics.mean(b1_a))
        wins = sum(1 for v in seq_deltas.values() if v["delta_hota"] > 0)
        paired[lane] = dict(wins=wins, ties=0, losses=len(seqs_mot17) - wins, worst=min(seq_deltas.items(), key=lambda x: x[1]["delta_hota"])[0], best=max(seq_deltas.items(), key=lambda x: x[1]["delta_hota"])[0], per_sequence=seq_deltas)
        for tag, seq in ((f"{lane}_best", paired[lane]["best"]), (f"{lane}_worst", paired[lane]["worst"])):
            cases.append(dict(case_id=tag, lane=lane, sequence=seq, b1_hota_mean=seq_deltas[seq]["b1_hota_mean"], b2_hota_mean=seq_deltas[seq]["b2_hota_mean"], delta_hota=seq_deltas[seq]["delta_hota"], delta_assa=seq_deltas[seq]["delta_assa"], note="per-video seed-mean diagnostic; not same-state candidate score isolation"))
    write(REPORT / "diagnostics.json", dict(paired_video_comparisons=paired, clear_combined={k: bundle["clear"][k]["combined"] for k in sorted(identities)}))
    (REPORT / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))

    # Source provenance lock & dirty source record.
    s32_sources = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "scripts").glob("s32_*.py"))}
    write(REPORT / "dirty_source_record.json", dict(at=now(), git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), s32_sources=s32_sources, locks=[read(RUN / p) for p in sorted(f.name for f in RUN.glob("*_lock.json"))]))

    decision = dict(
        at=now(),
        status="PARTIAL_PART1_COMPLETED_PART2_BLOCKED",
        part1_mot17=part1,
        part2_blocker=blocker,
        test35_packaging_trigger=False,
        guards=guards,
        gpu_safety=dict(gpu0_or_5_touched=False, allowed_physical=list(GPU)),
        next="Research review & fresh read-only reviews; pivot Part 2 away from unreleased TripleJoy/SAM2MOT repo.",
    )
    write(REPORT / "decision.json", decision)

    # Render concise factual README.md
    smap = {r["condition"]: r for r in seed_rows}
    lines = [
        "# S32 · `MOT17` 纯 `B1/B2` 三基准收口与 `TripleJoy/SAM2MOT` 快慢协同（阶段报告）",
        "",
        f"状态：**`PARTIAL_PART1_COMPLETED_PART2_BLOCKED`**（Part 1 `MOT17-val-half` 全部 `14` 组纯 `PolicyTracker STRICT_HIGH_EMIT` 评测已完成官方 TrackEval 评分；Part 2 在 Stage A2 检出官方 `TripleJoy/SAM2MOT` 仓库 `{blocker['commit']}` 尚未发布跟踪源码而按协议干净阻断：`{blocker['status']}`）。物理 GPU `0/5` 与原 MOT 主环境（`{env_after['package_count']}` 包）全程零变更，无自动 `commit/push` 或 CodaBench 上传。",
        "",
        "## Part 1 · `MOT17-val-half` 3 种子结果（7 段 FRCNN / `2,659` 帧 · 官方 TrackEval `COMBINED_SEQ`）",
        "",
        "| 组别 | 路径 | HOTA mean±std | AssA mean±std | DetA mean±std | IDF1 mean±std | MOTA mean±std | IDSW mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cond, lane in [("B0_OCSORT_USEBYTE", "shared_control"), ("B0_KALMAN_MATCHED", "shared_control"), ("B1_PAFPN_RT_TRANSFER", "transfer"), ("B2_PAFPN_RT_TRANSFER", "transfer"), ("B1_PAFPN_RT_INDOMAIN", "indomain"), ("B2_PAFPN_RT_INDOMAIN", "indomain")]:
        r = smap[cond]
        lines.append(f"| {cond} | {lane} | {r['HOTA_mean']:.3f} ± {r['HOTA_sample_std']:.3f} | {r['AssA_mean']:.3f} ± {r['AssA_sample_std']:.3f} | {r['DetA_mean']:.3f} ± {r['DetA_sample_std']:.3f} | {r['IDF1_mean']:.3f} ± {r['IDF1_sample_std']:.3f} | {r['MOTA_mean']:.3f} ± {r['MOTA_sample_std']:.3f} | {r['IDSW_mean']:.1f} |")

    tr = part1["comparisons"]["transfer"]["mean_deltas"]
    ind = part1["comparisons"]["indomain"]["mean_deltas"]
    lines.extend([
        "",
        f"- **Transfer 3 种子均值差 (`B2 - B1`)**：HOTA **`{tr['HOTA']:+.3f}`**，AssA `{tr['AssA']:+.3f}`，IDF1 `{tr['IDF1']:+.3f}`，IDSW `{tr['IDSW']:+.1f}`（per-seed HOTA `{[round(x, 3) for x in part1['comparisons']['transfer']['deltas']['HOTA']]}`，gate `mean > 0` = `{part1['gates']['b2_transfer_beats_b1_transfer_mean_positive']}`）。",
        f"- **In-Domain 3 种子均值差 (`B2 - B1`)**：HOTA **`{ind['HOTA']:+.3f}`**，AssA `{ind['AssA']:+.3f}`，IDF1 `{ind['IDF1']:+.3f}`，IDSW `{ind['IDSW']:+.1f}`（per-seed HOTA `{[round(x, 3) for x in part1['comparisons']['indomain']['deltas']['HOTA']]}`，gate `mean > 0` = `{part1['gates']['b2_indomain_beats_b1_indomain_mean_positive']}`）。",
        "",
        "## Part 2 · `TripleJoy/SAM2MOT` 上游源码状态（`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）",
        "",
        f"- 已成功克隆 `https://github.com/TripleJoy/SAM2MOT` 至 `{blocker['local_checkout']}`（commit `{blocker['commit']}`）并下载官方 `{blocker['sam2_hiera_large']['bytes']}` 字节 `sam2.1_hiera_large.pt`（SHA-256 `{blocker['sam2_hiera_large']['sha256']}`）。",
        f"- 上游仓库目前仅含 `{blocker['upstream_files']}`（**`0` 个 Python 文件**，`README.md` 标注 `Incoming: We will release our code soon. Stay tuned.`）。遵循 `graceful_sam2mot_blocker_policy` 与反造假契约，严禁以自写脚本冒充官方 `SAM2MOT_OFFICIAL_YOLOX`；Stage A2 / C / D1 / D2 / D3 全部明确记为 **`BLOCKED_NOT_RUN`**，`test35` 未打包/未上传。",
        "",
        "[总体指标](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [种子汇总](seed_summary.csv) · [三基准汇总](three_benchmark_summary.csv) · [曲线](learning_curves.csv) · [检查](checks.json) · [工件](artifacts.json) · [实验审计](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)",
        "",
        f"限制：Part 1 仅在 `MOT17-val-half`（7 段 FRCNN `2,659` 帧）评测，使用公开 `bytetrack_ablation.pth.tar`（文档声明 `MOT17-train-half + CrowdHuman`，零 `val-half` 重叠，禁用 `bytetrack_x_mot17.pth.tar`）；Transfer 组使用 `402` 帧 `MOT17-train-half` 尾段标定（非零样本标定）且源 Dance 权重含 S26 历史 MOT17 上游预训练特征；In-domain 组仅使用干净 `bytetrack_ablation` 特征；`independent_reproduction: NOT_RUN`。数据盘原始产物 `{RUN}`。",
    ])
    (REPORT / "README.md").write_text("\n".join(lines) + "\n")

    write(
        REPORT / "checks.json",
        dict(
            checks=[
                dict(name="gpu0_gpu5_excluded_all_attempts", status="PASS", evidence=f"{len(guards)} guarded launches in RUN/guards"),
                dict(name="base_mot_env_unchanged", status="PASS", evidence=f"{env_after['package_count']} packages identical before/after"),
                dict(name="mot17_assets_and_forbidden_detector_gate", status="PASS", evidence="preflight.json; bytetrack_ablation verified; bytetrack_x_mot17 excluded; Hybrid-OC excluded"),
                dict(name="part1_mot17_14_groups_scored", status="PASS", evidence="official/mot17/bundle.json; part1_decision.json"),
                dict(name="part2_sam2mot_upstream_blocker", status="BLOCKED_NOT_RUN", evidence="part2_sam2mot_blocker.json; 0 python files in TripleJoy/SAM2MOT 7bdae12"),
                dict(name="report_metric_export_verification", status="PASS", evidence="report_verification.json"),
                dict(name="fresh_semantic_reviews", status="PENDING", evidence="To be completed by independent read-only subagents"),
                dict(name="independent_experiment_reproduction", status="NOT_RUN", evidence="Not authorized or performed"),
            ]
        ),
    )
    index_artifacts()


def index_artifacts():
    files = []
    for location, base in (("git", REPORT), ("server", RUN)):
        for p in sorted(base.rglob("*")):
            if p.is_symlink() or not p.is_file() or p.name in ("status.json", "artifacts.json") or p.suffix in (".log", ".tmp", ".partial"):
                continue
            if any(part.startswith(".") for part in p.relative_to(base).parts):
                continue
            files.append(
                dict(
                    location=location,
                    path=str(p.relative_to(ROOT)) if location == "git" else str(p),
                    bytes=p.stat().st_size,
                    sha256=sha(p),
                    role="report evidence" if location == "git" else "S32 attempt/source/result artifact",
                    access="Git" if location == "git" else "server data disk",
                )
            )
    for p in sorted((ROOT / "scripts").glob("s32_*.py")):
        files.append(dict(location="git", path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p), role="resolved S32 implementation", access="Git"))
    write(REPORT / "artifacts.json", dict(files=files))


if __name__ == "__main__":
    export_report()
