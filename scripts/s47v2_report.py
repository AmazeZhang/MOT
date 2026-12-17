"""S47 v2 full or interrupted Git handoff and score-table replay."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from s47r_common import (
    EXECUTION_ORDER, FLOAT_METRICS, INT_METRICS, METRICS_9, ROOT, SEED, VIEWS,
    factorial_effects_from_s0_s7, now, read_csv_dicts, read_json,
    select_winner_and_evaluate_gates, sha256_file, write_csv, write_json,
)
from s47r_export import verify_prediction_lock_before_gt
from s47v2_runtime import ID, PRIOR, PROTOCOL, PROTOCOL_SHA, REPORT, RUN, protocol

CONDITIONS = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]
STAGES = ("A0", "A1", "B", "C")
SCORE_ARTIFACT = "scores_all_34_compact"
COVERAGE_FIELDS = ["arm", "sequence", "expected_frames", "status", "source_attempt", "reason"]
METRIC_FIELDS = ["run_id", "condition", "seed", "scope_id", "sequence", "status", "num_frames", *METRICS_9,
                 "source_artifact_id", "source_locator", "missing_reason"]


def verify_b_lock(root: Path, lock: dict) -> dict:
    seqs = protocol()["data"]["frame_counts"]
    assert set(lock["prediction_sha256"]) == {f"{c}/{s}.txt" for c in CONDITIONS for s in seqs}
    assert set(lock["cache_sha256"]) == {f"{a}/{s}.npz" for a in EXECUTION_ORDER for s in seqs}
    assert set(lock["ledger_sha256"]) == {f"{a}/{s}_ledger.json.gz" for a in EXECUTION_ORDER for s in seqs}
    checked = verify_prediction_lock_before_gt(root, lock)
    assert (checked["predictions_verified"], checked["caches_verified"], checked["ledgers_verified"]) == (272, 88, 88)
    return checked


def score_views(scores: dict) -> tuple[dict, dict]:
    def checked(record):
        row = {m: int(record[m]) if m in INT_METRICS else float(record[m]) for m in METRICS_9}
        assert all(math.isfinite(v) and (m not in INT_METRICS or v == record[m]) for m, v in row.items())
        return row
    aggregate = {cond: checked(s["COMBINED_SEQ"]) for cond, s in scores.items() if "COMBINED_SEQ" in s}
    per_sequence = {cond: {seq: checked(s) for seq, s in item["per_sequence"].items()} for cond, item in scores.items()}
    return aggregate, per_sequence


def compute_effects(aggregate: dict, seq_scores: dict, seqs: list[str]) -> tuple[list, list]:
    effects, paired = [], []
    for view in VIEWS:
        for metric in METRICS_9:
            def compute(source):
                return factorial_effects_from_s0_s7({a: source[f"{a}_{view}"][metric] for a in EXECUTION_ORDER})
            official = compute(aggregate)
            by_seq = {seq: compute({c: seq_scores[c][seq] for c in seq_scores}) for seq in seqs}
            for contrast, value in official.items():
                diff = [by_seq[seq][contrast] for seq in seqs]
                signed = [-d if metric in INT_METRICS else d for d in diff]
                earlier = {"view": view, "metric": metric, "contrast": contrast}
                effects.append({**earlier, "official_combined_delta": value, "per_seq_median_delta": statistics.median(diff),
                                "per_seq_mean_delta": statistics.mean(diff), "wins": sum(d > 0 for d in signed),
                                "ties": sum(d == 0 for d in signed), "losses": sum(d < 0 for d in signed),
                                "worst_sequence": seqs[min(range(len(seqs)), key=signed.__getitem__)]})
                paired.extend({**earlier, "sequence": seq, "delta": by_seq[seq][contrast]} for seq in seqs)
    return effects, paired


def djson(path: Path, default=None):
    return read_json(path) if path.is_file() else default


def completion_table(run: Path, reason: str) -> list[dict]:
    seqs = protocol()["data"]["frame_counts"]
    manifest = []
    for arm in EXECUTION_ORDER:
        for seq, frames in seqs.items():
            log = run / f"stage_b/job_stats/{arm}__{seq}.json"
            row = djson(log)
            partial = (run / f"stage_b/inflight/{arm}__{seq}").is_dir()
            status = row["status"] if row else ("FAILED" if partial else "NOT_RUN")
            manifest.append(dict(arm=arm, sequence=seq, expected_frames=frames, status=status,
                                 source_attempt=str(log.relative_to(run)) if row else "",
                                 reason=(row.get("error", "") if row else reason) if status != "COMPLETED" else ""))
    return manifest


def collect_evidence(run: Path, evidence: Path) -> None:
    allowed_suffixes = (".json", ".csv", ".diff", ".txt", ".jsonl", ".gz")
    excluded = {"ordered_images_manifest.csv", "dev8_gt.json", "scores_all_34.json"}
    for stage in STAGES:
        folder = run / f"stage_{stage.lower()}"
        for file in sorted(folder.iterdir()) if folder.is_dir() else []:
            if file.is_file() and file.suffix in allowed_suffixes and file.name not in excluded:
                dest_name = "runtime_lock.json" if file.name == "stage_a0_lock.json" else file.name
                shutil.copyfile(file, evidence / dest_name)
    retry = run / "stage_a1/r1"
    if retry.is_dir():
        for file in sorted(retry.iterdir()):
            if file.is_file() and file.suffix in allowed_suffixes:
                shutil.copyfile(file, evidence / f"a1_r1_{file.name}")
        repair = run / "repair_001"
        for name in ("repair_lock.json", "serialization.patch", "fixture_result.json"):
            if (repair / name).is_file():
                shutil.copyfile(repair / name, evidence / name)
    for name in ("execution_start.json", "outcome.json", "execution_resources.json"):
        src = run / name
        if src.is_file():
            shutil.copyfile(src, evidence / name)


def artifact_inventory(report: Path, external: list[dict]) -> None:
    files = []
    for path in sorted(report.rglob("*")):
        if path.is_file() and path != report / "artifacts.json":
            rel = str(path.relative_to(report))
            artifact = SCORE_ARTIFACT if path.name == "scores_all_34_compact.json" else rel.replace("/", "_")
            files.append(dict(artifact_id=artifact, location="git", path=rel, bytes=path.stat().st_size, sha256=sha256_file(path)))
    write_json(report / "artifacts.json", {"schema_version": "mot-report-v1", "files": files, "server_only": external})


def write_readme(report: Path, manifest: dict, coverage: dict, scores: dict, seq_scores: dict, reason: str) -> None:
    winner = manifest["winner_arm"]
    rows = ["# S47 v2 在线身份管理闭环消融", "",
            f"**{manifest['status']} · {manifest['decision']}**。执行止于 `{manifest['final_stage']}`。", "",
            f"正式闭环完成 **{coverage['completed']}/88**，TrackEval 覆盖总体 **{coverage['aggregate']}/34**、逐视频 **{coverage['per_sequence']}/272**。",
            f"阶段状态与直接原因见 [执行记录](evidence/outcome.json)。{reason}", "",
            "冻结的单种子 73 实验使用重复开发的 `motion_dev8`。YOLOX-X 微调包含这八段，SAM 2.1 预训练是否重叠未知。主指标为官方 `COMBINED_SEQ` MIX HOTA 点数，闭环推理隔离 GT。", ""]
    if winner:
        rows.extend([f"唯一 MIX 获胜臂为 **{winner}**，通过 **{manifest['gates_passed_count']}/18** 项门。每项差值按全精度判断。 [判门表](evidence/gates.csv)", "",
                     "| 条件 | HOTA | ΔHOTA 对同视图 S0 或 MK3 对 S0_MIX | AssA | DetA | IDF1 | IDSW | FP | FN |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for cond in CONDITIONS:
            vals = scores[cond]
            baseline = scores["S0_MIX" if cond == "REF_MK3" else "S0_" + cond.rsplit("_", 1)[1]]
            rows.append(f"| {cond} | {vals['HOTA']:.5f} | {vals['HOTA'] - baseline['HOTA']:+.5f} | {vals['AssA']:.5f} | {vals['DetA']:.5f} | {vals['IDF1']:.5f} | {vals['IDSW']} | {vals['FP']} | {vals['FN']} |")
        rows.extend(["", "| W_MIX 对照 | 逐段胜/平/负 | HOTA 差中位数 | 最差两段 |", "|---|---:|---:|---|"])
        for comparator in protocol()["evaluation"]["comparators"]:
            deltas = {seq: v["HOTA"] - seq_scores[comparator][seq]["HOTA"] for seq, v in seq_scores[f"{winner}_MIX"].items()}
            ranks = sorted(deltas, key=deltas.get)
            w, t, l = (sum(test(v) for v in deltas.values()) for test in (lambda x: x > 0, lambda x: x == 0, lambda x: x < 0))
            rows.append(f"| {comparator} | {w}/{t}/{l} | {statistics.median(deltas.values()):+.5f} | " + ", ".join(f"{seq} {deltas[seq]:+.5f}" for seq in ranks[:2]) + " |")
        rows.extend(["", "[总体指标](aggregate_metrics.csv) · [逐视频指标](per_sequence_metrics.csv) · [闭环效应](evidence/effects.csv) · [共同检测诊断](evidence/common_detection.csv) · [错误画像](evidence/residual_counts.csv)"])
    rows.extend(["", "[冻结协议](../../../manifests/protocols/s47_online_lifecycle_v2_20261217.yaml) · [覆盖状态](evidence/actual_rollout_coverage.csv) · [资源实耗](evidence/resources.csv) · [验收检查](checks.json) · [文件哈希](artifacts.json)", ""])
    (report / "README.md").write_text("\n".join(rows), encoding="utf-8")


def export(run=RUN, report=REPORT, *, synthetic_scores=None, synthetic_stopped=False) -> dict:
    synthetic = synthetic_scores is not None or synthetic_stopped
    report.mkdir(parents=True, exist_ok=True)
    evidence = report / "evidence"
    evidence.mkdir(exist_ok=True)
    summaries = {s: djson(run / f"stage_{s.lower()}/stage_{s.lower()}_summary.json") for s in STAGES}
    retried = djson(run / "stage_a1/r1/stage_a1_summary.json")
    if retried is not None:
        summaries["A1"] = retried
    outcome = djson(run / "outcome.json", {})
    stage = outcome.get("stage", "C" if synthetic_scores else "A0")
    reason = outcome.get("reason", "")
    source = run / "stage_c/scores_all_34.json"
    raw = {"scores": synthetic_scores} if synthetic_scores is not None else djson(source, {})
    scores = raw.get("scores", {})
    agg, seq = score_views(scores)
    dev8 = protocol()["data"]["frame_counts"]
    conditions_complete = set(agg) == set(CONDITIONS) and all(set(seq[c]) == set(dev8) for c in CONDITIONS)
    admissible = bool(conditions_complete and (synthetic or outcome.get("complete")))
    if not synthetic:
        collect_evidence(run, evidence)
    if scores:
        write_json(evidence / "scores_all_34_compact.json", raw)
    resource = djson(run / "execution_resources.json", {})
    attempts = [read_json(p) for p in sorted((run / "attempts").glob("*/attempt.json"))]
    if summaries["C"]:
        attempts.extend(summaries["C"].get("attempts", []))
    write_json(evidence / "attempts.json", attempts)
    resource_rows = [{"stage": key, **val} for key, val in resource.get("stages", {}).items()]
    columns = ["stage", "wall_seconds", "gpu_seconds", "disk_gib", "peak_process_mib", "peak_host_rss_gib"]
    write_csv(evidence / "resources.csv", columns, resource_rows)
    coverage_rows = completion_table(run, reason or "Stage B 未执行")
    write_csv(evidence / "actual_rollout_coverage.csv", COVERAGE_FIELDS, coverage_rows)
    agg_rows, seq_rows = [], []
    for cond in CONDITIONS:
        for name, count in [("COMBINED_SEQ", sum(dev8.values())), *dev8.items()]:
            value = agg.get(cond) if name == "COMBINED_SEQ" else seq.get(cond, {}).get(name)
            loc = f"scores.{cond}.COMBINED_SEQ" if name == "COMBINED_SEQ" else f"scores.{cond}.per_sequence.{name}"
            row_status = "COMPLETED" if value is not None else ("FAILED" if outcome.get("gt_read") else "NOT_RUN")
            row = dict(run_id=ID, condition=cond, seed=SEED, scope_id="motion_dev8", sequence=name,
                       status=row_status, num_frames=count, source_artifact_id=SCORE_ARTIFACT if value else "",
                       source_locator=loc if value else "", missing_reason="" if value else reason or "NO_OFFICIAL_SCORE")
            row.update(value or {m: "" for m in METRICS_9})
            (agg_rows if name == "COMBINED_SEQ" else seq_rows).append(row)
    write_csv(report / "aggregate_metrics.csv", METRIC_FIELDS, agg_rows)
    write_csv(report / "per_sequence_metrics.csv", METRIC_FIELDS, seq_rows)
    winner = n_gates = None
    decision = "INCONCLUSIVE"
    if admissible:
        winner, gates, passed = select_winner_and_evaluate_gates(agg, seq, list(dev8))
        decision = "ELIGIBLE_FOR_SEPARATE_CONFIRMATION" if passed else "STOP_LIFECYCLE_V1"
        n_gates = sum(row["passed"] for row in gates)
        effects, paired = compute_effects(agg, seq, list(dev8))
        write_csv(evidence / "gates.csv", list(gates[0]), gates)
        write_csv(evidence / "effects.csv", list(effects[0]), effects)
        write_csv(evidence / "effect_paired_videos.csv", list(paired[0]), paired)
        if not synthetic:
            assert decision == summaries["C"]["decision"] and winner == summaries["C"]["winner_arm"]
    coverage = dict(planned_rollouts=88, completed=sum(r["status"] == "COMPLETED" for r in coverage_rows),
                    failed=sum(r["status"] == "FAILED" for r in coverage_rows),
                    aggregate=len(agg), per_sequence=sum(map(len, seq.values())))
    omissions = [{"file_or_field": "learning_curves.csv and checkpoint selection", "reason": "Frozen zero-training experiment"}]
    if not admissible:
        omissions.append({"file_or_field": "winner, scientific gates, effect and mechanism claims", "reason": reason or "Incomplete evidence"})
    status = ("COMPLETED" if admissible else ("PARTIAL" if scores or coverage["completed"] else "FAILED"))
    lock = djson(run / "stage_a0/stage_a0_lock.json", {})
    manifest = dict(schema_version="mot-report-v1", run_id=ID, parent_run_id=PRIOR.name,
                    status=status, final_stage=stage, decision=decision, generated_at=now(), synthetic=synthetic,
                    winner_arm=winner, gates_passed_count=n_gates, coverage=coverage, scope="motion_dev8",
                    scope_sequences=dev8, seed=SEED, eval_attempt_id="stage_c_trackeval_34" if scores else None,
                    code_commit=lock.get("mot_git", {}).get("head"), command_lock="evidence/runtime_lock.json" if lock else None,
                    protocol={"path": str(PROTOCOL.relative_to(ROOT)), "sha256": PROTOCOL_SHA,
                              "frozen_at": protocol()["design_frozen_at"], "deviations": outcome.get("deviations", [])},
                    resources=resource, attempts=attempts, omissions=omissions, gt_read=bool(outcome.get("gt_read")))
    write_json(report / "run_manifest.json", manifest)
    write_json(report / "report.json", {"run_manifest": "run_manifest.json", **manifest})
    write_json(report / "omissions.json", omissions)
    write_json(report / "checks.json", {"stages": summaries, "coverage": coverage, "gt_read": manifest["gt_read"],
               "score_export": "verified on replay" if scores else "NOT_RUN_NO_SCORES",
               "independent_experiment_reproduction": "NOT_RUN", "reason": reason})
    write_json(report / "findings.json", {"decision": decision, "winner_arm": winner, "gates_passed_count": n_gates, "limitations": omissions})
    write_json(report / "diagnostics.json", {"coverage": coverage, "summaries": summaries, "reason": reason})
    if (evidence / "pair_cases.jsonl").is_file():
        shutil.copyfile(evidence / "pair_cases.jsonl", report / "cases.jsonl")
    write_readme(report, manifest, coverage, agg, seq, reason)
    if not synthetic:
        proof = ["# 实验执行核验", "", f"执行状态 `{status}`，实验裁决 `{decision}`。", "",
                 "冻结输入、兼容性和阶段通过状态见 [checks](checks.json) 与 [运行锁](evidence/runtime_lock.json)。",
                 "从 Git 指标表复核源值、覆盖、选组、效应和文件哈希。独立整轮复现未执行。"]
        (report / "EXPERIMENT_AUDIT.md").write_text("\n".join(proof) + "\n", encoding="utf-8")
        claims = ["# 证据支持的主张", "", f"冻结规则裁决 `{decision}`。", "",
                  "本轮的范围为固定检测与 SAM 2.1、重复使用 `motion_dev8`、种子 73 的闭环开发消融。",
                  "官方分数与共同检测及 CLEAR 事件诊断分别报告。共同检测连续性可能受错误合并影响。"]
        if not admissible:
            claims.append("工程证据不足，三个干预的科学表现仍待检验。")
        (report / "CLAIMS_FROM_RESULTS.md").write_text("\n".join(claims) + "\n", encoding="utf-8")
    external = []
    if not synthetic:
        for p in (source, run / "stage_a0/ordered_images_manifest.csv", run / "stage_b/prediction_lock.json"):
            if p.is_file():
                external.append({"path": str(p), "location": "server_only", "sha256": sha256_file(p), "bytes": p.stat().st_size})
    artifact_inventory(report, external)
    return manifest


def replay(report=REPORT) -> dict:
    manifest = read_json(report / "run_manifest.json")
    items = read_json(report / "artifacts.json")["files"]
    assert {row["path"] for row in items} == {str(p.relative_to(report)) for p in report.rglob("*") if p.is_file() and p != report / "artifacts.json"}
    for row in items:
        p = report / row["path"]
        assert p.stat().st_size == row["bytes"] and sha256_file(p) == row["sha256"], row["path"]
    ev = report / "evidence"
    scores = djson(ev / "scores_all_34_compact.json", {}).get("scores", {})
    agg, seq = score_views(scores)
    dev8 = protocol()["data"]["frame_counts"]
    agg_table = read_csv_dicts(report / "aggregate_metrics.csv")
    seq_table = read_csv_dicts(report / "per_sequence_metrics.csv")
    assert len(agg_table) == 34 and len(seq_table) == 272
    assert {(row["condition"], row["sequence"]) for row in agg_table + seq_table} == {(c, s) for c in CONDITIONS for s in ["COMBINED_SEQ", *dev8]}
    for row in agg_table + seq_table:
        c, s = row["condition"], row["sequence"]
        assert row["seed"] == "73" and row["scope_id"] == "motion_dev8"
        assert int(row["num_frames"]) == (sum(dev8.values()) if s == "COMBINED_SEQ" else dev8[s])
        expected = agg.get(c) if s == "COMBINED_SEQ" else seq.get(c, {}).get(s)
        if expected is None:
            assert row["status"] != "COMPLETED" and row["missing_reason"] and all(row[m] == "" for m in METRICS_9)
        else:
            assert row["status"] == "COMPLETED" and row["source_artifact_id"] == SCORE_ARTIFACT
            want = f"scores.{c}.COMBINED_SEQ" if s == "COMBINED_SEQ" else f"scores.{c}.per_sequence.{s}"
            assert row["source_locator"] == want
            assert all((int(row[m]) if m in INT_METRICS else float(row[m])) == v for m, v in expected.items())
    result = dict(decision=manifest["decision"], winner_arm=None, gates_passed_count=None, artifacts_verified=len(items),
                  aggregate_rows=len(agg_table), per_sequence_rows=len(seq_table))
    if manifest["status"] != "COMPLETED":
        assert manifest["decision"] == "INCONCLUSIVE" and manifest["winner_arm"] is None
        return result
    # Independently reselect against the protocol rather than using the exporter winner.
    ordered = protocol()["execution"]["decision_tiebreak"]
    def score_key(arm):
        row = agg[f"{arm}_MIX"]
        return (-row["HOTA"], -row["AssA"], -row["IDF1"], row["IDSW"], ordered.index(arm))
    winner = min(ordered, key=score_key)
    assert winner == manifest["winner_arm"]
    name = f"{winner}_MIX"
    eval_spec = protocol()["evaluation"]
    expected = {}
    for c in eval_spec["comparators"]:
        for m in ("HOTA", "AssA", "IDF1", "DetA", "IDSW"):
            value = agg[name][m] - agg[c][m]
            cap = eval_spec["gate_all_against_each"][m + ("_max_delta" if m == "IDSW" else "_min_delta")]
            expected[c, value, cap] = value <= cap if m == "IDSW" else value >= cap
        wins = sum(seq[name][v]["HOTA"] > seq[c][v]["HOTA"] for v in dev8)
        cap = eval_spec["gate_all_against_each"]["strictly_better_HOTA_videos_min"]
        expected[c, wins, cap] = wins >= cap
    gates = read_csv_dicts(ev / "gates.csv")
    assert len(gates) == 18 and len({(g["comparator"], g["gate"]) for g in gates}) == 18
    for g in gates:
        threshold = float(g["threshold"].removeprefix(">=").removeprefix("<=").strip())
        assert g["winner"] == winner and expected[g["comparator"], float(g["value"]), threshold] == (g["passed"] == "True")
    n_gates = sum(g["passed"] == "True" for g in gates)
    assert n_gates == manifest["gates_passed_count"]
    assert manifest["decision"] == ("ELIGIBLE_FOR_SEPARATE_CONFIRMATION" if n_gates == 18 else "STOP_LIFECYCLE_V1")
    effects, pairs = compute_effects(agg, seq, list(dev8))
    for filename, calculated in (("effects.csv", effects), ("effect_paired_videos.csv", pairs)):
        actual = read_csv_dicts(ev / filename)
        assert len(actual) == len(calculated) and [{k: str(v) for k, v in r.items()} for r in calculated] == actual
    if not manifest["synthetic"]:
        rows = read_csv_dicts(ev / "actual_rollout_coverage.csv")
        assert len(rows) == 88 and all(r["status"] == "COMPLETED" for r in rows)
        parity = read_csv_dicts(ev / "anchor_parity.csv")
        assert len(parity) == 36 and all(r["passed"] == "True" for r in parity)
        import csv
        from collections import Counter
        with gzip.open(ev / "idsw_flags.csv.gz", "rt") as handle:
            counts = Counter((row["arm"], row["sequence"]) for row in csv.DictReader(handle))
        for arm in set(("S0", "S7", winner)):
            assert all(counts[arm, s] == seq[f"{arm}_MIX"][s]["IDSW"] for s in dev8)
        cases = [json.loads(line) for line in (report / "cases.jsonl").read_text().splitlines()]
        result["case_records_verified"] = len(cases)
    return {**result, "winner_arm": winner, "gates_passed_count": n_gates, "effects_recomputed": len(effects)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    print(json.dumps(replay(args.report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
