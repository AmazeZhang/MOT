#!/usr/bin/env python3
"""Offline scoring and Stage D/E handoff for the frozen S17 comparison."""

import argparse
import csv
import json
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np

from run_s16_stage_a import DATA_ROOT, MOTIP_ROOT, json_dump, now, sha256_file
from run_s17 import PROTOCOL, ROOT, RUN_ROOT, SPEC, TRAIN, WORLD, read
from s17_pipeline import CONDITIONS, EVAL, completed_guard


REPORT = ROOT / SPEC["report_directory"]
DET = ("DetA", "DetRe", "DetPr", "LocA")
COUNTS = ("HOTA_TP", "HOTA_FP", "HOTA_FN")
METRIC_FIELDS = (*DET, "TP", "FP", "FN", "ms_per_frame", "trainable_params")


def csv_write(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frame_metrics(metric, similarity):
    # These IDs are local box indices. Matching receives no across-frame identity.
    gt, det = similarity.shape
    result = metric.eval_sequence({
        "num_gt_ids": gt, "num_tracker_ids": det, "num_gt_dets": gt, "num_tracker_dets": det,
        "gt_ids": [np.arange(gt)], "tracker_ids": [np.arange(det)], "similarity_scores": [similarity],
    })
    tp, fp, fn = (result[key] for key in COUNTS)
    if not np.all(tp+fn == gt) or not np.all(tp+fp == det):
        raise RuntimeError("TrackEval frame counts do not reconcile")
    return result


def extract(metric, scored, frames, seconds, params):
    index = np.flatnonzero(np.isclose(metric.array_labels, 0.5)).item()
    values = {key: float(np.asarray(scored[key], dtype=np.float64).mean() * 100) for key in DET}
    tp, fp, fn = (np.asarray(scored[key], dtype=np.float64) for key in COUNTS)
    for key, total in (("DetA", tp+fp+fn), ("DetRe", tp+fn), ("DetPr", tp+fp)):
        if abs(float((tp/np.maximum(1, total)).mean()*100)-values[key]) > 5e-6:
            raise RuntimeError(f"count-derived {key} disagrees with TrackEval")
    values.update(TP=int(tp[index]), FP=int(fp[index]), FN=int(fn[index]),
                  ms_per_frame=seconds/frames*1000, trainable_params=params)
    return values


def score(source, eval_lock, summaries):
    sys.path.insert(0, str(MOTIP_ROOT / "TrackEval"))
    import trackeval

    names = source["inventories"]["motion_dev"]["sequences"]
    frame_counts = {s: summaries[0]["sequences"][s]["frames"] for s in names}
    crowd = set(SPEC["evaluation_and_gates"]["stratum_breakdown_required"]["crowd_three_seqs"])
    for condition, expected, summary in zip(CONDITIONS, (source["coco"]["sha256"], eval_lock["training_checkpoint_sha256"]), summaries):
        if (summary["condition"] != condition or summary["checkpoint_sha256"] != expected
                or summary["gt_read_by_inference"] or summary["frames"] != SPEC["data"]["eval_frames"]
                or {s: v["frames"] for s, v in summary["sequences"].items()} != frame_counts):
            raise RuntimeError("checkpoint, GT boundary, or frame coverage mismatch")
        for row in summary["sequences"].values():
            path = Path(row["artifact_path"])
            with path.open() as handle:
                count = sum(1 for _ in handle)
            if sha256_file(path) != row["sha256"] or count != row["detections_before_trackeval_preprocess"]:
                raise RuntimeError(f"changed detection source: {path}")
    dataset = trackeval.datasets.MotChallenge2DBox(dict(
        GT_FOLDER=str(DATA_ROOT/"DanceTrack"/"dev8"), TRACKERS_FOLDER=str(RUN_ROOT/"attempts"),
        TRACKERS_TO_EVAL=list(EVAL), TRACKER_SUB_FOLDER="detections", BENCHMARK="MOT17",
        SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True, SEQ_INFO=frame_counts, DO_PREPROC=True, PRINT_CONFIG=False,
    ))
    metric = trackeval.metrics.HOTA()
    results = {}
    for condition, run_id, summary in zip(CONDITIONS, EVAL, summaries):
        per_sequence = {}
        for seq in names:
            raw = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(run_id, seq), "pedestrian")
            similarities = raw["similarity_scores"]
            if len(similarities) != frame_counts[seq]:
                raise RuntimeError(f"missing TrackEval frames: {seq}")
            per_sequence[seq] = metric.combine_sequences({i: frame_metrics(metric,s) for i,s in enumerate(similarities)})
        subsets = {"COMBINED_SEQ": names, "crowd_three": sorted(crowd), "other_five": sorted(set(names)-crowd)}
        combined = {}
        for key, seqs in ({seq: [seq] for seq in names} | subsets).items():
            raw = per_sequence[key] if key in per_sequence else metric.combine_sequences({s: per_sequence[s] for s in seqs})
            frames = sum(frame_counts[s] for s in seqs)
            seconds = sum(summary["sequences"][s]["synchronized_detector_forward_seconds"] for s in seqs)
            combined[key] = {
                "frames": frames, "sequences": seqs, "forward_seconds": seconds,
                "metrics": extract(metric, raw, frames, seconds, summary["trainable_params"]),
                "trackeval_arrays": {name: raw[name].tolist() for name in (*DET, *COUNTS)},
            }
        results[condition] = combined
    metric_path = RUN_ROOT/"dev8_detection_metrics.json"
    payload = {"scope": "motion_dev8", "iou_alphas": metric.array_labels.tolist(), "conditions": results}
    if metric_path.exists():
        if read(metric_path) != payload:
            raise RuntimeError("recomputed metrics differ from the preserved source export")
    else:
        temporary = metric_path.with_suffix(".partial")
        json_dump(temporary, payload)
        temporary.replace(metric_path)
    return results


def curves(report, lock, train):
    samples = {}
    interval = lock["steps_per_epoch"]
    final = lock["expected_optimizer_steps"]
    epochs = {row["epoch"]: row for row in train["summary"]["epochs"]}
    for artifact in train["verified_rank_records"]:
        path = Path(artifact["path"])
        if sha256_file(path) != artifact["sha256"]:
            raise RuntimeError(f"changed rank log: {path}")
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                step = row["step"]
                if step == 1 or step % interval == 0 or step % 100 == 0:
                    samples.setdefault(step, []).append(row)
    out = []
    for step, rows in sorted(samples.items()):
        epoch = rows[0]["epoch"]
        if len(rows) != WORLD:
            raise RuntimeError(f"missing curves for step {step}")
        for metric, unit in (("loss","native detection loss"),("detr_grad_norm","L2"),("lr","rate")):
            out.append(dict(
                run_id=TRAIN, seed=13, epoch=epoch, step=step, split="motion_train", metric=metric,
                value=statistics.fmean(row[metric] for row in rows), unit=unit,
                seen_samples=step*WORLD*lock["resolved_training_config"]["BATCH_SIZE"],
                elapsed_seconds=max(row["seconds"] for row in rows),
                checkpoint_id=Path(epochs[epoch]["checkpoint"]).name
                if step % interval == 0 and "checkpoint" in epochs[epoch] else "",
                selected_for_dev8=step==final,
            ))
    csv_write(report/"learning_curves.csv",out)
    return len(out)


def export_metrics(report, results, names):
    for filename, seqs in (("aggregate_metrics.csv", ["COMBINED_SEQ"]), ("per_sequence_metrics.csv", names)):
        rows = []
        for run_id, condition in zip(EVAL, CONDITIONS):
            for sequence in seqs:
                item = results[condition][sequence]
                rows.append(dict(
                    run_id=run_id, condition=condition, seed=13 if condition==CONDITIONS[1] else "NA",
                    scope_id="motion_dev8", sequence=sequence, status="COMPLETED", num_frames=item["frames"],
                    **item["metrics"], COCO_AP="", COCO_AP50="", source_artifact_id="detector_metrics",
                    source_locator=f"{condition}/{sequence}",
                    missing_reason="Pinned MOTIP evaluation path does not expose COCO AP/AP50",
                ))
        csv_write(report/filename, rows)
        with (report/filename).open() as handle:
            restored = list(csv.DictReader(handle))
        if len(restored) != len(rows):
            raise RuntimeError("incomplete metric export")
        for row in restored:
            expected = results[row["condition"]][row["sequence"]]["metrics"]
            if any(float(row[k]) != expected[k] for k in METRIC_FIELDS):
                raise RuntimeError("full-precision source and exported metrics disagree")


def artifact_index(report, external):
    rows = []
    for name, path in external.items():
        rows.append(dict(artifact_id=name, location="server", path=str(path), role="Source and run evidence",
                         bytes=path.stat().st_size, sha256=sha256_file(path)))
    for path in sorted(report.iterdir()):
        rows.append(dict(artifact_id=path.stem, location="git", path=path.name, role="Report evidence",
                         bytes=path.stat().st_size, sha256=sha256_file(path)))
    json_dump(report/"artifacts.json", {"files": rows})
    for row in rows:
        path = report/row["path"] if row["location"]=="git" else Path(row["path"])
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"failed artifact verification: {path}")


def export_completed(report):
    source = read(RUN_ROOT/"source_audit.json")
    lock = read(RUN_ROOT/"runtime_lock.json")
    train = read(RUN_ROOT/"stage_b_verification.json")
    lease = read(RUN_ROOT/"evaluation_lock.json")
    ledger = read(RUN_ROOT/"resource_ledger.json")
    guards = [completed_guard(run_id) for run_id in EVAL]
    summaries = [read(RUN_ROOT/"attempts"/run_id/"summary.json") for run_id in EVAL]
    results = score(source, lease, summaries)
    names = source["inventories"]["motion_dev"]["sequences"]
    n_curves = curves(report, lock, train)
    export_metrics(report, results, names)
    base, clean = (results[c]["COMBINED_SEQ"]["metrics"] for c in CONDITIONS)
    diff = clean["DetA"] - base["DetA"]
    deltas = {s: results[CONDITIONS[1]][s]["metrics"]["DetA"]-results[CONDITIONS[0]][s]["metrics"]["DetA"] for s in names}
    wins = sum(value > 0 for value in deltas.values())
    rules = SPEC["evaluation_and_gates"]["foundation_ready_gate_for_s18"]
    gates = dict(
        delta_deta=diff>=rules["delta_deta_over_coco_init_min"],
        absolute_deta=clean["DetA"]>=rules["deta_at_upstream_det_thresh_min"],
        wins=wins>=rules["per_sequence_deta_wins_min"],
        zero_overlap=not (source["train_dev_sequence_name_overlap"] or source["train_dev_resolved_path_overlap"]),
    )
    decision = "FOUNDATION_READY_FOR_RESEARCH_DESIGN" if all(gates.values()) else "FOUNDATION_GATE_NOT_MET"
    json_dump(report/"diagnostics.json", {
        "gate": gates, "delta_deta": diff, "wins": wins, "per_sequence_delta_deta": deltas,
        "strata": {c:{k:results[c][k] for k in ("crowd_three","other_five")} for c in CONDITIONS},
        "units": "DetA DetRe DetPr LocA are mean over the 19 native alphas in 0–100 points. TP FP FN at IoU 0.50.",
        "gt_role": "TrackEval MOT pedestrian preprocessing and offline one-frame matching after inference",
    })
    json_dump(report/"run_manifest.json", {
        "status":"COMPLETED", "stop_stage":"E", "decision":decision, "at":now(), "source":source, "runtime_lock":lock,
        "training":train, "eval_lock":lease, "eval_summaries":summaries, "eval_guards":guards, "ledger":ledger,
        "omissions":{"AP/AP50":"No COCO evaluator in pinned MOTIP path", "cases.jsonl":"No identity mechanism claims",
                     "intermediate_dev8":"Only the final checkpoint is eligible"},
    })
    json_dump(report/"checks.json", {
        "status":"PASS", "coverage":{"aggregate_rows":2,"per_sequence_rows":16,"frames_per_eval":7565,
                                     "learning_curve_rows":n_curves},
        "rank_records":WORLD*lock["expected_optimizer_steps"], "csv_vs_source":"EXACT",
        "trackeval_count_formulas":"PASS", "gpu_preflight_postflight":"PASS", "inference_gt":"DISABLED",
        "independent_reproduction":"NOT_RUN",
    })
    summary = f"DetA {base['DetA']:.3f} → {clean['DetA']:.3f}（{diff:+.3f} 个百分点），逐视频胜出 {wins}/8。"
    worst = min(deltas, key=deltas.get)
    table = ["| 条件 | DetA | DetRe | DetPr | LocA | TP | FP | FN | ms/帧 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, row in zip(CONDITIONS,(base,clean)):
        cols = [c, *(f"{row[k]:.3f}" for k in DET), *(f"{row[k]:,}" for k in ("TP","FP","FN")), f"{row['ms_per_frame']:.3f}"]
        table.append("| " + " | ".join(cols) + " |")
    (report/"README.md").write_text(
        "# S17 train32 检测底座\n\n" + f"已完成 Stage A–E，判定 {decision}。{summary}\n\n"
        + "\n".join(table) + "\n\n"
        + f"两条件各完成 dev8 的 8 段、7,565 帧。逐视频 DetA 差值中位数 {statistics.median(deltas.values()):+.3f}，"
        + f"最小差值为 {worst}（{deltas[worst]:+.3f}）。"
        + "使用相同输入尺寸和上游分数阈值 0.30。TrackEval 在每帧独立匹配检测框，"
        + "从 19 个 IoU 阈值的合并统计量计算检测指标，TP/FP/FN 使用 IoU 0.50。"
        + "延迟是物理 GPU1 上的同步前向时间。历史 S16 DetA 63.938 来自闭环跟踪，列作背景参照。"
        + "固定上游评估路径无 COCO AP/AP50。"
        + "[总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [分层](diagnostics.json)\n\n"
        + f"在物理 GPU 1、2、3、4、6、7 上锁定并完成 {lock['selected']['epochs']} 个 epoch、"
        + f"{lock['expected_optimizer_steps']:,} 个优化步、{lock['expected_global_frame_exposures']:,} 帧次曝光（含 DDP 补齐）。"
        + f"Stage A–C 记账 {ledger['gpu_hours']:.3f} GPUh。首次短测因 DDP 端口退出，未产生优化步。"
        + "末轮权重 CPU 重载逐项相等。接手人从固定门槛、单 seed 和反复使用的 dev8 的证据边界出发审定后续任务。"
        + "[配置与谱系](run_manifest.json) · [曲线](learning_curves.csv) · [自检](checks.json)\n")
    (report/"EXPERIMENT_AUDIT.md").write_text(
        "# S17 确定性完整性自检\n\n"
        "自动检查核对了初始化哈希、数据划分和实际目录、逐 rank 有限性、GPU 映射、唯一末轮 checkpoint、"
        "评测入口关闭标注以及源统计与导出的一致性。GT 仅用于两个 GPU 评测产出之后的匹配。"
        "这是服务器自检，新会话语义复核与独立复现待另附。"
        "[检查记录](checks.json) · [源与谱系](run_manifest.json)\n")
    (report/"CLAIMS_FROM_RESULTS.md").write_text(
        "# S17 主张范围\n\n" + summary + f"底座门判定为 {decision}。"
        "数值对应两组检测器在固定输入策略、单 seed 和开发集上的比较。"
        "后续关联、跨种子与完整基准证据仍待另立任务。"
        "[完整精度](aggregate_metrics.csv) · [底座门](diagnostics.json)\n")
    external = {name: RUN_ROOT/f"{name}.json" for name in (
        "runtime_lock","source_audit","evaluation_lock","stage_b_verification","resource_ledger")}
    external.update(detector_metrics=RUN_ROOT/"dev8_detection_metrics.json",final_checkpoint=Path(lease["training_checkpoint"]))
    for attempt in (lock["retained_failed_smoke"],lock["smoke"]["guard"],lock["probe"]["guard"],train["guard"],*guards):
        id_ = attempt["run_id"]
        external[id_] = RUN_ROOT/"guarded_attempts"/id_/"result.json"
        for phase in ("before","after"):
            external[f"{id_}_{phase}"] = RUN_ROOT/"preflights"/f"{id_}.{phase}.json"
    for result in summaries:
        for seq, row in result["sequences"].items():
            external[f"{result['run_id']}_{seq}"] = Path(row["artifact_path"])
    return decision, summary, external


def handoff(decision, summary, stage_a_only):
    rel = SPEC["report_directory"]
    latest = ROOT/"docs/a2a/LATEST.md"
    text = latest.read_text()
    start = text.index("## 当前任务 · S17")
    end = text.index("\n---\n",start)
    status = "阶段 A 停止" if stage_a_only else "Stage E 已完成"
    latest.write_text(text[:start]+f"## 当前交接 · S17 检测底座（{status}）\n\n"
                      f"{now()}。{decision}。{summary} [权威报告](../../{rel}/README.md)\n\n"
                      "下一步由研究端审阅结果与证据边界，再决定后续任务。\n"+text[end:])
    with (ROOT/"reports/README.md").open("a") as handle:
        handle.write(f"\n- S17 检测底座 {decision}。{summary} [报告]({rel.removeprefix('reports/')}/README.md)\n")
    with (ROOT/"docs/progress_log.md").open("a") as handle:
        handle.write(f"\n## {now()} · S17 执行回传\n\n{summary} 判定 {decision}。下一步由研究端审阅。"
                     f"[权威报告](../{rel}/README.md)\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-a-only", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("offline scoring must hide CUDA")
    if REPORT.exists():
        raise FileExistsError(REPORT)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".s17_export_",dir=REPORT.parent) as stage:
        bundle = Path(stage)/"bundle"
        bundle.mkdir()
        shutil.copyfile(PROTOCOL,bundle/"protocol_snapshot.yaml")
        if args.stage_a_only:
            path = RUN_ROOT/"runtime_lock.json"
            lock = read(path)
            decision = lock["status"]
            summary = "预算阶梯未找到满足 16h / 96 GPUh 的配方，保留短测与测速记录。"
            (bundle/"README.md").write_text("# S17 Stage A\n\n"+summary+" [运行锁](run_manifest.json)\n")
            json_dump(bundle/"run_manifest.json",{"status":"PARTIAL","runtime_lock":lock})
            json_dump(bundle/"checks.json",{"status":"PASS","scope":"Stage A finite steps and budget projection"})
            external = {"runtime_lock":path}
        else:
            decision, summary, external = export_completed(bundle)
        artifact_index(bundle,external)
        bundle.rename(REPORT)
    handoff(decision,summary,args.stage_a_only)


if __name__=="__main__":
    main()
