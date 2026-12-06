#!/usr/bin/env python3
"""Export S19's single epoch-six comparison, score calibration, and diagnostics."""

import csv
import json
import os
import shutil
import statistics
import tempfile
from pathlib import Path

import numpy as np

from export_s16_c import taxonomy, training_check_and_curves, verify_csv, write_csv
from export_s17 import artifact_index
from export_s18 import dev_conflict_stats, grade, metric_rows, prepare_tracks
from run_s15_motip import evaluate_trackers
from run_s19 import (
    CONDITIONS, DATA_ROOT, EPOCHS, EVAL_IDS, EXPOSURES, EXTRA_METRICS, PROTOCOL, ROOT, RUN_ROOT, SAVE_EPOCHS,
    SMOKE_IDS, SPEC, STEPS, TRAIN_IDS, guarded_result, json_dump, now, read, sha256_file,
)
from run_s19_eval import SCORE_FIELDS
from s18_protocol import SPEC as S18_SPEC


REPORT = ROOT/SPEC["report_directory"]
SCORING = SPEC["stage_c_and_d_evaluation_and_gates"]
CROWD = S18_SPEC["stage_c_and_d_evaluation_and_gates"]["stratum_breakdown_required"]["crowd_three_seqs"]
Q_LEVELS = (0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1)
S18_REPORT = ROOT/SPEC["predecessors"]["s18_report"]
T2_REFERENCE = ROOT/"reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/aggregate_metrics.csv"


def quantify_scores(evaluations, artifacts):
    def summary(items):
        results = {}
        for key in SCORE_FIELDS:
            data = np.concatenate([arrays[key] for arrays,_ in items])
            results[key] = {"n": int(data.size), "quantiles": np.quantile(data, Q_LEVELS).tolist() if data.size else None}
        results["active_without_decoder"] = sum(count for _,count in items)
        return results

    output = {}
    for condition, evaluation in evaluations.items():
        by_sequence = {}
        for row in evaluation["sequence_rows"]:
            seq = row["sequence"]
            file = RUN_ROOT/"attempts"/evaluation["run_id"]/"scores"/f"{seq}.npz"
            capture = row["score_trace"]
            if sha256_file(file) != capture["sha256"] or capture["frames"] != row["frames"]:
                raise RuntimeError(f"S19 score capture hash or frame mismatch: {file}")
            artifacts[f"{evaluation['run_id']}_{seq}_scores"] = file
            with np.load(file,allow_pickle=False) as data:
                if set(data.files) != set(SCORE_FIELDS):
                    raise RuntimeError(f"missing score groups: {file}")
                arrays = dict(data)
            if any(v.ndim!=1 or v.size != capture["counts"][k] or not np.isfinite(v).all()
                   or not ((0<=v)&(v<=1)).all() for k,v in arrays.items()):
                raise RuntimeError(f"invalid score observations: {file}")
            if (arrays["detector_all"].size < arrays["detector_active"].size
                    or not (arrays["detector_active"] > np.float32(.30)).all()
                    or arrays["id_top_posterior"].size != arrays["id_newborn_posterior"].size
                    or arrays["id_top_posterior"].size+capture["active_without_decoder"] != arrays["detector_active"].size):
                raise RuntimeError(f"invalid S19 score denominators: {file}")
            by_sequence[seq] = (arrays,capture["active_without_decoder"])
        groups = {
            "combined": list(by_sequence.values()),
            "crowd_three": [by_sequence[seq] for seq in CROWD],
            "other_five": [item for seq,item in by_sequence.items() if seq not in CROWD],
        }
        output[condition] = {key:summary(items) for key,items in groups.items()}
        output[condition]["per_sequence"] = {seq:summary([item]) for seq,item in by_sequence.items()}
    return {
        "quantile_probabilities": Q_LEVELS, "method": "linear empirical interpolation pooled over the named scope",
        "measurement": {
            "detector_all": "max sigmoid detector class score, all queries before threshold/area gating",
            "detector_active": "native DET_THRESH and area activated detections before association or newborn filtering",
            "id_top_posterior": "maximum native decoder posterior across vocabulary including newborn, before object-max assignment",
            "id_newborn_posterior": "native posterior for the newborn class over queries where the ID decoder ran",
            "active_without_decoder": "active detections with no posterior because tracking history was empty",
        },
        "conditions": output,
    }


def historical(results):
    fields = ("HOTA","AssA","IDF1","DetA","IDSW","FP","FN")
    with (S18_REPORT.parent/"aggregate_metrics.csv").open() as handle:
        previous = {row["condition"]: {key: float(row[key]) for key in fields} for row in csv.DictReader(handle)}
    with T2_REFERENCE.open() as handle:
        t2 = next(row for row in csv.DictReader(handle) if row["condition"]=="T2_TH040")
    reference = {key:float(t2[key]) for key in fields}
    comparisons = {}
    for condition in CONDITIONS:
        current = results[condition]["COMBINED_SEQ"]
        comparisons[condition] = {
            "s18_epoch3": previous[condition],
            "s19_epoch6": {k:current[k] for k in fields},
            "s19_minus_s18": {k:current[k]-previous[condition][k] for k in fields},
            "s19_minus_historical_t2": {k:current[k]-reference[k] for k in fields},
        }
    return {
        "arms": comparisons, "historical_t2": reference,
        "comparability": "S18 has a distinct training length and LR schedule. T2_TH040 uses a different detector and association pipeline.",
    }


def build(report,lock):
    required = ("runtime_lock","environment_before_stage_a","training_verification","resource_ledger")
    artifacts = {name:RUN_ROOT/f"{name}.json" for name in required}
    for run_id in (*SMOKE_IDS,*TRAIN_IDS,*EVAL_IDS):
        artifacts[run_id] = RUN_ROOT/"guarded_attempts"/run_id/"result.json"
        for phase in ("before","after"):
            artifacts[f"{run_id}_{phase}"] = RUN_ROOT/"preflights"/f"{run_id}.{phase}.json"
    if repair := lock["stage_a_repair"]:
        failed = repair["first_short_attempt"]
        artifacts[f"{failed}_result"] = RUN_ROOT/"guarded_attempts"/failed/"result.json"
        artifacts[f"{failed}_stdout"] = RUN_ROOT/"guarded_attempts"/failed/"stdout.log"
        artifacts[f"{failed}_postflight"] = RUN_ROOT/"preflights"/f"{failed}.after.json"
    pair, evaluations, training = prepare_tracks(
        lock,artifacts,run_root=RUN_ROOT,train_ids=TRAIN_IDS,eval_ids=EVAL_IDS,
        guard=guarded_result,final_epoch=EPOCHS,
    )
    quantiles = quantify_scores(evaluations,artifacts)
    dev_stats = dev_conflict_stats(evaluations,artifacts,run_root=RUN_ROOT)
    for run in TRAIN_IDS:
        artifacts[f"{run}_epoch4_recovery"] = RUN_ROOT/"attempts"/run/"epoch4.pth"
    seqs = lock["cpu_acceptance"]["dev8"]["sequences"]
    dev = DATA_ROOT/"DanceTrack"/"dev8"
    official = RUN_ROOT/"official_dev8"
    results = evaluate_trackers(pair,CONDITIONS,seqs,official,data_root=dev,strata={
        "crowd_three":CROWD, "other_five":sorted(set(seqs)-set(CROWD)),
    })
    artifacts["authoritative_trackeval"] = official/"summary.json"
    json_dump(artifacts["authoritative_trackeval"],results)
    clear,cases = taxonomy(pair,official,results,seqs,CROWD,data_root=dev,conditions=CONDITIONS)
    gate = grade(results,clear,seqs,CROWD,rule=SCORING["promotion_gates_for_s20_route_a_attribution_and_multiseed"],
                 baseline_key="converged_m_base_clean")
    comparisons = historical(results)
    comparison_rows = []
    for condition, versions in comparisons["arms"].items():
        for name in ("s18_epoch3","s19_epoch6","s19_minus_s18"):
            comparison_rows.append({"condition":condition,"record":name,**versions[name]})
    comparison_rows.append({"condition":"T2_TH040","record":"historical_reference",**comparisons["historical_t2"]})
    write_csv(report/"historical_comparison.csv",comparison_rows)
    aggregate,per_seq = metric_rows(results,evaluations,training)
    for filename,rows,expected in (("aggregate_metrics.csv",aggregate,2),("per_sequence_metrics.csv",per_seq,16)):
        if len(rows) != expected:
            raise RuntimeError("S19 metric coverage mismatch")
        write_csv(report/filename,rows)
        verify_csv(report/filename,rows)
    curves = list(training_check_and_curves(lock,run_root=RUN_ROOT,conditions=CONDITIONS,train_ids=TRAIN_IDS,
                                           checkpoints=SAVE_EPOCHS,extra_metrics=EXTRA_METRICS))
    write_csv(report/"learning_curves.csv",curves)
    with (report/"cases.jsonl").open("x") as out:
        out.writelines(json.dumps(case,allow_nan=False)+"\n" for case in cases)
    shutil.copyfile(PROTOCOL,report/"protocol_snapshot.yaml")
    json_dump(report/"diagnostics.json",{
        "gates":gate, "stage_d_clear":clear, "scores":quantiles, "historical_comparisons":comparisons,
        "route_a_precheck":{"tolerance":1e-6,"dev8":dev_stats,
            "scope":"Retained native-history observations from independent epoch6 rollouts, local max IoU vs mean across active detections",
            "decision_replay":False,"additional_training":False},
    })
    ledger = read(RUN_ROOT/"resource_ledger.json")
    json_dump(report/"run_manifest.json",{
        "status":"COMPLETED","stop_stage":"E","numeric_decision":gate["decision"],"epoch4_evaluated":False,
        "runtime_lock":lock,"training":training,"evaluations":evaluations,"resource_ledger":ledger,
    })
    json_dump(report/"checks.json",{
        "status":"PASS","aggregate_rows":2,"sequence_rows":16,"curve_rows":len(curves),"cases":len(cases),
        "finite_training_rank_records":12*STEPS,"expected_exposures_per_arm":EXPOSURES,
        "checkpoint_evaluated_per_arm":"epoch6.pth","metric_export_exact":True,
        "score_trace_coverage":"PASS","route_a_input_trace_coverage":"PASS","semantic_review":"PENDING",
        "independent_reproduction":"NOT_RUN",
    })
    for name,text in narrative(aggregate,gate,comparisons,ledger,cases).items():
        (report/name).write_text(text)
    artifact_index(report,artifacts)
    return gate["decision"],headline(aggregate,gate)


def headline(rows,gate):
    base,ours = rows
    delta = gate["deltas"]
    return (f"HOTA {base['HOTA']:.3f} → {ours['HOTA']:.3f}（{delta['HOTA']:+.3f}），"
            f"AssA {delta['AssA']:+.3f}，IDF1 {delta['IDF1']:+.3f}，逐视频 HOTA 胜出 {gate['wins']}/8。")


def narrative(rows,gate,comparisons,ledger,cases):
    summary = headline(rows,gate)
    lines = ["| 条件 | HOTA | DetA | AssA | IDF1 | IDSW | FP | FN |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        fields = [row["condition"],*(f"{row[k]:.3f}" for k in ("HOTA","DetA","AssA","IDF1")),
                  *(str(row[k]) for k in ("IDSW","FP","FN"))]
        lines.append("| "+" | ".join(fields)+" |")
    crowd = [gate["crowd"][c]["combined"] for c in CONDITIONS]
    warm = [comparisons["arms"][c]["s19_minus_s18"]["HOTA"] for c in CONDITIONS]
    t2 = comparisons["historical_t2"]["HOTA"]
    worst = min(gate["per_sequence_deltas"],key=lambda s:gate["per_sequence_deltas"][s]["HOTA"])
    median = statistics.median(row["HOTA"] for row in gate["per_sequence_deltas"].values())
    return {
        "README.md": "# S19 六轮温启动对照\n\n"
         +f"已停在 Stage E。数值决定 {gate['decision']}。{summary}\n\n"+"\n".join(lines)+"\n\n"
         +f"逐序列 HOTA 差值中位数 {median:+.3f}，最小为 {worst}（{gate['per_sequence_deltas'][worst]['HOTA']:+.3f}）。"
         +f"拥挤三段官方合并 HOTA {crowd[0]['HOTA']:.3f} → {crowd[1]['HOTA']:.3f}，"
         +f"AssA {crowd[0]['AssA']:.3f} → {crowd[1]['AssA']:.3f}，IDSW {crowd[0]['IDSW']} → {crowd[1]['IDSW']}。"
         +"[总体](aggregate_metrics.csv) · [分层、分数分位数和预检](diagnostics.json)\n\n"
         +f"相对各自 S18 三轮历史结果，两臂 HOTA 变化为 {warm[0]:+.3f} / {warm[1]:+.3f}。"
         +f"历史 T2_TH040 的 HOTA 为 {t2:.3f}，其检测与关联流程不同。"
         +"两臂共享 S17 起点，seed 13，训练周期及 LR 日程均按六轮协议。"
         +"epoch4 保存为恢复用途，正式评估均使用 epoch6。每臂 dev8 一次，共 8 段、7,565 帧。"
         +"耗时包含图像 I/O、追踪、分数采集与写出。[历史对照](historical_comparison.csv) · [逐视频](per_sequence_metrics.csv)\n\n"
         +f"服务器记账 {ledger['a_to_e_gpu_hours']:.3f} GPUh。保存 {len(cases)} 个独立闭环的配对错因样本。"
         +"研究端下一步按冻结门核对六轮表现及拥挤差距，跨 seed 和归因仍由后续任务决定。"
         +"[学习曲线](learning_curves.csv) · [运行谱系](run_manifest.json) · [自检](checks.json) · [审计](EXPERIMENT_AUDIT.md)\n",
        "EXPERIMENT_AUDIT.md": "# S19 自动完整性检查\n\n"
         +"已复核源码锁、依赖、共享初始化、逐 rank 有限性和样本、NCE 计数、末轮权重、评测范围、官方指标与出参。"
         +"真实标注只在在线推理结束后用于 TrackEval 与错因剖析。人工语义复核待补。"
         +"[检查记录](checks.json) · [运行谱系](run_manifest.json)\n",
        "CLAIMS_FROM_RESULTS.md": "# S19 结果范围\n\n"+summary
         +"证据范围为复用 dev8、seed 13 和既定六轮整包配方。输入差异率没有覆盖改分配策略后的闭环效果。"
         +"研究端以冻结训练及评测证据核对晋级门，历史参考和 S18 使用各自运行口径。"
         +"[完整精度](aggregate_metrics.csv) · [历史对照](historical_comparison.csv)\n",
    }


def handoff(decision,summary):
    rel = SPEC["report_directory"]
    latest = ROOT/"docs/a2a/LATEST.md"
    current = latest.read_text()
    start = current.index("## 当前任务 · S19")
    end = current.index("\n---\n",start)
    latest.write_text(current[:start]+"## 当前交接 · S19 六轮温启动对照（Stage E 已完成）\n\n"
                      f"{now()}。{decision}。{summary} [权威报告](../../{rel}/README.md)\n\n"
                      "下一步由研究端核对收敛后差距、拥挤场景和完整性复核。\n"+current[end:])
    with (ROOT/"docs/progress_log.md").open("a") as out:
        out.write(f"\n## {now()} · S19 Stage E\n\n{decision}。{summary} [报告](../{rel}/README.md)\n")
    with (ROOT/"reports/README.md").open("a") as out:
        out.write(f"\n- S19 六轮对照 {decision}。{summary} [报告]({rel.removeprefix('reports/')}/README.md)\n")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or REPORT.exists():
        raise RuntimeError("S19 export requires CUDA hidden and a new report bundle")
    lock = read(RUN_ROOT/"runtime_lock.json")
    if lock["status"]!="PASS" or lock["protocol_sha256"]!=sha256_file(PROTOCOL):
        raise RuntimeError("incompatible S19 export lock")
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REPORT.parent,prefix=".s19_export_") as temp:
        report = Path(temp)/"bundle"
        report.mkdir()
        decision,summary = build(report,lock)
        report.rename(REPORT)
    handoff(decision,summary)
