#!/usr/bin/env python3
"""CPU-only S18 official scoring, existing-observation diagnostics, and Stage E bundle."""

import csv
import json
import os
import shutil
import statistics
import tempfile

from export_s16_c import taxonomy, training_check_and_curves, verify_csv, write_csv
from export_s17 import artifact_index
from run_s15_motip import evaluate_trackers
from s18_protocol import (
    CONDITIONS, DATA_ROOT, EVAL_IDS, EXPOSURES, PROTOCOL, ROOT, RUN_ROOT, SMOKE_IDS, SPEC, STEPS, SWEEP_ID, TRAIN_IDS,
    guarded_result, json_dump, now, read, sha256_file,
)


REPORT = ROOT/SPEC["report_directory"]
SCORING = SPEC["stage_c_and_d_evaluation_and_gates"]
POLICY = {"ASSIGNMENT_PROTOCOL":"object-max","ID_THRESH":0.20,"DET_THRESH":0.30,"NEWBORN_THRESH":0.60}
TOLERANCE = 1e-6


def count_observations(path, expected):
    if sha256_file(path) != expected:
        raise RuntimeError(f"changed conflict trace: {path}")
    rows, observations, differing, empty_reference = 0, 0, 0, 0
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            reference, values = row["reference"], row["observations"]
            if not all(0 <= value <= 1 for value in reference+values):
                raise RuntimeError(f"invalid predicted IoU: {path}")
            frame_mean = statistics.fmean(reference) if reference else 0.0
            rows += 1
            observations += len(values)
            differing += sum(abs(value-frame_mean)>TOLERANCE for value in values)
            empty_reference += len(values) if not reference else 0
    return {"frame_records":rows,"observations":observations,"different":differing,
            "observations_with_empty_reference":empty_reference}


def sum_observations(items):
    total = {key:sum(item[key] for item in items) for key in items[0]}
    total["fraction_different"] = total["different"]/total["observations"] if total["observations"] else None
    return total


def dev_conflict_stats(evaluations, artifact_paths, *, run_root=RUN_ROOT):
    development = {}
    for condition, evaluation in evaluations.items():
        per_seq = {}
        for row in evaluation["sequence_rows"]:
            seq = row["sequence"]
            path = run_root/"attempts"/evaluation["run_id"]/"conflicts"/f"{seq}.jsonl"
            per_seq[seq] = count_observations(path,row["conflicts_sha256"])
            artifact_paths[f"{evaluation['run_id']}_{seq}_conflicts"] = path
            if per_seq[seq]["frame_records"] != row["frames"]:
                raise RuntimeError(f"incorrect dev8 observation-frame coverage in {path}")
        development[condition] = {"overall":sum_observations(list(per_seq.values())),"per_sequence":per_seq}
    return development


def route_precheck(lock, evaluations, artifact_paths):
    train = RUN_ROOT/"attempts"/SMOKE_IDS[1]
    probes = []
    for evidence in lock["a2_probes"][1]["rank_records"]:
        rank = evidence["rank"]
        path = train/f"conflicts_rank{rank}.jsonl"
        probes.append(count_observations(path,evidence["conflicts_sha256"]))
        artifact_paths[f"train_conflicts_rank{rank}"] = path
        if probes[-1]["frame_records"] != 20*30:
            raise RuntimeError(f"incorrect smoke clip coverage in {path}")
    return {
        "status":"COMPLETED", "tolerance":TOLERANCE,
        "conflict":"Maximum predicted box IoU with a different active detection in the same frame",
        "reference":"Mean conflict among all detections with score > 0.30 in the frame, zero with empty active set",
        "train_scope":"Treatment 20-step smoke only, six ranks, post-drop GT-aligned valid slots with a later valid query, counting group occurrences",
        "train_smoke":{"overall":sum_observations(probes),"by_rank":probes},
        "dev_scope":"Every retained detection written to the native tracker history, stratified by independent evaluation arm",
        "dev8":dev_conflict_stats(evaluations, artifact_paths),"decision_replay":False,"additional_gpu_training_or_inference":False,
    }


def prepare_tracks(lock, artifact_paths, *, run_root=RUN_ROOT, train_ids=TRAIN_IDS, eval_ids=EVAL_IDS,
                   guard=guarded_result, final_epoch=3):
    pair = run_root/"joint_trackers"
    pair.mkdir(exist_ok=True)
    evaluations = {}
    sequences = lock["cpu_acceptance"]["dev8"]["sequences"]
    training = read(run_root/"training_verification.json")
    for condition, train_id, run_id in zip(CONDITIONS,train_ids,eval_ids):
        guard(run_id,[1])
        attempt = run_root/"attempts"/run_id
        summary = read(attempt/"summary.json")
        rows = summary["sequence_rows"]
        frame_counts = {row["sequence"]:row["frames"] for row in rows}
        if (summary["status"]!="COMPLETED" or summary["gt_role"]!="none during inference"
                or summary["policy"]!=POLICY or len(rows)!=8 or sorted(frame_counts)!=sequences
                or sum(frame_counts.values())!=7565
                or summary["checkpoint_sha256"]!=training[condition]["final_checkpoint"]["checkpoint_sha256"]):
            raise RuntimeError(f"checkpoint, policy or coverage mismatch in {run_id}")
        source = attempt/"trackers"/condition
        for row in rows:
            track = source/f"{row['sequence']}.txt"
            if sha256_file(track)!=row["mot_sha256"]:
                raise RuntimeError(f"changed MOT artifact {track}")
            artifact_paths[f"{run_id}_{row['sequence']}_mot"] = track
        link = pair/condition
        if not link.is_symlink():
            link.symlink_to(source,target_is_directory=True)
        if link.resolve()!=source.resolve():
            raise RuntimeError("existing tracker link differs from locked attempt")
        artifact_paths[f"{train_id}_final_checkpoint"] = run_root/"attempts"/train_id/f"epoch{final_epoch}.pth"
        artifact_paths[f"{run_id}_summary"] = attempt/"summary.json"
        evaluations[condition] = summary
    return pair,evaluations,training


def grade(results, diagnostic, sequences, crowd, *, rule=None, baseline_key="m_base_clean"):
    left,right = (results[c] for c in CONDITIONS)
    deltas = {k:right["COMBINED_SEQ"][k]-left["COMBINED_SEQ"][k] for k in ("HOTA","AssA","IDF1","DetA","IDSW","FP","FN","Frag")}
    paired = {seq:{k:right["per_sequence"][seq][k]-left["per_sequence"][seq][k] for k in ("HOTA","AssA","IDSW","FP","FN")}
              for seq in sequences}
    wins = sum(row["HOTA"]>0 for row in paired.values())
    first,second = (diagnostic["strata"]["crowd_three"][c]["idsw"] for c in CONDITIONS)
    reduction = 100*(first-second)/first if first else None
    if rule is None:
        rule = SCORING["promotion_gates_for_s19_route_a_and_multiseed"]
    gates = {
        "delta_hota":deltas["HOTA"]>=rule[f"delta_hota_over_{baseline_key}_min"],
        "delta_assa":deltas["AssA"]>=rule[f"delta_assa_over_{baseline_key}_min"],
        "delta_idf1":deltas["IDF1"]>0,
        "crowd_idsw":reduction is not None and reduction>=rule["crowd_idsw_reduction_0012_0020_0044_pct_min"],
        "hota_wins":wins>=rule["per_sequence_hota_wins_min"],
    }
    diagnostics = {c:{
        "combined":results[c]["strata"]["crowd_three"],"mean_sequence_hota":statistics.fmean(results[c]["per_sequence"][s]["HOTA"] for s in crowd),
        "mean_sequence_assa":statistics.fmean(results[c]["per_sequence"][s]["AssA"] for s in crowd),
        "mean_sequence_fp":statistics.fmean(results[c]["per_sequence"][s]["FP"] for s in crowd),
    } for c in CONDITIONS}
    decision = "NUMERIC_PASS_PENDING_AUDIT" if all(gates.values()) else "STOP_AT_FROZEN_NUMERIC_GATE"
    return {"gates":gates,"deltas":deltas,"per_sequence_deltas":paired,"wins":wins,"crowd_idsw_reduction_pct":reduction,
            "decision":decision,"crowd":diagnostics,"other_five_combined":{c:results[c]["strata"]["other_five"] for c in CONDITIONS}}


def metric_rows(results, evaluations, training):
    aggregate, per_seq = [], []
    base_parameters = training[CONDITIONS[0]]["launch_config"]["trainable"]
    for condition,evaluation in evaluations.items():
        by_seq = {row["sequence"]:row for row in evaluation["sequence_rows"]}
        for name in ("COMBINED_SEQ",*by_seq):
            combined = name=="COMBINED_SEQ"
            timings = list(by_seq.values()) if combined else [by_seq[name]]
            frames = sum(row["frames"] for row in timings)
            metrics = results[condition][name] if combined else results[condition]["per_sequence"][name]
            row = {"run_id":evaluation["run_id"],"condition":condition,"seed":13,"scope_id":"motion_dev8",
                   "sequence":name,"status":"COMPLETED","num_frames":frames,**metrics,
                   "source_artifact_id":"authoritative_trackeval","source_locator":f"{condition}/{name}",
                   "missing_reason":"","ms_per_frame":1000*sum(r["wall_seconds"] for r in timings)/frames,
                   "extra_params":training[condition]["launch_config"]["trainable"]-base_parameters}
            (aggregate if combined else per_seq).append(row)
    return aggregate,per_seq


def build_report(report, lock):
    external = {name:RUN_ROOT/f"{name}.json" for name in ("runtime_lock","training_verification","resource_ledger")}
    external["a1_summary"] = RUN_ROOT/"a1_sweep/summary.json"
    for run_id in (SWEEP_ID,*SMOKE_IDS,*TRAIN_IDS,*EVAL_IDS):
        external[run_id] = RUN_ROOT/"guarded_attempts"/run_id/"result.json"
        for phase in ("before","after"):
            external[f"{run_id}_{phase}"] = RUN_ROOT/"preflights"/f"{run_id}.{phase}.json"
    pair,evaluations,training = prepare_tracks(lock,external)
    route = route_precheck(lock,evaluations,external)
    scopes = lock["cpu_acceptance"]["dev8"]
    seqs = scopes["sequences"]
    crowd = SCORING["stratum_breakdown_required"]["crowd_three_seqs"]
    dev = DATA_ROOT/"DanceTrack"/"dev8"
    official = RUN_ROOT/"official_dev8"
    results = evaluate_trackers(pair,CONDITIONS,seqs,official,data_root=dev,
                                strata={"crowd_three":crowd,"other_five":sorted(set(seqs)-set(crowd))})
    external["authoritative_trackeval"] = official/"summary.json"
    json_dump(external["authoritative_trackeval"],results)
    diag,cases = taxonomy(pair,official,results,seqs,crowd,data_root=dev,conditions=CONDITIONS)
    gate = grade(results,diag,seqs,crowd)
    aggregate, per_seq = metric_rows(results,evaluations,training)
    for filename,rows,expected in (("aggregate_metrics.csv",aggregate,2),("per_sequence_metrics.csv",per_seq,16)):
        if len(rows)!=expected:
            raise RuntimeError("incomplete S18 comparison")
        write_csv(report/filename,rows)
        verify_csv(report/filename,rows)
    curves = list(training_check_and_curves(lock,run_root=RUN_ROOT,conditions=CONDITIONS,train_ids=TRAIN_IDS))
    write_csv(report/"learning_curves.csv",curves)
    with (report/"cases.jsonl").open("x") as out:
        out.writelines(json.dumps(case,allow_nan=False)+"\n" for case in cases)
    shutil.copyfile(PROTOCOL,report/"protocol_snapshot.yaml")
    shutil.copyfile(RUN_ROOT/"a1_sweep/stage_a_det_threshold_sweep.csv",report/"stage_a_det_threshold_sweep.csv")
    with (report/"stage_a_det_threshold_sweep.csv").open() as handle:
        sweep_rows = list(csv.DictReader(handle))
    if len(sweep_rows)!=55 or len({(row["scope"],row["threshold"]) for row in sweep_rows})!=55:
        raise RuntimeError("incomplete five-band sweep export")
    json_dump(report/"diagnostics.json",{"stage_a1":lock["sweep"],"stage_d_clear":diag,"route_a_precheck":route,"gates":gate})
    ledger = read(RUN_ROOT/"resource_ledger.json")
    json_dump(report/"run_manifest.json",{
        "status":"COMPLETED","decision":gate["decision"],"stop_stage":"E","runtime_lock":lock,"training":training,
        "evaluations":evaluations,"gpu_resources":ledger,"gates":gate,
        "reference_boundaries":{"s16_c_base":"historical closed loop from COCO init","T2_TH040":"different detector and association"},
    })
    json_dump(report/"checks.json",{"status":"PASS","rows":{"aggregate":2,"per_sequence":16,"sweep":55,"curve":len(curves)},
              "cases":len(cases),"training_rank_steps":12*STEPS,"expected_exposures_per_arm":EXPOSURES,
              "metric_export_exact":True,"official_idsw_replay_match":True,"semantic_review":"PENDING",
              "independent_reproduction":"NOT_RUN"})
    left,right = aggregate
    summary = (f"HOTA {left['HOTA']:.3f} → {right['HOTA']:.3f}（{gate['deltas']['HOTA']:+.3f}），"
               f"AssA {gate['deltas']['AssA']:+.3f}，IDF1 {gate['deltas']['IDF1']:+.3f}，逐视频 HOTA 胜出 {gate['wins']}/8。")
    table = ["| 条件 | HOTA | DetA | AssA | IDF1 | IDSW | FP | FN |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        fields = [row["condition"],*(f"{row[k]:.3f}" for k in ("HOTA","DetA","AssA","IDF1")),
                  *(str(row[k]) for k in ("IDSW","FP","FN"))]
        table.append("| "+" | ".join(fields)+" |")
    (report/"README.md").write_text(
        "# S18 温启动洁净追踪\n\n"
        f"Stage E 已完成。数值裁决 {gate['decision']}。{summary}\n\n"+"\n".join(table)+"\n\n"
        "两臂从同一 S17 检测权重起步，seed 13，完成相同的 train32 三轮、16,653 步，以末轮权重各完成一次 dev8 评测。"
        "训练允许原生 MOTIP GT 匹配组织槽位。上下文框和分数来自 DETR；当前查询只接收共享投影。"
        "在线推理全程仅用预测输入，GT 用于闭环结束后的 TrackEval 和离线错因统计。"
        "[总体指标](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv)\n\n"
        "Stage A1 在 GPU1 通过一次前向产生五档阈值扫表。Stage C 固定 DET_THRESH 0.30、NEWBORN_THRESH 0.60 和 object-max@0.20。"
        "Route A CPU 预检统计个体冲突与同帧均值的输入差异，训练部分来自 20 步短测，dev8 使用实际在线保留观测。"
        "[阈值表](stage_a_det_threshold_sweep.csv) · [诊断与分层](diagnostics.json)\n\n"
        f"Stage A1 使用 {ledger['a1_gpu_hours']:.3f} GPUh，Stage A2–E 已计 GPU 使用 {ledger['a2_to_e_gpu_hours']:.3f} GPUh。"
        "后续研究端审阅五项数值门、拥挤分层与完整性判定。当前执行停在 Stage E。"
        "[谱系](run_manifest.json) · [检查](checks.json) · [审计](EXPERIMENT_AUDIT.md)\n"
    )
    (report/"EXPERIMENT_AUDIT.md").write_text(
        "# S18 自动完整性检查\n\n"
        "服务器校验覆盖输入权重、锁与源码、两臂优化步和有限性、检查点、正式评测谱系、"
        "在线 GT 边界、TrackEval 全精度导出和逐视频覆盖。状态为工程检查通过，语义复核待另附。"
        "[检查](checks.json) · [运行清单](run_manifest.json)\n"
    )
    (report/"CLAIMS_FROM_RESULTS.md").write_text(
        "# S18 结果范围\n\n"+summary
        +"证据范围为温启动单 seed、复用 dev8 和三件套整包。Route A 输入差异率只能说明输入能否区分。"
        "历史 T2_TH040 与本轮检测和关联流程不同，另列参考。研究端审阅后再定下一试验。"
        "[指标](aggregate_metrics.csv) · [诊断](diagnostics.json)\n"
    )
    artifact_index(report,external)
    return gate["decision"],summary


def handoff(decision,summary):
    rel = SPEC["report_directory"]
    latest = ROOT/"docs/a2a/LATEST.md"
    current = latest.read_text()
    start = current.index("## 当前任务 · S18")
    end = current.index("\n---\n",start)
    latest.write_text(current[:start]+"## 当前交接 · S18 温启动洁净追踪（Stage E 已完成）\n\n"
                      f"{now()}。{decision}。{summary} [权威报告](../../{rel}/README.md)\n\n"
                      "下一步由研究端审阅现有结果、拥挤序列与完整性复核。\n"+current[end:])
    with (ROOT/"docs/progress_log.md").open("a") as out:
        out.write(f"\n## {now()} · S18 Stage E\n\n{decision}。{summary} 已完成权重、覆盖及全精度导出校验。"
                  f"下一步由研究端复核。 [报告](../{rel}/README.md)\n")
    with (ROOT/"reports/README.md").open("a") as out:
        out.write(f"\n- S18 温启动闭环 {decision}。{summary} [报告]({rel.removeprefix('reports/')}/README.md)\n")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or REPORT.exists():
        raise RuntimeError("report export requires CUDA hidden and a new bundle")
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REPORT.parent,prefix=".s18_export_") as temp:
        from pathlib import Path

        folder = Path(temp)/"bundle"
        folder.mkdir()
        lock = read(RUN_ROOT/"runtime_lock.json")
        if lock["status"]!="PASS" or lock["protocol_sha256"]!=sha256_file(PROTOCOL):
            raise RuntimeError("S18 report protocol lock mismatch")
        decision, summary = build_report(folder,lock)
        folder.rename(REPORT)
    handoff(decision,summary)
