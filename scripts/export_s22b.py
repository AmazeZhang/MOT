#!/usr/bin/env python3
"""Export S22b's official dev8 comparison and compact, auditable handoff."""

from collections import Counter, defaultdict
import csv
import hashlib
import math
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from export_s20 import write_csv
from export_s22 import B0, CROWD, REFERENCE
from run_s16_stage_a import RAW_DANCE_ROOT
from s22_model import numpy_iou
from s22_train import gts, one_to_one
from s22b_assets import CONDITIONS, GRID, PROTOCOL, ROOT, RUN, S21, SPEC, WEIGHTS, json_dump, read, sequence_data, sha256_file

REPORT = ROOT / SPEC["report_directory"]
CORE = ("HOTA", "AssA", "IDF1", "DetA", "IDSW")
PREVIOUS = ROOT / SPEC["predecessors"]["s22_report"]
S21_REPORT = ROOT / SPEC["predecessors"]["s21_report"]


def indexed_server(report, path):
    by_path = {item["path"]: item["sha256"] for item in read(report.parent / "artifacts.json")["files"]
               if item["location"] == "server"}
    if sha256_file(path) != by_path[str(path)]:
        raise RuntimeError(f"archived reference hash differs: {path}")
    return read(path)


def official_results(lock, source):
    from run_s15_motip import evaluate_trackers
    from run_s16_stage_a import git_output

    motip = RUN.parents[1] / "third_party/MOTIP"
    if (git_output(motip, "rev-parse", "HEAD:TrackEval") != lock["software"]["trackeval_tree"]
            or git_output(motip, "status", "--porcelain", "-uno", "--", "TrackEval")):
        raise RuntimeError("TrackEval path differs from runtime lock")
    dev = source["sequences"]["dev"]
    for name, spec in lock["evaluation"].items():
        receipt = read(RUN / "rollouts" / spec["run_id"] / "summary.json")
        seqs = receipt["sequence_results"]
        if (receipt["status"] != "COMPLETED" or receipt["gt_read"] or set(seqs) != set(dev)
                or sum(row["frames"] for row in seqs.values()) != 7565):
            raise RuntimeError("incomplete GT-free dev8 rollout")
        for seq, row in seqs.items():
            path = RUN / "trackers" / name / f"{seq}.txt"
            if (row["gt_read"] or row["frames"] != dev[seq]["image"]["frames"]
                    or row["prefix"]["frames"] != 200 or sha256_file(path) != row["output_sha256"]):
                raise RuntimeError("rollout artifact or prefix scope differs")
            prefix = "".join(line for line in path.read_text().splitlines(keepends=True)
                             if int(line.split(",", 1)[0]) <= 200)
            if hashlib.sha256(prefix.encode()).hexdigest() != row["prefix"]["sha256"]:
                raise RuntimeError("verified dev8 prefix is inconsistent with final output")
    for row in dev.values():
        meta = row["image"]
        if sha256_file(Path(meta["path"]) / "gt/gt.txt") != meta["gt_sha256"]:
            raise RuntimeError("dev8 GT files differ from the official source inventory")
    output = RUN / "official_dev8"
    score = evaluate_trackers(RUN / "trackers", list(CONDITIONS), sorted(dev), output,
                              data_root=RAW_DANCE_ROOT / "train",
                              strata=dict(crowd_three=list(CROWD), other_five=sorted(dev.keys() - set(CROWD))))
    json_dump(output / "summary.json", score)
    b0 = indexed_server(S21_REPORT, S21 / "official_dev8" / "summary.json")[REFERENCE]
    if b0["COMBINED_SEQ"]["HOTA"] != SPEC["predecessors"]["s21_ocsort_byte_hota"]:
        raise RuntimeError("S21 B0 reference does not match frozen HOTA")
    return score | {B0: b0}, output

def run_metrics(score,src,lock):
    dev=src["sequences"]["dev"]
    frames={seq:row["image"]["frames"] for seq,row in dev.items()}
    scopes={"COMBINED_SEQ":list(dev),"crowd_three":list(CROWD),"other_five":sorted(dev.keys()-set(CROWD))}
    for name,keys in (("aggregate_metrics.csv",scopes),("per_sequence_metrics.csv",{s:[s] for s in sorted(dev)})):
        rows=[]
        for condition,result in score.items():
            run_id=lock["evaluation"][condition]["run_id"] if condition!=B0 else "s21_c_mot17ch_dev8_v1"
            for seq,members in keys.items():
                group=None if seq=="COMBINED_SEQ" else "strata" if seq in scopes else "per_sequence"
                values=result[group][seq] if group else result[seq]
                source=condition if condition!=B0 else REFERENCE
                locator=f"{source}/{group}/{seq}" if group else f"{source}/{seq}"
                rows.append(dict(run_id=run_id,condition=condition,seed=13 if condition in CONDITIONS[1:] else "NA",
                    sequence=seq,scope_id="motion_dev8",status="COMPLETED",num_frames=sum(frames[s] for s in members),
                    **values,source_artifact_id="s21_b0_official_trackeval" if condition==B0 else "official_trackeval",
                    source_locator=locator,missing_reason=""))
        write_csv(REPORT/name,rows)


def clear(official,score,dev):
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    dataset=trackeval_dataset(RUN/"trackers",official,data_root=RAW_DANCE_ROOT/"train",conditions=list(CONDITIONS))
    tax={}
    events={}
    for name in CONDITIONS:
        tally={}
        events[name]={}
        for seq in sorted(dev):
            raw=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,seq),"pedestrian")
            trace=clear_event_trace(raw)
            row=trace["idsw_events"]
            if len(row)!=score[name]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError("CLEAR event totals disagree with official output")
            counts=Counter(idsw=len(row),reacquisitions=len(trace["reacquisition_events"]))
            for event in row:
                key=(seq,event["frame"],event["gt_internal_id"])
                events[name][key]=event
                gap=event["gap_unmatched_frames"]>0
                new=gap and event["tracker_first_seen_this_frame"]
                counts.update(dict(high_overlap=int(event["heavy_gt_overlap_iou030"]),after_gap=int(gap),
                                   newborn_after_gap=int(new),both=int(new and event["heavy_gt_overlap_iou030"])))
            tally[seq]={k:counts[k] for k in ("idsw","high_overlap","after_gap","newborn_after_gap","both","reacquisitions")}
        tax[name]=dict(per_sequence=tally,combined={k:sum(item[k] for item in tally.values()) for k in tally[next(iter(tally))]})
    b0=read(S21_REPORT.parent/"diagnostics.json")["clear"]["conditions"][REFERENCE]
    tax[B0]=b0
    return tax,events


def exposure_proxy(lock,dev):
    result={name:np.zeros((10,4),dtype=np.float64) for name in CONDITIONS}
    for seq,info in dev.items():
        meta=info["image"]
        truth=gts(Path(meta["path"])/"gt/gt.txt")
        boxes,offset,_=sequence_data(seq)
        predicted={}
        for name,item in lock["evaluation"].items():
            value=np.load(RUN/"rollouts"/item["run_id"]/f"{seq}_visibility.npy",allow_pickle=False)
            if value.shape!=(len(boxes),GRID*GRID) or not np.isfinite(value).all():
                raise RuntimeError(f"invalid visibility export {seq}/{name}")
            predicted[name]=value
        grid=(np.arange(GRID)+.5)/GRID
        xg,yg=np.meshgrid(grid,grid)
        for frame in range(1,meta["frames"]+1):
            left,right=offset[frame-1:frame+1]
            labels=truth.get(frame,np.empty((0,5),dtype=np.float32))
            found=boxes[left:right,:4]
            for i,j in one_to_one(numpy_iou(found,labels[:,1:]),.50):
                x1,y1,x2,y2=found[i]
                x,y=(x1+(x2-x1)*xg).reshape(-1),(y1+(y2-y1)*yg).reshape(-1)
                front=labels[labels[:,4]>labels[j,4]]
                hidden=((x[:,None]>=front[:,1])&(x[:,None]<front[:,3])&
                        (y[:,None]>=front[:,2])&(y[:,None]<front[:,4])).any(1)
                target=(~hidden).astype(np.float64)
                for name,values in predicted.items():
                    pred=values[left+i].astype(np.float64)
                    bin_id=np.minimum((pred*10).astype(int),9)
                    for col,contribution in enumerate((np.ones(len(pred)),pred,target,(pred-target)**2)):
                        np.add.at(result[name][:,col],bin_id,contribution)
    output={}
    for name,observed in result.items():
        n=observed[:,0].sum()
        if not n:
            raise RuntimeError("empty visibility diagnostic eligibility")
        output[name]=dict(tokens=int(n),mean_prediction=float(observed[:,1].sum()/n),
            mean_proxy=float(observed[:,2].sum()/n),brier=float(observed[:,3].sum()/n),
            ece=float(np.abs(observed[:,1]-observed[:,2]).sum()/n),
            bins=[dict(count=int(n),prediction_sum=float(p),proxy_sum=float(q),squared_error_sum=float(s))
                  for n,p,q,s in observed])
    return dict(definition="offline GT IoU>=0.50 match, higher y2 boxes as occluder proxy, 10 equal-width bins",
                scope="development proxy, no direct measured visibility or calibration-based selection",conditions=output)


def compare(metrics, tax, events):
    spec = SPEC["evaluation_and_gates"]["round2_final_promotion_gate_to_s23_confirmation"]
    combined = {name: result["COMBINED_SEQ"] for name, result in metrics.items()}
    strongest = max(CONDITIONS[:2], key=lambda name: (combined[name]["HOTA"], combined[name]["AssA"], name))
    historical = {row["condition"]: row for row in csv.DictReader((PREVIOUS.parent / "aggregate_metrics.csv").open())
                  if row["sequence"] == "COMBINED_SEQ"}
    comparisons, details, samples, passers, populations = {}, [], [], [], {}
    for candidate in CONDITIONS[2:]:
        rows = {}
        for reference in (B0, *[arm for arm in CONDITIONS if arm != candidate]):
            diffs = {key: combined[candidate][key] - combined[reference][key] for key in combined[reference]}
            per = {seq: {key: ours[key] - metrics[reference]["per_sequence"][seq][key] for key in ours}
                   for seq, ours in metrics[candidate]["per_sequence"].items()}
            details.extend(dict(condition=candidate, reference=reference, sequence=seq, **row) for seq, row in per.items())
            rows[reference] = dict(deltas=diffs, hota_wins=sum(row["HOTA"] > 0 for row in per.values()),
                                   high_overlap_idsw_delta=tax[candidate]["combined"]["high_overlap"]
                                   - tax[reference]["combined"]["high_overlap"])
        base = rows[strongest]
        checks = dict(hota=base["deltas"]["HOTA"] >= spec["hota_gain_over_strongest_b1_min"],
                      assa=base["deltas"]["AssA"] >= spec["assa_gain_over_strongest_b1_min"],
                      hota_wins=base["hota_wins"] >= spec["per_sequence_hota_wins_over_b1_min"],
                      deta=base["deltas"]["DetA"] >= -spec["deta_max_drop_vs_b1"],
                      high_overlap_idsw=base["high_overlap_idsw_delta"] < 0,
                      exceeds_b0_hota=rows[B0]["deltas"]["HOTA"] > 0)
        if all(checks.values()):
            passers.append(candidate)
        sample_groups = defaultdict(list)
        for seq, frame, gt in events[candidate].keys() | events[strongest].keys():
            ours = events[candidate].get((seq, frame, gt))
            ref = events[strongest].get((seq, frame, gt))
            category = "both" if ours and ref else "candidate_only" if ours else "reference_only"
            identity = hashlib.sha256(f"13:{candidate}:{category}:{seq}:{frame}:{gt}".encode()).hexdigest()
            sample_groups[category].append(dict(case_id=identity, category=category, condition=candidate,
                sequence=seq, frame=frame, gt_internal_id=gt, comparator=strongest, reference=ref, ours=ours,
                scope="independent closed loops, common GT/frame, no shared-state causal attribution"))
        for values in sample_groups.values():
            samples.extend(sorted(values, key=lambda item: item["case_id"])[:3])
        populations[candidate] = {key: len(value) for key, value in sample_groups.items()}
        comparisons[candidate] = dict(checks=checks, by_reference=rows)
    history = {arm: {key: combined[arm][key] - float(historical[arm][key]) for key in CORE}
               for arm in CONDITIONS}
    return dict(strongest_control=strongest, qualifying_conditions=passers, comparisons=comparisons,
                status="PROMOTION_GATE_MET" if passers else "PROMOTION_GATE_NOT_MET",
                s22_historical_deltas=history, case_populations=populations,
                b0_clause="strictly greater official combined HOTA than S21 B0"), details, samples


def train_curves(lock):
    curves, training, calibration, checked = [], {}, {}, 0
    for arm, item in lock["training"].items():
        directory = RUN / "train" / item["run_id"]
        summary = read(directory / "summary.json")
        if sha256_file(Path(summary["checkpoint"])) != summary["checkpoint_sha256"]:
            raise RuntimeError("final checkpoint changed before export")
        previous = None
        with (directory / "steps.jsonl").open() as stream:
            for step, line in enumerate(stream, 1):
                row = json.loads(line)
                if row["step"] != step or not all(math.isfinite(value) for value in row.values()):
                    raise RuntimeError("training loss record is incomplete or nonfinite")
                if step in (1, summary["steps"]) or step % 100 == 0 or step % (summary["steps"] // summary["epochs"]) == 0:
                    for key in ("loss", "association", "contrastive", "visibility", "shift", "shift_null",
                                "separation", "lr", "grad_norm"):
                        curves.append(dict(run_id=item["run_id"], condition=arm, seed=13, epoch=row["epoch"], step=step,
                                           split="motion_train32", metric=key, value=row[key], unit="scalar",
                                           seen_samples=row["samples"], elapsed_seconds=row["elapsed"],
                                           checkpoint_id="final.pt" if step == summary["steps"] else ""))
                previous = row
        if previous is None or previous["step"] != summary["steps"] or previous["samples"] != summary["samples"]:
            raise RuntimeError("full training curve not archived")
        training[arm] = summary
        checked += summary["steps"]
    for arm, item in lock["calibration"].items():
        calibration[arm] = read(RUN / "calibration" / item["run_id"] / "summary.json")
    write_csv(REPORT / "learning_curves.csv", curves)
    return training, calibration, checked


def audit_tables(metrics):
    count = 0
    for filename, scopes in (("aggregate_metrics.csv", ("COMBINED_SEQ", "crowd_three", "other_five")),
                             ("per_sequence_metrics.csv", tuple(metrics[B0]["per_sequence"]))):
        with (REPORT / filename).open() as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(metrics) * len(scopes) or {(r["condition"], r["sequence"]) for r in rows} != {
                (condition, scope) for condition in metrics for scope in scopes}:
            raise RuntimeError("exported condition or sequence coverage mismatch")
        for row in rows:
            condition, scope = row["condition"], row["sequence"]
            record = metrics[condition]
            source = record["COMBINED_SEQ"] if scope == "COMBINED_SEQ" else record[
                "strata" if scope in ("crowd_three", "other_five") else "per_sequence"][scope]
            for metric, value in source.items():
                if float(row[metric]) != value:
                    raise RuntimeError(f"metric precision mismatch: {condition}/{scope}/{metric}")
                count += 1
    return count


def score():
    REPORT.mkdir(parents=True)
    lock = read(RUN / "runtime_lock.json")
    source = read(RUN / "source_audit.json")
    dev = source["sequences"]["dev"]
    metrics, output = official_results(lock, source)
    tax, events = clear(output, metrics, dev)
    gate, details, samples = compare(metrics, tax, events)
    run_metrics(metrics, source, lock)
    exact_fields = audit_tables(metrics)
    write_csv(REPORT / "paired_sequence_deltas.csv", details)
    write_csv(REPORT / "calibration.csv", [
        dict(condition=arm, w_app=c["parameters"][0], high_min=c["parameters"][1], low_min=c["parameters"][2],
             frames=c["frames"], gt=c["gt"], predicted=c["predicted"], idtp_proxy=c["idtp_proxy"],
             matched_idf1_proxy=c["matched_idf1_proxy"], switches_proxy=c["switches_proxy"],
             selected=c["parameters"] == row["selected"], default=c["parameters"] == row["default"]["parameters"])
        for arm, row in ((arm, read(RUN / "calibration" / cfg["run_id"] / "summary.json"))
                         for arm, cfg in lock["calibration"].items()) for c in row["candidates"]
    ])
    training, calibration, checked = train_curves(lock)
    shadow = {}
    for arm, cfg in lock["evaluation"].items():
        shadow[arm] = {}
        for sequence in dev:
            counts = Counter()
            path = RUN / "rollouts" / cfg["run_id"] / f"{sequence}.jsonl"
            with path.open() as stream:
                for line in stream:
                    counters = json.loads(line)["calibration_shadow"]
                    counts.update({name: value for name, value in counters.items() if isinstance(value, int)})
            shadow[arm][sequence] = dict(counts)
    with (REPORT / "cases.jsonl").open("x") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, allow_nan=False) + "\n")
    json_dump(REPORT / "diagnostics.json", dict(gate=gate, clear=tax, visibility_proxy=exposure_proxy(lock, dev),
              calibration_shadow=shadow, shadow_scope="same selected state; no GT and no extra dev8 rollout"))
    json_dump(REPORT / "checks.json", dict(status="PASS", paired_seed=13, evaluated_new_conditions=4,
              expected_new_conditions=4, sequences_per_condition=8, frames_per_condition=7565,
              b0_reused=True, causal_prefixes_reconciled=32, finite_training_steps_checked=checked,
              official_export_fields_exact=exact_fields, clear_matches_official=True,
              independent_reproduction="NOT_RUN"))
    json_dump(REPORT / "run_manifest.json", dict(status="STAGE_E_PENDING", lock=lock, training=training,
              calibration={arm: {key: val for key, val in row.items() if key != "candidates"}
                           for arm, row in calibration.items()}, gate=gate, b0_reused=True))
    shutil.copyfile(PROTOCOL, REPORT / "protocol_snapshot.yaml")


def index_artifacts():
    files = []
    references = [WEIGHTS, WEIGHTS.parent / "vit_b_16.headers", S21 / "official_dev8" / "summary.json",
                  PREVIOUS.parent / "aggregate_metrics.csv"]
    for path in sorted(RUN.rglob("*")) + references:
        if path.is_file() and not path.name.startswith(".") and not path.name.endswith((".partial.npy", ".tmp")):
            if path.name.startswith("export_") and path.suffix == ".log":
                continue
            name = "_".join(path.relative_to(RUN).parts) if path.is_relative_to(RUN) else "reference_" + path.name
            files.append(dict(artifact_id=name, location="server", path=str(path), bytes=path.stat().st_size,
                              role="Archived evidence", sha256=sha256_file(path)))
    for path in sorted(REPORT.iterdir()):
        if path.is_file() and path.name != "artifacts.json":
            files.append(dict(artifact_id=path.name, location="git", path=path.name, bytes=path.stat().st_size,
                              role="Handoff evidence", sha256=sha256_file(path)))
    if len(files) != len({row["artifact_id"] for row in files}):
        raise RuntimeError("duplicate artifact ID")
    json_dump(REPORT / "artifacts.json", dict(files=files))


def handoff(status, text, next_step):
    rel = Path(SPEC["report_directory"])
    p = ROOT / "docs/a2a/LATEST.md"
    active, history = p.read_text().split("\n---\n", 1)
    if "S22b" not in active:
        raise RuntimeError("latest handoff has moved to another experiment")
    p.write_text("# Latest Experiment Handoff\n\n"
                 f"## 当前任务 · S22b 方案 X 第 2 轮（`{status}`）\n\n"
                 f"{text} {next_step} [权威报告](../../{rel}/README.md)\n\n---\n" + history)
    p = ROOT / SPEC["task_document"]
    previous = p.read_text().splitlines(keepends=True)
    previous[2] = f"> 当前执行状态为 **`{status}`**。[报告](../../{rel}/README.md)\n"
    p.write_text("".join(previous))
    with (ROOT / "docs/progress_log.md").open("a") as p:
        p.write(f"\n## 2026-12-07 · S22b {status}\n\n{text} {next_step} [报告](../{rel}/README.md)\n")
    with (ROOT / "reports/README.md").open("a") as p:
        p.write(f"\n- S22b `{status}`。{text} [报告]({rel.relative_to('reports')}/README.md)\n")


def finalize():
    manifest = read(REPORT / "run_manifest.json")
    terminal = read(RUN / "pipeline_result.json")
    gate = manifest["gate"]
    baseline = gate["strongest_control"]
    rows = []
    for arm, item in gate["comparisons"].items():
        primary = item["by_reference"][baseline]
        rows.append(f"{arm} 的 HOTA / AssA 差值为 {primary['deltas']['HOTA']:+.3f} / "
                    f"{primary['deltas']['AssA']:+.3f}，{primary['hota_wins']}/8 段 HOTA 胜出。")
    summary = (f"北京时间 {terminal['ended_at'][11:19]} 完成并停在 Stage E，晋级裁决为 "
               f"**`{gate['status']}`**。最强对照为 `{baseline}`。"
               + "".join(rows) + "S23 未启动。")
    if gate["qualifying_conditions"]:
        next_step = "由研究端复核晋级条件，再单独冻结 S23 协议。"
    else:
        next_step = "按协议关闭方案 X，由研究端在新协议下选择方案 Y 或洁净 CAMEL 路线。"
    with (REPORT / "aggregate_metrics.csv").open() as handle:
        aggregate = [row for row in csv.DictReader(handle) if row["sequence"] == "COMBINED_SEQ"]
    table = ["| 条件 | HOTA | AssA | IDF1 | DetA | IDSW |", "|---|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        table.append(f"| {row['condition']} | " + " | ".join(f"{float(row[key]):.3f}" for key in CORE[:-1])
                     + f" | {row['IDSW']} |")
    (REPORT / "README.md").write_text("# S22b 方案 X 收官验证\n\n" + summary + "\n\n" + "\n".join(table) + "\n\n"
        f"墙钟 {terminal['wall_hours']:.3f} 小时，{terminal['gpu_hours']:.3f} GPUh。"
        + "固定 S21 MOT17CH 检测，使用 ImageNet-1K ViT-B/16 全维度裁切 token。"
          "初次提取在 GPU 子进程启动前因路径类型失败，兼容修复后按同一方案完成。"
          "四组在复用 dev8 各完成 8 段、7,565 帧，B0 复用 S21 正式结果。"
          "样本仅覆盖 seed 13，遮挡指标使用几何代理。\n\n"
        + next_step + " [完整指标](aggregate_metrics.csv) · [逐段指标](per_sequence_metrics.csv)"
          " · [裁决和错误分类](diagnostics.json) · [运行清单](run_manifest.json)\n")
    (REPORT / "EXPERIMENT_AUDIT.md").write_text("# S22b 已执行的确定性检查\n\n"
        "已对照官方源指标、CLEAR 事件、闭环覆盖和逐段截断前缀。"
        "完整性语义审阅待补。[检查](checks.json)\n")
    (REPORT / "CLAIMS_FROM_RESULTS.md").write_text("# S22b 结论范围\n\n" + summary
        + "各组共享源检测与 ImageNet-1K ViT。比较范围为单种子、复用 dev8 和独立闭环；"
          "遮挡误差对账基于 GT 几何代理。机制归因及泛化缺少证据。[诊断](diagnostics.json)\n")
    manifest.update(status="COMPLETED", terminal=terminal)
    json_dump(REPORT / "run_manifest.json", manifest)
    index_artifacts()
    handoff("COMPLETED", summary, next_step)


def partial():
    REPORT.mkdir(parents=True, exist_ok=True)
    terminal = read(RUN / "pipeline_result.json")
    summary = (f"Stage {terminal['stop_stage']} 退出，状态 `{terminal['status']}`。"
               f"原因记录在运行清单。已经保留各阶段证据。")
    for name in ("run_manifest.json", "checks.json"):
        path = REPORT / name
        if not path.exists():
            json_dump(path, dict(status=terminal["status"], terminal=terminal))
    if not (REPORT / "README.md").exists():
        (REPORT / "README.md").write_text("# S22b 阶段记录\n\n" + summary + "\n")
    if not (REPORT / "protocol_snapshot.yaml").exists():
        shutil.copyfile(PROTOCOL, REPORT / "protocol_snapshot.yaml")
    index_artifacts()
    handoff("PARTIAL", summary, "根据失败记录和剩余兼容修复预算决定是否续跑。")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("report export must run without CUDA")
    actions = {"score": score, "finalize": finalize, "partial": partial}
    actions[sys.argv[1]]()
