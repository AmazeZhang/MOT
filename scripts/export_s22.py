#!/usr/bin/env python3
"""Produce official dev8 results, visibility diagnostics and the S22 handoff."""

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from export_s20 import write_csv
from run_s16_stage_a import RAW_DANCE_ROOT
from s22_assets import CONDITIONS,GRID,PROTOCOL,ROOT,RUN,S21,SPEC,json_dump,now,read,sequence_data,sha256_file
from s22_model import numpy_iou
from s22_train import gts,one_to_one

REPORT=ROOT/SPEC["report_directory"]
B0="B0_OCSORT_USEBYTE"
REFERENCE="YOLOX_MOT17CH_TRAIN32_CLEAN__OCSORT_060_USEBYTE"
CROWD=("dancetrack0012","dancetrack0020","dancetrack0044")
ASSETS={}


def add(name,path):
    ASSETS[name]=Path(path)


def official_results(lock,src):
    from run_s15_motip import evaluate_trackers
    dev=src["sequences"]["dev"]
    split=dict(crowd_three=list(CROWD),other_five=sorted(dev.keys()-set(CROWD)))
    for condition,info in lock["evaluation"].items():
        path=RUN/"rollouts"/info["run_id"]/"summary.json"
        summary=read(path)
        got=summary["sequence_results"]
        if (summary["status"]!="COMPLETED" or summary["gt_read"] or set(got)!=set(dev)
                or sum(v["frames"] for v in got.values())!=7565):
            raise RuntimeError("incomplete GT-free dev8 rollout coverage")
        add(info["run_id"]+"_summary",path)
        for seq,row in got.items():
            output=RUN/"trackers"/condition/f"{seq}.txt"
            if row["prefix"]["frames"]!=200 or row["gt_read"] or sha256_file(output)!=row["output_sha256"]:
                raise RuntimeError("prefix or output provenance mismatch")
            add(f"{condition}_{seq}_mot",output)
            add(f"{condition}_{seq}_association",path.parent/f"{seq}.jsonl")
            add(f"{condition}_{seq}_visibility",path.parent/f"{seq}_visibility.npy")
    for seq,row in dev.items():
        dataset=Path(row["image"]["path"])
        if sha256_file(dataset/"gt/gt.txt")!=row["image"]["gt_sha256"]:
            raise RuntimeError("official GT changed after the audit")
    official=RUN/"official_dev8"
    score=evaluate_trackers(RUN/"trackers",list(CONDITIONS),sorted(dev),official,
                            data_root=RAW_DANCE_ROOT/"train",strata=split)
    metrics=official/"summary.json"
    json_dump(metrics,score)
    add("official_trackeval",metrics)
    add("official_seqmap",official/"seqmap.txt")
    for path in sorted((official/"official").glob("*/*")):
        if path.is_file():
            add(path.parent.name+"_"+path.name,path)
    baseline_path=S21/"official_dev8"/"summary.json"
    baseline=read(baseline_path)[REFERENCE]
    expected=SPEC["predecessors"]
    row=baseline["COMBINED_SEQ"]
    if (row["HOTA"],row["AssA"],row["IDSW"])!=(expected["s21_ocsort_byte_hota"],
                                              expected["s21_ocsort_byte_assa"],expected["s21_ocsort_byte_idsw"]):
        raise RuntimeError("S21 B0 reference changed")
    known=(ROOT/SPEC["predecessors"]["s21_report"]).parent/"artifacts.json"
    digest={v["path"]:v["sha256"] for v in read(known)["files"] if v["location"]=="server"}
    if sha256_file(baseline_path)!=digest[str(baseline_path)]:
        raise RuntimeError("S21 B0 TrackEval archive SHA changed")
    add("s21_b0_official_trackeval",baseline_path)
    return score|{B0:baseline},official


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
    b0=read((ROOT/SPEC["predecessors"]["s21_report"]).parent/"diagnostics.json")["clear"]["conditions"][REFERENCE]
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


def comparison(score,tax,events):
    comparator=max(CONDITIONS[:2],key=lambda name:(score[name]["COMBINED_SEQ"]["HOTA"],
                                                score[name]["COMBINED_SEQ"]["AssA"],name))
    spec=SPEC["evaluation_and_gates"]["round1_promotion_gate_to_s23_confirmation"]
    x="X_OUR_FULL"
    final=score[x]["COMBINED_SEQ"]
    core={}
    details=[]
    for other in (B0,*CONDITIONS[:-1]):
        values=score[other]["COMBINED_SEQ"]
        all_delta={m:final[m]-values[m] for m in values}
        per_seq={}
        for seq,vals in score[x]["per_sequence"].items():
            per_seq[seq]={m:vals[m]-score[other]["per_sequence"][seq][m] for m in vals}
            details.append(dict(condition=x,reference=other,sequence=seq,**per_seq[seq]))
        wins=sum(v["HOTA"]>0 for v in per_seq.values())
        overlap_x=tax[x]["combined"]["high_overlap"]
        overlap_other=tax[other]["combined"].get("high_overlap")
        if other==B0 and overlap_other is None:
            overlap_other=tax[B0]["combined"]["high_overlap"]
        passed=dict(hota=all_delta["HOTA"]>=spec["hota_gain_over_strongest_b1_min"],
                    assa=all_delta["AssA"]>=spec["assa_gain_over_strongest_b1_min"],
                    hota_wins=wins>=spec["per_sequence_hota_wins_over_b1_min"],
                    deta=all_delta["DetA"]>=-spec["deta_max_drop_vs_b1"],
                    high_overlap_idsw=overlap_x<overlap_other)
        core[other]=dict(deltas=all_delta,hota_wins=wins,checks=passed,high_overlap_idsw_delta=overlap_x-overlap_other)
    required={comparator,"B1_WHOLEBOX_VIT"}
    b0_progress=core[B0]["deltas"]["HOTA"]>0 and core[B0]["deltas"]["AssA"]>0
    promoted=b0_progress and all(all(core[n]["checks"].values()) for n in required)
    cases=[]
    strata=dict(reference_only=[],full_only=[],both=[])
    for key in events[x].keys()|events[comparator].keys():
        ours,base=events[x].get(key),events[comparator].get(key)
        kind="both" if ours and base else "full_only" if ours else "reference_only"
        seq,frame,gt_id=key
        case_id=hashlib.sha256(f"13:{kind}:{key}".encode()).hexdigest()
        strata[kind].append(dict(case_id=case_id,category=kind,sequence=seq,frame=frame,gt_internal_id=gt_id,
                comparator=comparator,reference=base,full=ours,
                scope="independent closed loops at the same GT/frame, no same-state causal implication"))
    for rows in strata.values():
        cases.extend(sorted(rows,key=lambda row:row["case_id"])[:3])
    return dict(strongest_b1=comparator,compare_required=sorted(required),exceeds_b0_hota_and_assa=b0_progress,
                score_decision="PROMOTION_GATE_MET" if promoted else "PROMOTION_GATE_NOT_MET",
                comparisons=core,case_populations={k:len(r) for k,r in strata.items()}),details,cases


def curves(lock):
    curves=[]
    totals={}
    for condition,arm in lock["training"].items():
        stage=RUN/"train"/arm["run_id"]
        info=read(stage/"summary.json")
        path=stage/"steps.jsonl"
        add(arm["run_id"]+"_steps",path)
        add(arm["run_id"]+"_final",info["checkpoint"])
        add(arm["run_id"]+"_summary",stage/"summary.json")
        totals[condition]=info
        interval=info["steps"]//info["epochs"]
        count=0
        with path.open() as handle:
            for count,line in enumerate(handle,1):
                row=json.loads(line)
                if row["step"]!=count or not all(np.isfinite(v) for v in row.values()):
                    raise RuntimeError("missing/nonfinite train telemetry")
                if count==1 or count%100==0 or count%interval==0 or count==info["steps"]:
                    for key in ("loss","assoc","id","visibility","shift","separation","lr","grad_norm"):
                        curves.append(dict(run_id=arm["run_id"],condition=condition,seed=13,epoch=row["epoch"],step=count,
                                           split="motion_train32",metric=key,value=row[key],unit="scalar",
                                           seen_samples=row["samples"],elapsed_seconds=row["elapsed"],
                                           checkpoint_id="final.pt" if count==info["steps"] else ""))
        if count!=info["steps"] or sha256_file(Path(info["checkpoint"]))!=info["checkpoint_sha256"]:
            raise RuntimeError("training final state or coverage differs")
    write_csv(REPORT/"learning_curves.csv",curves)
    return totals


def score():
    REPORT.mkdir(parents=True)
    lock=read(RUN/"runtime_lock.json")
    src=read(RUN/"source_audit.json")
    dev=src["sequences"]["dev"]
    metrics,official=official_results(lock,src)
    tax,events=clear(official,metrics,dev)
    gate,table,cases=comparison(metrics,tax,events)
    run_metrics(metrics,src,lock)
    write_csv(REPORT/"paired_sequence_deltas.csv",table)
    training=curves(lock)
    proxy=exposure_proxy(lock,dev)
    with (REPORT/"cases.jsonl").open("x") as handle:
        for case in cases:
            handle.write(json.dumps(case,allow_nan=False)+"\n")
    json_dump(REPORT/"diagnostics.json",dict(gates=gate,clear=tax,visibility_proxy=proxy,condition_count=len(metrics)))
    json_dump(REPORT/"checks.json",dict(status="PASS",paired_seed=13,eval_groups_expected=4,eval_groups_completed=4,
              eval_sequences_per_group=8,frames_per_group=7565,causal_prefix_exact_by_sequence=True,
              finite_training_steps=True,capacity_error=lock["base_full_capacity_relative_error"],
              csv_roundtrip_exact=True,clear_matches_official=True,independent_reproduction="NOT_RUN"))
    json_dump(REPORT/"run_manifest.json",dict(status="STAGE_E_PENDING",lock=lock,training=training,
              b0_reused=True,metrics_scope="actual dev8 closed loop and offline GT diagnostics",decision=gate))
    shutil.copyfile(PROTOCOL,REPORT/"protocol_snapshot.yaml")
    json_dump(RUN/"export_paths.json",{key:str(path) for key,path in ASSETS.items()})


def artifact_index():
    for name in ("source_audit","runtime_lock","token_coverage","pipeline_result","extraction_plan","s22_b_static_calibrate_v1"):
        path=RUN/f"{name}.json"
        if path.is_file():
            add(name,path)
    for folder in (RUN/"guards",RUN/"tokens",RUN/"prefix_smoke"):
        for path in folder.rglob("*"):
            if path.is_file() and not path.name.startswith(".") and not path.name.endswith(".partial.npy"):
                add("_".join(path.relative_to(RUN).parts),path)
    rows=[]
    for key,path in sorted(ASSETS.items()):
        rows.append(dict(artifact_id=key,location="server",path=str(path),role="Run evidence",
                         bytes=path.stat().st_size,sha256=sha256_file(path)))
    for path in sorted(REPORT.iterdir()):
        if path.name!="artifacts.json":
            rows.append(dict(artifact_id=path.name,location="git",path=path.name,role="Evidence export",
                             bytes=path.stat().st_size,sha256=sha256_file(path)))
    json_dump(REPORT/"artifacts.json",dict(files=rows))


def handoff(status,summary):
    p=ROOT/"docs/a2a/LATEST.md"
    relative=Path(SPEC["report_directory"])
    groups=p.read_text().split("\n---\n",1)
    if len(groups)!=2 or "S22" not in groups[0]:
        raise RuntimeError("current handoff changed")
    p.write_text("# Latest Experiment Handoff\n\n"
        f"## 当前任务 · S22 方案 X（{status}）\n\n{summary} [报告](../../{relative}/README.md)\n\n---\n"+groups[1])
    task=ROOT/SPEC["task_document"]
    lines=task.read_text().splitlines(keepends=True)
    lines[2]=f"> 当前执行状态为 **`{status}`**。[报告](../../{relative}/README.md)\n"
    task.write_text("".join(lines))
    with (ROOT/"docs/progress_log.md").open("a") as handle:
        handle.write(f"\n## {now()[:10]} · S22 {status}\n\n{summary} [报告](../{relative}/README.md)\n")
    with (ROOT/"reports/README.md").open("a") as handle:
        handle.write(f"\n- S22 `{status}`。{summary} [报告]({relative.relative_to('reports')}/README.md)\n")


def finalize():
    terminal=read(RUN/"pipeline_result.json")
    manifest=read(REPORT/"run_manifest.json")
    manifest.update(status="COMPLETED",terminal=terminal)
    json_dump(REPORT/"run_manifest.json",manifest)
    gate=manifest["decision"]
    core=gate["comparisons"][gate["strongest_b1"]]
    summary=(f"完成 Stage E，裁决为 `{gate['score_decision']}`。"
             f"X 相对 {gate['strongest_b1']} 的 HOTA {core['deltas']['HOTA']:+.3f}、AssA {core['deltas']['AssA']:+.3f}，"
             f"逐视频 HOTA 胜出 {core['hota_wins']}/8。S23 未启动。")
    if gate["score_decision"]=="PROMOTION_GATE_MET":
        action="研究端复核后单独冻结确认实验。"
    else:
        action="研究端复核最强对照和错因后按冻结止损线决定一次有证据的修订或转向。"
    summary+=action
    combined=[row for row in csv.DictReader((REPORT/"aggregate_metrics.csv").open()) if row["sequence"]=="COMBINED_SEQ"]
    lines=["| 条件 | HOTA | AssA | IDF1 | DetA | IDSW |","|---|---:|---:|---:|---:|---:|"]
    for row in combined:
        lines.append("| "+row["condition"]+" | "+" | ".join(f"{float(row[k]):.3f}" for k in ("HOTA","AssA","IDF1","DetA"))+f" | {row['IDSW']} |")
    (REPORT/"README.md").write_text("# S22 方案 X 第一轮验证\n\n"+summary+"\n\n"+"\n".join(lines)+"\n\n"
        +f"总墙钟 {terminal['wall_hours']:.3f} 小时、{terminal['gpu_hours']:.3f} GPUh。"
        +"因 DINOv2 缺少可核实的零重叠证据，按协议使用 S21 冻结多尺度 PAFPN ROI tokens。"
        +"比较范围为种子 13 和已复用 dev8，遮挡可见性只与离线几何代理校核。"
        +"[指标](aggregate_metrics.csv) · [逐段](per_sequence_metrics.csv) · [门与错因](diagnostics.json) · [运行谱系](run_manifest.json)\n")
    (REPORT/"EXPERIMENT_AUDIT.md").write_text("# S22 确定性检查\n\n"
        "源检测缓存与两套划分的哈希、骨干回退、参数配平、100 步短测、逐序列前缀一致及末轮权重 CPU 重载均保留记录。"
        "配对诊断比较独立闭环，GT 在在线推理之后使用。同家族独立语义审阅待补。"
        "[检查](checks.json) · [运行证据](artifacts.json)\n")
    (REPORT/"CLAIMS_FROM_RESULTS.md").write_text("# S22 证据范围\n\n"+summary
        +" 结果范围为固定 S21 检测缓存、PAFPN 回退、单种子与复用 dev8。同家族语义审阅待补。[诊断](diagnostics.json)\n")
    ASSETS.update({k:Path(v) for k,v in read(RUN/"export_paths.json").items()})
    artifact_index()
    handoff("COMPLETED",summary)


def partial():
    REPORT.mkdir(parents=True,exist_ok=True)
    terminal=read(RUN/"pipeline_result.json")
    summary=f"S22 执行在 Stage {terminal['stop_stage']} 退出，状态 `{terminal['status']}`。保留既有尝试和证据，待定位后在协议范围内处理。"
    if not (REPORT/"README.md").exists():
        (REPORT/"README.md").write_text("# S22 阶段记录\n\n"+summary+"\n")
    if not (REPORT/"run_manifest.json").exists():
        json_dump(REPORT/"run_manifest.json",dict(status=terminal["status"],terminal=terminal))
    if not (REPORT/"checks.json").exists():
        json_dump(REPORT/"checks.json",dict(status=terminal["status"],stop=terminal["stop_stage"]))
    shutil.copyfile(PROTOCOL,REPORT/"protocol_snapshot.yaml")
    artifact_index()
    handoff("PARTIAL",summary)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("S22 scoring and export are CPU-only")
    {"score":score,"finalize":finalize,"partial":partial}[sys.argv[1]]()
