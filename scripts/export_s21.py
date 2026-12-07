#!/usr/bin/env python3
"""Score the frozen detector thresholds and OC-SORT policies and export S21."""

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys

import numpy as np

from export_s20 import cache_arrays, write_csv
from run_s16_stage_a import MOTIP_ROOT, RAW_DANCE_ROOT
from run_s21 import PROTOCOL, ROOT, RUN, SPEC, WORLD, json_dump, now, sha256_file
from s21_pipeline import BUDGET, gpu_results, read
import run_s20 as s20

REPORT = ROOT/SPEC["report_directory"]
THRESHOLDS = tuple(SPEC["evaluation_and_gates"]["detection_thresholds_reported"])
POLICIES = SPEC["evaluation_and_gates"]["tracker_baselines_on_same_cache"]
CROWD = ("dancetrack0012","dancetrack0020","dancetrack0044")
TRACK_ROOT = RUN/"trackers"
DET_ROOT = RUN/"threshold_predictions"
A = {}


def add(name,path):
    A[name] = Path(path)


def capture(lock,dev):
    captures = {}
    for condition,arm in lock["arms"].items():
        stage = RUN/"attempts"/arm["eval_run_id"]
        path = stage/"summary.json"
        summary = read(path)
        final = read(RUN/f"{arm['train_run_id']}_verification.json")
        if (summary["run_id"]!=arm["eval_run_id"] or summary["condition"]!=condition
                or summary["scope"]!="dev" or summary["status"]!="COMPLETED" or summary["gt_read_by_inference"]
                or summary["checkpoint_sha256"]!=final["checkpoint_sha256"] or set(summary["sequences"])!=set(dev)
                or summary["input_size"]!=[800,1440] or summary["cache_conf"]!=.10 or summary["nms_iou"]!=.70):
            raise RuntimeError("evaluation does not match frozen scope, checkpoint and policy")
        captures[condition] = summary
        add(arm["eval_run_id"]+"_summary",path)
    return captures


def track_id(condition,policy):
    return f"{condition}__{policy}"


def det_id(condition,threshold):
    return f"{condition}__DET_{threshold:.2f}"


def replay():
    sys.path.insert(0,str(s20.UPSTREAM))
    from trackers.ocsort_tracker.ocsort import OCSort

    lock = read(RUN/"runtime_lock.json")
    dev = read(RUN/"source_audit.json")["dev"]
    for condition,summary in capture(lock,dev).items():
        for seq,info in dev.items():
            recorded = summary["sequences"][seq]
            cache = Path(recorded["path"])
            if recorded["frames"]!=info["frames"] or sha256_file(cache)!=recorded["sha256"]:
                raise RuntimeError("cache changed before scoring")
            arrays = cache_arrays(cache,recorded)
            add(f"{condition}_{seq}_cache",cache)
            for policy in POLICIES:
                name = track_id(condition,policy["name"])
                target = TRACK_ROOT/name/f"{seq}.txt"
                target.parent.mkdir(parents=True,exist_ok=True)
                tracker = OCSort(**{k:v for k,v in policy.items() if k!="name"})
                image_size = (info["height"],info["width"])
                with target.open("x",newline="") as handle:
                    writer = csv.writer(handle,lineterminator="\n")
                    for frame in range(1,info["frames"]+1):
                        dets = arrays.get(frame)
                        tracks = tracker.update(None if dets is None else dets.copy(),image_size,image_size)
                        for x1,y1,x2,y2,track in tracks:
                            if x2>x1 and y2>y1:
                                writer.writerow([frame,int(track),float(x1),float(y1),float(x2-x1),float(y2-y1),1,-1,-1,-1])
                add(f"{name}_{seq}_mot",target)
            for threshold in THRESHOLDS:
                name = det_id(condition,threshold)
                target = DET_ROOT/name/f"{seq}.txt"
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open("x",newline="") as handle:
                    writer = csv.writer(handle,lineterminator="\n")
                    identity = 0
                    for frame,dets in arrays.items():
                        for x1,y1,x2,y2,score in dets[dets[:,4]>=np.float32(threshold)]:
                            identity += 1
                            writer.writerow([frame,identity,float(x1),float(y1),float(x2-x1),float(y2-y1),float(score),-1,-1,-1])
                add(f"{name}_{seq}_detections",target)
    json_dump(RUN/"replay_paths.json",{name:str(path) for name,path in A.items()})


def detector_scores(summaries,dev,strata):
    from export_s17 import COUNTS, DET, extract, frame_metrics
    sys.path.insert(0,str(MOTIP_ROOT/"TrackEval"))
    import trackeval

    count = {seq:info["frames"] for seq,info in dev.items()}
    ids = [det_id(c,t) for c in summaries for t in THRESHOLDS]
    config = dict(GT_FOLDER=str(RAW_DANCE_ROOT/"train"),TRACKERS_FOLDER=str(DET_ROOT),TRACKERS_TO_EVAL=ids,
                  TRACKER_SUB_FOLDER="",BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,
                  SEQ_INFO=count,DO_PREPROC=True,PRINT_CONFIG=False)
    dataset = trackeval.datasets.MotChallenge2DBox(config)
    metric = trackeval.metrics.HOTA(dict(PRINT_CONFIG=False))
    output = {}
    scopes = {seq:[seq] for seq in dev}|{"COMBINED_SEQ":list(dev)}|strata
    for condition,summary in summaries.items():
        for threshold in THRESHOLDS:
            code = det_id(condition,threshold)
            per_sequence = {}
            for seq in dev:
                got = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(code,seq),"pedestrian")
                similarities = got["similarity_scores"]
                if len(similarities)!=count[seq]:
                    raise RuntimeError("detector scoring frame coverage mismatch")
                per_sequence[seq] = metric.combine_sequences({
                    i:frame_metrics(metric,frame) for i,frame in enumerate(similarities)})
            output[code] = {}
            for name,seqs in scopes.items():
                raw = per_sequence[name] if name in dev else metric.combine_sequences({s:per_sequence[s] for s in seqs})
                frames = sum(count[s] for s in seqs)
                seconds = sum(summary["sequences"][s]["detector_seconds"] for s in seqs)
                output[code][name] = dict(frames=frames,
                    metrics=extract(metric,raw,frames,seconds,summary["trainable_parameters"]),
                    trackeval_arrays={key:raw[key].tolist() for key in (*DET,*COUNTS)})
    return output


def clear_diagnostics(official,tracking,dev,conditions):
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    dataset = trackeval_dataset(TRACK_ROOT,official,data_root=RAW_DANCE_ROOT/"train",conditions=list(tracking))
    result = {}
    lookup = {}
    fields = ("idsw","after_gap","newborn_after_gap","high_overlap","both","reacquisitions")
    for name,raw in tracking.items():
        per_seq = {}
        lookup[name] = {}
        for seq in dev:
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,seq),"pedestrian")
            trace = clear_event_trace(data)
            events = trace["idsw_events"]
            if len(events)!=raw["per_sequence"][seq]["IDSW"]:
                raise RuntimeError("CLEAR and official IDSW disagree")
            counters = Counter(idsw=len(events),reacquisitions=len(trace["reacquisition_events"]))
            for event in events:
                gap = event["gap_unmatched_frames"]>0
                newborn = gap and event["tracker_first_seen_this_frame"]
                overlap = event["heavy_gt_overlap_iou030"]
                counters.update(dict(after_gap=int(gap),newborn_after_gap=int(newborn),
                                     high_overlap=int(overlap),both=int(overlap and newborn)))
                lookup[name][seq,event["frame"],event["gt_internal_id"]] = event
            per_seq[seq] = {field:counters[field] for field in fields}
        result[name] = dict(per_sequence=per_seq,combined={field:sum(x[field] for x in per_seq.values()) for field in fields},
                            crowd_three={field:sum(per_seq[s][field] for s in CROWD) for field in fields})
    samples = []
    comparisons = {}
    for condition in conditions:
        reference = track_id(condition,POLICIES[0]["name"])
        for policy in POLICIES[1:]:
            altered = track_id(condition,policy["name"])
            strata = dict(base_only=[],alternative_only=[],both=[])
            for key in lookup[reference].keys()|lookup[altered].keys():
                left,right = lookup[reference].get(key),lookup[altered].get(key)
                group = "both" if left and right else "base_only" if left else "alternative_only"
                case_id = hashlib.sha256(f"13:{altered}:{group}:{key}".encode()).hexdigest()
                seq,frame,gt_id = key
                strata[group].append(dict(case_id=case_id,condition=condition,reference=reference,alternative=altered,
                    stratum=group,sequence=seq,frame=frame,gt_internal_id=gt_id,reference_event=left,alternative_event=right,
                    comparison="independent closed-loop trajectories aligned by sequence, frame and offline GT ID"))
            comparisons[altered] = {k:len(v) for k,v in strata.items()}
            for cases in strata.values():
                samples.extend(sorted(cases,key=lambda item:item["case_id"])[:3])
    return dict(conditions=result,event_presence_comparison=comparisons,
                definitions=dict(newborn_after_gap="IDSW after >=1 unmatched frame to an output ID first seen on the switch frame",
                    high_overlap="IDSW with another visible GT box at IoU >=0.30",both="intersection; categories overlap",
                    units="event counts; all fields describe outcomes of independent rollouts",
                    gt_boundary="offline TrackEval/CLEAR after GT-free cache and tracker replay")),samples


def rows_from_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def gates(det,summaries,dev):
    refs = SPEC["predecessors"]
    s17 = ROOT/refs["s17_report"]
    s20_report = ROOT/refs["s20_report"]
    old17 = {r["sequence"]:float(r["DetA"]) for r in rows_from_csv(s17.parent/"per_sequence_metrics.csv")
             if r["condition"]=="DETR_TRAIN32_CLEAN"}
    old20 = {(r["sequence"],float(r["confidence"])):float(r["DetA"])
             for r in rows_from_csv(s20_report.parent/"per_sequence_metrics.csv")
             if r["detector"]=="YOLOX_TRAIN32_CLEAN" and r["evaluation"]=="detection_only"}
    options = SPEC["evaluation_and_gates"]["foundation_ready_gate_for_s22_route2"]
    if set(old17)!=set(dev) or set(old20)!={(s,t) for s in dev for t in (.30,.60)}:
        raise RuntimeError("historical reference split mismatches S21")
    results = {}
    best = []
    paired = []
    for condition in summaries:
        counts30 = det[det_id(condition,.30)]
        wins = sum(counts30[s]["metrics"]["DetA"]>old17[s] for s in dev)
        checks = {}
        for t in THRESHOLDS:
            row = det[det_id(condition,t)]
            overall = row["COMBINED_SEQ"]["metrics"]["DetA"]
            crowd = row["crowd_three"]["metrics"]["DetA"]
            same = overall >= options["deta_at_0_30_or_0_60_min"] and crowd >= options["crowd_three_deta_min"]
            eligible = t in (.30,.60) and same and wins>=options["per_sequence_deta_wins_over_s17_r50detr_min"]
            checks[f"{t:.2f}"] = dict(deta=overall,crowd_deta=crowd,absolute_pair_pass=same,eligible=eligible)
            if eligible:
                best.append((overall,crowd,condition,t))
            if t in (.30,.60):
                for s in dev:
                    new = row[s]["metrics"]["DetA"]
                    paired.append(dict(condition=condition,sequence=s,confidence=t,s21_deta=new,
                                       s20_deta=old20[s,t],delta_s21_s20=new-old20[s,t],
                                       s17_deta=old17[s] if t==.30 else "",
                                       delta_s21_s17=new-old17[s] if t==.30 else ""))
        results[condition] = dict(wins_vs_s17_at_030=wins,thresholds=checks,
                                  passed=any(item["eligible"] for item in checks.values()))
    selected = max(best) if best else None
    decision = dict(decision="FOUNDATION_GATE_MET" if selected else "FOUNDATION_GATE_NOT_MET",
                    best_condition=selected[2] if selected else None,best_threshold=selected[3] if selected else None,
                    checks=results,selection="absolute metrics must jointly pass at .30 or .60; nominal .30 sequence wins vs S17",
                    requires_pivot=not any(row["thresholds"][f"{t:.2f}"]["absolute_pair_pass"]
                                           for row in results.values() for t in (.30,.60)))
    return decision,paired


def export_metrics(det,track,locked,dev):
    scopes = {"COMBINED_SEQ":list(dev),"crowd_three":list(CROWD),"other_five":sorted(set(dev)-set(CROWD))}
    fields=("HOTA","DetA","AssA","IDF1","DetRe","DetPr","LocA","MOTA","IDSW","TP","FP","FN","Frag",
            "ms_per_frame","trainable_params")
    output = {}
    for basis,sequences in (("aggregate_metrics.csv",scopes),("per_sequence_metrics.csv",{s:[s] for s in dev})):
        rows=[]
        for condition,arm in locked["arms"].items():
            for seq,members in sequences.items():
                common=dict(run_id=arm["eval_run_id"],detector=condition,seed=13,scope_id="motion_dev8",
                            sequence=seq,status="COMPLETED",num_frames=sum(dev[s]["frames"] for s in members))
                for threshold in THRESHOLDS:
                    name=det_id(condition,threshold)
                    vals=det[name][seq]["metrics"]
                    rows.append(dict(common,condition=name,evaluation="detection_only",confidence=threshold,
                                **{key:vals.get(key,"") for key in fields},source_artifact_id="detector_metrics",
                                source_locator=f"{name}/{seq}/metrics",missing_reason="tracking-only fields are not applicable"))
                for policy in POLICIES:
                    name=track_id(condition,policy["name"])
                    source=track[name]
                    group = "strata" if seq in ("crowd_three","other_five") else "per_sequence"
                    vals=source[seq] if seq=="COMBINED_SEQ" else source[group][seq]
                    link=f"{name}/{seq}" if seq=="COMBINED_SEQ" else f"{name}/{group}/{seq}"
                    rows.append(dict(common,condition=name,evaluation="official_closed_loop",confidence=policy["det_thresh"],
                                **{key:vals.get(key,"") for key in fields},source_artifact_id="official_trackeval",
                                source_locator=link,missing_reason="detection-only fields and detector latency are not applicable"))
        if len(rows)!=6*len(sequences)*len(locked["arms"]):
            raise RuntimeError("export matrix incomplete")
        write_csv(REPORT/basis,rows)
        output[basis]=len(rows)
    return output


def learning_curves(locked):
    rows = []
    for condition,arm in locked["arms"].items():
        verification=read(RUN/f"{arm['train_run_id']}_verification.json")
        params=arm["training_config"]
        stride=100
        interval=params["steps_per_epoch"]
        selected=verification["steps_per_rank"]
        sampled={}
        for record in verification["rank_records"]:
            path=Path(record["path"])
            if sha256_file(path)!=record["sha256"]:
                raise RuntimeError("rank log changed before export")
            add(f"{arm['train_run_id']}_rank{record['rank']}",path)
            with path.open() as handle:
                for line in handle:
                    event=json.loads(line)
                    step=event["step"]
                    if step==1 or step%stride==0 or step%interval==0:
                        sampled.setdefault(step,[]).append(event)
        for step,items in sorted(sampled.items()):
            if len(items)!=WORLD:
                raise RuntimeError("incomplete training curves")
            for name in ("loss","grad_norm","lr","iou_loss","l1_loss","conf_loss","cls_loss"):
                rows.append(dict(run_id=arm["train_run_id"],condition=condition,seed=params["seed"],
                                 epoch=items[0]["epoch"],step=step,split="motion_train32",metric=name,
                                 value=statistics.fmean(item[name] for item in items),
                                 unit="lr" if name=="lr" else "L2" if name=="grad_norm" else "native loss",
                                 seen_samples=step*params["batch_global"],
                                 elapsed_seconds=max(item["elapsed_seconds"] for item in items),
                                 checkpoint_id="final.pth" if step==selected else "",selected_for_dev8=step==selected))
    write_csv(REPORT/"learning_curves.csv",rows)
    return len(rows)


def compare_aggregate(det,tracking,conditions):
    refs=SPEC["predecessors"]
    p20=(ROOT/refs["s20_report"]).parent
    p17=(ROOT/refs["s17_report"]).parent
    s17row=next(r for r in rows_from_csv(p17/"aggregate_metrics.csv") if r["condition"]=="DETR_TRAIN32_CLEAN")
    s20rows=[r for r in rows_from_csv(p20/"aggregate_metrics.csv") if r["detector"]=="YOLOX_TRAIN32_CLEAN" and r["sequence"]=="COMBINED_SEQ"]
    previous={(r["evaluation"],float(r["confidence"])):r for r in s20rows}
    rows=[]
    for condition in conditions:
        for t in THRESHOLDS:
            new=det[det_id(condition,t)]["COMBINED_SEQ"]["metrics"]["DetA"]
            comparison=[("S20_CLEAN",previous["detection_only",t]["DetA"])] if t in (.30,.60) else []
            if t==.30:
                comparison.append(("S17_CLEAN",s17row["DetA"]))
            for name,value in comparison:
                rows.append(dict(condition=condition,policy=f"DETECTOR_{t:.2f}",reference=name,metric="DetA",
                                 s21=new,reference_value=float(value),delta=new-float(value)))
        same=track_id(condition,POLICIES[0]["name"])
        for metric in ("HOTA","DetA","AssA","IDF1","IDSW","FP","FN","Frag"):
            new=tracking[same]["COMBINED_SEQ"][metric]
            old=float(previous["official_closed_loop",.60][metric])
            rows.append(dict(condition=condition,policy=POLICIES[0]["name"],reference="S20_CLEAN_OCSORT",
                             metric=metric,s21=new,reference_value=old,delta=new-old))
    write_csv(REPORT/"historical_comparison.csv",rows)


def score():
    from run_s15_motip import evaluate_trackers

    REPORT.mkdir(parents=True)
    lock=read(RUN/"runtime_lock.json")
    source=read(RUN/"source_audit.json")
    dev=source["dev"]
    for seq,info in dev.items():
        path=Path(info["path"])
        if (sha256_file(path/"seqinfo.ini")!=info["seqinfo_sha256"]
                or sha256_file(path/"gt/gt.txt")!=info["gt_sha256"]):
            raise RuntimeError(f"dev8 scoring data changed: {seq}")
    summaries=capture(lock,dev)
    A.update({name:Path(path) for name,path in read(RUN/"replay_paths.json").items()})
    splits=dict(crowd_three=list(CROWD),other_five=sorted(set(dev)-set(CROWD)))
    det=detector_scores(summaries,dev,splits)
    official=RUN/"official_dev8"
    track_names=[track_id(arm,p["name"]) for arm in summaries for p in POLICIES]
    tracking=evaluate_trackers(TRACK_ROOT,track_names,list(dev),official,data_root=RAW_DANCE_ROOT/"train",strata=splits)
    json_dump(RUN/"detection_metrics.json",det)
    json_dump(official/"summary.json",tracking)
    result,paired=gates(det,summaries,dev)
    json_dump(RUN/"foundation_gates.json",result)
    clear,examples=clear_diagnostics(official,tracking,dev,summaries)
    with (REPORT/"cases.jsonl").open("x") as handle:
        for row in examples:
            handle.write(json.dumps(row,allow_nan=False)+"\n")
    sizes=export_metrics(det,tracking,lock,dev)
    curve_rows=learning_curves(lock)
    compare_aggregate(det,tracking,summaries)
    write_csv(REPORT/"paired_detector_comparison.csv",paired)
    json_dump(REPORT/"diagnostics.json",dict(
        foundation=result,clear=clear,detector_strata={k:{s:x[s]["metrics"] for s in splits} for k,x in det.items()},
        tracking_strata={k:x["strata"] for k,x in tracking.items()},
        units={"closed_loop":"TrackEval points 0–100, counts in events or boxes",
               "detection":"Framewise TrackEval HOTA family over 19 IoU thresholds; TP/FP/FN at IoU 0.50"},
        native_oc_sort_note="upstream None behavior retained; use_byte selects scores strictly between 0.10 and 0.60",
    ))
    json_dump(REPORT/"checks.json",dict(status="PASS",gated_train_arms=len(summaries),
              groups_expected=len(summaries)*6,groups_completed=len(summaries)*6,
              dev8_sequences_per_arm=8,dev8_frames_per_arm=7565,zero_gt_in_inference=True,
              exact_metrics_csv_roundtrip=True,clear_idsw_reconciled=True,case_count=len(examples),
              curve_rows=curve_rows,coverage=sizes,semantic_review="PENDING",independent_reproduction="NOT_RUN"))
    shutil.copyfile(PROTOCOL,REPORT/"protocol_snapshot.yaml")
    training={}
    for name,arm in lock["arms"].items():
        path=RUN/f"{arm['train_run_id']}_verification.json"
        info=read(path)
        training[name]=info
        add(arm["train_run_id"]+"_verification",path)
        add(arm["train_run_id"]+"_checkpoint",info["checkpoint"])
        add(arm["train_run_id"]+"_config",arm["config_path"])
    json_dump(REPORT/"run_manifest.json",dict(status="STAGE_E_EXPORT_PENDING",lock=lock,training=training,
              evaluations=summaries,gate=result,tracker_policies=POLICIES,
              checkpoint_selection="final epoch EMA, no dev8 selection within arms",
              baseline_scope="one trained seed and reused motion_dev8; no tracker training",
              comparability="same nominal thresholds for S20 and S17 comparisons; scores/recipes are not calibration matched"))
    for name,path in {
        "source_audit":RUN/"source_audit.json","runtime_lock":RUN/"runtime_lock.json",
        "precision_probe":RUN/"precision_probe.json","train32_coco_json":source["train_coco"]["path"],
        "detector_metrics":RUN/"detection_metrics.json","official_trackeval":official/"summary.json",
        "foundation_gates":RUN/"foundation_gates.json","official_seqmap":official/"seqmap.txt",
    }.items():
        add(name,path)
    for arm,info in source["checkpoint_audit"].items():
        add(arm+"_initialization",info["path"])
    for path in (official/"official").glob("*/*"):
        if path.is_file():
            add(f"{path.parent.name}_{path.name}",path)
    json_dump(RUN/"export_paths.json",{name:str(path) for name,path in A.items()})


def index_artifacts():
    for folder in (RUN/"guarded_attempts",RUN/"preflights"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                name="_".join(path.relative_to(folder).parts)
                add(f"{folder.name}_{name}",path)
    for name in ("pipeline_result","optional_train_cache","runtime_lock","source_audit","precision_probe"):
        path=RUN/f"{name}.json"
        if path.is_file():
            add(name,path)
    for path in RUN.glob("mot17_gdown*"):
        add(path.name,path)
    files = []
    for name,path in sorted(A.items()):
        files.append(dict(artifact_id=name,location="server",path=str(path),role="Run evidence",
                          bytes=path.stat().st_size,sha256=sha256_file(path)))
    for path in sorted(REPORT.iterdir()):
        if path.is_file() and path.name!="artifacts.json":
            files.append(dict(artifact_id=path.name,location="git",path=path.name,role="Report evidence",
                              bytes=path.stat().st_size,sha256=sha256_file(path)))
    assert len({row["artifact_id"] for row in files})==len(files)
    json_dump(REPORT/"artifacts.json",dict(files=files))


def handoff(status,summary):
    rel=Path(SPEC["report_directory"])
    latest=ROOT/"docs/a2a/LATEST.md"
    parts=latest.read_text().split("\n---\n",1)
    if len(parts)!=2 or "S21" not in parts[0]:
        raise RuntimeError("current handoff no longer refers to S21")
    latest.write_text("# Latest Experiment Handoff (`a2a/LATEST`)\n\n"
                      f"## 当前任务 · S21 洁净 YOLOX-X 底座（{status}）\n\n"
                      f"{summary} [权威报告](../../{rel}/README.md)\n\n---\n"+parts[1])
    task=ROOT/SPEC["task_document"]
    lines=task.read_text().splitlines(keepends=True)
    lines[2]=f"> 当前状态为 **`{status}`**。[交接](LATEST.md) · [权威报告](../../{rel}/README.md)\n"
    task.write_text("".join(lines))
    with (ROOT/"docs/progress_log.md").open("a") as handle:
        handle.write(f"\n## {now()[:10]} · S21 {status}\n\n{summary} [报告](../{rel}/README.md)\n")
    with (ROOT/"reports/README.md").open("a") as handle:
        relative=rel.relative_to("reports")
        handle.write(f"\n- S21 `{status}`。{summary} [报告]({relative}/README.md)\n")


def finalize():
    terminal=read(RUN/"pipeline_result.json")
    manifest=read(REPORT/"run_manifest.json")
    if terminal["status"]!="COMPLETED" or terminal["stop_stage"]!="E":
        raise RuntimeError("missing Stage E stop record")
    optional=read(RUN/"optional_train_cache.json")
    gate=manifest["gate"]
    tracking=read(RUN/"official_dev8"/"summary.json")
    A.update({name:Path(path) for name,path in read(RUN/"export_paths.json").items()})
    if optional["status"]=="COMPLETED":
        optional_path=Path(optional["summary_path"])
        optional_summary=read(optional_path)
        add("optional_train_cache_summary",optional_path)
        for seq,row in optional_summary["sequences"].items():
            if sha256_file(Path(row["path"]))!=row["sha256"]:
                raise RuntimeError(f"optional cache changed: {seq}")
            add(f"optional_train_cache_{seq}",row["path"])
    manifest.update(status="COMPLETED",terminal=terminal,optional_train_cache=optional)
    json_dump(REPORT/"run_manifest.json",manifest)
    slots="、".join(f"{name} {arm['training_config']['epochs']} 轮" for name,arm in manifest["lock"]["arms"].items())
    final=(f"于 {terminal['ended_at']} 完成 Stage E，{slots}，"
           f"决定为 `{gate['decision']}`。")
    if gate["requires_pivot"]:
        next_action="冻结协议结束 YOLOX-X 检测调优，交研究端裁决切换骨干或固定现有检测进入路线二。"
    elif gate["decision"]=="FOUNDATION_GATE_MET":
        next_action="通过的候选底座交研究端复核和独立冻结下一阶段。"
    else:
        next_action="绝对门与分视频交叉门的结果交研究端复核。"
    final+=next_action+"S22 未启动。"
    det_headers=["| 条件 | 阈值 | 总体 DetA | 拥挤三段 DetA | 0.30 逐段胜过 S17 |",
                 "|---|---:|---:|---:|---:|"]
    for condition,info in gate["checks"].items():
        for threshold,row in info["thresholds"].items():
            det_headers.append(f"| {condition} | {threshold} | {row['deta']:.3f} | {row['crowd_deta']:.3f} | {info['wins_vs_s17_at_030']}/8 |")
    track_headers=["| 检测流与分配 | HOTA | AssA | IDF1 | IDSW |",
                   "|---|---:|---:|---:|---:|"]
    for name,raw in tracking.items():
        values=raw["COMBINED_SEQ"]
        track_headers.append(f"| {name.replace('__',' / ')} | {values['HOTA']:.3f} | {values['AssA']:.3f} | {values['IDF1']:.3f} | {values['IDSW']} |")
    (REPORT/"README.md").write_text("# S21 洁净 YOLOX-X 底座第二轮与原版 OC-SORT 标定\n\n"+final+"\n\n"
        +"\n".join(det_headers)+"\n\n"
        +"绝对门使用同一个 0.30 或 0.60 阈值同时达到总体 75.0 与拥挤三段 66.0，0.30 逐段比较至少胜出 6/8。"
        +"0.45 只参与报告和固定跟踪对照。各检测臂只在 dev8 推理一次，三种跟踪配置各自独立重放同一个缓存。"
        +"[冻结协议](protocol_snapshot.yaml) · [完整精度](aggregate_metrics.csv)\n\n"
        +"\n".join(track_headers)+"\n\n"
        +f"累计 {terminal['wall_hours']:.3f} 小时、{terminal['gpu_hours']:.3f} GPUh。"
        +f"条件性 train32 缓存状态为 `{optional['status']}`。"
        +"训练和评估限于固定 seed 13 与反复使用的 dev8，无多种子、完整 val/test 或 S22 训练。"
        +"不同初始化臂同时采用不同日程，结果属于配方层面的比较。"
        +"[运行谱系](run_manifest.json) · [历史参照](historical_comparison.csv) · [逐段检测比较](paired_detector_comparison.csv)\n")
    (REPORT/"EXPERIMENT_AUDIT.md").write_text("# S21 确定性执行检查\n\n"
        "已核对初始化 SHA、train32 与 dev8 划分、逐 rank 有限值及末轮 EMA 重载。"
        "在线推理无 GT，离线 TrackEval 和 CLEAR 使用数据集标注。"
        "源出参与 CSV 一致，CLEAR IDSW 与官方统计一致。独立同家族语义审阅待补。"
        "[检查记录](checks.json) · [运行谱系](run_manifest.json)\n")
    (REPORT/"CLAIMS_FROM_RESULTS.md").write_text("# S21 证据范围\n\n"+final
        +"结果限于固定配方和开发集。Byte 对比来自同缓存上的独立闭环。CLEAR 标签描述已发生的事件和重叠，"
        +"尚无同状态反事实与可恢复机会的证据。独立语义审阅待补。"
        +"[门及错因](diagnostics.json) · [完整指标](aggregate_metrics.csv)\n")
    index_artifacts()
    handoff("COMPLETED",final)


def partial():
    REPORT.mkdir(parents=True,exist_ok=True)
    terminal=read(RUN/"pipeline_result.json")
    summary=(f"执行状态为 `{terminal['status']}`，停在 Stage {terminal['stop_stage']}。"
             "保留原始尝试及退出记录，后续仅在冻结门允许时从现有产物恢复。"
             "S22 未启动。")
    (REPORT/"README.md").write_text("# S21 执行记录\n\n"+summary+"\n")
    payload=dict(status=terminal["status"],terminal=terminal,independent_reproduction="NOT_RUN")
    if (REPORT/"run_manifest.json").is_file():
        payload = read(REPORT/"run_manifest.json")|payload
    json_dump(REPORT/"run_manifest.json",payload)
    json_dump(REPORT/"checks.json",dict(status=terminal["status"],incomplete_stage=terminal["stop_stage"],
              metrics_exported=(REPORT/"aggregate_metrics.csv").is_file()))
    shutil.copyfile(PROTOCOL,REPORT/"protocol_snapshot.yaml")
    index_artifacts()
    handoff("PARTIAL",summary)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU export requires empty CUDA visibility")
    {"replay":replay,"score":score,"finalize":finalize,"partial":partial}[sys.argv[1]]()
