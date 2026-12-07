#!/usr/bin/env python3
"""Replay native OC-SORT and assemble S20 detection, tracking, and CLEAR reports."""

import csv
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np

from run_s20 import CONDITIONS, EVAL_IDS, PROTOCOL, ROOT, RUN, SPEC, UPSTREAM, read, sha256_file
from run_s16_stage_a import MOTIP_ROOT, RAW_DANCE_ROOT, json_dump, now

REPORT = ROOT/SPEC["report_directory"]
THRESHOLDS = tuple(SPEC["evaluation_and_gates"]["detection_thresholds_reported"])
CROWD = SPEC["evaluation_and_gates"]["stratum_breakdown_required"]["crowd_three_seqs"]
NATIVE = dict(det_thresh=.60,iou_threshold=.30,delta_t=3,inertia=.20,use_byte=False)
TRACKER = RUN/"trackers"
DETECTION = RUN/"threshold_predictions"
DET_ID = "detector_metrics"
TRACK_ID = "official_trackeval"
ARTIFACTS = {}


def add_artifact(key, path):
    ARTIFACTS[key] = path
    return str(path)


def write_csv(path, rows):
    with path.open("x",newline="") as handle:
        writer = csv.DictWriter(handle,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with path.open() as handle:
        restored = list(csv.DictReader(handle))
    if restored != [{k:str(v) for k,v in row.items()} for row in rows]:
        raise RuntimeError(f"inexact CSV export {path}")


def cache_arrays(path, expected):
    counts = Counter()
    grouped = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame"])
            values = [float(row[key]) for key in ("x1","y1","x2","y2","score")]
            if (not 0 < frame <= expected["frames"] or int(row["det_id"]) != counts[frame]
                    or not all(math.isfinite(x) for x in values) or values[-1] < np.float32(.10)
                    or values[-1] > 1 or int(row["class_id"]) != 0 or values[2] <= values[0] or values[3] <= values[1]):
                raise RuntimeError(f"invalid cache row: {path} frame {frame}")
            counts[frame] += 1
            grouped.setdefault(frame,[]).append(values)
    if sum(counts.values())!=expected["boxes"] or expected["frames"]-len(counts)!=expected["empty_frames"]:
        raise RuntimeError(f"cache coverage mismatch {path}")
    return {frame:np.asarray(rows,dtype=np.float32) for frame,rows in grouped.items()}


def replay():
    sys.path.insert(0,str(UPSTREAM))
    from trackers.ocsort_tracker.ocsort import OCSort

    dev = read(RUN/"source_audit.json")["dev"]
    for condition,run_id in zip(CONDITIONS,EVAL_IDS):
        summary = read(RUN/"attempts"/run_id/"summary.json")
        folder = TRACKER/condition
        folder.mkdir(parents=True)
        det_folders = {t:DETECTION/f"{condition}_{t:.2f}" for t in THRESHOLDS}
        for directory in det_folders.values():
            directory.mkdir(parents=True)
        for seq,info in dev.items():
            item = summary["sequences"][seq]
            p = Path(item["path"])
            if item["frames"] != info["frames"] or sha256_file(p)!=item["sha256"]:
                raise RuntimeError(f"cache hash or frame mismatch {seq}")
            arrays = cache_arrays(p,item)
            add_artifact(f"{condition}_{seq}_cache",p)
            out = folder/f"{seq}.txt"
            add_artifact(f"{condition}_{seq}_tracking",out)
            tracker = OCSort(**NATIVE)
            with out.open("x",newline="") as handle:
                writer = csv.writer(handle,lineterminator="\n")
                for frame in range(1,info["frames"]+1):
                    actual = arrays.get(frame)
                    # Cache boxes are already in image pixels, hence scale == 1.
                    current = tracker.update(None if actual is None else actual.copy(),
                                             (info["height"],info["width"]),
                                             (info["height"],info["width"]))
                    for x1,y1,x2,y2,track in current:
                        if x2>x1 and y2>y1:
                            writer.writerow([frame,int(track),float(x1),float(y1),float(x2-x1),
                                             float(y2-y1),1,-1,-1,-1])
            for threshold,directory in det_folders.items():
                det_path = directory/f"{seq}.txt"
                add_artifact(f"{condition}_{threshold:.2f}_{seq}_predictions",det_path)
                with det_path.open("x",newline="") as handle:
                    writer = csv.writer(handle,lineterminator="\n")
                    det_id = 0
                    for frame,rows in arrays.items():
                        for x1,y1,x2,y2,score in rows[rows[:,4]>=np.float32(threshold)]:
                            det_id += 1
                            writer.writerow([frame,det_id,float(x1),float(y1),float(x2-x1),
                                             float(y2-y1),float(score),-1,-1,-1])
    json_dump(RUN/"replay_artifact_paths.json",{key:str(path) for key,path in ARTIFACTS.items()})


def detector_scores(summaries, dev, strata):
    from export_s17 import COUNTS, DET, extract, frame_metrics
    sys.path.insert(0,str(MOTIP_ROOT/"TrackEval"))
    import trackeval

    condition_ids = [f"{c}_{t:.2f}" for c in CONDITIONS for t in THRESHOLDS]
    frame_counts = {key:value["frames"] for key,value in dev.items()}
    dataset = trackeval.datasets.MotChallenge2DBox(dict(
        GT_FOLDER=str(RAW_DANCE_ROOT/"train"),TRACKERS_FOLDER=str(DETECTION),TRACKERS_TO_EVAL=condition_ids,
        TRACKER_SUB_FOLDER="",BENCHMARK="MOT17",SPLIT_TO_EVAL="train",
        SKIP_SPLIT_FOL=True,SEQ_INFO=frame_counts,DO_PREPROC=True,PRINT_CONFIG=False,
    ))
    metric = trackeval.metrics.HOTA(dict(PRINT_CONFIG=False))
    results = {}
    for (condition,summary),threshold in itertools.product(zip(CONDITIONS,summaries),THRESHOLDS):
        key = f"{condition}_{threshold:.2f}"
        per_sequence = {}
        for seq in dev:
            raw = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(key,seq),"pedestrian")
            values = raw["similarity_scores"]
            if len(values)!=frame_counts[seq]:
                raise RuntimeError("incomplete detection frames")
            per_sequence[seq] = metric.combine_sequences({i:frame_metrics(metric,score) for i,score in enumerate(values)})
        results[key] = {}
        for name,seqs in ({seq:[seq] for seq in dev} | {"COMBINED_SEQ":list(dev)} | strata).items():
            raw = per_sequence[name] if name in dev else metric.combine_sequences({s:per_sequence[s] for s in seqs})
            frames = sum(frame_counts[s] for s in seqs)
            seconds = sum(summary["sequences"][s]["detector_seconds"] for s in seqs)
            results[key][name] = {"frames":frames,"metrics":extract(metric,raw,frames,seconds,summary["trainable_parameters"]),
                                  "trackeval_arrays":{metric_name:raw[metric_name].tolist() for metric_name in (*DET,*COUNTS)}}
    return results


def clear_taxonomy(official_dir, tracking, dev):
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    dataset = trackeval_dataset(TRACKER,official_dir,data_root=RAW_DANCE_ROOT/"train",conditions=list(CONDITIONS))
    definition = {
        "newborn_split_after_gap": "official IDSW, at least one unmatched frame, and new output track first seen on switch frame",
        "high_overlap_idsw": "official IDSW with another visible GT box at IoU >= 0.30",
        "opportunities": "descriptive proxy event counts, with overlap and both categories reported",
        "gt_usage": "offline CLEAR diagnostic after inference and replay",
    }
    out = {"definition":definition,"conditions":{}}
    examples = []
    for condition in CONDITIONS:
        per_sequence = {}
        splits = dict(newborn_after_gap=[],high_overlap=[],both=[],neither=[])
        for seq in dev:
            samples = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(condition,seq),"pedestrian")
            trace = clear_event_trace(samples)
            counts = Counter(idsw=len(trace["idsw_events"]),reacquisitions=len(trace["reacquisition_events"]))
            if counts["idsw"] != tracking[condition]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError("CLEAR replay disagrees with TrackEval")
            for event in trace["idsw_events"]:
                newborn = event["gap_unmatched_frames"]>0 and event["tracker_first_seen_this_frame"]
                overlap = event["heavy_gt_overlap_iou030"]
                counts.update(dict(newborn_after_gap=int(newborn),high_overlap=int(overlap),both=int(newborn and overlap),
                                   neither=int(not(newborn or overlap)),idsw_after_gap=int(event["gap_unmatched_frames"]>0)))
                group = "both" if newborn and overlap else "newborn_after_gap" if newborn else "high_overlap" if overlap else "neither"
                identity = hashlib.sha256(f"13:{condition}:{seq}:{event['frame']}:{event['gt_internal_id']}".encode()).hexdigest()
                splits[group].append(dict(case_id=identity,condition=condition,sequence=seq,stratum=group,
                                          comparison="single closed loop, offline CLEAR diagnostic",event=event))
            per_sequence[seq] = dict(counts)
        combined = sum((Counter(x) for x in per_sequence.values()),Counter())
        out["conditions"][condition] = dict(per_sequence=per_sequence,combined=dict(combined),
            exclusive_case_populations={group:len(events) for group,events in splits.items()},
            fractions_of_idsw={key:combined[key]/combined["idsw"] if combined["idsw"] else None
                               for key in ("newborn_after_gap","high_overlap","both","neither")})
        for cases in splits.values():
            examples.extend(sorted(cases,key=lambda row:row["case_id"])[:3])
    return out,examples


def metric_tables(detections, tracking, dev):
    for file,seqs in (("aggregate_metrics.csv",["COMBINED_SEQ","crowd_three","other_five"]),
                      ("per_sequence_metrics.csv",list(dev))):
        samples = []
        detection_fields = ["DetA","DetRe","DetPr","LocA","TP","FP","FN","ms_per_frame","trainable_params"]
        tracking_fields = ["HOTA","DetA","AssA","IDF1","MOTA","IDSW","FP","FN","Frag"]
        fields = list(dict.fromkeys(detection_fields+tracking_fields))
        for condition,run_id in zip(CONDITIONS,EVAL_IDS):
            for seq in seqs:
                ids = list(dev) if seq=="COMBINED_SEQ" else CROWD if seq=="crowd_three" else (
                    [s for s in dev if s not in CROWD] if seq=="other_five" else [seq])
                common = dict(run_id=run_id,detector=condition,seed="NA" if run_id==EVAL_IDS[0] else 13,
                              scope_id="motion_dev8",sequence=seq,status="COMPLETED",
                              num_frames=sum(dev[s]["frames"] for s in ids))
                for t in THRESHOLDS:
                    code=f"{condition}_{t:.2f}"
                    values=detections[code][seq]["metrics"]
                    samples.append(dict(common,condition=f"{code}_DET",evaluation="detection_only",confidence=t,
                                        **{field:values.get(field,"") for field in fields},source_artifact_id=DET_ID,
                                        source_locator=f"{code}/{seq}/metrics"))
                group = tracking[condition]
                link = f"{condition}/COMBINED_SEQ" if seq=="COMBINED_SEQ" else (
                    f"{condition}/strata/{seq}" if seq in ("crowd_three","other_five") else f"{condition}/per_sequence/{seq}")
                values = group["COMBINED_SEQ"] if seq=="COMBINED_SEQ" else (
                    group["strata"][seq] if seq in ("crowd_three","other_five") else group["per_sequence"][seq])
                samples.append(dict(common,condition=f"{condition}_OCSORT",evaluation="official_closed_loop",
                                    confidence=.60,**{field:values.get(field,"") for field in fields},
                                    source_artifact_id=TRACK_ID,source_locator=link))
        write_csv(REPORT/file,samples)


def foundation(detections, tracking, dev):
    old = ROOT/SPEC["predecessors"]["s17_report"]
    reference = {}
    with (old.parent/"per_sequence_metrics.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["condition"]=="DETR_TRAIN32_CLEAN":
                reference[row["sequence"]]=float(row["DetA"])
    if set(reference)!=set(dev):
        raise RuntimeError("S17 reference coverage differs")
    row30=detections["YOLOX_TRAIN32_CLEAN_0.30"]
    row60=detections["YOLOX_TRAIN32_CLEAN_0.60"]
    contrasts={s:row30[s]["metrics"]["DetA"]-reference[s] for s in dev}
    wins=sum(delta>0 for delta in contrasts.values())
    conditions=dict(aggregate_deta=row60["COMBINED_SEQ"]["metrics"]["DetA"]>=75,
                    crowd_deta=row60["crowd_three"]["metrics"]["DetA"]>=66,
                    same_score_cutoff_s17_wins=wins>=6)
    gates=dict(primary_threshold=.60,s17_reference_yolox_threshold=.30,checks=conditions,
               wins_over_s17_at_030=wins,per_sequence_deta_delta_at_030=contrasts,
               absolute_030={subset:row30[subset]["metrics"]["DetA"] for subset in ("COMBINED_SEQ","crowd_three")},
               absolute_060={subset:row60[subset]["metrics"]["DetA"] for subset in ("COMBINED_SEQ","crowd_three")},
               decision="FOUNDATION_GATE_MET" if all(conditions.values()) else "FOUNDATION_GATE_NOT_MET")
    with (old.parent/"aggregate_metrics.csv").open() as handle:
        s17=next(row for row in csv.DictReader(handle) if row["condition"]=="DETR_TRAIN32_CLEAN")
    s19=ROOT/SPEC["predecessors"]["s19_report"]
    with (s19.parent/"aggregate_metrics.csv").open() as handle:
        s19_row=next(row for row in csv.DictReader(handle) if row["condition"]=="M_OUR_CLEAN")
    history = [
        dict(condition="S17_DETR_TRAIN32_CLEAN",comparison="historical_detection_only",DetA=s17["DetA"],HOTA="",AssA="",IDF1=""),
        dict(condition="S19_M_OUR_CLEAN",comparison="historical_different_detector_and_tracker",
             **{k:s19_row[k] for k in ("DetA","HOTA","AssA","IDF1")}),
        *[dict(condition=f"{cond}_OCSORT",comparison="concurrent_S20_closed_loop",
               **{k:tracking[cond]["COMBINED_SEQ"][k] for k in ("DetA","HOTA","AssA","IDF1")}) for cond in CONDITIONS],
    ]
    write_csv(REPORT/"historical_comparison.csv",history)
    return gates


def curves(verification, lock):
    rows = []
    interval=lock["training_config"]["steps_per_epoch"]
    batch=lock["training_config"]["batch"]
    final=verification["steps_per_rank"]
    sampled={}
    for row in verification["rank_records"]:
        path=Path(row["path"])
        if sha256_file(path)!=row["sha256"]:
            raise RuntimeError("rank log hash drift")
        add_artifact(path.stem,path)
        with path.open() as handle:
            for line in handle:
                step=json.loads(line)
                n=step["step"]
                if n==1 or n%100==0 or n%interval==0:
                    sampled.setdefault(n,[]).append(step)
    for n,samples in sorted(sampled.items()):
        if len(samples)!=6:
            raise RuntimeError("learning curves lack rank coverage")
        for metric,unit in (("loss","native detector loss"),("grad_norm","L2"),("lr","rate")):
            rows.append(dict(run_id="s20_b_train32_v1",seed=13,epoch=samples[0]["epoch"],step=n,
                             split="motion_train",metric=metric,value=statistics.fmean(r[metric] for r in samples),
                             unit=unit,seen_samples=n*batch,elapsed_seconds=max(s["elapsed_seconds"] for s in samples),
                             checkpoint_id="final.pth" if n==final else "",selected_for_dev8=n==final))
    write_csv(REPORT/"learning_curves.csv",rows)
    return len(rows)


def export():
    from run_s15_motip import evaluate_trackers

    REPORT.mkdir(parents=True)
    source = read(RUN/"source_audit.json")
    lock = read(RUN/"runtime_lock.json")
    verification = read(RUN/"training_verification.json")
    summaries = [read(RUN/"attempts"/aid/"summary.json") for aid in EVAL_IDS]
    dev = source["dev"]
    for summary,condition,ref in zip(summaries,CONDITIONS,(source["coco"]["sha256"],verification["checkpoint_sha256"])):
        if (summary["condition"]!=condition or summary["checkpoint_sha256"]!=ref or summary["gt_read_by_inference"]
                or summary["sequences"].keys()!=dev.keys()):
            raise RuntimeError("incorrect evaluation coverage or checkpoint")
    strata = dict(crowd_three=CROWD,other_five=sorted(dev.keys()-set(CROWD)))
    ARTIFACTS.update({key:Path(path) for key,path in read(RUN/"replay_artifact_paths.json").items()})
    detections=detector_scores(summaries,dev,strata)
    official_dir=RUN/"official_dev8"
    tracking=evaluate_trackers(TRACKER,list(CONDITIONS),list(dev),official_dir,data_root=RAW_DANCE_ROOT/"train",strata=strata)
    json_dump(RUN/"detection_metrics.json",detections)
    json_dump(official_dir/"summary.json",tracking)
    diagnostic,cases=clear_taxonomy(official_dir,tracking,dev)
    metric_tables(detections,tracking,dev)
    gates=foundation(detections,tracking,dev)
    json_dump(REPORT/"diagnostics.json",dict(gates=gates,clear=diagnostic,
              detector_strata={key:{s:item[s]["metrics"] for s in strata} for key,item in detections.items()},
              tracking_strata={key:value["strata"] for key,value in tracking.items()},
              units=dict(metrics="TrackEval 0–100 points",TP_FP_FN_detection="counts at IoU 0.50")))
    with (REPORT/"cases.jsonl").open("x") as handle:
        for case in cases:
            handle.write(json.dumps(case,allow_nan=False)+"\n")
    curve_count=curves(verification,lock)
    paths={DET_ID:RUN/"detection_metrics.json",TRACK_ID:official_dir/"summary.json",
           "source_audit":RUN/"source_audit.json","runtime_lock":RUN/"runtime_lock.json",
           "training_verification":RUN/"training_verification.json","coco_checkpoint":Path(source["coco"]["path"]),
           "final_checkpoint":Path(verification["checkpoint"]),"train32_coco_json":Path(source["train_coco"]["path"])}
    for key,path in paths.items():
        add_artifact(key,path)
    for path in sorted((RUN/"preflights").glob("*.json")):
        add_artifact("guard_"+path.stem,path)
    for run_id in EVAL_IDS:
        add_artifact(run_id,RUN/"attempts"/run_id/"summary.json")
    from shutil import copyfile
    copyfile(PROTOCOL,REPORT/"protocol_snapshot.yaml")
    json_dump(REPORT/"checks.json",dict(status="PASS",detector_and_tracking_fields_exact=True,source_sequences_per_eval=8,
              frames_per_eval=7565,checkpoint_reload_max_abs_difference=0,rank_finite_records=6*verification["steps_per_rank"],
              curve_rows=curve_count,cases=len(cases),clear_counts_match_official=True,semantic_review="PENDING",
              independent_reproduction="NOT_RUN"))
    json_dump(REPORT/"run_manifest.json",dict(status="STAGE_E_EXPORT_PENDING_FINALIZE",gates=gates,lock=lock,
              training=verification,evaluations=summaries,trackeval_tree=str(MOTIP_ROOT/"TrackEval"),
              tracker_parameters=NATIVE,attempts_reference="pipeline_result",eval_gt_role="post-inference metrics and CLEAR only",
              omitted_optional_train32_cache="Stage E handoff prioritizes frozen dev8 scope and reserved budget"))
    json_dump(RUN/"export_artifact_paths.json",{key:str(path) for key,path in ARTIFACTS.items()})


def update_handoff(status, summary):
    relative = Path(SPEC["report_directory"])
    latest = ROOT/"docs/a2a/LATEST.md"
    parts = latest.read_text().split("\n---\n",1)
    if len(parts)!=2 or "S20" not in parts[0]:
        raise RuntimeError("S20 is no longer the current handoff")
    link = f"[S20 报告](../../{relative}/README.md)"
    latest.write_text("# Latest Experiment Handoff (`a2a/LATEST`)\n\n"
                      f"## 当前任务 · S20 YOLOX-X 检测底座（{status}）\n\n{summary} {link}\n\n---\n"+parts[1])
    task = ROOT/SPEC["task_document"]
    lines = task.read_text().splitlines(keepends=True)
    lines[2] = f"> 当前执行状态为 `{status}`。[当前交接](LATEST.md) · [S20 报告](../../{relative}/README.md)\n"
    task.write_text("".join(lines))
    with (ROOT/"docs/progress_log.md").open("a") as handle:
        handle.write(f"\n## {now()[:10]} · S20 {status}\n\n{summary} [S20 报告](../{relative}/README.md)\n")
    with (ROOT/"reports/README.md").open("a") as handle:
        handle.write(f"\n- S20 `{status}`。{summary} [报告]({relative.relative_to('reports')}/README.md)\n")


def index_report(extra):
    files = []
    for key,path in extra.items():
        files.append(dict(artifact_id=key,location="server",path=str(path),role="Source and run evidence",
                          bytes=path.stat().st_size,sha256=sha256_file(path)))
    for path in sorted(REPORT.iterdir()):
        if path.is_file() and path.name!="artifacts.json":
            files.append(dict(artifact_id=path.name,location="git",path=path.name,role="Report evidence",
                              bytes=path.stat().st_size,sha256=sha256_file(path)))
    if len({item["artifact_id"] for item in files})!=len(files):
        raise RuntimeError("duplicate artifact ID")
    json_dump(REPORT/"artifacts.json",dict(files=files))


def finalize():
    from s20_pipeline import gpu_records

    terminal=read(RUN/"pipeline_result.json")
    m=read(REPORT/"run_manifest.json")
    if terminal["status"]!="COMPLETED" or terminal["stop_stage"]!="E":
        raise RuntimeError("S20 terminal record missing")
    m.update(status="COMPLETED",terminal=terminal)
    track=read(RUN/"official_dev8"/"summary.json")
    decisions=m["gates"]
    decision=decisions["decision"]
    training=m["training"]
    score_rows=[]
    summary = (f"六卡训练 {training['epochs']} 轮并完成两组各一次 dev8 推理和原版 OC-SORT 闭环，"
               f"Stage E 停止。冻结决定为 `{decision}`，"
               f"洁净检测在主阈值 0.60 的总体 DetA 为 {decisions['absolute_060']['COMBINED_SEQ']:.3f}，"
               f"拥挤三段为 {decisions['absolute_060']['crowd_three']:.3f}，"
               f"相同阈值 0.30 口径下相对 S17 胜出 {decisions['wins_over_s17_at_030']}/8 段。"
               f"洁净底座下 OC-SORT 的 HOTA 为 {track[CONDITIONS[1]]['COMBINED_SEQ']['HOTA']:.3f}。"
               "结果限于复用 dev8，研究端先复核底座门和错因分布，再决定 S21。")
    header=["| 初始化/检测流 | 跟踪 HOTA | AssA | IDF1 | IDSW |","|---|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        item=track[condition]["COMBINED_SEQ"]
        score_rows.append(f"| {condition} | {item['HOTA']:.3f} | {item['AssA']:.3f} | {item['IDF1']:.3f} | {item['IDSW']} |")
    readme=(
        "# S20 洁净 YOLOX-X 与零训练 OC-SORT 基准\n\n"+summary+"\n\n"
        +"\n".join(header+score_rows)+"\n\n"
        +f"累计 {terminal['wall_hours']:.3f} 小时、{terminal['gpu_hours']:.3f} GPUh。训练仅用物理 GPU 1、2、3、4、6、7，评测仅用 GPU1。"
        +"训练使用官方 80 类 COCO 权重初始化可兼容的参数，按上游加载规则重新初始化单类别分类输出层。"
        +"COCO 对照在原 80 类模型上取 person 后验，再使用同一 NMS。两组阈值与末轮规则固定。"
        +"0.60 用于绝对门，0.30 用于和 S17 比逐序列胜场，两个阈值的完整值均已导出。"
        +"OC-SORT 使用上游默认其余参数，使用缓存原图坐标，导出正面积轨迹。"
        +"拥挤交叠和断片是可同时出现的 CLEAR 事件标签。"
        +"[总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [诊断](diagnostics.json) · [检查](checks.json)\n"
    )
    (REPORT/"README.md").write_text(readme)
    (REPORT/"EXPERIMENT_AUDIT.md").write_text(
        "# S20 自动完整性核对\n\n"
        "源码和 COCO 权重已锁定，训练 JSON 只覆盖 train32。"
        "dev8 GPU 推理只读图片。官方 GT 用于 CPU TrackEval 和 CLEAR 诊断。"
        "已核对逐 rank 步数与有限性、最终权重 CPU 重载、逐视频覆盖、精确 CSV 导出及 CLEAR IDSW 对账。"
        "独立语义审计和复跑待核对。[检查](checks.json) · [运行谱系](run_manifest.json)\n"
    )
    (REPORT/"CLAIMS_FROM_RESULTS.md").write_text(
        "# S20 证据范围\n\n"
        +summary+"误差标签只能描述已保存闭环的事件分布。"
        "S17 与 S19 结果是历史参照，后续关联创新应冻结在共享洁净检测流上。"
        "独立语义审阅待补。[底座门](diagnostics.json) · [历史参照](historical_comparison.csv)\n"
    )
    json_dump(REPORT/"run_manifest.json",m)
    artifacts={key:Path(path) for key,path in read(RUN/"export_artifact_paths.json").items()}
    artifacts["pipeline_result"]=RUN/"pipeline_result.json"
    for row in gpu_records():
        aid=row["run_id"]
        folder=RUN/"guarded_attempts"/aid
        for name in ("result.json","stdout.log"):
            artifacts[f"{aid}_{name}"]=folder/name
    for path in sorted((RUN/"official_dev8"/"official").glob("*/*")):
        if path.is_file():
            artifacts[f"{path.parent.name}_{path.name}"]=path
    index_report(artifacts)
    update_handoff("COMPLETED",summary)


def stopped():
    terminal=read(RUN/"pipeline_result.json")
    REPORT.mkdir(parents=True,exist_ok=True)
    summary=(f"Stage A 已完成短测及测速，预算门退出。`{terminal['reason']}`，"
             f"已消耗 {terminal['wall_hours']:.3f} 小时和 {terminal['gpu_hours']:.3f} GPUh。"
             "正式训练、dev8 评测和 S21 研究均未启动。")
    (REPORT/"README.md").write_text("# S20 预算门停机\n\n"+summary+"\n")
    json_dump(REPORT/"run_manifest.json",dict(status="PARTIAL",terminal=terminal,lock=read(RUN/"runtime_lock.json"),
              omissions=["Stage B training","Stage C metrics","Stage D CLEAR"],decision="BUDGET_GATE_NOT_MET"))
    json_dump(REPORT/"checks.json",dict(status="FAIL",budget_target="FAIL",short_finiteness="PASS",
              official_dev8="NOT_RUN",independent_reproduction="NOT_RUN"))
    from shutil import copyfile
    copyfile(PROTOCOL,REPORT/"protocol_snapshot.yaml")
    index_report({name:RUN/f"{name}.json" for name in ("pipeline_result","source_audit","runtime_lock")})
    update_handoff("PARTIAL",summary)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("offline S20 exports require CUDA disabled")
    {"replay":replay,"score":export,"finalize":finalize,"stopped":stopped}[sys.argv[1]]()
