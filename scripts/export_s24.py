#!/usr/bin/env python3
"""S24 CPU-only scoring, CLEAR taxonomy, and frozen policy selection."""

from collections import Counter
import hashlib
import os
from pathlib import Path
from statistics import mean
import sys

from s24_assets import B0, B0M, B1, B2, BASE, RECAL, STRICT, ROOT, RUN, SEEDS, SPEC, key, metadata, read, sha256_file


def dump(path, data):
    from run_s16_stage_a import json_dump
    json_dump(path, data)


def score(scope, jobs, label):
    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace
    from run_s16_stage_a import git_output

    head=read(RUN/"source_audit.json")
    official_repo=RUN.parents[1]/"third_party/MOTIP"
    if (git_output(official_repo,"rev-parse","HEAD:TrackEval")!=head["source_software"]["trackeval_tree"]
            or git_output(official_repo,"status","--porcelain","-uno","--","TrackEval")):
        raise RuntimeError("locked TrackEval source changed")
    data=metadata(scope)
    root=Path(data[min(data)]["path"]).parent
    receipts={}
    for job in jobs:
        run=job["run_id"]
        log=read(RUN/"rollouts"/run/"summary.json")
        got=log["sequences"]
        if (log["status"]!="COMPLETE" or log["scope"]!=scope or log["gt_read"] or set(got)!=set(data) or
                any(row["frames"]!=data[s]["frames"] or row["gt_read"] for s,row in got.items())):
            raise RuntimeError(f"rollout coverage differs: {run}")
        for name,row in got.items():
            path=Path(log["trackers"])/f"{name}.txt"
            if sha256_file(path)!=row["sha256"]:
                raise RuntimeError("trajectory changed before score")
            if row["prefix"]:
                prefix="".join(line for line in path.read_text().splitlines(keepends=True) if int(line.split(",",1)[0])<=200)
                if hashlib.sha256(prefix.encode()).hexdigest()!=row["prefix"]["sha256"]:
                    raise RuntimeError("frozen first 200 row prefix changed")
        receipts[run]=log
    gt_hashes={}
    for seq,item in data.items():
        path=Path(item["path"])/"gt/gt.txt"
        gt_hashes[seq]=sha256_file(path)
        if "gt_sha256" in item and gt_hashes[seq]!=item["gt_sha256"]:
            raise RuntimeError("GT differs from locked archive")
    groups=None
    if scope=="sports_val":
        groups={sport:sorted(s for s,row in data.items() if row["sport"]==sport)
                for sport in ("basketball","volleyball","football")}
        if not all(groups.values()):
            raise RuntimeError("sports categories incomplete")
    output=RUN/"official"/label
    names=list(receipts)
    tracker=RUN/"trackers"/scope
    values=evaluate_trackers(tracker,names,sorted(data),output,data_root=root,strata=groups)
    dataset=trackeval_dataset(tracker,output,data_root=root,conditions=names)
    details={}
    for run in names:
        table={}
        for seq in sorted(data):
            sample = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(run,seq),"pedestrian")
            result=clear_event_trace(sample)
            idsw=result["idsw_events"]
            if len(idsw)!=values[run]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError("official CLEAR mismatch")
            count=Counter(idsw=len(idsw),high_overlap=0,after_gap=0,newborn_after_gap=0,both=0,
                          reacquisitions=len(result["reacquisition_events"]))
            for item in idsw:
                gap=item["gap_unmatched_frames"]>0
                new=gap and item["tracker_first_seen_this_frame"]
                ho=item["heavy_gt_overlap_iou030"]
                count.update(high_overlap=int(ho),after_gap=int(gap),newborn_after_gap=int(new),both=int(new and ho))
            table[seq]=dict(count)
        subsets={"COMBINED_SEQ":list(table),**(groups or {})}
        details[run]=dict(per_sequence=table,by_scope={name:{k:sum(table[s][k] for s in seqs)
                        for k in next(iter(table.values()))} for name,seqs in subsets.items()})
    bundle=dict(scope=scope,scores=values,clear=details,receipts=receipts,gt_hashes=gt_hashes,groups=groups)
    dump(output/"bundle.json",bundle)
    return bundle


def assemble(scope):
    plan=read(RUN/"phase_b_plan.json")
    jobs=plan["evaluation"][scope]
    source=read(RUN/"source_audit.json")["base_refs"][scope]
    if sha256_file(Path(source["path"]))!=source["sha256"]:
        raise RuntimeError("immutable S23 comparison output changed")
    original=read(Path(source["path"]))
    current=score(scope,jobs,f"phase_b_{scope}")
    policies={}
    for role in (BASE,RECAL,STRICT):
        sc, clear, loc={}, {}, {}
        if role==BASE:
            for arm in source["arms"]:
                sc[arm]=original["scores"][arm]
                table=original["clear"][arm]
                clear[arm]={"per_sequence":table["per_sequence"],"by_scope":{"COMBINED_SEQ":table["combined"]}}
                loc[arm]=dict(source=source["path"],source_key=arm,source_scope=scope,reused=True)
        for job in jobs:
            if job["preset"]!=role:
                continue
            attempt=job["run_id"]
            arm=key(job["condition"],job["seed"])
            sc[arm]=current["scores"][attempt]
            clear[arm]=current["clear"][attempt]
            loc[arm]=dict(source=str(RUN/"official"/f"phase_b_{scope}"/"bundle.json"),source_key=attempt,
                          source_scope=scope,reused=False)
        policies[role]=dict(scores=sc,clear=clear,locators=loc)
    dump(RUN/f"phase_b_{scope}_comparison.json",policies)


def pooled(preset,condition):
    names=[key(condition,seed) for seed in SEEDS] if condition in (B1,B2) else [key(condition,0)]
    rows=[preset["scores"][name]["COMBINED_SEQ"] for name in names]
    sums={metric:mean(row[metric] for row in rows) for metric in rows[0]}
    sums["high_overlap_idsw"]=mean(preset["clear"][name]["by_scope"]["COMBINED_SEQ"]["high_overlap"] for name in names)
    return sums


def select():
    sets=read(RUN/"phase_b_val_comparison.json")
    old=pooled(sets[BASE],B2)
    scored={}
    qualifying=[]
    for role,slot in sets.items():
        b2,b1,b0m=(pooled(slot,a) for a in (B2,B1,B0M))
        difference={k:b2[k]-b1[k] for k in b1}
        checks=dict(hota_at_least_57p5=b2["HOTA"]>=57.5,hota_gain=difference["HOTA"]>=1.5,
                    assa_gain=difference["AssA"]>=2., high_overlap_vs_matched_b1=difference["high_overlap_idsw"]<0,
                    high_overlap_below_s23_base=b2["high_overlap_idsw"]<old["high_overlap_idsw"])
        if role!=BASE and all(checks.values()):
            qualifying.append(role)
        scored[role]=dict(b2=b2,b1=b1,matched_motion=b0m,paired_delta=difference,checks=checks,
                         delta_high_overlap_vs_s23=b2["high_overlap_idsw"]-old["high_overlap_idsw"],
                         delta_high_overlap_vs_native_b0=b2["high_overlap_idsw"]-
                         pooled(sets[BASE],B0)["high_overlap_idsw"])
    ranking=lambda role:(scored[role]["b2"]["high_overlap_idsw"],-scored[role]["b2"]["HOTA"],role)
    picked=min(qualifying,key=ranking) if qualifying else BASE
    dump(RUN/"phase_b_gate.json",dict(picked=picked,qualifying=qualifying,presets=scored,
         original_high_overlap=old["high_overlap_idsw"],selection_split="val25 for prespecified policy choice",
         calibration_split="train32 four held-out 128-frame suffixes",optional_extra_test_pack=False))
    print("Stage B selected",picked,flush=True)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("official scoring always runs CPU only")
    command=sys.argv[1]
    if command=="select":
        select()
    elif command in ("phase_b_dev","phase_b_val"):
        assemble(command.rsplit("_",1)[-1])
    elif command in ("sports_zero","sports_in"):
        table=read(RUN/f"{command}_plan.json")
        score("sports_val",table,command)
    else:
        raise ValueError(command)
