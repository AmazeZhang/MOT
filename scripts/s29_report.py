#!/usr/bin/env python3
"""Factual S29 engineering/running/final exports; scientific claim reviews remain separate."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from s29_common import ROOT, RUN, REPORT, PROTOCOL, SPEC, ZERO, BASE, OURS, ARMS, read, sha, write, now, guard
from s29_scoring import POLICIES, name

METRICS=('HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','Frag')
SCOPE='dancetrack_val25_s29_det050_new050'
FIELDS=('run_id','condition','seed','scope_id','sequence','status','num_frames',*METRICS,
        'source_artifact_id','source_locator','missing_reason','assignment_protocol','high_overlap_idsw','after_gap_idsw')


def csv_write(path,fields,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def metrics_export(bundle,source_id):
    val=read(RUN/'input_inventory.json')['sequences']['val']
    aggregate,per_seq=[],[]
    for arm in (ZERO,*ARMS):
        for policy in POLICIES:
            condition=name(arm,policy)
            if condition not in bundle['scores']: continue
            data=bundle['scores'][condition]
            for seq,m in [('COMBINED_SEQ',data['COMBINED_SEQ']),*sorted(data['per_sequence'].items())]:
                counts=bundle['clear'][condition]['combined'] if seq=='COMBINED_SEQ' else bundle['clear'][condition]['per_sequence'][seq]
                row=dict(run_id=condition,condition=arm,seed='NA' if arm==ZERO else 13,scope_id=SCOPE,sequence=seq,
                    status='COMPLETED',num_frames=25508 if seq=='COMBINED_SEQ' else val[seq]['frames'],
                    **{k:m[k] for k in METRICS},source_artifact_id=source_id,
                    source_locator=f'scores/{condition}/'+('COMBINED_SEQ' if seq=='COMBINED_SEQ' else f'per_sequence/{seq}'),
                    missing_reason='',assignment_protocol=policy,high_overlap_idsw=counts['high_overlap'],after_gap_idsw=counts['after_gap'])
                (aggregate if seq=='COMBINED_SEQ' else per_seq).append(row)
    csv_write(REPORT/'aggregate_metrics.csv',FIELDS,aggregate)
    csv_write(REPORT/'per_sequence_metrics.csv',FIELDS,per_seq)
    return aggregate,per_seq


def curves():
    rows=[]
    for path in sorted((RUN/'attempts').glob('*/rank*.jsonl')):
        values=[json.loads(line) for line in path.read_text().splitlines() if line]
        smoke='_a_50_' in path.parent.name
        arm=OURS if OURS in path.parent.name else BASE
        for i,r in enumerate(values):
            if not (smoke or i==0 or i==len(values)-1 or r['step']%100==0 or values[i+1]['epoch']!=r['epoch']): continue
            rows.append(dict(run_id=path.parent.name,condition=arm,seed=13,rank=int(path.stem.removeprefix('rank')),
                stage='A_SMOKE' if smoke else 'B_FIT',epoch=r['epoch'],step=r['step'],split='train40',
                loss=r['loss'],native_id_loss=r.get('native_id_loss',''),visibility=r.get('visibility',''),
                separation=r.get('separation',''),residual_ratio=r.get('residual_ratio',''),
                out_proj_norm=r.get('out_proj_norm',''),detr_grad_norm=r['detr_grad_norm'],
                tracking_grad_norm=r['tracking_grad_norm'],lr_groups=json.dumps(r['lr_groups']),
                elapsed_seconds=r['seconds'],source_locator=f'{path}:step={r["step"]}'))
    if rows: csv_write(REPORT/'learning_curves.csv',list(rows[0]),rows)


def decision(bundle):
    p='hungarian_030'
    z,b,v=(bundle['scores'][name(arm,p)]['COMBINED_SEQ'] for arm in (ZERO,BASE,OURS))
    rule=SPEC['evaluation_and_gates']['promotion_gate_to_s30_multiseed_and_test35']
    delta=dict(hota_vs_base=v['HOTA']-b['HOTA'],assa_vs_base=v['AssA']-b['AssA'],
        deta_vs_base=v['DetA']-b['DetA'],hota_vs_same_policy_zero=v['HOTA']-z['HOTA'])
    checks=dict(absolute_hota=v['HOTA']>=rule['vda_ft_min_val25_hota'],
        hota_vs_base=delta['hota_vs_base']>=rule['vda_minus_base_ft_hota_min'],
        assa_vs_base=delta['assa_vs_base']>=rule['vda_minus_base_ft_assa_min'],
        deta_regression=delta['deta_vs_base']>=rule['deta_regression_max_vs_base_ft'],
        hota_vs_same_policy_zero=delta['hota_vs_same_policy_zero']>=rule['vda_minus_official_zero_ft_hota_min'])
    per=[]
    for seq in bundle['sequences']:
        left=bundle['scores'][name(BASE,p)]['per_sequence'][seq]
        right=bundle['scores'][name(OURS,p)]['per_sequence'][seq]
        per.append(dict(sequence=seq,**{k:right[k]-left[k] for k in METRICS}))
    return dict(primary_protocol=p,det_thresh=.50,newborn_thresh=.50,
        numerical_promotion_gate_passed=all(checks.values()),checks=checks,thresholds=rule,
        observed=dict(official_zero=z,base=b,vda=v),differences=delta,
        official_reference=dict(hota=z['HOTA'],source='official/baseline/bundle.json',same_policy=True),
        historical_s16=dict(hota=64.52034115791321,det=.30,newborn=.60,used_as_reference=False),
        per_sequence=per,wins=sum(r['HOTA']>0 for r in per),ties=sum(r['HOTA']==0 for r in per),
        losses=sum(r['HOTA']<0 for r in per),median_delta=float(np.median([r['HOTA'] for r in per])),
        worst_sequence=min(per,key=lambda r:r['HOTA']),
        next_action='research-side review only; no automatic S30, multiseed, test35, SportsMOT, upload or commit',
        semantic_claim_review='NOT_RUN_PENDING_FRESH_REVIEW')


def cases(bundle):
    events=read(RUN/'official/final/clear_events.json')
    left,right=(name(a,'hungarian_030') for a in ARMS)
    candidates={k:[] for k in ('base_switch_only','vda_switch_only','both_switch')}
    for seq in bundle['sequences']:
        base={(e['frame'],e['gt_internal_id']):e for e in events[left][seq]['idsw_events']}
        vda={(e['frame'],e['gt_internal_id']):e for e in events[right][seq]['idsw_events']}
        for anchor in base.keys()|vda.keys():
            group='both_switch' if anchor in base and anchor in vda else 'base_switch_only' if anchor in base else 'vda_switch_only'
            order=hashlib.sha256(f'13/{seq}/{anchor}'.encode()).hexdigest()
            candidates[group].append((order,seq,anchor,base.get(anchor),vda.get(anchor)))
    exported=[]
    for group,items in candidates.items():
        for order,seq,(frame,gt),a,b in sorted(items)[:3]:
            case_id=f'{group}_{order[:12]}'
            evidence={}
            for arm,condition,event in ((BASE,left,a),(OURS,right,b)):
                mot=RUN/'val_trackers'/condition/f'{seq}.txt'
                trace=RUN/'decision_traces'/arm/f'{seq}.jsonl'
                selected=[]
                with trace.open() as stream:
                    for line in stream:
                        record=json.loads(line)
                        if abs(record['frame']-frame)<=2: selected.append(record)
                        if record['frame']>frame+2:break
                snippets=[row for row in mot.read_text().splitlines() if abs(int(row.split(',',1)[0])-frame)<=2]
                evidence[arm]=dict(clear_switch=event,mot_rows=snippets,decision_trace=selected,
                    missing_trace_reason=None if selected else 'No predicted-overlap>=0.30 frame in this window; logging is not GT-triggered')
            target=REPORT/'evidence'/f'{case_id}.json'
            write(target,dict(sequence=seq,frame=frame,gt_internal_id=gt,gt_box_xywh=(a or b)['gt_box_xywh'],branches=evidence,
                all_frame_switches={condition:[e for e in events[condition][seq]['idsw_events'] if e['frame']==frame] for condition in (left,right)}))
            exported.append(dict(case_id=case_id,run_id=right,baseline_run_id=left,scope_id=SCOPE,condition=OURS,seed=13,
                sequence=seq,frame_start=max(1,frame-2),frame_end=frame+2,comparison_type='independent_rollouts',
                gt_role='offline official CLEAR and GT-box anchor only',sampling_stratum=group,sampling_rank_key=order,
                mapping='identical per-frame GT-ID/box signatures; detector indices and permanent tracker IDs remain branch-local',
                baseline_pairs=a,method_pairs=b,evidence=str(target.relative_to(REPORT)),
                interpretation='switch-event presence only; absence may include unmatched GT, not proved correct recovery',
                collateral_identity_accounting='all same-frame switch events in evidence; complete per-sequence IDSW/FP/FN/Frag in CSV',
                same_state_causal_attribution=False))
    with (REPORT/'cases.jsonl').open('w') as stream:
        for row in exported:stream.write(json.dumps(row,allow_nan=False)+'\n')
    return dict(rule='seed13 SHA256 order; at most3 per descriptive event-presence stratum',
        strata_total_counts={k:len(v) for k,v in candidates.items()},exported_cases=len(exported),
        unit='unique sequence/frame/GT-identity switch-event union; not independent replicated trials')


def artifacts():
    files=[]
    def add(path,location,role,artifact_id=None):
        digest=sha(path)
        aliases={REPORT/'runtime_lock.json':'S29_RUNTIME_LOCK',
                 REPORT/'dirty_source_record.json':'S29_DIRTY_SOURCE_RECORD',
                 RUN/'preflight.json':'S29_PREFLIGHT'}
        artifact_id=artifact_id or aliases.get(path)
        files.append(dict(artifact_id=artifact_id or 'sha256:'+digest,location=location,
            path=str(path.relative_to(ROOT)) if location=='git' else str(path),bytes=path.stat().st_size,
            sha256=digest,role=role,access='Git' if location=='git' else 'server data disk'))
    for path in sorted(REPORT.rglob('*')):
        if path.is_file() and path.name!='artifacts.json':add(path,'git','report evidence')
    live={'status.json','pipeline_v1.log','s29_a_running_handoff.log','s29_e_report.log','s29_e_verification.log',
          'controller_a.log','controller_a_retry1.log'}
    for path in sorted(RUN.rglob('*')):
        if not path.is_file() or path.is_symlink() or path.name in live or path.name.startswith('.'):continue
        aid='S29_OFFICIAL_FINAL' if path==RUN/'official/final/bundle.json' else 'S29_OFFICIAL_BASELINE' if path==RUN/'official/baseline/bundle.json' else None
        add(path,'server','raw immutable attempt/input lock/source/metric evidence',aid)
    write(REPORT/'artifacts.json',dict(files=files))


def handoff(mode,d=None):
    latest=ROOT/'docs/a2a/LATEST.md'
    text=latest.read_text()
    history=text[text.index('<!-- S28_RUNTIME_HANDOFF -->'):]
    if mode=='running':
        lock=read(RUN/'runtime_lock.json')['choices']
        stage=f'Stage A已通过，锁定{lock["epochs"]}轮/{lock["steps_per_arm"]}步每臂，正在依次执行六卡BASE与VDA联合微调，之后自动双协议val25/画像/导出后停止。'
    else:
        stage=f'Stage E已完成并停止，数值晋级门={d["numerical_promotion_gate_passed"]}；主协议VDA相对BASE ΔHOTA={d["differences"]["hota_vs_base"]:+.6f}、ΔAssA={d["differences"]["assa_vs_base"]:+.6f}。语义完整性与结论审阅待补。'
    content=f'''## 当前任务 · S29（{'RUNNING_STAGE_B' if mode=='running' else 'COMPLETED_STAGE_E'}）

{stage}

用户授权协议v2，三组统一det/newborn=0.50/0.50；主hungarian@0.30、副object-max@0.20。历史S16的64.520使用0.30/0.60，仅作背景；相对官方+0.8门使用本轮同阈值ZERO_FT实测值。GPU0/5全程排除；不自动开启S30、多seed、test35、SportsMOT或commit/push。

[权威报告](../../{SPEC['report_directory']}/README.md) · [冻结协议](../../{PROTOCOL.relative_to(ROOT)})

'''
    latest.write_text('# Latest Experiment Handoff\n\n'+content+history)
    task=ROOT/SPEC['task_document']
    document=task.read_text()
    start=document.index('> 当前状态')
    end=document.index('\n',start)
    task.write_text(document[:start]+'> 当前状态：**`'+('RUNNING_STAGE_B' if mode=='running' else 'COMPLETED_STAGE_E')+'`**。'+stage+'[当前交接](LATEST.md)'+document[end:])
    marker=f'<!-- S29_{mode.upper()}_HANDOFF -->'
    progress=ROOT/'docs/progress_log.md'
    if marker not in progress.read_text():
        with progress.open('a') as stream:stream.write(f'\n{marker}\n## {now()[:10]} · S29 {mode}\n\n{stage} 同阈值官方基线与原S16分开记载。证据路径{RUN}，下一步'+
            ('保持当前作业运行，不重复启动。' if mode=='running' else '仅研究端复核报告及待补语义审阅，不扩大实验。')+f' [报告](../{SPEC["report_directory"]}/README.md)\n')
    index=ROOT/'reports/README.md'
    if marker not in index.read_text():
        index.write_text(marker+f'\nS29 {mode}：{stage} [报告]({SPEC["report_directory"].removeprefix("reports/")}/README.md)\n\n'+index.read_text())


def export(mode):
    if mode=='index':artifacts();return
    REPORT.mkdir(parents=True,exist_ok=True)
    for source in (ROOT/'docs/templates/report_bundle').iterdir():
        if source.is_file() and source.name not in ('README.md','FIELDS.md','case_template.json') and not (REPORT/source.name).exists():
            shutil.copyfile(source,REPORT/source.name)
    for filename in ('runtime_lock.json','stage_a_gate.json','evaluation_resolution.json','dirty_source_record.json',
                     'full_epoch_schedule.json','execution_complete.json'):
        if (RUN/filename).exists():shutil.copyfile(RUN/filename,REPORT/filename)
    shutil.copyfile(RUN/'protocol_runtime.yaml',REPORT/'protocol_snapshot.yaml')
    bundle=read(RUN/('official/final/bundle.json' if mode=='final' else 'official/baseline/bundle.json'))
    agg,per=metrics_export(bundle,'S29_OFFICIAL_FINAL' if mode=='final' else 'S29_OFFICIAL_BASELINE')
    curves()
    d=decision(bundle) if mode=='final' else None
    if d:write(REPORT/'decision.json',d)
    profiles=[]
    for arm in (ZERO,*ARMS):
        path=RUN/'profiles'/f'{arm}.json'
        if path.exists():profiles.append(read(path))
    if profiles:csv_write(REPORT/'efficiency_frontier.csv',list(profiles[0]),profiles)
    sample=cases(bundle) if mode=='final' else dict(status='NOT_RUN_UNTIL_FINAL')
    limits=['Only seed13 and repeatedly exposed DanceTrack val25; no hidden-test or second-benchmark evidence inS29.',
        'Full model is jointly fine-tuned: comparison measures an adapter+auxiliary-loss bundle, not an isolated visibility mechanism.',
        'Visibility targets are GT-geometry proxies and cut-paste labels, not official human visibility annotations.',
        'Cases and branch scores are independent-rollout diagnostics; missing switch is not proof of correct identity recovery.',
        'S16 historical .30/.60 baseline is not comparable as the numerical reference for S29 .50/.50.',
        'FPS includes CPU preprocessing+H2D+deployment compute, excludes image-file decode and diagnostic trace serialization.',
        'Fresh semantic integrity and result-to-claim review is pending; export reconciliation is not independent experiment reproduction.']
    write(REPORT/'diagnostics.json',dict(status='COMPLETED' if mode=='final' else 'PARTIAL',comparison_type='independent_rollouts',
        definitions=dict(high_overlap='official CLEAR IDSW whose GT box has same-frame neighbor IoU>=0.30',
            after_gap='official CLEAR IDSW after one or more unmatched frames',trace='all primary-policy frames with predicted box overlap>=0.30; no inference GT'),
        clear_combined={k:v['combined'] for k,v in bundle['clear'].items()},case_sampling=sample,
        gt_alignment='identical preprocessed GT IDs and boxes across conditions, verified by per-frame signatures',
        unit_of_analysis='video and fixed training seed; event windows are correlated descriptive evidence',limitations=limits))
    attempts=[]
    for p in sorted((RUN/'guards').glob('*/result.json')):
        attempts.append(dict(result=read(p),launch=read(p.with_name('launch.json')) if p.with_name('launch.json').exists() else None))
    lock=read(RUN/'runtime_lock.json')
    manifest=read(ROOT/'docs/templates/report_bundle/run_manifest.json')
    manifest.update(experiment_id=SPEC['protocol_id'],status='COMPLETED' if mode=='final' else 'RUNNING',stage='E' if mode=='final' else 'B',
        created_at=now(),decision='PENDING_RESEARCH_REVIEW' if mode=='final' else 'CONTINUE_AUTHORIZED_STAGES',
        decision_reason='frozen numerical gates reported separately from pending semantic claim judgment',
        protocol=dict(path='protocol_snapshot.yaml',sha256=sha(RUN/'protocol_runtime.yaml'),frozen_at=lock['at'],
            known_results_at_freeze=['bounded engineering smoke','fixed official ZERO_FT baseline, not used for model/threshold selection'],
            amendments=SPEC.get('amendments',[])),code=dict(commit=lock['code_commit'],dirty=True,
            source_index_artifact_id='S29_RUNTIME_LOCK',dirty_patch_artifact_id='S29_DIRTY_SOURCE_RECORD',
            evaluator='MOTIP pinned TrackEval HOTA/CLEAR/Identity',exporter=sha(Path(__file__))),
        inputs=dict(dataset='DanceTrack train40 / val25',split_manifest='input_inventory.json',split_sha256=sha(RUN/'input_inventory.json'),
            initial_checkpoint_sha256=read(RUN/'preflight.json')['checkpoint_sha256'],gt_usage='train supervision; val offline metrics/diagnostics only; no inference GT'),
        scopes=[dict(scope_id=SCOPE,sequences=bundle['sequences'],frames=25508,frame_range='1..seqLength',prior_val_exposure=True)],
        conditions=[dict(arm=arm,policy=p,seed='NA' if arm==ZERO else 13,det=.50,newborn=.50) for arm in (ZERO,*ARMS) for p in POLICIES],
        planned_runs=dict(training_arms=2,seed=13,val25_conditions=6,sequences_per_condition=25),attempts=attempts,
        authoritative_evaluations=dict(baseline=str(RUN/'official/baseline/bundle.json'),final=str(RUN/'official/final/bundle.json') if mode=='final' else None),
        metric_contract=dict(ratio_scale='0..100 points; MOTA may be negative',counts='integer',aggregation='official COMBINED_SEQ',tie_tolerance=0.),
        training=dict(lock['choices'],gradient_clipping_detail='native separate DETR/other norms, max0.1 each'),
        environment_artifact_id='S29_PREFLIGHT',resources=guard.resources(),
        omissions=[dict(file='EXPERIMENT_AUDIT.md',reason='fresh-agent semantic integrity review pending'),
            dict(file='CLAIMS_FROM_RESULTS.md',reason='fresh-agent claim review pending')],limitations=limits,
        next_action='research-side review only' if mode=='final' else 'complete frozen B-C-D-E automatically and stop')
    write(REPORT/'run_manifest.json',manifest)
    write(REPORT/'input_inventory.json',read(RUN/'input_inventory.json'))
    write(REPORT/'checks.json',dict(checks=[
        dict(name='official weights, upstream commit, train40/val25 GT/frame hashes, disjoint scope',status='PASS',evidence='preflight.json'),
        dict(name='step0 bit identity, physical prefix, capacity and six-rank50 finite/nonzero gradients',status='PASS',evidence='engineering_gate.json; step0_gate.json'),
        dict(name='user-authorized .50/.50 policy and same-policy official reference',status='PASS',evidence='evaluation_resolution.json; stage_a_gate.json'),
        dict(name='baseline dual protocols 2x25 coverage',status='PASS',evidence='official/baseline/bundle.json'),
        dict(name='full fit, exact updates/sample schedule, CPU reload, final dual eval/prefix',status='PASS' if mode=='final' else 'NOT_RUN',evidence='attempts/; full_fit/; eval_receipts/'),
        dict(name='metric export/source equality, coverage and artifact hashes',status='NOT_RUN',evidence='verify_s29_report.py scheduled after final export'),
        dict(name='fresh semantic audit/claim review and independent experiment reproduction',status='NOT_RUN',evidence='pending; no independent rerun')]))
    lines=['# S29 · 全联合 MOTIP 与零初始化 VDA-Adapter','',
        '执行状态 `'+('COMPLETED_STAGE_E' if mode=='final' else 'RUNNING_STAGE_B')+'`。'+
        ('双臂固定末轮、三条件双协议共6×25段评测和GPU1画像已完成，停在Stage E。语义审计与结论审阅待补。' if mode=='final' else f'工程门和同阈值官方基线已完成，锁定每臂{lock["choices"]["epochs"]}轮/{lock["choices"]["steps_per_arm"]}步。将依次训练BASE/VDA，再自动评测、导出和停止。'),'',
        '用户授权协议v2：全部条件 det/newborn=0.50/0.50，主hungarian@0.30、副object-max@0.20。S16历史64.520来自0.30/0.60，仅作背景；本轮+0.8门使用同阈值ZERO_FT实测值。修订发生于任何S29基线科研指标或长训结果出现前。','',
        '| 条件 | 协议 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | FP | FN |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in agg:
        lines.append('| '+' | '.join(str(row[k]) if k not in ('HOTA','AssA','DetA','IDF1','MOTA') else f'{row[k]:.6f}' for k in
            ('condition','assignment_protocol','HOTA','AssA','DetA','IDF1','MOTA','IDSW','FP','FN'))+' |')
    if d:
        lines+=['',f'主协议数值晋级门 `{"PASS" if d["numerical_promotion_gate_passed"] else "NOT_MET"}`。VDA−BASE HOTA `{d["differences"]["hota_vs_base"]:+.6f}`、AssA `{d["differences"]["assa_vs_base"]:+.6f}`、DetA `{d["differences"]["deta_vs_base"]:+.6f}`；VDA−同口径ZERO HOTA `{d["differences"]["hota_vs_same_policy_zero"]:+.6f}`。',
            f'逐视频胜/平/负 `{d["wins"]}/{d["ties"]}/{d["losses"]}`，中位数 `{d["median_delta"]:.6f}`，最差 `{d["worst_sequence"]["sequence"]}` `{d["worst_sequence"]["HOTA"]:.6f}`。数值过门不等于独立泛化或机制因果成立。']
    lines+=['','完整性范围：原生六卡BF16训练、同一初始化和片段日程，新增478,785参数（实际原模型59,141,664的0.8096%），仅加外观残差，框/坐标无直接改写或quality缩放。首个elastic rendezvous启动前SIGSEGV尝试已保留，静态启动修复1/2，两臂都用相同FP32 MSDA算子桥接。',
        '', '本轮仅seed13、复用val25；没有test35、SportsMOT、多seed、上传或自动commit/push。辅助可见性标签是几何代理与合成遮挡。配对事件是独立闭环描述，不能证明单一机制或把未发生切换当作正确恢复。',
        '', '[完整精度总体](aggregate_metrics.csv) · [逐序列](per_sequence_metrics.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [诊断](diagnostics.json) · [运行锁](runtime_lock.json) · [检查](checks.json) · [工件](artifacts.json)',
        '', f'原始产物 `{RUN}`。当前资源取自各UUID守卫预留卡时与总墙钟，包含启动/退出和先前工程阶段，详见manifest。',
        '', '下一步：'+('研究端复核完整报告，补语义审阅后再决定独立授权下一阶段。' if mode=='final' else '保持既有控制器与作业运行，不重复启动；固定日程后自动在Stage E停止。')]
    (REPORT/'README.md').write_text('\n'.join(lines)+'\n')
    handoff(mode,d)
    artifacts()
    print('S29 report export',mode,'rows',len(agg),len(per),REPORT,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('running','final','index'))
    export(parser.parse_args().mode)
