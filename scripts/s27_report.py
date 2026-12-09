#!/usr/bin/env python3
"""Export factual S27 results and transparent omissions; no automatic claims audit."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from s27_common import (ROOT, RUN, S26, REPORT, SPEC, PART1, PART2, B0, MOTION,
                        condition_root, key, read, sha, write, now)
from s27_test import SUBMISSIONS

METRICS=('HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','Frag')
FIELDS=('run_id','condition','seed','scope_id','sequence','status','num_frames',*METRICS,
        'source_artifact_id','source_locator','missing_reason','reused','high_overlap_idsw','after_gap_idsw')


def csv_write(path,fields,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def identity(name):
    if '_s' in name:
        arm,seed=name.rsplit('_s',1)
        return arm,int(seed)
    return name,'NA'


def source_for(arm,seed):
    return S26 if seed==13 else condition_root(seed)


def curves():
    rows=[]
    for seed in (13,37,73):
        for arm in PART1:
            root=source_for(arm,seed)/'pair_fit'/arm
            lines=[json.loads(r) for r in (root/'steps.jsonl').read_text().splitlines() if r]
            chosen=[r for i,r in enumerate(lines) if r['step']%500==0 or i==0 or i==len(lines)-1
                    or (i+1<len(lines) and lines[i+1]['epoch']!=r['epoch'])]
            for row in chosen:
                rows.append(dict(run_id=f'{arm}_s{seed}',condition=arm,seed=seed,stage='B_FIT',
                    epoch=row['epoch'],step=row['step'],split='train40_fit',loss=row['loss'],
                    identity_ce='',grad_norm=row['grad_norm'],lr=row['lr'],seen_samples=row['samples'],
                    elapsed_seconds=row['elapsed_seconds'],reused=seed==13,
                    source_locator=f'{root}/steps.jsonl:step={row["step"]}'))
    for arm in PART2:
        path=RUN/'v2_smoke'/arm/'rank0.jsonl'
        for line in path.read_text().splitlines():
            row=json.loads(line)
            rows.append(dict(run_id=f's27_a_smoke_{PART2.index(arm)}_v1',condition=arm,seed=13,
                stage='A_ENGINEERING_SMOKE',epoch=row['epoch'],step=row['step'],split='train40_fit',
                loss=row['loss'],identity_ce=row['identity'],grad_norm=row['grad_norm'],lr='',
                seen_samples=row['step'],elapsed_seconds=row['seconds'],reused=False,
                source_locator=f'{path}:step={row["step"]}'))
    csv_write(REPORT/'learning_curves.csv',list(rows[0]),rows)


def cases(bundle):
    events=read(RUN/'official/stage_b/new_clear_events.json')
    alignment=read(RUN/'official/stage_b/gt_alignment.json')
    if alignment['status']!='PASS':
        raise RuntimeError('offline GT alignment required for independent-rollout event comparison')
    exported=[]
    statistics=[]
    for seed in (37,73):
        b,o=(key(arm,seed) for arm in PART1)
        strata={name:[] for name in ('switch_only_in_base','switch_only_in_ours','switch_in_both')}
        for seq in bundle['sequences']:
            left={(e['frame'],e['gt_internal_id']):e for e in events[b][seq]['idsw_events']}
            right={(e['frame'],e['gt_internal_id']):e for e in events[o][seq]['idsw_events']}
            for anchor in left.keys()|right.keys():
                group='switch_in_both' if anchor in left and anchor in right else 'switch_only_in_base' if anchor in left else 'switch_only_in_ours'
                digest=hashlib.sha256(f'13/{seed}/{seq}/{anchor}'.encode()).hexdigest()
                strata[group].append((digest,seq,anchor,left.get(anchor),right.get(anchor)))
        total=sum(map(len,strata.values()))
        statistics.append(dict(seed=seed,unit='GT-frame CLEAR switch-event union',denominator=total,
            counts={k:len(v) for k,v in strata.items()},interpretation='event presence under independent rollouts, not a same-state causal attribution'))
        for group,candidates in strata.items():
            for digest,seq,(frame,gt),left,right in sorted(candidates)[:3]:
                case_id=f's{seed}_{group}_{digest[:12]}'
                evidence={}
                for label,name in (('baseline',b),('method',o)):
                    folder=RUN/'val_trackers'/name
                    text=[r for r in (folder/f'{seq}.txt').read_text().splitlines() if abs(int(r.split(',',1)[0])-frame)<=2]
                    evidence[label]=dict(condition=name,mot_rows=text,clear_event=left if label=='baseline' else right)
                evidence_file=REPORT/'evidence'/f'{case_id}.json'
                write(evidence_file,dict(sequence=seq,gt_internal_id=gt,gt_box_xywh=(left or right)['gt_box_xywh'],
                    frame_start=max(1,frame-2),frame_end=frame+2,**evidence))
                exported.append(dict(case_id=case_id,run_id=o,baseline_run_id=b,condition=PART1[1],seed=seed,
                    scope_id='DanceTrack_val25',sequence=seq,frame_start=max(1,frame-2),frame_end=frame+2,
                    sampling_stratum=group,sampling_rank_key=digest,comparison_type='independent_rollouts',
                    gt_role='offline official CLEAR matching only',
                    track_and_detection_mapping='GT internal ID and identical per-frame GT-box signature; tracker IDs are branch-local',
                    baseline_pairs=left,method_pairs=right,decision_reason='descriptive switch-event presence difference',
                    all_affected_identities_outcomes='not causal; full-sequence IDSW/FP/FN/Frag are exported for collateral accounting',
                    score_and_legal_mask_evidence='NOT_RECORDED; no same-state mechanism claim',
                    evidence=str(evidence_file.relative_to(REPORT))))
    with (REPORT/'cases.jsonl').open('w') as stream:
        for row in exported:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    return statistics,len(exported)


def index_artifacts():
    files=[]
    def add(path,location,role):
        artifact_id={RUN/'official/stage_b/bundle.json':'S27_official_stage_b_bundle',
                     RUN/'stage_d_omission.json':'S27_stage_d_omission'}.get(path,'sha256:'+sha(path))
        files.append(dict(artifact_id=artifact_id,location=location,
            path=str(path.relative_to(ROOT)) if location=='git' else str(path),
            bytes=path.stat().st_size,sha256=sha(path),role=role,access='Git' if location=='git' else 'server data disk'))
    for path in sorted(REPORT.rglob('*')):
        if path.is_file() and path.name!='artifacts.json': add(path,'git','report evidence')
    # All own data files are immutable after terminal export except live status/controller logs.
    excluded={'status.json','controller_ab.log','controller_ce.log','stage_e_export.log','stage_e_verify.log'}
    for path in sorted(RUN.rglob('*')):
        if not path.is_file() or path.is_symlink() or path.name in excluded or path.name.startswith('.gpu'):
            continue
        # Symlinked old/new trajectories are already indexed through their real folders.
        if 'val_trackers' in path.parts and path.parent.parent==RUN/'val_trackers':
            continue
        add(path,'server','S27 raw result, frozen input reference, source snapshot, or guarded attempt evidence')
    for path in sorted(SUBMISSIONS.glob('*')):
        if path.is_file(): add(path,'server','verified test35 READY_NOT_SUBMITTED bundle/checksum')
    for arm in (B0,*PART1):
        for path in (S26/'official/stage_c/bundle.json',S26/'efficiency'/f'{arm}.json'):
            if str(path) not in {f['path'] for f in files}: add(path,'server','reused SHA-verified S26 source')
    for arm in PART1:
        for path in (S26/'pair_fit'/arm/'summary.json',S26/'pair_fit'/arm/'final.pt',S26/'calibration'/arm/'summary.json'):
            add(path,'server','reused seed13 checkpoint or receipt')
    write(REPORT/'artifacts.json',dict(schema_version='mot-report-v1',files=files))


def export():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('report exporter requires CPU-only environment')
    REPORT.mkdir(parents=True,exist_ok=True)
    for path in (ROOT/'docs/templates/report_bundle').iterdir():
        if path.is_file() and path.name not in ('case_template.json','FIELDS.md') and not (REPORT/path.name).exists():
            shutil.copyfile(path,REPORT/path.name)
    shutil.copyfile(RUN/'protocol_runtime.yaml',REPORT/'protocol_snapshot.yaml')
    for name in ('runtime_lock.json','stage_a_gate.json','part1_calibration_resolution_lock.json','stage_d_omission.json',
                 'stage_c_gate.json','test35_submissions.json','terminal.json','amendment_v2.json'):
        shutil.copyfile(RUN/name,REPORT/name)
    bundle=read(RUN/'official/stage_b/bundle.json')
    inventory=read(S26/'input_inventory.json')
    val=inventory['sequences']['val']
    expected={B0,MOTION,*[key(a,s) for a in PART1 for s in (13,37,73)]}
    if set(bundle['scores'])!=expected or len(val)!=25 or bundle['frames']!=25508:
        raise RuntimeError('S27 official metric condition coverage incomplete')
    aggregate=[]
    sequence=[]
    for name,data in sorted(bundle['scores'].items()):
        arm,seed=identity(name)
        reused=name in bundle['reused']
        if set(data['per_sequence'])!=set(val):
            raise RuntimeError('S27 per-sequence metric coverage incomplete')
        for seq,m in [('COMBINED_SEQ',data['COMBINED_SEQ']),*sorted(data['per_sequence'].items())]:
            clear=bundle['clear'][name]['combined' if seq=='COMBINED_SEQ' else 'per_sequence']
            if seq!='COMBINED_SEQ': clear=clear[seq]
            row=dict(run_id=name,condition=arm,seed=seed,scope_id='DanceTrack_val25',sequence=seq,status='COMPLETED',
                num_frames=25508 if seq=='COMBINED_SEQ' else val[seq]['frames'],**{k:m[k] for k in METRICS},
                source_artifact_id='S27_official_stage_b_bundle',source_locator=f'scores/{name}/'+('COMBINED_SEQ' if seq=='COMBINED_SEQ' else f'per_sequence/{seq}'),
                missing_reason='',reused=reused,high_overlap_idsw=clear['high_overlap'],after_gap_idsw=clear['after_gap'])
            (aggregate if seq=='COMBINED_SEQ' else sequence).append(row)
    # Gated-off planned arms remain explicit, without fabricated zero metrics.
    for arm in PART2:
        row=dict(run_id=arm,condition=arm,seed=13,scope_id='DanceTrack_val25',sequence='COMBINED_SEQ',status='NOT_RUN',
            num_frames='',source_artifact_id='S27_stage_d_omission',source_locator='stage_d_omission.json',
            missing_reason='Stage A 100-step identity CE sanity gate not met',reused=False)
        aggregate.append(row)
        for seq in val: sequence.append(dict(row,sequence=seq))
    csv_write(REPORT/'aggregate_metrics.csv',FIELDS,aggregate)
    csv_write(REPORT/'per_sequence_metrics.csv',FIELDS,sequence)
    curves()
    ef={B0:read(S26/'efficiency'/f'{B0}.json'),MOTION:read(RUN/'motion_profile.json')}
    ef.update({a:read(S26/'efficiency'/f'{a}.json') for a in PART1})
    efficiency=[]
    for arm,record in ef.items():
        efficiency.append(dict(condition=arm,physical_gpu=1,profile_seed=13 if arm in PART1 else 'NA',
            reused=arm!=MOTION,**{k:record[k] for k in ('fps','ms_per_frame','peak_vram_gib','detector_ms','feature_ms','association_ms')},
            timing_boundary='batch1 synchronized compute; disk decode excluded; FPS inherited for PAFPN seed13 only'))
    csv_write(REPORT/'efficiency_frontier.csv',list(efficiency[0]),efficiency)
    metrics=bundle['scores']
    means={}
    for arm in PART1:
        means[arm]={k:dict(mean=float(np.mean([metrics[key(arm,s)]['COMBINED_SEQ'][k] for s in (13,37,73)])),
            sample_std=float(np.std([metrics[key(arm,s)]['COMBINED_SEQ'][k] for s in (13,37,73)],ddof=1))) for k in METRICS}
    delta={k:[metrics[key(PART1[1],s)]['COMBINED_SEQ'][k]-metrics[key(PART1[0],s)]['COMBINED_SEQ'][k] for s in (13,37,73)] for k in METRICS}
    byseq=[]
    for seq in sorted(val):
        values=[metrics[key(PART1[1],s)]['per_sequence'][seq]['HOTA']-metrics[key(PART1[0],s)]['per_sequence'][seq]['HOTA'] for s in (13,37,73)]
        byseq.append(dict(sequence=seq,hota_difference_mean=float(np.mean(values)),per_seed=values))
    thresholds=SPEC['evaluation_and_gates']['part1_pafpn_rt_3seed_confirmation_gate_val25']
    checks_gate=dict(hota_margin=float(np.mean(delta['HOTA']))>=thresholds['b2_minus_b1_mean_hota_min'],
        assa_margin=float(np.mean(delta['AssA']))>=thresholds['b2_minus_b1_mean_assa_min'],
        positive_seeds=sum(v>0 for v in delta['HOTA'])>=3,
        fps_inherited_seed13=ef[PART1[1]]['fps']>=15.,seven_test_zips=read(RUN/'stage_c_gate.json')['bundles']==7)
    decision=dict(part1_confirmation_gate=all(checks_gate.values()),checks=checks_gate,means=means,
        paired_differences=delta,target_mean_hota_59p5_met=means[PART1[1]]['HOTA']['mean']>=59.5,
        per_sequence_hota=byseq,per_sequence_wins=sum(r['hota_difference_mean']>0 for r in byseq),
        per_sequence_ties=sum(r['hota_difference_mean']==0 for r in byseq),
        per_sequence_losses=sum(r['hota_difference_mean']<0 for r in byseq),
        median_per_sequence_hota_difference=float(np.median([r['hota_difference_mean'] for r in byseq])),
        worst_sequence=min(byseq,key=lambda r:r['hota_difference_mean']),
        part2_gate='NOT_MET_AT_SANITY',independent_claim_review='NOT_RUN')
    write(REPORT/'decision.json',decision)
    eventstats,ncases=cases(bundle)
    calibration={}
    for seed in (13,37,73):
        for arm in PART1:
            path=source_for(arm,seed)/'calibration'/arm/'summary.json'
            c=read(path)
            if c['val25_read'] or c['suffixes']!=inventory['train40_calibration_suffixes']:
                raise RuntimeError('calibration split/GT boundary differs')
            calibration[key(arm,seed)]=dict(selected=c['selected'],source=str(path),reused=seed==13,
                proxy_emission='NON_STRICT_S26_REUSED' if seed==13 else 'STRICT_HIGH_EMIT',scope='train40_suffixes_640')
    write(REPORT/'diagnostics.json',dict(schema_version='mot-report-v1',status='COMPLETED',
        comparison_type='independent_rollouts',unit_of_analysis='sequence, paired training seed; descriptive GT-frame switch events',
        calibration=calibration,statistics=eventstats,clear_combined={k:v['combined'] for k,v in bundle['clear'].items()},
        definitions=dict(high_overlap='official CLEAR IDSW where GT maximum neighbor box IoU>=0.30, offline only',
            after_gap='official CLEAR IDSW with intervening unmatched GT frames',
            cases='hash seed13 ordering, up to3 per event-presence stratum per new training seed'),
        case_sampling=dict(actual_count=ncases,strata='switch-only-in-base / only-in-ours / both'),
        limitations=['No same-state score/mask intervention trace; event differences do not establish VDA mechanism causality.',
            'val25 has prior S16/S23/S24/S25/S26 exposure; seed replicates are not independent datasets.',
            'Inherited seed13 calibration used non-strict proxy; new seeds follow S27 strict calibration; all val25/test35 learned rollouts use STRICT_HIGH_EMIT.',
            'No test GT or online official scores; submission readiness is an engineering result.',
            'MOTIP v2 CE failure after100steps cannot identify which change caused nonconvergence or predict a longer run.']))
    terminal=read(RUN/'terminal.json')
    attempts=[]
    for path in sorted((RUN/'guards').glob('*/launch.json')):
        launch=read(path)
        result=read(path.with_name('result.json'))
        attempts.append(dict(**launch,result=result))
    uuids=SPEC['gpu_safety']['six_gpu_uuids']
    for attempt in attempts:
        cards=attempt['physical']
        if (not cards or any(card not in (1,2,3,4,6,7) for card in cards)
                or attempt['CUDA_VISIBLE_DEVICES']!=','.join(uuids[card] for card in cards)
                or attempt['logical_to_physical']!=[[i,c] for i,c in enumerate(cards)]
                or attempt['result']['status']!='COMPLETED'):
            raise RuntimeError('guard allocation or successful-completion evidence differs')
    data_used=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file() and not p.is_symlink())+sum(p.stat().st_size for p in SUBMISSIONS.glob('*') if p.is_file())
    manifest=read(ROOT/'docs/templates/report_bundle/run_manifest.json')
    manifest.update(experiment_id=SPEC['protocol_id'],status='COMPLETED',stage='E',created_at=now(),
        decision='STOP_CURRENT_METHOD' if not decision['part1_confirmation_gate'] else 'CONTINUE_RESEARCH_REVIEW',
        decision_reason='Part1 numerical gate reported separately; Part2 stopped at predeclared sanity gate; all authorized routes stop here',
        protocol=dict(path='protocol_snapshot.yaml',sha256=sha(RUN/'protocol_runtime.yaml'),
            frozen_at=read(RUN/'runtime_lock.json')['at'],known_results_at_freeze=['S26','S27 CPU forward/backward only'],
            deviations=[read(RUN/'amendment_v2.json')],calibration_resolution='part1_calibration_resolution_lock.json'),
        code=dict(commit=read(RUN/'preflight_v3.json')['code_commit'],dirty=True,
            source_index_artifact_id='runtime_lock.json and stage_c_lock.json; actual launch SHA records',
            dirty_patch_artifact_id='source_change_record.json',third_party_locks=read(RUN/'dependency_lock.json'),
            evaluator='MOTIP/TrackEval official HOTA/CLEAR/Identity with DO_PREPROC=True',exporter=sha(Path(__file__))),
        inputs=dict(dataset='DanceTrack',split_manifest='input_splits.json',detector='frozen S26 final train40 YOLOX-X 800x1440',
            weights=read(RUN/'preflight_v3.json')['reuse']['detector'],
            gt_usage='train40 fit labels and held-out suffix calibration; val25 official scoring/offline diagnostics; no inference GT; test35 no GT'),
        scopes=[dict(scope_id='DanceTrack_val25',sequences=sorted(val),frames=25508,prior_exposure=True),
                dict(scope_id='DanceTrack_test35',sequences=sorted(read(RUN/'preflight_v3.json')['test_inventory']['sequences']),frames=38551,gt_read=False)],
        conditions=sorted(expected|set(PART2)),planned_runs=dict(part1_val25=8,test35_bundles=7,part2_smokes=2,part2_full_fit=2),
        attempts=attempts,authoritative_evaluations=['S27_official_stage_b_bundle, reused S26 scores explicitly marked'],
        training=dict(new_seeds=[37,73],reused_seed=13,part1_epochs=6,part1_steps=40710,part1_sample_exposure=122130,
            checkpoint_selection='fixed last; no val25 model or threshold tuning',
            part2_smoke_steps=100,part2_full_training='NOT_RUN_SANITY_GATE',
            curves='all smoke steps; pair curves first/every500/epoch endpoints/final; full logs on data disk'),
        resources=dict(**terminal['resources'],extra_storage_bytes=data_used,method='guard reserved-card wall seconds, includes process startup/postflight; excludes reused S26 cost'),
        omissions=[dict(stage='D',status='NOT_RUN',reason='predeclared Stage A sanity gate failed'),
            dict(file='EXPERIMENT_AUDIT.md',reason='fresh-agent integrity review pending; not automatically claimed'),
            dict(file='CLAIMS_FROM_RESULTS.md',reason='fresh-agent claim review pending')],
        limitations=read(REPORT/'diagnostics.json')['limitations'],
        next_action='Research side reviews full S27 report and seven READY_NOT_SUBMITTED ZIPs; no new GPU work or upload authorized')
    # Copy exact split/frame and lineage records into the Git-sized handoff.
    write(REPORT/'input_splits.json',dict(train=inventory['sequences']['train'],val=val,
        calibration=inventory['train40_calibration_suffixes'],test=read(RUN/'preflight_v3.json')['test_inventory']))
    write(REPORT/'source_change_record.json',read(RUN/'source_change_record.json'))
    write(REPORT/'run_manifest.json',manifest)
    write(REPORT/'checks.json',dict(schema_version='mot-report-v1',checks=[
        dict(name='frozen_S26_reuse_hashes_and_65_feature_caches',status='PASS',evidence=str(RUN/'preflight_v3.json')),
        dict(name='MOTIP_v2_capacity_common_init_finite_grad_physical_prefix',status='PASS',evidence='stage_a_gate.json'),
        dict(name='MOTIP_v2_identity_CE_below_1p20',status='FAIL',evidence='stage_a_gate.json'),
        dict(name='new_seeds_train_and_640_frame_calibration',status='PASS',evidence='run_manifest.json; diagnostics.json'),
        dict(name='official_val25_export',status='PASS',evidence='8x25 completed rows; verify_s27_report.py invoked after export'),
        dict(name='seven_test35_zips_full_validation_and_200_frame_prefix',status='PASS',evidence='test35_submissions.json'),
        dict(name='GPU0_GPU5_excluded_all_attempts_and_kernel_monitor',status='PASS',evidence='run_manifest.json attempts'),
        dict(name='fresh_agent_integrity_and_claim_review',status='NOT_RUN',evidence='pending'),
        dict(name='independent_reproduction',status='NOT_RUN',evidence='not a rerun; current checks reconcile existing artifacts')]))
    lines=['# S27 · PAFPN_RT 三种子确认与 test35 打包', '',
        f'执行状态 `COMPLETED`，停止于 Stage E。Part 1 完成 8 组 val25、7 份 test35 ZIP；Part 2 两臂各100步后未过 CE 门，未启动长训或 val25。独立完整性与结论审阅尚未运行。', '',
        f'官方 test35 按用户授权采用 **35 段 / 38,551 帧**，原协议38,448帧已在任何S27 CUDA结果前修订。提交包为 `READY_NOT_SUBMITTED`，没有线上分数。', '',
        f'Part 1 数值确认门 `{"PASS" if decision["part1_confirmation_gate"] else "NOT_MET"}`。B2相对B1三种子均值差 HOTA `{np.mean(delta["HOTA"]):+.6f}` / AssA `{np.mean(delta["AssA"]):+.6f}`；HOTA正增量 `{sum(v>0 for v in delta["HOTA"])}/3`。B2均值 `{means[PART1[1]]["HOTA"]["mean"]:.6f}`，样本标准差 `{means[PART1[1]]["HOTA"]["sample_std"]:.6f}`。', '',
        '| 条件 | seed | 复用 | HOTA | AssA | DetA | IDF1 | IDSW | FP | FN |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in aggregate:
        if row['status']=='COMPLETED': lines.append('| '+ ' | '.join(str(row[k]) if k not in ('HOTA','AssA','DetA','IDF1') else f'{row[k]:.6f}' for k in ('condition','seed','reused','HOTA','AssA','DetA','IDF1','IDSW','FP','FN'))+' |')
    lines += ['',f'逐视频三种子平均差胜/平/负 `{decision["per_sequence_wins"]}/{decision["per_sequence_ties"]}/{decision["per_sequence_losses"]}`，中位数 `{decision["median_per_sequence_hota_difference"]:.6f}`，最差 `{decision["worst_sequence"]["sequence"]}` `{decision["worst_sequence"]["hota_difference_mean"]:.6f}`。官方总体为TrackEval COMBINED_SEQ，未用逐段平均替代。', '',
        f'GPU1效率沿用核验过的S26 seed13 B1/B2记录，B2 `{ef[PART1[1]]["fps"]:.6f} FPS`。纯运动匹配控制本轮实测 `{ef[MOTION]["fps"]:.6f} FPS`。均为排除磁盘图像解码的同步batch1计算边界，未对新seed分别测速。', '',
        'MOTIP v2末20步平均身份CE为 '+ ' / '.join(f'{a}: {read(RUN/"stage_a_gate.json")["arms"][a]["identity_last20_mean"]:.6f}' for a in PART2)+'，均高于1.20。等参、共享初始化、模块梯度和物理截断检查通过。该结果只支持本次100步验收未过门，不能证明长训必然失败，也不能定位单项修复的因果作用。', '',
        '两项兼容性限制须保留。seed13为S26复用，其标定代理使用非严格发射；新seed按S27明确要求使用STRICT_HIGH_EMIT标定，所有正式推理均严格发射。val25有多轮既往暴露，三seed重复不能当作新数据集确认。事件案例只描述独立闭环CLEAR差异，未记录同状态分数与合法边掩码，不宣称机制因果。', '',
        '[完整精度总体](aggregate_metrics.csv) · [逐段](per_sequence_metrics.csv) · [门槛与配对差值](decision.json) · [效率](efficiency_frontier.csv) · [曲线](learning_curves.csv) · [诊断](diagnostics.json) · [验收](checks.json) · [工件](artifacts.json)', '',
        f'本轮资源 `{terminal["resources"]["wall_hours"]:.3f}h / {terminal["resources"]["gpu_hours"]:.3f} GPUh`，新增数据 `{data_used/2**30:.3f} GiB`，GPU0/5未进入任何CUDA环境。大型权重、缓存、完整日志位于 `{RUN}`；提交包位于 `{SUBMISSIONS}`。', '',
        '下一步仅复核本报告与七份提交包，补完整性和结论审阅后由研究端裁决。未启动新路线、SportsMOT或线上上传；未自动commit/push。']
    (REPORT/'README.md').write_text('\n'.join(lines)+'\n')
    update_handoffs(decision,terminal)
    index_artifacts()
    print('S27 Stage E report exported',REPORT,flush=True)


def update_handoffs(decision,terminal):
    link=str((REPORT/'README.md').relative_to(ROOT))
    marker='<!-- S27_RUNTIME_HANDOFF -->'
    content=f'{marker}\n## S27 运行交接（2026-12-09）\n\nPart1八组val25与七份test35 ZIP完成，官方test35采用用户授权的35段/38,551帧。Part1数值门={decision["part1_confirmation_gate"]}，Part2停于100步CE门，未长训。独立完整性与结论审阅待补。下一步仅研究端复核报告和提交包，不自动扩大实验。资源{terminal["resources"]["wall_hours"]:.3f}h/{terminal["resources"]["gpu_hours"]:.3f}GPUh。\n\n[权威报告]({link})\n\n'
    latest=ROOT/'docs/a2a/LATEST.md'
    old=latest.read_text()
    # Retain completed predecessors; the terminal entry replaces S27's running entry.
    if marker not in old:
        historical=old[old.index('<!-- S26:'):] if '<!-- S26:' in old else old
        latest.write_text('# Latest Experiment Handoff\n\n'+content.replace(f']({link})',f'](../../{link})')+historical)
    progress=ROOT/'docs/progress_log.md'
    if marker not in progress.read_text():
        with progress.open('a') as stream: stream.write('\n'+content.replace(f']({link})',f'](../{link})'))
    index=ROOT/'reports/README.md'
    if marker not in index.read_text():
        original=index.read_text()
        start='<!-- S27_RUNNING_INDEX -->'
        end='<!-- /S27_RUNNING_INDEX -->'
        if start in original and end in original:
            original=original[:original.index(start)]+original[original.index(end)+len(end):]
        index.write_text(content.replace(f']({link})',f']({link.removeprefix("reports/")})')+original)
    task=ROOT/SPEC['task_document']
    text=task.read_text()
    first=text.index('> 当前状态')
    last=text.index('\n',first)
    task.write_text(text[:first]+'> 当前状态为 **`COMPLETED`**。Part1完成并导出；Part2未过Stage A CE门，按协议未长训。完整性与结论审阅待补。[当前交接](LATEST.md)'+text[last:])


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='index': index_artifacts()
    else: export()
