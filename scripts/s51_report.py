"""Export S51 v1.2 official/reused metrics and immutable handoff evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import time

from s51_common import B12, LEARNED, PROTOCOL, PROTOCOL_SHA, PUBLIC, REPORT, ROOT, RUN, S26, SPEC, now, read_json, sha, validate_attempt, write_json


METRICS=('HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','Frag','high_overlap_idsw','after_gap_idsw')
SEEDS=(13,37,73)
QMEM='PAFPN_QMEM_ONLY_K0'
SPATIAL='PAFPN_MASK_ONLY_K3'
K0='PAFPN_B2_K0'
ROLES={B12[0]:'Shared-Base',QMEM:'VisRoute-QMem',SPATIAL:'VisRoute-Spatial',B12[1]:'VisRoute',K0:'VisRoute K=0'}


def csv_out(path, rows, fields=None):
    with path.open('w',newline='') as stream:
        if fields is None:
            fields=list(rows[0])
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def label(arm, seed):
    return arm if seed=='NA' else f'{arm}_s{seed}'


def metric(points, clear):
    return {**points,'high_overlap_idsw':clear['high_overlap'],'after_gap_idsw':clear['after_gap']}


def values(bundle, prefix, seq='COMBINED_SEQ'):
    row=bundle[prefix]
    scores,clear=row['scores'],row['clear']
    if seq=='COMBINED_SEQ':
        return metric(scores[seq], clear['combined'])
    return metric(scores['per_sequence'][seq],clear['per_sequence'][seq])


def parse_anchor(old_label):
    part = old_label.removesuffix('_STRICT')
    if '_s' not in part:
        return part,'NA'
    arm, seed=part.rsplit('_s',1)
    return arm,int(seed)


def paired_rows(bundles, sequences):
    per=[]
    for seed in SEEDS:
        for seq in ['COMBINED_SEQ',*sequences]:
            left,right=(values(bundles,label(arm,seed), seq) for arm in (B12[1],K0))
            per.append(dict(seed=seed,sequence=seq,**{f'delta_{m}':left[m]-right[m] for m in METRICS}))
    overall=[r for r in per if r['sequence']=='COMBINED_SEQ']
    means={m:mean(r[f'delta_{m}'] for r in overall) for m in METRICS}
    deviations={m:stdev(r[f'delta_{m}'] for r in overall) for m in METRICS}
    per_video=[]
    for seq in sequences:
        rows=[r for r in per if r['sequence']==seq]
        per_video.append(dict(sequence=seq,**{f'delta_{m}':mean(r[f'delta_{m}'] for r in rows) for m in METRICS}))
    return per,means,deviations,per_video


def decisions(bundles, paired, deltas):
    def row(gate, actual, comparator, cutoff, passed):
        return dict(gate=gate,observed=actual,operator=comparator,threshold=cutoff,pass_gate=passed)
    combined=[r for r in paired if r['sequence']=='COMBINED_SEQ']
    same_pos=[r['seed'] for r in combined if r['delta_HOTA']>0 and r['delta_AssA']>0]
    gates=[row('paired_mean_HOTA',deltas['HOTA'],'>=',.5,deltas['HOTA']>=.5),
           row('paired_mean_AssA',deltas['AssA'],'>=',.8,deltas['AssA']>=.8),
           row('same_seed_HOTA_and_AssA_strictly_positive',len(same_pos),'>=',2,len(same_pos)>=2)]
    order_arms=(B12[0],QMEM,SPATIAL,B12[1])
    ordering={}
    inter={}
    for seed in SEEDS:
        block=[values(bundles,label(arm,seed)) for arm in order_arms]
        ordering[str(seed)]={m:all(x[m]<y[m] for x,y in zip(block,block[1:])) for m in ('HOTA','AssA')}
        inter[str(seed)]={m:block[3][m]-block[1][m]-block[2][m]+block[0][m] for m in METRICS}
    overall_order={m:all(mean(values(bundles,label(x,seed))[m] for seed in SEEDS) <
                         mean(values(bundles,label(y,seed))[m] for seed in SEEDS)
                         for x,y in zip(order_arms,order_arms[1:])) for m in ('HOTA','AssA')}
    supported=all(x['pass_gate'] for x in gates)
    desc=dict(neighbor_claim_supported=supported, same_positive_seeds=same_pos,
        four_config_ascending_order=order_arms, per_seed_ordering=ordering, mean_ordering=overall_order,
        interaction=inter, interaction_mean={m:mean(v[m] for v in inter.values()) for m in METRICS},
        interaction_sample_std={m:stdev(v[m] for v in inter.values()) for m in METRICS})
    return gates,desc


def table_four(bundles):
    result=[]
    for arm in ROLES:
        rows=[values(bundles,label(arm,seed)) for seed in SEEDS]
        result.extend(dict(condition=arm,paper_name=ROLES[arm],row_type='seed',seed=seed,**r) for seed,r in zip(SEEDS,rows))
        for mode,aggregate in [('mean',mean),('sample_std',stdev)]:
            result.append(dict(condition=arm,paper_name=ROLES[arm],row_type=mode,seed='',**{
                m:aggregate([r[m] for r in rows]) for m in METRICS}))
    return result


def table_public(bundles):
    B2=B12[1]
    by_seed=[values(bundles,label(B2,seed)) for seed in SEEDS]
    center={m:mean(row[m] for row in by_seed) for m in METRICS}
    rows=[dict(condition=B2,row_type='seed',seed=seed,**row) for seed,row in zip(SEEDS,by_seed)]
    rows.extend([dict(condition=B2,row_type='mean',seed='',**center),dict(condition=B2,row_type='sample_std',seed='',
                 **{m:stdev(r[m] for r in by_seed) for m in METRICS})])
    for arm in PUBLIC:
        record=values(bundles,arm)
        rows.append(dict(condition=arm,row_type='deterministic',seed='NA',**record))
        rows.append(dict(condition=arm,row_type='B2_mean_minus_baseline',seed='',**{m:center[m]-record[m] for m in METRICS}))
    return rows


def learning(attempt):
    fits=[]
    curves=[]
    calibration=[]
    seal_path=attempt/'stage_b/blind_lock_b.json'
    seal=read_json(seal_path)['arms'] if seal_path.exists() else {}
    for arm,seed in LEARNED:
        record=seal.get(label(arm,seed))
        work=Path(record['receipt']).parent if record else attempt/arm/f'seed_{seed}'
        path=work/'pair_fit'/arm
        if not (path/'summary.json').exists():
            continue
        fit=read_json(path/'summary.json')
        assert fit['steps']==40710 and fit['samples']==122130 and fit['reload']=='EXACT'
        assert sha(Path(fit['checkpoint']))==fit['checkpoint_sha256']
        fits.append(dict(condition=arm,seed=seed,epochs=6,steps=fit['steps'],samples=fit['samples'],
                         fit_items=fit['fit_items_per_epoch'],trainable=fit['parameters'],wall_seconds=fit['elapsed_seconds'],
                         peak_bytes=fit['peak_bytes'],physical_gpu=fit['physical_gpu'],checkpoint_sha256=fit['checkpoint_sha256'],
                         log_sha256=sha(path/'steps.jsonl')))
        steps=defaultdict(list)
        with (path/'steps.jsonl').open() as stream:
            for line in stream:
                value=json.loads(line)
                steps[value['epoch']].append(value)
        assert set(steps)==set(range(1,7)) and sum(len(v) for v in steps.values())==40710
        previous=0
        for epoch, samples in sorted(steps.items()):
            end=samples[-1]
            weights=[]
            for x in samples:
                weights.append(x['samples']-previous)
                previous=x['samples']
            assert sum(weights)==20355
            curves.append(dict(condition=arm,seed=seed,epoch=epoch,step=end['step'],samples=end['samples'],epoch_samples=sum(weights),
                lr=end['lr'], cumulative_wall_seconds=end['elapsed_seconds'], grad_norm_max=max(s['grad_norm'] for s in samples),
                **{k:sum(s[k]*w for s,w in zip(samples,weights))/sum(weights) for k in
                   ('loss','association','contrastive','visibility','separation')},picked=epoch==6,
                checkpoint_sha256=fit['checkpoint_sha256'] if epoch==6 else ''))
        cal=work/'calibration'/arm/'summary.json'
        if cal.exists():
            cfg=read_json(cal)
            assert len(cfg['candidates'])==27 and not cfg['val25_read']
            for j,item in enumerate(cfg['candidates'],1):
                flat={k:v for k,v in item.items() if k!='parameters'}
                appearance,high,low=item['parameters']
                calibration.append(dict(condition=arm,seed=seed,candidate=j,appearance_weight=appearance,high=high,low=low,
                                        selected=item==cfg['chosen'],**flat))
    return fits,curves,calibration


def artifacts(attempt):
    report_files={str(path.relative_to(REPORT)):{'sha256':sha(path),'bytes':path.stat().st_size,'location':'git',
                   'path':str(path.relative_to(REPORT))} for path in sorted(REPORT.rglob('*')) if path.is_file() and path.name!='artifacts.json'}
    references={}
    for key in ('stage_a0/asset_locks.json','stage_a1/forecast.json','stage_b/blind_lock_b.json','stage_c/blind_lock_all.json',
                'stage_d/anchors.json','stage_d/scores.json','stage_d/score_acceptance.json','stage_d/score_source_replay.json',
                'terminal_ab.json','terminal_cd.json'):
        path=attempt/key
        if path.exists():
            references[key]=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,location='server')
    write_json(REPORT/'artifacts.json',dict(schema_version='mot-report-v1', files=report_files,server_only=references))
    assert all(sha(REPORT/key)==row['sha256'] for key,row in report_files.items())
    assert all(sha(Path(row['path']))==row['sha256'] for row in references.values())
    return len(report_files),len(references)


def export(attempt):
    validate_attempt(attempt)
    REPORT.mkdir(exist_ok=False)
    evidence=REPORT/'evidence'
    evidence.mkdir()
    stages={a:read_json(attempt/a) for a in ('terminal_ab.json','terminal_cd.json') if (attempt/a).exists()}
    accept_path=attempt/'stage_d/score_acceptance.json'
    complete=accept_path.exists() and read_json(accept_path)['status']=='PASS' and stages.get('terminal_cd.json',{}).get('status')=='PASS'
    raw=read_json(attempt/'stage_d/scores.json') if complete else {}
    clear=read_json(attempt/'stage_d/clear_summary.json') if complete else {}
    anchors=read_json(attempt/'stage_d/anchors.json') if complete else {}
    bundles={name:dict(scores=scores,clear=clear[name],source='new_official') for name,scores in raw.items()}
    bundles.update({label(*parse_anchor(key)):{**value,'source':'historical_official','historical_label':key}
                    for key,value in anchors.items()})
    fits,curves,calibration=learning(attempt)
    for name,rows in [('evidence/fit_summary.csv',fits),('evidence/calibration_grid.csv',calibration),('learning_curves.csv',curves)]:
        if rows:
            csv_out(REPORT/name,rows)
    inventory=read_json(S26/'input_inventory.json')['sequences']['val']
    seqs=sorted(inventory)
    conditions=[*LEARNED,*[(arm,'NA') for arm in PUBLIC],*[parse_anchor(x) for x in anchors]]
    def metric_row(arm,seed,seq):
        name=label(arm,seed)
        found=bundles.get(name)
        return dict(run_id=f'{SPEC["protocol_id"]}/{attempt.name}/{name}' if not found or found['source']=='new_official' else f'{Path(found["bundle"]).parts[-4]}/{found["historical_label"]}',
                    condition=arm,seed=seed,scope_id='DanceTrack_val25',sequence=seq,status='COMPLETED' if found else 'NOT_RUN',
                    num_frames=25508 if seq=='COMBINED_SEQ' else inventory[seq]['frames'],
                    **(values(bundles,name,seq) if found else dict.fromkeys(METRICS,'')),
                    evidence_role=found['source'] if found else 'new_official',source_artifact_id='evidence/official_and_anchors.json' if found else '',
                    source_locator=f'{name}/scores/'+('COMBINED_SEQ' if seq=='COMBINED_SEQ' else f'per_sequence/{seq}') if found else '',
                    missing_reason='' if found else 'Formal evaluation acceptance incomplete in this attempt')
    agg=[metric_row(arm,seed,'COMBINED_SEQ') for arm,seed in conditions]
    per=[metric_row(arm,seed,seq) for arm,seed in conditions for seq in seqs]
    assert len(agg)==len(conditions) and len(per)==len(conditions)*25
    assert len({(r['condition'],r['seed'],r['sequence']) for r in agg+per})==len(agg+per)
    metrics_ids=['condition','seed','sequence','status','evidence_role','missing_reason']
    csv_out(REPORT/'aggregate_metrics.csv',agg)
    csv_out(REPORT/'per_sequence_metrics.csv',per)
    csv_out(evidence/'coverage.csv',[{k:r[k] for k in metrics_ids} for r in agg+per])
    if complete:
        assert len(raw)==9 and len(anchors)==11 and len(fits)==7 and len(calibration)==189
        write_json(evidence/'official_and_anchors.json',bundles)
        pairs,delta,spread,videos=paired_rows(bundles,seqs)
        gates,diag=decisions(bundles,pairs,delta)
        case_sampling=attempt/'stage_d/case_sampling.json'
        case_available=case_sampling.is_file()
        diag.update(paired_mean=delta,paired_sample_std=spread,val25_reused=True,seed_count=3,
            test_set_evidence=False,case_sampling=read_json(case_sampling) if case_available else None,
            per_video_HOTA=dict(wins=sum(r['delta_HOTA']>0 for r in videos),ties=sum(r['delta_HOTA']==0 for r in videos),
                losses=sum(r['delta_HOTA']<0 for r in videos),worst=min(videos,key=lambda x:x['delta_HOTA'])['sequence'],
                best=max(videos,key=lambda x:x['delta_HOTA'])['sequence']))
        csv_out(evidence/'gates.csv',gates)
        csv_out(evidence/'paired_k3_minus_k0.csv',pairs)
        csv_out(evidence/'paired_video_means.csv',videos)
        csv_out(REPORT/'ablation_2x2_and_k0_3seed.csv',table_four(bundles))
        csv_out(REPORT/'public_tbd_same_det.csv',table_public(bundles))
        write_json(REPORT/'diagnostics.json',diag)
        if case_available:
            shutil.copyfile(attempt/'stage_d/cases.jsonl',REPORT/'cases.jsonl')
    else:
        diag=None
        case_available=False
    small_files={
        'stage_a0/preflight.json':'preflight.json','stage_a0/resolved_protocol.json':'resolved_protocol.json',
        'stage_a0/asset_locks.json':'asset_locks.json','intake/compatibility_repair.json':'compatibility_repair.json',
        'stage_a1/PAFPN_B2_K0/seed_73/smoke.json':'smoke.json','stage_a1/forecast.json':'forecast.json',
        'stage_b/blind_lock_b.json':'blind_lock_b.json','stage_c/public_baselines_config.json':'public_baselines_config.json',
        'stage_c/post_gpu_kernel_check.json':'post_gpu_kernel_check.json',
        'stage_c/blind_lock_all.json':'blind_lock_all.json','stage_d/clear_summary.json':'clear_summary.json',
        'stage_d/score_acceptance.json':'score_acceptance.json','stage_d/score_source_replay.json':'score_source_replay.json',
        'stage_d/case_sampling_failure.json':'case_sampling_failure.json',
        'stage_d/gt_open_authorization.json':'gt_open_authorization.json','stage_d/gt_signatures.json':'gt_signatures.json',
        'execution_lock_ab.json':'execution_lock_ab.json','execution_lock_cd.json':'execution_lock_cd.json',
        'terminal_ab.json':'terminal_ab.json','terminal_cd.json':'terminal_cd.json'}
    for rel,name in small_files.items():
        path=attempt/rel
        if path.exists():
            shutil.copyfile(path,evidence/name)
    shutil.copyfile(RUN/'dispatch.json',evidence/'dispatch.json')
    for p in sorted(RUN.glob('attempts/*/terminal.json')):
        shutil.copyfile(p,evidence/f'{p.parents[0].name}_terminal.json')
        failure=p.with_name('intake')/'assets.json'
        if failure.exists():
            shutil.copyfile(failure,evidence/f'{p.parents[0].name}_asset_failure.json')
    for p in sorted(RUN.glob('attempts/*/terminal_cd.json')):
        if p.parent!=attempt:
            shutil.copyfile(p,evidence/f'{p.parent.name}_terminal_cd.json')
    repair_diff=attempt/'intake/repair_source.diff'
    if repair_diff.is_file():
        shutil.copyfile(repair_diff,evidence/repair_diff.name)
    sched={f'{p.parents[2].name}/{p.parent.name}':read_json(p) for p in sorted(RUN.glob('attempts/*/processes/*/receipt.json'))}
    write_json(evidence/'process_receipts.json',sched)
    mapping={p.stem:read_json(p) for p in sorted(attempt.glob('preflight/*.json'))}
    if mapping:
        write_json(evidence/'gpu_preflight.json',mapping)
    dispatch=read_json(RUN/'dispatch.json')
    stop_reason='The planned CPU score was accepted.' if complete else 'The accepted score is unavailable. See terminal attempt receipts.'
    claim='NEIGHBOR_INCREMENT_SUPPORTED' if complete and diag['neighbor_claim_supported'] else ('PACKAGE_ONLY' if complete else 'INCONCLUSIVE')
    gpus=sum(r['gpu_seconds'] for r in sched.values())
    cover=dict(planned_new_fits=7,completed_fits=len(fits),planned_trials=189,completed_trials=len(calibration),
        planned_new_sequences=225,completed_scored_sequences=25*len(raw),planned_official_aggregate=9,completed_official_aggregate=len(raw),
        historical_anchors=len(anchors),physical_prefixes=len(read_json(attempt/'stage_c/blind_lock_all.json')['conditions']) if (attempt/'stage_c/blind_lock_all.json').exists() else 0)
    write_json(REPORT/'run_manifest.json',dict(schema_version='mot-report-v1',experiment_id=SPEC['protocol_id'],
        status=('COMPLETED' if case_available else 'PARTIAL') if complete else 'FAILED',stage='R',decision=claim,decision_reason=stop_reason,
        protocol=dict(path=str(PROTOCOL.relative_to(ROOT)),sha256=PROTOCOL_SHA,parent_sha256=SPEC['retry']['parent_sha256']),
        code=dict(commit=dispatch['head'],dirty=True,source_locks=['evidence/execution_lock_ab.json','evidence/execution_lock_cd.json'] if complete else ['evidence/execution_lock_ab.json']),
        authoritative_eval=str(attempt/'stage_d/evaluation') if complete else None,scope='reused DanceTrack val25; 25 sequences and 25508 frames',
        resources=dict(gpu_seconds=gpus,gpu_hours=gpus/3600,wall_seconds_through_export=time.monotonic()-dispatch['monotonic_start'],
                       max_gpu_hours=14,max_wall_hours=4),coverage=cover, stages=stages,
        attempts=[p.name for p in sorted((RUN/'attempts').iterdir())],public_config='evidence/public_baselines_config.json' if complete else None,
        reused_learned_attempt=read_json(attempt/'stage_b/blind_lock_b.json').get('reused_from') if (attempt/'stage_b/blind_lock_b.json').exists() else None,
        val_gt_role='D-only official evaluation and offline CLEAR matching after blind seal' if complete else 'see stop stage',
        comparison_limits=['val25 previously reused', 'n=3 seeds; sample SD, no parametric significance claim',
                           'K measures both neighboring content and relative geometry', 'Four configurations are descriptive package contrasts'],
        next_action='Research side reviews Table 1 and Table 4 and archives. No additional training or evaluation is authorized.'))
    write_json(REPORT/'checks.json',dict(at=now(),status='PASS' if complete else 'FAIL',static_locks=32,
        formal_score_status='PASS' if complete else 'NOT_ACCEPTED',source_metric_replay=read_json(attempt/'stage_d/score_acceptance.json') if complete else None,
        coverage=cover,hash_verification='See artifacts.json',validation='Verification of existing outputs only. Independent reproduction was not run.'))
    status=('COMPLETED' if case_available else 'PARTIAL') if complete else 'FAILED'
    lines=['# S51 v1.2 VisRoute 邻框消融与公开对照','',f'**{status} / {claim}**。',
           f'完成 {len(fits)}/7 组拟合、{len(calibration)}/189 组标定、{len(raw)}/9 组正式评分。累计 {gpus/3600:.3f} GPUh。',
           '','[运行清单](run_manifest.json) · [验收](checks.json) · [证据索引](artifacts.json)','']
    if complete:
        swing=[f'{seq}: {diag["per_seed_ordering"][str(seq)]["HOTA"]}' for seq in SEEDS]
        public_rows={r['condition']:r for r in table_public(bundles) if r['row_type']=='deterministic'}
        b2_average=mean(values(bundles,label(B12[1],seed))['HOTA'] for seed in SEEDS)
        lines.extend([f'K=3 相对 K=0 的三种子均值差为 {delta["HOTA"]:+.3f} HOTA、{delta["AssA"]:+.3f} AssA、{delta["IDF1"]:+.3f} IDF1，'
            f'IDSW 平均变化 {delta["IDSW"]:+.2f}。同种子 HOTA 与 AssA 双正为 {len(diag["same_positive_seeds"])}/3。',
            f'逐段先对种子取均值，HOTA 胜、平、负分别为 {diag["per_video_HOTA"]["wins"]}、{diag["per_video_HOTA"]["ties"]}、{diag["per_video_HOTA"]["losses"]} 段。',
            '[冻结门](evidence/gates.csv) · [三种子消融](ablation_2x2_and_k0_3seed.csv) · [同检测流公开对照](public_tbd_same_det.csv) · [总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv)','',
            f'四配置 HOTA 严格递增的逐种子结果为 {", ".join(swing)}。配置间描述性交互的 HOTA 均值为 {diag["interaction_mean"]["HOTA"]:+.3f} 点。',
            f'同检测流下 VisRoute 三种子均值为 {b2_average:.3f} HOTA，ByteTrack 为 {public_rows["PUB_BYTETRACK"]["HOTA"]:.3f}，'
            f'原生 OC-SORT 为 {public_rows["PUB_OCSORT_NATIVE"]["HOTA"]:.3f}。','',
            '三个种子均使用复用的 DanceTrack val25。在线推理只读取冻结检测和当帧与历史信息。GT 用于 train40 拟合与标定，以及封存后的正式评分和离线 CLEAR 案例。',
            '逐个案的匹配 IoU 来自离线 CLEAR 回放。报告保留了阈值、身份切换与旁观者上下文，在线打分未留档。 [案例](cases.jsonl) · [诊断](diagnostics.json)' if case_available else
            '正式评分通过。离线案例导出缺失，见案例失败凭据。 [诊断](diagnostics.json)'])
    else:
        lines.extend(['正式评分未完成验收，论文主张门无法判定。失败原因及最后完成阶段见运行清单。'])
    lines.extend(['','研究端下一步核对表 1、表 4 和主张边界后归档。本轮到 R 停止。',''])
    (REPORT/'README.md').write_text('\n'.join(lines))
    (REPORT/'CLAIMS_FROM_RESULTS.md').write_text(f'# S51 主张边界\n\n**{claim}**。\n\n'+(
        'Part A 的三项冻结门记录在 gates.csv。邻框整体增量包含纹理和相对几何，两者的贡献未单独识别。四配置交互是描述性统计。公开基线的范围是同一检测流下的默认实现。\n'
        if complete else '未获得通过验收的闭环评分。邻框收益、四配置交互及公开基线差值均无新结论。\n'))
    print(dict(report=REPORT.name,complete=complete,claim=claim,artifacts=artifacts(attempt)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt',type=Path)
    parser.add_argument('--index-only',action='store_true')
    args=parser.parse_args()
    if args.index_only:
        print(artifacts(args.attempt))
    else:
        export(args.attempt)
