"""S31 Git-readable report export with exact planned/completed coverage and original evidence."""
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess
from s31_common import *

METRICS=('HOTA','AssA','DetA','IDF1','MOTA','IDSW','FP','FN','Frag')

def csv_write(path,fields,rows):
    with path.open('w') as stream:
        out=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');out.writeheader();out.writerows(rows)

def metric_tables():
    agg=[];per=[];pre=read(RUN/'preflight.json')
    for domain in ('dance','sports'):
        scope=domain+'_val';seqs=sorted(pre['sequences'][scope])
        for phase in ('baseline','occ','hybrid'):
            path=(S30/'official'/domain/'bundle.json') if phase=='baseline' else (RUN/'official'/phase/domain/'bundle.json')
            bundle=read(path) if path.exists() else None
            if phase=='baseline':planned=bundle['identities']
            elif phase=='occ':planned={f'OCC_s{s}':dict(condition='B2_PAFPN_RT_SAM2_OCC_ONLY',seed=s) for s in (13,37,73)}
            else:
                planned={'B0_s0':dict(condition='B0_HYBRID_MOTION',seed=0)}
                for target,condition in [('B1','B1_HYBRID_PAFPN_RT'),('Y2','B2_HYBRID_PAFPN_RT')]+([('OCC','B2_HYBRID_SAM2_OCC_ONLY')] if (RUN/'track2_decision.json').exists() and read(RUN/'track2_decision.json')['hybrid_occ_trigger'] else []):
                    planned.update({f'{target}_s{s}':dict(condition=condition,seed=s) for s in (13,37,73)})
            for key,identity in planned.items():
                scores=bundle['scores'].get(key) if bundle else None
                base=dict(run_id=f's31_{phase}_{domain}_{key}',condition=identity['condition'],seed=identity['seed'],scope_id=scope,
                    status='COMPLETED' if scores else 'NOT_RUN',missing_reason='' if scores else 'stage pending, gate stopped, or run incomplete',
                    reused=phase=='baseline',source_path=str(path) if scores else '',source_key=key,phase=phase,
                    metric_source='official_TrackEval_COMBINED_SEQ',provenance='CROSS_TRACKING_DETECTOR_TRANSFER' if domain=='sports' else 'S26_TRAIN40_ONLY')
                agg.append(dict(base,sequence='COMBINED_SEQ',expected_sequences=len(seqs),completed_sequences=len(scores['per_sequence']) if scores else 0,**({k:scores['COMBINED_SEQ'][k] for k in METRICS} if scores else {})))
                if domain=='sports':
                    for sport in ('basketball','football','volleyball'):
                        n=sum(pre['sequences'][scope][s]['sport']==sport for s in seqs)
                        agg.append(dict(base,scope_id=scope+'_'+sport,sequence='COMBINED_SEQ',expected_sequences=n,completed_sequences=n if scores else 0,**({k:scores['strata'][sport][k] for k in METRICS} if scores else {})))
                for seq in seqs:per.append(dict(base,sequence=seq,expected_sequences=1,completed_sequences=1 if scores else 0,**({k:scores['per_sequence'][seq][k] for k in METRICS} if scores else {})))
    mpath=RUN/'official/mot17/bundle.json';mot=read(mpath) if mpath.exists() else None
    planned={f'{lane}_{target}_{mode}_s{s}':dict(condition=('B1' if target=='B1' else 'B2')+('_HYBRID_PAFPN_RT' if mode=='hybrid' else '_PAFPN_RT'),seed=s,lane=lane) for lane in ('transfer','indomain') for target in ('B1','Y2') for mode in ('plain','hybrid') for s in (13,37,73)}
    planned.update({c:dict(condition=c,seed=0,lane='shared_control') for c in ('B0_OCSORT_USEBYTE','B0_HYBRID_MOTION')})
    seqs=mot['sequences'] if mot else [f'MOT17-{i:02d}-FRCNN' for i in (2,4,5,9,10,11,13)]
    for key,identity in planned.items():
        scores=mot['scores'].get(key) if mot else None
        lane=identity['lane'];base=dict(run_id=f's31_mot17_{key}',condition=identity['condition'],seed=identity['seed'],scope_id='mot17_val_half_'+lane,phase='mot17',
          status='COMPLETED' if scores else 'NOT_RUN',missing_reason='' if scores else 'MOT17 lane pending/unavailable or scientific-input provenance unresolved',
          reused=False,source_path=str(mpath) if scores else '',source_key=key,metric_source='official_TrackEval_COMBINED_SEQ',provenance=mot['provenance']['detector']['official_model'] if mot else 'authorized ablation or COCO-only fallback pending')
        agg.append(dict(base,sequence='COMBINED_SEQ',expected_sequences=7,completed_sequences=7 if scores else 0,**({k:scores['COMBINED_SEQ'][k] for k in METRICS} if scores else {})))
        per.extend(dict(base,sequence=s,expected_sequences=1,completed_sequences=1 if scores else 0,**({k:scores['per_sequence'][s][k] for k in METRICS} if scores else {})) for s in seqs)
    fields=['run_id','condition','seed','scope_id','sequence','status','missing_reason','expected_sequences','completed_sequences',*METRICS,'phase','reused','metric_source','provenance','source_path','source_key']
    csv_write(REPORT/'aggregate_metrics.csv',fields,agg);csv_write(REPORT/'per_sequence_metrics.csv',fields,per)
    summaries=[]
    groups={(r['scope_id'],r['condition']) for r in agg if r['status']=='COMPLETED' and r['seed']!=0}
    for scope,condition in sorted(groups):
        rows=[r for r in agg if r['scope_id']==scope and r['condition']==condition and r['status']=='COMPLETED' and r['seed']!=0]
        summaries.append(dict(scope_id=scope,condition=condition,seeds=','.join(str(r['seed']) for r in rows),n=len(rows),
            **{k+'_'+stat:statistics.mean(r[k] for r in rows) if stat=='mean' else statistics.stdev(r[k] for r in rows) if len(rows)>1 else '' for k in METRICS for stat in ('mean','sample_std')}))
    csv_write(REPORT/'seed_summary.csv',['scope_id','condition','seeds','n',*[k+'_'+s for k in METRICS for s in ('mean','sample_std')]],summaries)
    # Reproducible descriptive video cases; no same-state or sole-mechanism causal interpretation.
    cases=[]
    for domain in ('dance','sports'):
        for kind in ('success','failure','unchanged'):
            candidates=[]
            new=[r for r in per if r['phase']=='occ' and r['scope_id']==domain+'_val' and r['seed']==13 and r['status']=='COMPLETED']
            for row in new:
                before=next(r for r in per if r['phase']=='baseline' and r['scope_id']==row['scope_id'] and r['source_key']=='SAM2_s13' and r['sequence']==row['sequence'])
                delta=row['HOTA']-before['HOTA'];tag='success' if delta>0 else 'failure' if delta<0 else 'unchanged'
                if tag==kind:candidates.append(dict(scope=row['scope_id'],sequence=row['sequence'],seed=13,before_hota=before['HOTA'],after_hota=row['HOTA'],delta_hota=delta,
                    before_source=before['source_path'],after_source=row['source_path'],sampling_stratum=kind,unit='video descriptive independent rollouts',same_state_causal=False,
                    trajectory_before=str(S30/'students'/domain/'SAM2/seed13/val_trackers/B2_PAFPN_RT'/f"{row['sequence']}.txt"),
                    trajectory_after=str(RUN/'students'/domain/'OCC/seed13/val_trackers/B2_PAFPN_RT'/f"{row['sequence']}.txt"),
                    gt_source=str(Path(pre['sequences'][domain+'_val'][row['sequence']]['path'])/'gt/gt.txt')))
            cases.extend(sorted(candidates,key=lambda r:r['sequence'])[:1])
    with (REPORT/'cases.jsonl').open('w') as stream:
        for row in cases:stream.write(json.dumps(row,allow_nan=False)+'\n')
    return agg,per

def training_and_efficiency():
    curves=[];checkpoints=[]
    for path in sorted(RUN.rglob('steps.jsonl')):
        if 'pair_fit' not in path.parts:continue
        data=[json.loads(line) for line in path.read_text().splitlines()];last={r['epoch']:r['step'] for r in data}
        for row in data:
            if row['step']==1 or row['step']%100==0 or row['step']==last[row['epoch']]:curves.append(dict(source=str(path.relative_to(RUN)),**row))
        summary=path.with_name('summary.json')
        if summary.exists():checkpoints.append(dict(source=str(summary),summary=read(summary),selection='fixed epoch6 final; no val-based checkpoint choice',raw_step_sha256=sha(path)))
    csv_write(REPORT/'learning_curves.csv',['source','epoch','step','samples','lr','grad_norm','elapsed_seconds','loss','association','contrastive','visibility','separation'],curves)
    write(REPORT/'checkpoint_selection.json',dict(checkpoints=checkpoints,export='first/every100/epochfinal; complete raw JSONLs on data disk'))
    efficiency=[read(p) for p in sorted((RUN/'efficiency').glob('*.json'))]
    csv_write(REPORT/'efficiency_frontier.csv',['condition','seed','physical_gpu','sequence','fps','peak_vram_gib','detector_ms','feature_ms','association_ms','ms_per_frame','measured_frames','warmup_frames','definition'],efficiency)

def index_artifacts():
    files=[]
    for location,base in (('git',REPORT),('server',RUN)):
        for path in sorted(base.rglob('*')):
            if path.is_symlink() or not path.is_file() or path.name in ('status.json','artifacts.json','download_progress.json') or path.suffix in ('.log','.tmp','.partial'):continue
            if 'review_snapshots' in path.parts or any(p.startswith('.') for p in path.relative_to(base).parts):continue
            files.append(dict(location=location,path=str(path.relative_to(ROOT)) if location=='git' else str(path),bytes=path.stat().st_size,sha256=sha(path),role='report evidence' if location=='git' else 'source/input/attempt/raw result',access='Git' if location=='git' else 'server data disk'))
    for path in sorted((ROOT/'scripts').glob('s31_*.py')):files.append(dict(location='git',path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),role='resolved implementation',access='Git'))
    write(REPORT/'artifacts.json',dict(files=files,transient_rois='Sports ROI bytes reside in anonymous RAM until controller exit; exact hashes match S30v2 receipts. Raw ROI contents unavailable after release; original images/weights/projection persist.'))

def verify(agg,per):
    cells=0;cache={};keys=[]
    for row in agg+per:
        keys.append((row['run_id'],row['scope_id'],row['sequence']))
        if row['status']!='COMPLETED':continue
        if row['source_path'] not in cache:cache[row['source_path']]=read(row['source_path'])
        value=cache[row['source_path']]['scores'][row['source_key']]
        if row['sequence']!='COMBINED_SEQ':source=value['per_sequence'][row['sequence']]
        elif row['scope_id'].startswith('sports_val_'):source=value['strata'][row['scope_id'][len('sports_val_'):]]
        else:source=value['COMBINED_SEQ']
        for k in METRICS:
            if row[k]!=source[k]:raise RuntimeError(f'Metric export differs {row["run_id"]}/{k}')
            cells+=1
    if len(keys)!=len(set(keys)):raise RuntimeError('Duplicate scope/seed/video report key')
    write(REPORT/'report_verification.json',dict(status='PASS',at=now(),metric_cells_checked=cells,aggregate_rows=len(agg),per_sequence_rows=len(per),
        completed_aggregate_rows=sum(r['status']=='COMPLETED' for r in agg),completed_per_sequence_rows=sum(r['status']=='COMPLETED' for r in per),independent_reproduction=False,
        scope='existing source metric equality and explicit coverage; not a training or inference reproduction'))

def handoff(state,text):
    latest=ROOT/'docs/a2a/LATEST.md';old=latest.read_text();history=old[old.index('<!-- S30_V2_RUNTIME_HANDOFF -->'):]
    latest.write_text(f'# Latest Experiment Handoff\n\n## 当前任务 · S31（{state}）\n\n{text} 零检测训练、零SAM2重提，GPU0/5排除，禁止自动commit/push或上传。\n\n[权威报告](../../{REPORT.relative_to(ROOT)}/README.md) · [任务书](S31_HYBRID_MOTION_OCC_MECHANISM_AND_MOT17_TASK.md) · [冻结协议](../../{PROTOCOL.relative_to(ROOT)})\n\n---\n\n'+history)
    index=ROOT/'reports/README.md';prior=index.read_text();marker='<!-- S31_RUNTIME_HANDOFF -->'
    if marker in prior:prior=prior[prior.index('<!-- S30_V2_RUNTIME_HANDOFF -->'):] if '<!-- S30_V2_RUNTIME_HANDOFF -->' in prior else prior.split('\n\n',1)[1]
    index.write_text(f'{marker}\nS31 {state}：{text} [报告](feasibility/{ID}/README.md)\n\n'+prior)
    progress=ROOT/'docs/progress_log.md';marker='<!-- S31_'+state+' -->'
    if marker not in progress.read_text():
        with progress.open('a') as out:out.write(f'\n{marker}\n## {now()[:10]} · S31 {state}\n\n{text} 证据`{RUN}`，限制与精确下一步见[报告](../{REPORT.relative_to(ROOT)}/README.md)。未自动commit/push或上传。\n')

def export():
    REPORT.mkdir(parents=True,exist_ok=True)
    for p in (ROOT/'docs/templates/report_bundle').iterdir():
        if p.is_file() and not (REPORT/p.name).exists():shutil.copyfile(p,REPORT/p.name)
    terminal=read(RUN/'execution_terminal.json') if (RUN/'execution_terminal.json').exists() else None
    state='COMPLETED_STAGE_E' if terminal and terminal['status']=='COMPLETED' else 'STOPPED_PARTIAL' if terminal else read(RUN/'status.json')['stage']
    decision=read(RUN/'decision.json') if (RUN/'decision.json').exists() else None
    lane=read(RUN/'mot17_lane.json') if (RUN/'mot17_lane.json').exists() else None
    if terminal and terminal['failure']:text=f"执行已停止，失败/未完成原因：{terminal['failure']['error']}。"
    elif decision:text=f"Track1过门={decision['track1_pass']}；Track2数值门={decision['track2']['mechanism_numerical_gate_pass']}；MOT17={lane['status'] if lane else '待执行'}。"+('已按协议停止。' if terminal else '自动继续后续冻结阶段。')
    elif (RUN/'track2_decision.json').exists():text=f"Track2两域各3种子训练/评测完成，数值门={read(RUN/'track2_decision.json')['mechanism_numerical_gate_pass']}；继续Hybrid前端闭环与MOT17，未作最终主张判断。"
    else:text='Stage A已过，正执行Track2的特征提取与3种子固定6轮训练；尚无本轮科研结论。'
    for name in ('preflight.json','hardware_preflight.json','stage_a_gate.json','hybrid_cpu_acceptance.json','hybrid_prefix_gate.json','occ_pooling_acceptance.json','occ_only_target_audit.json','occ_student_cpu_acceptance.json','mot17_availability.json','mot17_provenance_issue.json','mot17_resolution.json','mot17_lane.json','mot17_runtime_lock.json','track2_decision.json','decision.json','test35_submissions.json','execution_terminal.json'):
        if (RUN/name).exists():shutil.copyfile(RUN/name,REPORT/name)
    if not (REPORT/'mot17_availability.json').exists():write(REPORT/'mot17_availability.json',dict(status='ACQUISITION_RUNNING',provenance_resolution='required'))
    if not (REPORT/'test35_submissions.json').exists():write(REPORT/'test35_submissions.json',dict(status='NOT_RUN',reason='promotion gate pending',uploaded=False))
    shutil.copyfile(PROTOCOL,REPORT/'protocol_snapshot.yaml')
    import importlib.metadata as metadata
    before=read(RUN/'base_mot_environment_before.json')['packages']
    overlay=(S26/'python_deps').resolve()
    distributions=list(metadata.distributions())
    after={d.metadata['Name']:d.version for d in distributions if not Path(str(d.locate_file(''))).resolve().is_relative_to(overlay)}
    overlay_versions={d.metadata['Name']:d.version for d in distributions if Path(str(d.locate_file(''))).resolve().is_relative_to(overlay)}
    write(RUN/'base_mot_environment_after.json',dict(at=now(),packages=after))
    write(REPORT/'base_mot_environment_check.json',dict(status='PASS' if before==after else 'FAIL',at=now(),before_package_count=len(before),after_package_count=len(after),
          safe_runtime_versions={k:after.get(k) for k in ('torch','torchvision','numpy','scipy','opencv-python')},
          before_source=str(RUN/'base_mot_environment_before.json'),before_sha256=sha(RUN/'base_mot_environment_before.json'),
          after_source=str(RUN/'base_mot_environment_after.json'),after_sha256=sha(RUN/'base_mot_environment_after.json'),
          runtime_overlay=dict(path=str(overlay),existing_reused_versions=overlay_versions,excluded_from_base_installation_comparison=True),
          limitation='exact base-installation package-name/version equality, not a byte-for-byte environment filesystem audit; existing S26 PYTHONPATH dependencies recorded separately; full records remain on data disk'))
    if before!=after:raise RuntimeError('MOT environment package snapshot changed')
    locks={p.name:read(p) for p in RUN.glob('*_lock.json') if 'memory' not in p.name}
    write(REPORT/'runtime_lock.json',dict(code_commit=read(RUN/'stage_a0.json')['code_commit'],protocol_sha256=sha(PROTOCOL),locks=locks))
    write(REPORT/'dirty_source_record.json',dict(base_commit=read(RUN/'stage_a0.json')['code_commit'],sources={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'scripts').glob('s31_*.py'))},contents='working-tree scripts plus immutable per-stage data-disk snapshots'))
    agg,per=metric_tables();training_and_efficiency();verify(agg,per)
    write(REPORT/'quality_same_inputs.json',dict(evaluations=[dict(source=str(p),data=read(p)) for p in sorted((RUN/'students').glob('*/*/seed*/quality_same_inputs.json'))],
          scope='GT-free same detector proposals/ROI tensors across OCC, silhouette andY2 heads; onlyOCC produces trajectories; no claim of sole-mediator causality'))
    limitations=['SAM2-derived occupancy is a quantized archived model pseudo-label, not human visible/depth GT; projection cannot establish true occluder depth.',
        'PolicyTracker already shared native ORU; new Hybrid bundle is not an ORU-only ablation or an official Hybrid-SORT reproduction.',
        'All val scopes were previously exposed; no new validation tuning is authorized; fixed promotion gates are investment criteria, not statistical significance or global SOTA proof.',
        'OCC-only vs silhouette changes full label distribution and independently fitted heads/calibration; it cannot isolate det_quality as the sole causal mediator.',
        'S27 Dance seed13 retains historical S26 non-strict calibration; Sports is CROSS_TRACKING_DETECTOR_TRANSFER.',
        'Teacher GT prompts in archived chunks may cross student calibration-tail boundaries; these training tails are not independent of teacher target generation.',
        'MOT17 v2 forbids the full-train bytetrack_x_mot17 test model; user authorized official ablation plus checksum-verified COCO-only fallback. Dataset-exposure provenance is documentary, not cryptographically attested.',
        'Semantic reviews pending; deterministic reconciliation is not independent experiment reproduction.']
    manifest=read(ROOT/'docs/templates/report_bundle/run_manifest.json')
    manifest.update(experiment_id=ID,status=state,stage='E' if terminal else 'B',created_at=now(),decision='STOPPED_AT_GATE' if terminal and terminal['failure'] else 'STOP_STAGE_E' if terminal else 'RUNNING',decision_reason=text,
      protocol=dict(path=str(PROTOCOL.relative_to(ROOT)),sha256=sha(PROTOCOL),original_snapshot=str(RUN/'protocol_runtime.yaml'),frozen_at=read(RUN/'stage_a0.json')['begin']),
      code=dict(commit=read(RUN/'stage_a0.json')['code_commit'],dirty=True,source_index_artifact_id='dirty_source_record.json',evaluator='pinned official TrackEval via run_s15_motip.evaluate_trackers'),
      inputs=dict(dataset='DanceTrack train40/val25, SportsMOT train45/val45; optional MOT17 FRCNN7 halves',gt_usage='train loss/pseudo-label projection and train-tail calibration; official evaluation after GT-free tracking only'),
      conditions=sorted({r['condition'] for r in agg}),planned_runs=[{k:r[k] for k in ('run_id','scope_id','seed','status','reused')} for r in agg],
      attempts=[read(p) for p in sorted((RUN/'guards').glob('*/result.json'))],authoritative_evaluations=[str(p) for p in (RUN/'official').rglob('bundle.json')],
      training=read(REPORT/'checkpoint_selection.json'),resources=terminal or dict(status='RUNNING'),limitations=limitations,
      next_action='Finish fresh semantic reviews and research-side review of existing results only; no automatic reruns.' if terminal else 'Keep guarded B-C running; D uses user-authorized v2 ablation/COCO fallback with clean current half split; automatically export Stage E then stop.')
    write(REPORT/'run_manifest.json',manifest)
    write(REPORT/'checks.json',dict(checks=[dict(name='frozen asset lineage',status='PASS',evidence='preflight.json'),dict(name='OCC5-video target sanity',status=read(RUN/'occ_only_target_audit.json')['status'],evidence='occ_only_target_audit.json'),dict(name='Hybrid physical200-frame prefix7conditions',status='PASS',evidence='hybrid_prefix_gate.json'),dict(name='MOT package snapshot',status='PASS',evidence='base_mot_environment_check.json'),dict(name='metric export/source equality and coverage',status='PASS',evidence='report_verification.json'),dict(name='fresh semantic reviews',status='PENDING'),dict(name='independent experiment reproduction',status='NOT_RUN')]))
    write(REPORT/'diagnostics.json',dict(occ_audit=read(RUN/'occ_only_target_audit.json'),new_clear_sources=[str(p) for p in (RUN/'official').rglob('clear_events.json')],mechanism_causal_limitations=limitations,cases='cases.jsonl; video descriptive independent rollouts'))
    (REPORT/'README.md').write_text(f'''# S31 · Hybrid-OC / SAM2 OCC-only / MOT17

状态 `{state}`。{text}

Stage A资产、纯遮挡目标与七组物理前缀门均通过。原MOT环境不改，固定物理GPU1/2/3/4/6/7 UUID，0/5禁用。零检测重训、零SAM2重提。两条核心路线按单轮固定3种子13/37/73推进；原始运行 `{RUN}`。

{json.dumps(decision,ensure_ascii=False,indent=2) if decision else '尚无本轮闭环科研结果；NOT_RUN占位不是零分。历史基线行明确标reused。'}

[总体全精度](aggregate_metrics.csv) · [逐序列](per_sequence_metrics.csv) · [种子均值/标准差](seed_summary.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [标签审计](occ_only_target_audit.json) · [检查](checks.json) · [工件](artifacts.json)

限制：{' '.join(limitations)}

下一步：{manifest['next_action']} 不自动commit/push或上传CodaBench。
''')
    sample=REPORT/'case_template.json'
    if sample.exists():sample.unlink()
    index_artifacts();handoff(state,text);print('S31_REPORT_EXPORTED',state,flush=True)

if __name__=='__main__':export()
