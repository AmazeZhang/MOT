"""Export factual S30 partial/completed reports without running experiments."""
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import statistics
import subprocess
from s30_common import *

METRICS=('HOTA','AssA','DetA','IDF1','MOTA','IDSW','FP','FN','Frag')


def csv_write(path,fields,rows):
    with path.open('w') as stream:
        out=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');out.writeheader();out.writerows(rows)


def tables():
    pre=read(RUN/'preflight.json');agg=[];seqs=[]
    for domain,scope in (('sports','sports_val'),('dance','dance_val'),('teacher','dance_val_teacher')):
        path=RUN/'official'/domain/'bundle.json'
        bundle=read(path) if path.exists() else None
        expected=[(f'{t}_s{s}',{'B1':'B1_PAFPN_RT','Y2':'B2_PAFPN_RT_Y2','SAM2':'B2_PAFPN_RT_SAM2_DISTILL'}[t],s) for t in ('B1','Y2','SAM2') for s in (13,37,73)]
        if domain!='teacher':expected += [(arm,arm,0) for arm in ('B0_OCSORT_USEBYTE','B0_KALMAN_MATCHED')]
        else:expected=[('TEACHER_YOLOX_SAM2_REF','TEACHER_YOLOX_SAM2_REF',0)]
        sequences=bundle['sequences'] if bundle else sorted(pre['sequences']['sports_val' if domain=='sports' else 'dance_val'])
        for name,condition,seed in expected:
            data=bundle['scores'].get(name) if bundle else None
            run_id=f's30_{domain}_{name}'
            base=dict(run_id=run_id,condition=condition,seed=seed,scope_id=scope,status='COMPLETED' if data else 'NOT_RUN',
                      missing_reason='' if data else 'prior execution gate not passed or run incomplete',
                      metric_source='official_TrackEval_COMBINED_SEQ',units='points_0_to_100; counts_integer',
                      reused=bool(bundle and name in bundle.get('reused',{})),
                      provenance='CROSS_TRACKING_DETECTOR_TRANSFER' if domain=='sports' else 'S26_TRAIN40_ONLY',
                      source_json=str(path) if data else '')
            agg.append(dict(base,sequence='COMBINED_SEQ',expected_sequences=len(sequences),completed_sequences=len(data['per_sequence']) if data else 0,
                            **({k:data['COMBINED_SEQ'][k] for k in METRICS} if data else {})))
            if domain=='sports':
                for sport in ('basketball','football','volleyball'):
                    n=sum(pre['sequences']['sports_val'][s]['sport']==sport for s in sequences)
                    agg.append(dict(base,scope_id=f'{scope}_{sport}',sequence='COMBINED_SEQ',expected_sequences=n,completed_sequences=n if data else 0,
                                    **({k:data['strata'][sport][k] for k in METRICS} if data else {})))
            for seq in sequences:
                seqs.append(dict(base,sequence=seq,expected_sequences=1,completed_sequences=1 if data else 0,
                                 **({k:data['per_sequence'][seq][k] for k in METRICS} if data else {})))
    fields=['run_id','condition','seed','scope_id','sequence','status','missing_reason','expected_sequences','completed_sequences',*METRICS,'metric_source','units','reused','provenance','source_json']
    csv_write(REPORT/'aggregate_metrics.csv',fields,agg);csv_write(REPORT/'per_sequence_metrics.csv',fields,seqs)
    summaries=[]
    for scope in sorted({r['scope_id'] for r in agg}):
        for condition in sorted({r['condition'] for r in agg if r['seed']!=0}):
            rows=[r for r in agg if r['scope_id']==scope and r['condition']==condition and r['status']=='COMPLETED' and r['seed']!=0]
            if not rows:continue
            summaries.append(dict(scope_id=scope,condition=condition,seeds=','.join(str(r['seed']) for r in rows),n=len(rows),
                **{f'{k}_{stat}':statistics.mean(r[k] for r in rows) if stat=='mean' else statistics.stdev(r[k] for r in rows) if len(rows)>1 else '' for k in METRICS for stat in ('mean','sample_std')}))
    csv_write(REPORT/'seed_summary.csv',['scope_id','condition','seeds','n',*[f'{k}_{s}' for k in METRICS for s in ('mean','sample_std')]],summaries)
    return agg,seqs


def curves():
    rows=[];checkpoints=[]
    for path in sorted((RUN/'students').glob('*/*/seed*/pair_fit/*/steps.jsonl')):
        domain,target,seed=path.parts[-6:-3]
        data=[json.loads(line) for line in path.read_text().splitlines()]
        last={r['epoch']:r['step'] for r in data}
        for r in data:
            if r['step']==1 or r['step']%100==0 or r['step']==last[r['epoch']]:rows.append(dict(domain=domain,target=target,seed=seed,**r))
        summary=read(path.with_name('summary.json'))
        checkpoints.append(dict(domain=domain,target=target,seed=seed,summary=summary,selection='fixed final epoch6, no val-based selection',raw_steps=str(path),raw_sha256=sha(path)))
    keys=['domain','target','seed','epoch','step','samples','lr','grad_norm','elapsed_seconds','loss','association','contrastive','visibility','separation']
    csv_write(REPORT/'learning_curves.csv',keys,rows)
    write(REPORT/'checkpoint_selection.json',dict(checkpoints=checkpoints,export='step1/every100/epochend; all raw steps retained on data disk'))


def efficiency():
    rows=[]
    for seed in (13,37,73):
        path=RUN/'students/dance/SAM2'/f'seed{seed}/efficiency/B2_PAFPN_RT.json'
        if path.exists():rows.append(dict(condition='B2_PAFPN_RT_SAM2_DISTILL',seed=seed,**read(path),measurement='same native S26 online GPU1 profile; file decode excluded',reused=False))
    for arm in ('B0_OCSORT_USEBYTE','B1_PAFPN_RT','B2_PAFPN_RT'):
        path=S26/'efficiency'/f'{arm}.json'
        if path.exists():rows.append(dict(condition=arm,seed=13,**read(path),measurement='historical S26 GPU1; source reused, no new speed test',reused=True))
    profile=RUN/'teacher_profile/dancetrack0004.json'
    if profile.exists():
        p=read(profile);rows.append(dict(condition='TEACHER_YOLOX_SAM2_REF',seed=0,physical_gpu=p['physical_gpu'],fps=p['decode_and_chunk_state_inclusive_fps'],
            peak_vram_gib=p['peak_vram_gib'],ms_per_frame=p['online_ms_per_frame'],measurement='live two-environment YOLOX+SAM2 sequential profile over IPC; wall FPS includes decode and chunk loading; VRAM sums per-process torch peaks',reused=False))
    csv_write(REPORT/'efficiency_frontier.csv',['condition','seed','physical_gpu','fps','peak_vram_gib','ms_per_frame','measurement','reused'],rows)


def artifact_index():
    items=[]
    for location,base in (('git',REPORT),('server',RUN)):
        for path in sorted(base.rglob('*')):
            if path.is_symlink() or not path.is_file() or path.name in ('artifacts.json','status.json') or path.suffix in ('.log','.tmp'):continue
            if any(a.startswith('.') for a in path.relative_to(base).parts):continue
            if 'install_cache' in path.parts:continue
            items.append(dict(location=location,path=str(path.relative_to(ROOT)) if location=='git' else str(path),bytes=path.stat().st_size,sha256=sha(path),
                              role='report evidence' if location=='git' else 'immutable attempt/input/source/result evidence',access='Git' if location=='git' else 'server data disk'))
    for path in sorted((ROOT/'scripts').glob('s30_*.py')):
        items.append(dict(location='git',path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),role='resolved implementation source; archived stage snapshots on data disk',access='Git'))
    write(REPORT/'artifacts.json',dict(files=items,transient_roi='exact Sports ROI byte hashes are in per-video cache summaries; RAM arrays unavailable after controller exit'))


def verify(agg,seqs):
    cells=0
    for row in agg+seqs:
        if row['status']!='COMPLETED':continue
        bundle=read(row['source_json']);name=row['run_id'].split(f"s30_{'sports' if row['scope_id'].startswith('sports') else 'teacher' if 'teacher' in row['scope_id'] else 'dance'}_",1)[1]
        value=bundle['scores'][name]
        if row['sequence']!='COMBINED_SEQ':source=value['per_sequence'][row['sequence']]
        elif row['scope_id'].startswith('sports_val_'):source=value['strata'][row['scope_id'].replace('sports_val_','')]
        else:source=value['COMBINED_SEQ']
        for k in METRICS:
            if row[k]!=source[k]:raise RuntimeError('Official metric export mismatch')
            cells+=1
    write(REPORT/'report_verification.json',dict(status='PASS',at=now(),completed_metric_cells_checked=cells,aggregate_rows=len(agg),per_sequence_rows=len(seqs),
          completed_aggregate_rows=sum(r['status']=='COMPLETED' for r in agg),completed_per_sequence_rows=sum(r['status']=='COMPLETED' for r in seqs),
          independent_experiment_reproduction=False,scope='existing result export arithmetic/coverage; not a training/inference reproduction'))


def handoff(state,decision):
    latest=ROOT/'docs/a2a/LATEST.md';text=latest.read_text();start=text.index('## 前序阶段 · S29')
    link=f'../../{REPORT.relative_to(ROOT)}/README.md'
    current=f'''# Latest Experiment Handoff

## 当前任务 · S30（{state}）

SAM2隔离环境与GPU1十帧冒烟已通过。{decision} GPU0/5排除，原MOT环境不修改；无自动commit/push或上传。

[权威报告]({link}) · [任务书](S30_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md) · [协议](../../{PROTOCOL.relative_to(ROOT)})

---

'''
    latest.write_text(current+text[start:])
    index=ROOT/'reports/README.md';marker='<!-- S30_RUNTIME_HANDOFF -->'
    previous=index.read_text()
    if marker in previous:previous=previous.split('<!-- S29_REVIEWED_HANDOFF -->',1)[1];previous='<!-- S29_REVIEWED_HANDOFF -->'+previous
    index.write_text(f'{marker}\nS30 {state}：{decision} [权威报告](feasibility/{ID}/README.md)\n\n'+previous)


def export():
    REPORT.mkdir(parents=True,exist_ok=True)
    for source in (ROOT/'docs/templates/report_bundle').iterdir():
        if source.is_file() and not (REPORT/source.name).exists():shutil.copyfile(source,REPORT/source.name)
    terminal=read(RUN/'execution_terminal.json') if (RUN/'execution_terminal.json').exists() else None
    import importlib.metadata as metadata
    current_packages={d.metadata['Name']:d.version for d in metadata.distributions()}
    original_packages=read(RUN/'base_mot_environment_before.json')['packages']
    environment_status='PASS' if current_packages==original_packages else 'FAIL'
    write(RUN/'base_mot_environment_after.json',dict(at=now(),status=environment_status,packages=current_packages,
          check='exact package-name/version snapshot equality; installation commands explicitly targeted sam2 path; not a byte-for-byte environment filesystem audit'))
    if environment_status!='PASS':raise RuntimeError('Original MOT package snapshot changed')
    state='COMPLETED_STAGE_E' if terminal and terminal['status']=='COMPLETED' else 'STOPPED_PARTIAL' if terminal else 'RUNNING_STAGE_A1'
    failure=terminal['failure']['error'] if terminal and terminal['failure'] else None
    result=read(RUN/'decision.json') if (RUN/'decision.json').exists() else None
    for name in ('preflight.json','sam2_environment.json','base_mot_environment_before.json','base_mot_environment_after.json','hardware_preflight.json','stage_a0_smoke.json','target_pooling_acceptance.json',
                 'teacher_mask_audit.json','stage_b_budget_gate.json','stage_b_gate.json','sports_feature_gate.json','visibility_alignment.json','decision.json','test35_submissions.json','execution_terminal.json'):
        if (RUN/name).exists():shutil.copyfile(RUN/name,REPORT/name)
    shutil.copyfile(PROTOCOL,REPORT/'protocol_snapshot.yaml')
    locks={p.name:read(p) for p in RUN.glob('*_runtime_lock.json')}
    write(REPORT/'dirty_source_record.json',dict(base_commit=read(RUN/'stage_a0.json')['code_commit'],
          sources={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted((ROOT/'scripts').glob('s30_*.py'))},
          contents='scripts/s30_*.py in working tree; exact per-stage copies under run/sources; upstream original files unchanged'))
    write(REPORT/'runtime_lock.json',dict(code_commit=read(RUN/'stage_a0.json')['code_commit'],protocol_sha256=sha(PROTOCOL),stage_locks=locks,
           sam2_environment=read(RUN/'sam2_environment.json'),source_commit=subprocess.check_output(['git','-C',str(SAM_REPO),'rev-parse','HEAD'],text=True).strip(),weight_sha256=sha(WEIGHT)))
    agg,seqs=tables();curves();efficiency();verify(agg,seqs)
    decision=f'执行停在门禁：{failure}；未运行的下游组明确列为NOT_RUN。' if failure else f"主张1={result['claim1_pass']}，主张2={result['claim2']}；按协议完成后停止。" if result else '正在进行预定5段训练视频的教师掩码质量与预算审计；仅A0工程门已通过。'
    limits=['SAM2输出是模型伪参照，不是人工像素GT，不能称为已证明教师上界。',
            'SportsMOT采用CROSS_TRACKING_DETECTOR_TRANSFER。Dance val25及Sports val45均有历史暴露，零本轮val调参。',
            'teacher GT prompts include full training-video chunks; student loss excludes calibration tails, but teacher prompt/image processing may cross those training-tail boundaries; calibration is not independent of teacher label generation.',
            'S27 reused Dance seed13 retains historical S26 non-strict calibration; new SAM2 and seeds37/73 use STRICT_HIGH_EMIT.',
            'fresh semantic review and independent reproduction are separate from deterministic report verification; semantic reviews pending, independent reproduction NOT_RUN.']
    template=read(ROOT/'docs/templates/report_bundle/run_manifest.json')
    template.update(experiment_id=ID,status=state,stage='E' if terminal else 'A1',created_at=now(),decision='STOP_AT_GATE' if failure else 'STOP_STAGE_E' if terminal else 'RUNNING',decision_reason=decision,
        protocol=dict(path=str(PROTOCOL.relative_to(ROOT)),sha256=sha(PROTOCOL),frozen_at=read(RUN/'stage_a0.json')['begin'],deviations=[
            'Actual PAFPN environment torch2.6.0+cu124 differs from illustrative torch2.2; kept untouched.',
            'SAM2 optional CUDA extension disabled as preauthorized; native dynamic mask stability retained.',
            'Exact float16 Sports ROI cache uses anonymous RAM under35GiB disk limit if B is reached.']),
        code=dict(commit=read(RUN/'stage_a0.json')['code_commit'],dirty=True,source_index_artifact_id='runtime_lock.json',third_party_locks=[dict(repo=str(SAM_REPO),commit=subprocess.check_output(['git','-C',str(SAM_REPO),'rev-parse','HEAD'],text=True).strip())]),
        inputs=dict(dataset='DanceTrack train40/val25 and SportsMOT train45/val45',weights=[dict(path=str(WEIGHT),sha256=sha(WEIGHT))],gt_usage='GT only offline train teacher/student loss, train calibration, offline11 mechanism diagnostics, and official TrackEval after rollouts'),
        scopes=[dict(name=k,sequences=len(v),frames=sum(m['frames'] for m in v.values())) for k,v in read(RUN/'preflight.json')['sequences'].items()],
        planned_runs=[dict(run_id=r['run_id'],condition=r['condition'],seed=r['seed'],scope=r['scope_id'],status=r['status']) for r in agg if r['sequence']=='COMBINED_SEQ'],
        attempts=[read(p) for p in sorted((RUN/'guards').glob('*/result.json'))],authoritative_evaluations=[str(p) for p in (RUN/'official').glob('*/bundle.json')],
        resources=terminal or dict(status='RUNNING'),limitations=limits,next_action='Review existing failure/results and semantic audits; no additional experimental route.' if terminal else 'Finish A1 gate; PASS permits B-E automatically within budgets, failure stops route and exports report.')
    write(REPORT/'run_manifest.json',template)
    checks=[dict(name='frozen S21/S24/S26/S27 lineage and caches',status='PASS',evidence='preflight.json'),
            dict(name='isolated SAM2 Py3.11/torch2.5.1cu121 and GPU1 finite10-frame smoke',status='PASS',evidence='sam2_environment.json; stage_a0_smoke.json'),
            dict(name='exact pixel-area target pooling CPU identities',status='PASS',evidence='target_pooling_acceptance.json'),
            dict(name='original MOT package snapshot unchanged',status=environment_status,evidence='base_mot_environment_before.json; base_mot_environment_after.json'),
            dict(name='A1 teacher quality and mask projection',status=read(RUN/'teacher_mask_audit.json')['status'] if (RUN/'teacher_mask_audit.json').exists() else 'RUNNING',evidence='teacher_mask_audit.json'),
            dict(name='report metric export/coverage',status='PASS',evidence='report_verification.json'),
            dict(name='fresh semantic reviews',status='PENDING'),dict(name='independent experiment reproduction',status='NOT_RUN')]
    write(REPORT/'checks.json',dict(checks=checks))
    write(REPORT/'diagnostics.json',dict(teacher_mask_audit=read(RUN/'teacher_mask_audit.json') if (RUN/'teacher_mask_audit.json').exists() else None,
          visibility_alignment='visibility_alignment.json' if (RUN/'visibility_alignment.json').exists() else None,
          limits=limits,classification='engineering acceptance separated from official closed-loop tracking and offline pseudo-reference alignment'))
    (REPORT/'README.md').write_text(f'''# S30 · SAM2像素可见性蒸馏

状态 `{state}`。{decision}

问题：只替换训练期可见性标签，是否修复SportsMOT排球负增益并保持DanceTrack的零SAM2学生推理性能？协议为v1，单轮3种子13/37/73，禁止追加调参。

SAM2独立环境 `{SAM.parent.parent}`，Python3.11 / torch2.5.1cu121；原PAFPN环境保留实际torch2.6.0cu124，未按任务示例降级。已核验固定物理GPU1/2/3/4/6/7 UUID/PCI，GPU0/5禁用。安装缺少setuptools的失败与修复1/2已保留。

{json.dumps(result,ensure_ascii=False,indent=2) if result else '尚无本轮闭环科研结果；A0冒烟不是HOTA证据。'}

[完整精度总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [种子汇总](seed_summary.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [检查](checks.json) · [工件](artifacts.json)

限制：{' '.join(limits)}

数据盘原始产物 `{RUN}`。下一步：{template['next_action']} 不自动commit/push或上传CodaBench。
''')
    # Remove template-only example cases; no fabricated result samples.
    example=REPORT/'case_template.json'
    if example.exists():example.unlink()
    artifact_index();handoff(state,decision)
    marker='<!-- S30_'+state+' -->';progress=ROOT/'docs/progress_log.md'
    if marker not in progress.read_text():
        with progress.open('a') as stream:stream.write(f'\n{marker}\n## {now()[:10]} · S30 {state}\n\n{decision} 已核验隔离环境/输入与GPU1十帧工程门；原始证据`{RUN}`。限制与精确下一步见[报告](../{REPORT.relative_to(ROOT)}/README.md)。未自动commit/push或上传。\n')
    print('S30_REPORT_EXPORTED',state,flush=True)


if __name__=='__main__':export()
