#!/usr/bin/env python3
"""Export S25's observed results, including a detector-gate or engineering stop."""

from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import shutil

from s25_assets import PROTOCOL, ROOT, RUN, SPEC, read, sha, write


REPORT = ROOT/SPEC['report_directory']


def optional(path):
    return read(path) if path.is_file() else None


def csv_write(name,rows):
    if not rows:
        return
    path=REPORT/name
    with path.open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with path.open(newline='') as handle:
        if list(csv.DictReader(handle))!=[{k:str(v) for k,v in r.items()} for r in rows]:
            raise RuntimeError(f'CSV export differs for {name}')


def track_metrics():
    val=read(RUN/'input_inventory.json')['sequences']['val']
    output=RUN/'official'
    file=output/'stage_c'/'bundle.json'
    if not file.exists():
        file=output/'stage_b_motion'/'bundle.json'
    if not file.exists():
        return None,0,0
    bundle=read(file)
    both,per,clear=[],[],[]
    for arm,data in bundle['scores'].items():
        judge=bundle['clear'][arm]
        if set(data['per_sequence'])!=set(val):
            raise RuntimeError('S25 official val25 table incomplete')
        for seq, row in {'COMBINED_SEQ':data['COMBINED_SEQ'],**data['per_sequence']}.items():
            combined=seq=='COMBINED_SEQ'
            tax=judge['combined'] if combined else judge['per_sequence'][seq]
            loc=f'scores/{arm}/{seq if combined else "per_sequence/"+seq}'
            prefix=dict(run_id=arm,condition=arm,seed='NA' if arm=='DEIM_OCSORT_BYTE' else '13',scope_id='dancetrack_val25',
                        sequence=seq,status='COMPLETED',num_frames=25508 if combined else val[seq]['frames'])
            if tax['idsw']!=row['IDSW']:
                raise RuntimeError(f'S25 TrackEval CLEAR mismatch in reported {arm}/{seq}')
            fields=dict(prefix,**row,high_overlap_idsw=tax['high_overlap'],after_gap_idsw=tax['after_gap'],
                        source_artifact_id=str(file.relative_to(RUN)),source_locator=loc,missing_reason='')
            (both if combined else per).append(fields)
            clear.append(dict(prefix,**tax))
    csv_write('aggregate_metrics.csv',both)
    csv_write('per_sequence_metrics.csv',per)
    csv_write('clear_breakdown.csv',clear)
    return bundle,len(both),len(per)


def learning_curves():
    records=[]
    count=0
    det_path=RUN/'detector_training/s25_stage_b_v1'
    lanes={'DEIM_DFINE_L_PERSON':det_path}
    lanes.update({arm:RUN/'association_fit'/arm for arm in ('E2E_BASE','E2E_OUR')})
    for label,folder in lanes.items():
        for source in sorted(folder.glob('rank*.jsonl')):
            rank=int(source.stem[4:])
            totals=defaultdict(Counter)
            last_step=0
            with source.open() as stream:
                for line in stream:
                    data=json.loads(line)
                    if data['step']!=last_step+1 or not all(math.isfinite(x) for x in data.values()):
                        raise RuntimeError(f'nonfinite or nonconsecutive step in {source}')
                    last_step=data['step']
                    epoch=data['epoch']
                    bucket=totals[epoch]
                    bucket.update(loss=data['loss'],steps=1)
                    bucket['elapsed_seconds']=data.get('seconds',data.get('elapsed_seconds'))
                    bucket['lr']=data['lr']
                    bucket['step']=data['step']
                    bucket['samples']=data.get('frames_seen',data['step'])
            count+=last_step
            for epoch,values in totals.items():
                records.append(dict(run_id=label,rank=rank,seed=13,scope_id='dancetrack_train40',
                   epoch=epoch,steps=values['steps'],end_step=values['step'],mean_loss=values['loss']/values['steps'],
                   lr_end=values['lr'],exposure=values['samples'],elapsed_seconds=values['elapsed_seconds'],
                   source=str(source.relative_to(RUN))))
    csv_write('learning_curves.csv',records)
    return count


def decision_summary(end,detector,verdict):
    summary=f"北京时间 {end['ended_at'][:19].replace('T',' ')} 关闭 S25 主尝试。结果为 `{end['status']}`。"
    if detector:
        summary+=f"DEIM val25 静态检测 DetA {detector['deta']:.3f}，最高档阈值 {detector['threshold']:.2f}。"
    if verdict:
        delta=verdict['mean_diff']
        summary+=f"配对变化 {delta['HOTA']:+.3f} HOTA、{delta['AssA']:+.3f} AssA，{verdict['sequence_wins']}/25 段胜出。"
    if end['failure']:
        summary+=f"阻断发生在 Stage {end['completed_scope']}。证据见运行清单。"
    return summary


def index(backup):
    artifacts=[]
    def add(path,key,location,role,digest=None):
        artifacts.append(dict(artifact_id=key,location=location,path=str(path) if location=='server' else path.name,
                    role=role,bytes=path.stat().st_size,sha256=digest or sha(path)))
    known=['stage_a0.json','runtime_lock.json','stage_a_association.json','input_inventory.json','upstream_receipt.json',
           'stage_c_fit_plan.json','stage_c_projection.json','terminal.json','detector_gpu1_profile.json',
           'stage_b_detector_gate.json','stage_d_gate.json','native_receipt.json']
    paths={RUN/name for name in known if (RUN/name).is_file()}
    for pattern in ('guards/*/*.json','official/*/bundle.json','sources/*/scripts/*.py','*_fps_gpu1.json',
                    '*_val_receipt.json','*_calibration.json','*/**/rank*_summary.json','detector_training/*/final.*',
                    'association_fit/*/final.*','val_trackers/*/*.txt','val_trackers/*/*.decisions.jsonl'):
        paths.update(RUN.glob(pattern))
    for path in sorted(paths):
        add(path,str(path.relative_to(RUN)),'server','Immutable S25 run result or snapshot')
    for item in backup['archives']:
        path=Path(item['path'])
        add(path,path.name,'server','Verified CPU backup archive',item['sha256'])
    sums=Path(backup['checksums'])
    add(sums,'backup_sha256sums','server','Backup checksums')
    for path in sorted(REPORT.iterdir()):
        if path.is_file() and path.name!='artifacts.json':
            add(path,path.name,'git','S25 report file')
    write(REPORT/'artifacts.json',dict(files=artifacts))


def handoff(summary,next_action,status):
    relative=SPEC['report_directory']
    link=f' [权威报告](../../{relative}/README.md)'
    pointer=ROOT/'docs/a2a/LATEST.md'
    head,tail=pointer.read_text().split('\n---\n',1)
    if '当前任务 · S25' not in head:
        raise RuntimeError('current handoff changed while S25 ran')
    pointer.write_text(f'# Latest Experiment Handoff\n\n## 当前任务 · S25（`{status}`）\n\n{summary}\n\n{next_action}{link}\n\n---\n{tail}')
    doc=ROOT/SPEC['task_document']
    text=doc.read_text().splitlines(keepends=True)
    text[2]=f'> 当前状态为 **`{status}`**。{link}\n'
    doc.write_text(''.join(text))
    for path,label,ref in (('docs/progress_log.md','\n## 2026-12-08 · S25 Stage E\n\n',f'../{relative}'),
        ('reports/README.md','\n- S25。',str(Path(relative).relative_to('reports')))):
        with (ROOT/path).open('a') as out:
            out.write(f'{label}{summary}{next_action} [报告]({ref}/README.md)\n')


def finalize():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('S25 report requires CPU-only environment')
    end=read(RUN/'terminal.json')
    backup=read(RUN/'stage_a0.json')
    REPORT.mkdir(parents=True)
    shutil.copyfile(PROTOCOL,REPORT/'protocol_snapshot.yaml')
    write(REPORT/'backup_verification.json',backup)
    detector=optional(RUN/'stage_b_detector_gate.json')
    decision=optional(RUN/'stage_d_gate.json')
    associated=optional(RUN/'stage_a_association.json')
    detector_profile=optional(RUN/'detector_gpu1_profile.json')
    _,agg,per=track_metrics()
    trace_rows=learning_curves()
    profiles={arm:optional(RUN/f'{arm}_fps_gpu1.json') for arm in ('E2E_BASE','E2E_OUR')}
    omitted=[]
    if not per:
        omitted.append(dict(deliverable='aggregate/per-sequence tracking metrics',reason='No completed TrackEval rollout'))
    elif not decision:
        omitted.append(dict(deliverable='paired association metrics and profiles',reason='Stage C gated off or incomplete'))
    if not trace_rows:
        omitted.append(dict(deliverable='full training learning curve',reason='No recorded full training steps'))
    inspected={}
    for file in sorted((RUN/'guards').glob('*/result.json')):
        value=read(file)
        if any(gpu not in (1,2,3,4,6,7) for gpu in value['physical']):
            raise RuntimeError('forbidden physical GPU found in S25 receipt')
        inspected[file.parent.name]=value
    write(REPORT/'run_manifest.json',dict(terminal=end,backup=backup,upstream=optional(RUN/'upstream_receipt.json'),
        inputs=optional(RUN/'input_inventory.json'),runtime=optional(RUN/'runtime_lock.json'),gpu_jobs=inspected,
        stage_c=optional(RUN/'stage_c_fit_plan.json'),omissions=omitted))
    write(REPORT/'diagnostics.json',dict(detector=detector,promotion=decision,profile_gpu1=detector_profile,
        association_profiles=profiles,trial_status=end['status'],val25_usage='fixed scoring; Stage B compared the three prespecified detector cutoffs',
        high_overlap_definition='CLEAR switch at IoU 0.50 with another current GT box overlap IoU >= 0.30',
        same_state_counterfactual='NOT_RUN'))
    write(REPORT/'checks.json',dict(status=end['status'],backup_compatibility='PASS',association_A=associated,
        aggregate_rows=agg,per_sequence_rows=per,finite_full_training_rank_steps=trace_rows,
        completed_gpu_jobs=sum(row['status']=='COMPLETED' for row in inspected.values()),
        hands_off_independent_reproduction='NOT_RUN',scope_coverage='25 expected sequences per completed tracker'))
    summary=decision_summary(end,detector,decision)
    if end['status']=='DETECTOR_GATE_NOT_MET':
        next_action='研究端复核检测止损与底座证据后，决定是否另外立项路线 B。'
    elif decision:
        next_action='研究端复核冻结晋级门与结论边界，再决定是否立项后续工作。'
    else:
        next_action='研究端复核已保留的阻断证据与前置结果。'
    spent=end['resources']
    (REPORT/'README.md').write_text(f'# S25 DEIM-VDA-MOTIP\n\n{summary}\n\n'
        f"已消耗 {spent['wall_hours']:.3f} 小时、{spent['gpu_hours']:.3f} GPUh。核心与扩展备份已核验。\n\n"
        f'{next_action} [运行清单](run_manifest.json) · [备份](backup_verification.json) · [指标与裁决](diagnostics.json) · [检查](checks.json)\n')
    (REPORT/'EXPERIMENT_AUDIT.md').write_text('# S25 确定性检查\n\n源评分、运行及工程收据见检查表。语义审阅待补。[检查](checks.json)\n')
    (REPORT/'CLAIMS_FROM_RESULTS.md').write_text('# S25 结果范围\n\n'+summary+' 结论审阅待补。[诊断](diagnostics.json)\n')
    index(backup)
    handoff(summary,next_action,end['status'])


if __name__=='__main__':
    finalize()
