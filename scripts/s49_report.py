"""Git-sized S49 result or stop bundle, with complete planned score coverage."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from s47r_common import INT_METRICS, METRICS_9, now, read_json, sha256_file, write_csv, write_json
from s49_runtime import REPORT, ROOT, RUN, SPEC_SHA, config, csv_rows, inv, rehash


def score_tables(report,raw,reason,scoring_started):
    aggregate,sequence=[],[]
    spec=config(); frames=spec['data']['frame_counts']
    for arm in spec['methods']['order']:
        condition=arm+'_MIX'
        item=raw.get(condition,{})
        for seq in ('COMBINED_SEQ',*frames):
            is_combined=seq=='COMBINED_SEQ'
            data=item.get('COMBINED_SEQ') if is_combined else item.get('per_sequence',{}).get(seq)
            row={'run_id':spec['protocol_id'],'condition':condition,'seed':spec['data']['seed'],'scope_id':'motion_dev8',
                 'sequence':seq,'status':'COMPLETED' if data else ('FAILED' if scoring_started else 'NOT_RUN'),
                 'num_frames':sum(frames.values()) if is_combined else frames[seq],**(data or {m:'' for m in METRICS_9}),
                 'source_artifact_id':'official_score_snapshot' if data else '',
                 'source_locator':f'scores.{condition}.COMBINED_SEQ' if data and is_combined else f'scores.{condition}.per_sequence.{seq}' if data else '',
                 'missing_reason':'' if data else reason}
            (aggregate if is_combined else sequence).append({k:row[k] for k in ('run_id','condition','seed','scope_id','sequence','status','num_frames',*METRICS_9,'source_artifact_id','source_locator','missing_reason')})
    write_csv(report/'aggregate_metrics.csv',list(aggregate[0]),aggregate)
    write_csv(report/'per_sequence_metrics.csv',list(sequence[0]),sequence)
    return aggregate,sequence


def replicate(report=REPORT):
    manifest=read_json(report/'run_manifest.json')
    files=read_json(report/'artifacts.json')['files']
    assert set(files)=={str(p.relative_to(report)) for p in report.rglob('*') if p.is_file() and p.name!='artifacts.json'}
    verified=rehash(report,files)
    raw=report/'evidence/scores.json'
    source=read_json(raw)['scores'] if raw.exists() else {}
    ag=csv_rows(report/'aggregate_metrics.csv'); seq=csv_rows(report/'per_sequence_metrics.csv')
    assert len(ag)==4 and len(seq)==32
    for row in ag+seq:
        item=source.get(row['condition'],{})
        factual=item.get('COMBINED_SEQ') if row['sequence']=='COMBINED_SEQ' else item.get('per_sequence',{}).get(row['sequence'])
        if factual:
            assert row['status']=='COMPLETED'
            assert all((int(row[k]) if k in INT_METRICS else float(row[k]))==factual[k] for k in METRICS_9)
        else:
            assert row['missing_reason'] and all(row[k]=='' for k in METRICS_9)
    decision=manifest['decision']
    if manifest['status']=='COMPLETED':
        from s49_stage_c import decisions
        e=report/'evidence'
        gates,exposed,rerun=decisions(source,read_json(e/'reference_scores.json'),read_json(e/'prefix_and_output_checks.json'))
        csv=csv_rows(e/'gates.csv'); assert csv==[{k:str(v) for k,v in r.items()} for r in gates] and rerun==decision
    return {'artifacts_verified':verified,'aggregate_slots':len(ag),'sequence_slots':len(seq),'decision':decision}


def report(outcome,attempts,elapsed):
    REPORT.mkdir(exist_ok=False)
    e=REPORT/'evidence'; e.mkdir()
    stages={k:RUN/v for k,v in [('A0','stage_a0'),('A1','stage_a1'),('B','stage_b'),('C','stage_c')]}
    for stage,folder in stages.items():
        if not folder.exists(): continue
        for file in sorted(folder.iterdir()):
            if file.is_file() and file.suffix in ('.json','.csv','.diff','.jsonl','.py') and (stage!='A0' or file.name!='input_lock.json'):
                copy=e/(f'{stage}_'+file.name if file.name=='summary.json' else file.name)
                shutil.copyfile(file,copy)
    if (stages['A0']/'input_lock.json').is_file():
        lock=read_json(stages['A0']/'input_lock.json')
        write_json(e/'reference_scores.json',lock['reference_scores'])
        write_json(e/'historical_input_locks.json',lock)
    for start_file in ['start.json','failure.json']:
        if (RUN/start_file).exists(): shutil.copyfile(RUN/start_file,e/start_file)
    score=e/'scores.json'; raw=read_json(score)['scores'] if score.exists() else {}
    aggregate,seq=score_tables(REPORT,raw,outcome['reason'],(e/'gt_boundary.json').is_file())
    rollouts={}
    for f in (RUN/'attempts').glob('*/**/job.json'):
        job=read_json(f)
        if job.get('policy')!='A1': rollouts[(job['policy'],job['sequence'])]=job['status']
    coverage=[{'policy':p,'sequence':s,'expected_frames':n,'status':rollouts.get((p,s),'NOT_RUN')}
              for p in config()['methods']['order'] for s,n in config()['data']['frame_counts'].items()]
    write_csv(e/'rollout_coverage.csv',list(coverage[0]),coverage)
    total_gpu=sum(x.get('gpu_seconds',0.0) for x in attempts)
    c=e/'C_summary.json'; summary_c=read_json(c) if c.is_file() else {}
    manifest={'protocol':config()['protocol_id'],'protocol_sha256':SPEC_SHA,'status':outcome['status'],'decision':outcome['decision'],
              'stop_stage':outcome['stage'],'reason':outcome['reason'],'at':now(),'wall_s_through_export':elapsed,'gpu_seconds':total_gpu,
              'attempts':attempts,'gt_open_logged':(e/'gt_boundary.json').is_file(),'completed_rollouts':len(rollouts),
              'aggregate_completed':sum(r['status']=='COMPLETED' for r in aggregate),'video_completed':sum(r['status']=='COMPLETED' for r in seq),
              'score_scope':'reused motion_dev8 train development split','single_run_seed':73,'C':summary_c,
              'next_action':'Research-side archive or decision on independent confirmation if REVIEW_ONLY; this run stops here.'}
    write_json(REPORT/'run_manifest.json',manifest)
    write_json(REPORT/'report.json',manifest)
    write_json(REPORT/'omissions.json',[{'item':'learning_curves/checkpoint_selection','reason':'Frozen inference, no training'},
       *([{'item':'unrun downstream outputs','reason':outcome['reason']}] if outcome['status']!='COMPLETED' else [])])
    write_json(REPORT/'checks.json',{'actual_final_stage':outcome['stage'],'attempts_recorded':len(attempts),'A0':(e/'A0_summary.json').is_file(),
        'A1':(e/'A1_summary.json').is_file(),'B':(e/'prediction_lock.json').is_file(),'C':summary_c,'independent_reproduction':'NOT_RUN'})
    write_json(REPORT/'diagnostics.json',{'coverage':'evidence/rollout_coverage.csv','C':summary_c,'run_state':outcome})
    write_json(REPORT/'findings.json',{'decision':outcome['decision'],'bounds':'development only','C':summary_c})
    lines=['# S49 v1 空间记忆写入','',f"**`{outcome['status']} / {outcome['decision']}`**。停在 `{outcome['stage']}`。{outcome['reason']}",'',
           f"新闭环 {len(rollouts)}/32，正式总体 {manifest['aggregate_completed']}/4、逐视频 {manifest['video_completed']}/32。"
           f"卡时 {total_gpu/3600:.6f} GPUh，导出前墙钟 {elapsed:.1f} 秒。",'']
    if raw:
        lines.extend(['| 新臂 | HOTA | AssA | IDF1 | DetA | IDSW |','|---|---:|---:|---:|---:|---:|'])
        for cond,item in raw.items():
            s=item['COMBINED_SEQ'];lines.append(f"| {cond} | {s['HOTA']:.5f} | {s['AssA']:.5f} | {s['IDF1']:.5f} | {s['DetA']:.5f} | {s['IDSW']} |")
        lines+=['']
    if summary_c:
        lines.extend([f"冻结判门通过 {summary_c['passed_gates']}/{summary_c['gates']}。ROBUST 有 {len(summary_c['exposure_videos'])}/8 段满足实际读取曝光。 [判门](evidence/gates.csv)",''])
    lines.extend(['范围为复用的 `motion_dev8`，历史检测器的微调包含这八段。正式指标为 TrackEval 官方聚合，案例与共同检测另属离线诊断。','',
                  '研究端下一步核对冻结判门与失败或机制证据，归档本轮。','',
                  '[冻结协议](../../../manifests/protocols/s49_ownership_v1_20261217.yaml) · [覆盖](evidence/rollout_coverage.csv) · [核验](checks.json) · [总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv)',''])
    (REPORT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (REPORT/'EXPERIMENT_AUDIT.md').write_text('# S49 核验\n\n报告校验文件 SHA-256、覆盖、官方源值及已执行的冻结判门复算。独立整轮复现未执行。 [核验](checks.json)\n',encoding='utf-8')
    (REPORT/'CLAIMS_FROM_RESULTS.md').write_text(f"# 主张边界\n\n裁决 `{outcome['decision']}`，限定原冻结开发集和兼容性证据。\n",encoding='utf-8')
    files=inv(REPORT,sorted(p for p in REPORT.rglob('*') if p.is_file()))
    write_json(REPORT/'artifacts.json',{'files':files,'server_run':str(RUN)})
    return replicate(REPORT)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--report',type=Path,default=REPORT)
    print(json.dumps(replicate(ap.parse_args().report),ensure_ascii=False))
