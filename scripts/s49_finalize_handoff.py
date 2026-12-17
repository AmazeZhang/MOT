"""Complete and verify the Git handoff from the S49 supervisor's immutable outputs."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from statistics import median

from s47r_common import METRICS_9, now, read_json, sha256_file, write_csv, write_json
from s49_report import replicate
from s49_runtime import OLD, OLD_REPORT, REPORT, ROOT, RUN, SPEC, SPEC_SHA, config, csv_rows, inv, read_gzip, rehash


def collect_evidence(evidence):
    for folder in ('stage_a0','stage_a1','stage_b','stage_c'):
        source=RUN/folder/'monitor.jsonl'
        if source.exists():
            full=list(map(json.loads,source.read_text().splitlines()))
            if full:
                write_json(evidence/f'{folder}_monitor_summary.json',{
                    'source':str(source),'source_sha256':sha256_file(source),'samples':len(full),
                    'first':full[0],'last':full[-1],'peak_observed_rss_gib':max(r['rss_gib'] for r in full),
                    'peak_observed_disk_bytes':max(r['disk_bytes_upper_observed'] for r in full)})
    (evidence/'monitor.jsonl').unlink(missing_ok=True)
    shutil.copyfile(RUN/'resource_summary.json',evidence/'resource_summary.json')
    attempts=evidence/'attempts'
    attempts.mkdir(exist_ok=True)
    for directory in sorted((RUN/'attempts').iterdir()):
        if not directory.is_dir():
            continue
        target=attempts/directory.name
        target.mkdir(exist_ok=True)
        for name in ('attempt.json','init.json','heartbeat.json'):
            source=directory/name
            if source.is_file():
                shutil.copyfile(source,target/name)
        log=directory/'stdout.log'
        if log.is_file():
            tail=log.read_text(errors='replace').splitlines()[-24:]
            (target/'stdout_tail.txt').write_text('\n'.join(tail)+'\n',encoding='utf-8')
    locks=read_json(evidence/'source_lock.json')
    assert rehash(ROOT,locks['sources'])==len(locks['sources'])
    snapshot=RUN/'stage_a0/source_snapshot'
    for rel,item in locks['sources'].items():
        assert sha256_file(snapshot/Path(rel).name)==item['sha256']
    return locks


def score_comparisons(evidence):
    source=evidence/'scores.json'
    if not source.is_file():
        return []
    scores=read_json(source)['scores']
    refs=read_json(evidence/'reference_scores.json')
    deltas=[]
    groups=[]
    for name,result in scores.items():
        baselines={**refs,**{key:value for key,value in scores.items() if key!=name}} if name=='ROBUST_MIX' else {'S4_MIX':refs['S4_MIX']}
        for base,reference in baselines.items():
            for seq in ('COMBINED_SEQ',*config()['data']['frame_counts']):
                actual,ref=(result[seq],reference[seq]) if seq=='COMBINED_SEQ' else (result['per_sequence'][seq],reference['per_sequence'][seq])
                deltas.append({'condition':name,'reference':base,'sequence':seq,**{m:actual[m]-ref[m] for m in METRICS_9}})
            data=deltas[-8:]
            groups.append({'condition':name,'reference':base,'aggregate':deltas[-9],
                'video_wins':sum(row['HOTA']>0 for row in data),'video_ties':sum(row['HOTA']==0 for row in data),
                'video_losses':sum(row['HOTA']<0 for row in data),'median_video_hota':median(row['HOTA'] for row in data),
                'worst_video':min(data,key=lambda row:row['HOTA'])})
    write_csv(evidence/'score_deltas.csv',list(deltas[0]),deltas)
    write_json(evidence/'paired_comparison_summary.json',groups)
    return groups


def write_ownership_summary(evidence):
    checks=evidence/'prefix_and_output_checks.json'
    if not checks.is_file():
        return 0
    plan={(r['policy'],r['seq']):r for r in read_json(checks)}
    rows=[]
    for path in sorted((RUN/'attempts').glob('B_*/*/job.json')):
        job=read_json(path)
        info=plan[job['policy'],job['sequence']]
        frames=[r['ownership'] for r in read_gzip(path.with_name('ledger.json.gz'))['frames']]
        summary=read_json(path.with_name('ownership.json'))
        assert len(frames)==job['frames'] and sum(f['on_positive'] for f in frames)==info['on_foreground_pixels']
        rows.append({'policy':job['policy'],'sequence':job['sequence'],'frames':len(frames),
            'on_foreground_pixels':info['on_foreground_pixels'],'writer_frame_slots':sum(len(f['writers']) for f in frames),
            'encoded_slots':sum(len(f['encoded']) for f in frames),'edited_slots':summary['edited_slots'],
            'edited_slots_read':len(summary['first_spatial_reads_of_edits']),'qualifying_reads':len(summary['qualifying_reads']),
            'qualifying_write_frames':len(summary['qualifying_write_frames']),'erased_entire_foreground_slots':sum(len(f['fully_erased']) for f in frames),
            'first_edit_frame':summary['first_edit'],'first_assignment_divergence':info['first_assignment_divergence_vs_historical'],
            **{arm+'_candidate_pixels':sum(f['candidate_counts'][arm] for f in frames) for arm in config()['methods']['order']},
            **{key:sum(f[key] for f in frames) for key in ('robust_not_joint','robust_not_self','robust_match_symdiff')}})
    assert len(rows)==len(plan)
    write_csv(evidence/'ownership_by_rollout.csv',list(rows[0]),rows)
    return len(rows)


def supplement_case_context(report_dir=REPORT):
    """Export contextual events from the existing sealed case and B ledgers."""
    evidence=report_dir/'evidence'
    case_path=report_dir/'cases.jsonl'
    cases=sorted(map(json.loads,case_path.read_text().splitlines()),key=lambda r:(r['sequence'],r['arm'],r['case_id']))
    checks={(r['policy'],r['seq']):r for r in read_json(evidence/'prefix_and_output_checks.json')}
    lock=read_json(evidence/'prediction_lock.json')['inventory']
    old_hashes=read_json(evidence/'historical_input_locks.json')['S4_history_by_sequence']
    paths={}
    for relative in lock:
        path=Path(relative)
        if path.name=='ledger.json.gz':
            arm,seq=path.parent.name.split('__',1)
            paths[arm,seq]=relative
    rows=[]
    previous_old=previous_new=None
    for case in cases:
        arm,seq=case['arm'],case['sequence']
        if seq!=previous_old:
            source=OLD/f'stage_b/ledgers/S4/{seq}_ledger.json.gz'
            assert sha256_file(source)==old_hashes[seq]['ledger_sha256']
            old=read_gzip(source)
            old_frames={r['t']:r for r in old['frames']}
            previous_old=seq
        if (arm,seq)!=previous_new:
            relative=paths[arm,seq]
            assert rehash(RUN,{relative:lock[relative]})==1
            new=read_gzip(RUN/relative)
            new_frames={r['t']:r for r in new['frames']}
            previous_new=(arm,seq)
        old_ids=set(case['s4']['tids'])
        new_ids=set(case['arm_observation']['tids'])
        timeline=[]
        for step in case['timeline']:
            t=step['frame']
            hr,nr=old_frames[t],new_frames[t]
            timeline.append({'frame':t,
                'S4':{'fifo_writes':sorted(old_ids.intersection(hr['wrote_fifo_tids'])),
                    'promotions':sorted(old_ids.intersection(hr['acm_promoted'])),
                    'observed_conditional_reads_and_fifo_count':{str(tid):hr['read_details'].get(str(tid)) for tid in sorted(old_ids)}},
                'arm':{'fifo_writes':sorted(new_ids.intersection(nr['wrote_fifo_tids'])),
                    'promotions':sorted(new_ids.intersection(nr['acm_promoted'])),
                    'observed_spatial_frames':step['arm_spatial_reads'],'edited_winner_pixels':step['arm_edited']}})
        divergence=checks[arm,seq]['first_assignment_divergence_vs_historical']
        first_assignment=None
        if divergence is not None:
            def decisions(frame):
                return {str(match['det_id']):{'local_tid':tid,**match} for tid,match in frame['match_passes'].items()}
            a,b=decisions(old_frames[divergence]),decisions(new_frames[divergence])
            differences=sorted({did for did in a.keys()|b.keys() if
                (a.get(did,{}).get('local_tid'),a.get(did,{}).get('pass'))!=
                (b.get(did,{}).get('local_tid'),b.get(did,{}).get('pass'))},key=int)
            first_assignment={'frame':divergence,'differences':{did:{'S4':a.get(did),'arm':b.get(did)} for did in differences}}
        rows.append({'case_id':case['case_id'],'sequence':seq,'arm':arm,'frames':case['frames'],
            'first_rollout_write_frame':checks[arm,seq]['first_write'],'first_rollout_structural_assignment_divergence':first_assignment,
            'history_note':'S4 logs conditional frame IDs and recent FIFO spatial counts. Exact S4 FIFO read frame IDs are unavailable.',
            'assignment_note':'Local track IDs remain scoped to their own rollout. The shared key is the original detection ID within a frame.',
            'timeline':timeline})
    output=evidence/'case_context.jsonl'
    temporary=output.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in rows),encoding='utf-8')
    temporary.replace(output)
    return len(rows)


def fingerprint(path, location, rel):
    return {'artifact_id':'official_score_snapshot' if rel=='evidence/scores.json' else rel.replace('/','_'),
        'location':location,'path':rel,'bytes':path.stat().st_size,'sha256':sha256_file(path),
        'role':('official_trackeval_score_source' if rel=='evidence/scores.json' else path.name)}


def build_handoff(report_dir):
    reproduce_before=replicate(report_dir)
    e=report_dir/'evidence'
    source=collect_evidence(e)
    comparisons=score_comparisons(e)
    ownership_rows=write_ownership_summary(e)
    if (e/'cases.jsonl').is_file():
        shutil.copyfile(e/'cases.jsonl',report_dir/'cases.jsonl')
        assert supplement_case_context(report_dir)==len((report_dir/'cases.jsonl').read_text().splitlines())
    diagnostics=read_json(report_dir/'diagnostics.json')
    diagnostics.update(ownership_rows=ownership_rows,statistics=[{'name':'edited_spatial_slot_read',
        'definition':'Edited write-frame and local track slot used as a spatial tensor by later attention.',
        'numerator':'edited_slots_read','denominator':'edited_slots','unit':'slots','scope':'each blind rollout',
        'gt_role':'none','source':'evidence/ownership_by_rollout.csv'}] if ownership_rows else [])
    write_json(report_dir/'diagnostics.json',diagnostics)
    spec=config()
    output=read_json(report_dir/'run_manifest.json')
    frames=spec['data']['frame_counts']
    conditions={arm+'_MIX' for arm in spec['methods']['order']}
    for filename,expected_frames in [('aggregate_metrics.csv',{'COMBINED_SEQ':sum(frames.values())}),
                                     ('per_sequence_metrics.csv',frames)]:
        rows=csv_rows(report_dir/filename)
        assert len(rows)==len(conditions)*len(expected_frames)
        assert {(row['condition'],row['sequence']) for row in rows}=={
            (condition,seq) for condition in conditions for seq in expected_frames}
        assert all(int(row['num_frames'])==expected_frames[row['sequence']] and
                   row['seed']=='73' and row['scope_id']=='motion_dev8' for row in rows)
    plan=csv_rows(e/'rollout_coverage.csv')
    assert len(plan)==32 and {(r['policy'],r['sequence']) for r in plan}=={
        (arm,seq) for arm in spec['methods']['order'] for seq in frames}
    jobs={}
    for path in sorted((RUN/'attempts').glob('*/*/job.json')):
        job=read_json(path)
        jobs[job['policy'],job['sequence']]=job
    for row in plan:
        key=row['policy'],row['sequence']
        job=jobs.get(key)
        row.update(seed=73,expected_frames=int(row['expected_frames']),
            frame_visits=job['frames'] if job else None,worker_job_s=job['worker_job_s'] if job else None,
            peak_vram_gib=job['peak_vram_gib'] if job else None,peak_reserved_gib=job['peak_reserved_gib'] if job else None)
    for path in sorted((RUN/'attempts').glob('B_*/*__*')):
        policy,seq=path.name.split('__',1)
        if path.is_dir() and (policy,seq) not in jobs:
            for row in plan:
                if (row['policy'],row['sequence'])==(policy,seq):
                    row['status']='FAILED'
                    row['attempt_id']=path.parent.name
    write_csv(e/'rollout_coverage.csv',list(dict.fromkeys(k for row in plan for k in row)),plan)
    template=read_json(ROOT/'docs/templates/report_bundle/run_manifest.json')
    protocol={'path':str(SPEC.relative_to(ROOT)),'sha256':SPEC_SHA,'frozen_at':spec['design_frozen_at'],
        'known_results_at_freeze':[spec['prior']],'deviations':[]}
    if (RUN/'repair_index.json').exists():
        protocol['deviations']=read_json(RUN/'repair_index.json')
    omissions=read_json(report_dir/'omissions.json')
    next_action=('研究端在固定口径下复核四臂、强对照和病例，再决定是否另立独立确认。'
        if output['decision']=='REVIEW_ONLY' else
        '研究端按冻结判门及覆盖归档本轮。' if output['decision']=='STOP' else
        '研究端核对本轮停止原因和已保留证据，按冻结协议归档。')
    template.update(output)
    template.update(experiment_id=spec['protocol_id'],stage=output['stop_stage'],created_at=now(),
        decision_reason=output['reason'],protocol=protocol,
        code={'commit':source['git_head'],'dirty':True,'source_index_artifact_id':'evidence_source_lock.json',
            'dirty_patch_artifact_id':'evidence_tracked_source.diff','sources':source['sources'],
            'evaluator':'scripts/s42_score_helper.py','exporter':'scripts/s49_finalize_handoff.py',
            'exporter_sha256':sha256_file(Path(__file__))},
        scopes=[{'id':'motion_dev8','frames':spec['data']['frame_counts'],'seed':73}],
        conditions=[{'name':arm+'_MIX','inference':arm,'view':'MIX'} for arm in spec['methods']['order']],
        inputs={'dataset':'DanceTrack train / motion_dev8','split_manifest':spec['data']['manifest'],
            'input_lock_artifact_id':'evidence_historical_input_locks.json','s47_reference':str(OLD_REPORT.relative_to(ROOT)),
            'gt_usage':spec['data']['gt'],'overlap':spec['data']['overlap']},
        environment_artifact_id='evidence_historical_input_locks.json',
        planned_runs=plan,authoritative_evaluations=[{'artifact_id':'official_score_snapshot','calls':1}] if comparisons else [],
        resources=read_json(e/'resource_summary.json'),omissions=omissions,limitations=[
            '单种子，复用开发集。','YOLOX-X 训练覆盖八段。SAM 训练重叠未核实。',
            '旧 S4 的 73 为标签，历史前缀已另行逐位复核。','REF_MK3 使用 60 帧前视。',
            '独立全轮复现未执行。'],next_action=next_action)
    write_json(report_dir/'run_manifest.json',template)
    write_json(report_dir/'report.json',template)
    checks=read_json(ROOT/'docs/templates/report_bundle/checks.json')
    statuses=['PASS','PASS','PASS' if comparisons else 'NOT_RUN','PASS' if (e/'B_summary.json').exists() else 'NOT_RUN',
        'PASS' if (e/'A1_summary.json').exists() else 'NOT_RUN','PASS']
    paths=['aggregate_metrics.csv','evidence/rollout_coverage.csv','evidence/scores.json',
        'evidence/prefix_and_output_checks.json','evidence/A1_summary.json','artifacts.json']
    for item,status,path in zip(checks['checks'],statuses,paths):
        item.update(status=status,evidence=[path] if (report_dir/path).exists() else [],
            scope='S49 v1 frozen motion_dev8 / single seed')
    checks.update(status=output['status'],executed_at=now(),reviewer_or_process='S49 server / deterministic verification',
        independent_reproduction='NOT_RUN',preliminary_bundle_checks=reproduce_before)
    write_json(report_dir/'checks.json',checks)
    if comparisons:
        readme=report_dir/'README.md'
        lines=readme.read_text().splitlines()
        lines+=['','| 对照 | ROBUST HOTA 差 | AssA 差 | IDF1 差 | 逐段 HOTA 胜/平/负 |',
            '|---|---:|---:|---:|---:|']
        for row in comparisons:
            if row['condition']=='ROBUST_MIX':
                d=row['aggregate']
                lines.append(f"| {row['reference']} | {d['HOTA']:+.5f} | {d['AssA']:+.5f} | {d['IDF1']:+.5f} | {row['video_wins']}/{row['video_ties']}/{row['video_losses']} |")
        lines+=['','[全精度差值](evidence/score_deltas.csv) · [逐段分布](evidence/paired_comparison_summary.json) · [共同检测诊断](evidence/common_detection.csv)','']
        readme.write_text('\n'.join(lines),encoding='utf-8')
    return rehash_and_index(report_dir)


def rehash_and_index(report_dir=REPORT):
    paths=[p for p in sorted(report_dir.rglob('*')) if p.is_file() and p!=report_dir/'artifacts.json']
    git_records=inv(report_dir,paths)
    for (rel,entry),path in zip(git_records.items(),paths):
        entry.update(fingerprint(path,'git',rel))
    server_paths=sorted(p for p in RUN.rglob('*') if p.is_file())
    server=[fingerprint(p,'server',str(p.relative_to(RUN))) for p in server_paths]
    payload=read_json(ROOT/'docs/templates/report_bundle/artifacts.json')
    payload.update(status=read_json(report_dir/'run_manifest.json')['status'],generated_at=now(),files=git_records,
        server_root=str(RUN),server_only=server)
    write_json(report_dir/'artifacts.json',payload)
    assert len({item['artifact_id'] for item in git_records.values()})==len(git_records)
    return {**replicate(report_dir),'server_files_indexed':len(server)}



def finalize():
    existing=read_json(REPORT/'run_manifest.json')
    if existing.get('schema_version')=='mot-report-v1':
        return replicate(REPORT)
    with TemporaryDirectory(prefix='.s49_handoff_',dir=REPORT.parent) as tmp:
        temporary=Path(tmp)
        working=temporary/'report'
        shutil.copytree(REPORT,working)
        verified=build_handoff(working)
        original=temporary/'preliminary'
        REPORT.rename(original)
        try:
            working.rename(REPORT)
        except BaseException:
            original.rename(REPORT)
            raise
    return verified


if __name__=='__main__':
    print(json.dumps(finalize(),ensure_ascii=False))
