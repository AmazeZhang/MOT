"""Seal existing S48 tables after the stage deadline without resuming the experiment."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import gzip
import json
from pathlib import Path
import shutil
import time

from s47r_common import now, read_csv_dicts, read_json, sha256_file, write_json
from s48_identity_contract import FRAMES
from s48_replay import check_tables, replay
from s48_runtime import EXPECTED, ID, OLD, OLD_REPORT, PROTOCOL, REPORT, ROOT, RUN, check_inventory, inventory, protocol


def verify_sources(b: Path) -> dict:
    """Compare the completed coverage and age exports directly to the blind ledgers."""
    age = {(r['arm'],r['sequence']):r for r in read_csv_dicts(b/'k_age_and_recovery_crosstab.csv')}
    counts = read_csv_dicts(b/'coverage.csv')
    parent_lock = read_json(OLD_REPORT/'evidence/prediction_lock.json')['ledger_sha256']
    verified_coverage_fields = 0
    for row in counts:
        arm, seq = row['arm'], row['sequence']
        rel = f'{arm}/{seq}_ledger.json.gz'
        path = OLD/'stage_b/ledgers'/rel
        assert sha256_file(path) == parent_lock[rel]
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            raw = json.load(stream)
        assert raw['seq']==seq and raw['arm']==arm
        for field,value in row.items():
            if field not in ('arm','sequence','missing_reason'):
                assert int(value) == raw['counters'][field], (arm,seq,field)
                verified_coverage_fields += 1
        ch = age[arm,seq]
        birth, extras, sizes = Counter(), Counter(), Counter()
        for frame in raw['frames']:
            for tid in frame['read_k']:
                frames = frame['read_details'][tid]['cond_frames']
                sizes[len(frames)] += 1
                birth[frame['t']-frames[0]] += 1
                extras.update(frame['t']-f for f in frames[1:])
        assert {str(k):n for k,n in birth.items()}==json.loads(ch['birth_anchor_age_frequency'])
        assert {str(k):n for k,n in extras.items()}==json.loads(ch['extra_anchor_age_frequency'])
        assert all(int(ch[f'k{k}_reads'])==sizes[k] for k in range(1,7))
        for field in ('recoveries','lost_recovery_attempts','lost_recovery_reject_unassigned',
                      'lost_recovery_reject_no_mask_ell','lost_recovery_reject_below_028',
                      'acm_extra_with_recovery','acm_no_recent_spatial_with_recovery'):
            assert int(ch[field])==raw['counters'][field], (seq,arm,field)
    return {'ledgers_and_age_histograms':len(counts),'coverage_values':verified_coverage_fields,
            'full_precision_parent_tracking_metrics':'2754 compared in A',
            'independent_rollout_reproduction':'NOT_RUN'}


def copy_artifact(src: Path, dst: Path):
    assert src.is_file() and not src.is_symlink()
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
    assert sha256_file(src)==sha256_file(dst)


def write_documents(root: Path, summary: dict, a: dict, b: dict):
    columns=['| Arm | 活动读取 | K≥2 读取 | 额外锚读取项 | LOST 恢复 |','|---|---:|---:|---:|---:|']
    for arm,counts in summary['by_arm'].items():
        columns.append(f"| {arm} | {counts['active_reads']:,} | {counts['multi_anchor_reads']:,} | {counts['extra_anchor_instances']:,} | {counts['lost_recoveries']:,} |")
    readme=['# S48 v1 身份诊断补证','',
      '**`PARTIAL / INCONCLUSIVE`。** A 通过。B 达累计墙钟硬顶时，两张表已落盘，各覆盖 11 臂 × 8 段。B 整体验收未通过，G0、G1 和 D 未启动。','',
      '| 阶段 | 完成覆盖 | 结果 |','|---|---|---|',
      '| A | 99 份清单、448 个历史产物、88 次旧闭环、2,754 个官方值、81,099 个行人帧 | CPU 核验通过 |',
      '| B | 覆盖表 88/88、锚龄与恢复表 88/88 | 累计 11,700 秒截止，保留两个已写文件 |',
      '| G0 / G1 | 冒烟 0/1，正式片段 0/8 | `NOT_RUN` |',
      '| D | 对照分层 0/16 | `NOT_RUN` |','',
      'B 的首次启动在审批额度耗尽时被拒绝，未创建计算进程。审批恢复后于 16:38:40 +08:00 派发 `b_r0`，运行 28.27 秒后按原阶段截止发送 SIGTERM。A 的计算进程退出码为 0，验收已写入。控制器随后在打印摘要时因缺少 `json` 导入退出。B 从已验收记录继续，本轮未重跑 A。','',
      '[A 核验](evidence/a_summary.json) · [尝试记录](evidence/attempts.json) · [阶段停因](evidence/stage_stop.json) · [逐臂逐段覆盖](evidence/coverage.csv) · [锚龄与恢复](evidence/k_age_and_recovery_crosstab.csv)','',
      '## 已落盘的读取与恢复计数','',
      '以下为 S47 历史主路账本的活动目标汇总。K≥2 的分母为活动目标读取步数。额外锚读取项统计每一步实际读取的全部额外锚。LOST 恢复来自单独的事件计数。', '',*columns,'',
      '共同检测、四组 A 配对、2,585 条 CLEAR 切换核验、残余画像、持有时长与案例未落盘。当前材料可描述实际锚点暴露，无同状态 ON/OFF 证据。正式分数沿用 S47 v2，S48 使用 0 GPUh，未进行新的正式评分。','',
      '下一步从现有产物归档本轮。如果研究端仍需共同检测和 CLEAR 缺项，需另行下发有新截止时间的只读补证任务。','',
      '[S47 v2 官方分数](../../feasibility/s47_online_lifecycle_v2_20261217/aggregate_metrics.csv) · [冻结协议](../../../manifests/protocols/s48_identity_diagnostics_v1_20261217.yaml) · [完整性核验](EXPERIMENT_AUDIT.md) · [缺项](omissions.json) · [回放入口](../../../scripts/s48_replay.py)','']
    (root/'README.md').write_text('\n'.join(readme),encoding='utf-8')
    (root/'EXPERIMENT_AUDIT.md').write_text('''# S48 档案与输入完整性核验

A 验证 S47 报告清单、执行源码、检测缓存和 448 个旧产物，再按 S42 行人口径与八段真实 GT 逐数组核对。历史正式分数与 Git 逐值相同。B 继承了原 GT 和检测映射。回传逐项复核两个已写表的 88 个键、原始账本哈希、活动读取步数、锚龄直方图和 LOST 恢复计数。

阶段 B 达累计强制截止，未封存完整 B，也未执行 G 或 D。S48 无新官方指标、性能晋级判门或独立整轮复现。当前为对已有表和源文件的确定性复核。 [核验明细](checks.json) · [来源锁](evidence/a_source_lock.json) · [截止记录](evidence/stage_stop.json)
''',encoding='utf-8')
    (root/'CLAIMS_FROM_RESULTS.md').write_text('''# S48 v1 主张边界

`INCONCLUSIVE`。可报告 88 个历史闭环的读取与恢复暴露。共同检测和 CLEAR 补证未完成。S2 同状态切换规则无观测结果。
''',encoding='utf-8')


def main():
    spec = protocol()
    start = read_json(RUN/'start.json')
    stage_a = read_json(RUN/'status_A.json')
    assert stage_a['status']=='PASS'
    a, b = (RUN/'attempts'/name for name in ('a_r0','b_r0'))
    a_record,b_record = (read_json(p/'attempt.json') for p in (a,b))
    assert a_record['status']=='COMPLETED' and b_record['exit_code']==-15
    assert not (b/'b_lock.json').exists() and not REPORT.exists()
    a_summary = read_json(a/'summary.json')
    required = ['coverage.csv','k_age_and_recovery_crosstab.csv']
    summary = check_tables(b)
    verified = verify_sources(b)
    parent_report = read_json(OLD_REPORT/'run_manifest.json')
    assert parent_report['status']=='PARTIAL' and parent_report['decision']=='INCONCLUSIVE'
    for name in ('a_r0','b_r0'):
        locked = read_json(RUN/'locks'/name/'source_lock.json')
        check_inventory(ROOT,locked['sources'])
        assert locked['protocol_sha256']==EXPECTED
    report_temp = REPORT.parent / ('.'+ID+'.report_in_progress')
    report_temp.mkdir(exist_ok=False)
    ev = report_temp/'evidence'
    ev.mkdir()
    for name in required:
        copy_artifact(b/name,ev/name)
    for src, target in [
        (RUN/'start.json','start.json'), (RUN/'status_A.json','stage_a_pass.json'),
        (a/'summary.json','a_summary.json'), (a/'repo_locks.json','a_repo_locks.json'),
        (a/'gt_access.json','a_gt_access.json'), (a/'pre_gt_lock_verification.json','a_pre_gt_verification.json'),
        (b/'fixtures.json','b_fixtures.json'),
        (RUN/'locks/a_r0/source_lock.json','a_source_lock.json'), (RUN/'locks/b_r0/source_lock.json','b_source_lock.json'),
    ]:
        copy_artifact(src,ev/target)
    write_json(ev/'partial_table_summary.json',summary)
    write_json(ev/'attempts.json',[a_record,b_record])
    stop = {'A_result':'PASS','A_supervisor_postpublication_error':'NameError: json is not defined in console summary; A acceptance persisted',
            'B_first_dispatch':'AUTOMATIC_REVIEW_QUOTA_REJECTED_NO_PROCESS','B_accepted_attempt':'b_r0',
            'B_budget_limit_s':11700,'B_actual_worker_wall_s':b_record['wall_s'],'B_stop_reason':'A+B+G cumulative wall deadline',
            'B_stop_signal':'SIGTERM','B_ended_at':b_record['ended_at'],'B_locked_complete':False,
            'G0_and_G1_and_D':'NOT_RUN','gpu_s':0.0,'repairs_consumed':0}
    write_json(ev/'stage_stop.json',stop)
    omissions = [
      {'group':'B','files':['common_detection.csv','acm_pairs.csv','residual_counts.csv','idsw_flags.csv.gz',
           'clear_gt_duration.csv','clear_new_tid_holds.csv','pair_cases.jsonl','pair_case_sampling.json'],
       'reason':'Wall deadline before publication','status':'NOT_COMPLETED'},
      {'group':'G0/G1/D','files':['paired blind frames','same-state counts','probe cases'],
       'reason':'B incomplete and cumulative deadline elapsed','status':'NOT_RUN'},
      {'group':'tracking metrics','files':['aggregate_metrics.csv','per_sequence_metrics.csv'],
       'reason':'Reference the already scored S47 v2 official tables; no new scoring','status':'REUSED_BY_REFERENCE'},
      {'group':'training and checkpoint selection','files':['learning_curves.csv'],'reason':'Frozen offline diagnostics','status':'NOT_APPLICABLE'},
    ]
    write_json(report_temp/'omissions.json',omissions)
    source_scores = {}
    for name in ('aggregate_metrics.csv','per_sequence_metrics.csv','evidence/scores_all_34_compact.json'):
        p=OLD_REPORT/name
        source_scores[name]={'path':str(p.relative_to(ROOT)),'sha256':sha256_file(p)}
    manifest={'schema_version':'mot-report-v1','run_id':ID,'parent_run':spec['lineage']['parent'],
              'status':'PARTIAL','decision':'INCONCLUSIVE','stages':{'A':'PASS','B':'PARTIAL','G0':'NOT_RUN','G1':'NOT_RUN','D':'NOT_RUN','R':'COMPLETE'},
              'data_scope':{'split':'motion_dev8','frames':FRAMES},'protocol':{'path':str(PROTOCOL.relative_to(ROOT)),'sha256':EXPECTED},
              'attempts':[a_record,b_record],'omissions':omissions,'prior_official_scores':source_scores,
              'new_official_trackeval_runs':0,'new_online_rollouts':0,'gpu_s':0.0,
              'known_old_results':spec['lineage']['prior'],'next_action':'Archive verified tables. Any recovery of missing diagnostics requires a new bounded handoff.'}
    write_documents(report_temp,summary,a_summary,b_record)
    write_json(report_temp/'findings.json',{'decision':'INCONCLUSIVE','verified_history_coverage':summary,
                                            'same_state_policy_decision':None,'reason':'B deadline before completion; no G or D'})
    write_json(report_temp/'diagnostics.json',{'type':'old blind ledger exposure and recovery only','coverage':summary,'omissions':omissions})
    write_json(report_temp/'checks.json',{'deterministic_verification':verified,'A':'PASS','B':'PARTIAL',
               'sha_matches':True,'report_replay':'scripts/s48_replay.py', 'expected_vs_completed':{
                   'coverage':[88,88],'k_age':[88,88],'common_detection':[88,0],'acm_pairs':[32,0],
                   'residual_counts':[192,0],'idsw_flags':[2585,0],'G0':[1,0],'G1':[8,0],'D':[16,0]}})
    elapsed=time.monotonic()-start['monotonic_s']
    assert elapsed<spec['resources']['total']['wall_s']
    manifest.update(report_validation_measured_wall_s=elapsed,stage_budget_s=11700,total_budget_s=14400,report_checked_at=now())
    write_json(report_temp/'run_manifest.json',manifest)
    write_json(report_temp/'report.json',{'manifest':'run_manifest.json',**manifest})
    files=inventory(report_temp,sorted(p for p in report_temp.rglob('*') if p.is_file()))
    original_paths=[a/'summary.json',b/'coverage.csv',b/'k_age_and_recovery_crosstab.csv',b/'attempt.json']
    write_json(report_temp/'artifacts.json',{'schema_version':'mot-report-v1',
        'files':[{'path':key,**val} for key,val in files.items()],
        'data_disk_inputs':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha256_file(p)} for p in original_paths]})
    verified_report=replay(report_temp)
    report_temp.rename(REPORT)
    print(json.dumps(verified_report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
