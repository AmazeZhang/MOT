"""Seal and report completed S48 Stage B without rescoring."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

import s47r_residuals as residual
from s47r_common import DANCE_TRAIN_ROOT, TRACKEVAL_ROOT, now, read_json, sha256_file, write_json
from s48_b_completion import ADDENDUM_REPORT, AMENDMENT, config
from s48_b_replay import check_evidence, replay
from s48_identity_contract import FRAMES, PROFILE_IDSW
from s48_runtime import OLD, OLD_REPORT, REPORT, ROOT, RUN, check_inventory, inventory


def check_reporting_budget(lock):
    used=time.monotonic()-lock['start_monotonic']
    if used>=config()['resources']['wall_s']:
        raise TimeoutError('S48 B completion deadline reached during reporting')
    return used


def get_id_maps(attempt: Path, evidence: Path, lock: dict):
    """Keep both directions of the exact CLEAR preprocessing ID map."""
    sys.path.insert(0,str(TRACKEVAL_ROOT))
    from export_s16_c import trackeval_dataset

    temp=attempt/'stage_c/_tmp_clear_te'
    labels=[a+'_MIX' for a in PROFILE_IDSW]
    dataset=trackeval_dataset(OLD/'stage_b/predictions',temp,data_root=DANCE_TRAIN_ROOT,conditions=labels)
    mapping={}
    for arm in PROFILE_IDSW:
        for seq in FRAMES:
            check_reporting_budget(lock)
            raw=dataset.get_raw_seq_data(arm+'_MIX',seq)
            data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
            gt,tracks=residual._build_verified_clear_id_maps(dataset,raw,data)
            entry={}
            for label,m in (('gt',gt),('tracker',tracks)):
                inverted={value:key for key,value in m.items()}
                assert len(inverted)==len(m)
                assert all(inverted[v]==k for k,v in m.items())
                entry[label]={'internal_to_original':m,'original_to_internal':inverted}
            mapping[f'{arm}/{seq}']=entry
    with gzip.open(evidence/'idsw_flags.csv.gz','rt',encoding='utf-8',newline='') as handle:
        for row in csv.DictReader(handle):
            maps=mapping[f"{row['arm']}/{row['sequence']}"]
            assert int(row['gt_id']) in maps['gt']['original_to_internal']
            assert all(int(row[k]) in maps['tracker']['original_to_internal'] for k in ('previous_tid','current_tid'))
    write_json(evidence/'clear_id_maps.json',mapping)
    return len(mapping)


def hold_distribution(path):
    from s47r_common import read_csv_dicts
    counts=Counter((r['arm'],r['sequence'],r['right_censored'],int(r['hold_frames']))
                   for r in read_csv_dicts(path/'clear_new_tid_holds.csv'))
    result=[{'arm':arm,'sequence':seq,'right_censored':flag=='True','hold_frames':frames,'count':n}
            for (arm,seq,flag,frames),n in sorted(counts.items())]
    assert sum(r['count'] for r in result)==2585
    write_json(path/'clear_hold_distribution.json',result)


def write_readme(root, checks, cutoff, run):
    rows=['# S48 v1 · B 身份诊断补齐','',
          '**B 已通过。** 续接保留原覆盖与锚龄表各 88 行，补齐 88 行共同检测、32 行四组 A 配对、192 行残余画像和 2,585 条切换。切换逐臂逐段与 S47 官方 IDSW 核对，S0 为 925、S7 为 813、S4 为 847。G/D 属后续授权，本次结束在 B 回传。','',
          '[共同检测](evidence/common_detection.csv) · [四组 A 配对](evidence/acm_pairs.csv) · [残余画像](evidence/residual_counts.csv) · [切换明细](evidence/idsw_flags.csv.gz) · [案例](evidence/pair_cases.jsonl)','',
          '## 固定 C、M 后的长期记忆配对','',
          '分母为交集检测中、同一 GT 在 1–30 帧内的相邻观测对。逐臂在内部判断 tid 是否连续。净变化为修复减损伤，净率使用所有合格观测对加权。', '',
          '| A 开减关 | 合格观测对 | 修复 | 损伤 | 净变化 | 净率 | 逐段净正 / 净负 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for name,s in checks['acm_pairs'].items():
        rows.append(f"| {name} | {s['eligible']:,} | {s['corrected']:,} | {s['harmed']:,} | {s['net']:+,} | {s['net_rate']:+.3%} | {s['sequence_positive']} / {s['sequence_negative']} |")
    rows+=['','共同检测连续性是描述性代理，受检测覆盖与轨迹合并影响。逐段配对表并列报告官方 IDF1 和 FN。','',
           '## CLEAR 残余与案例','',
           '| 臂 | IDSW | 当前无候选 | 原始碰撞 | 历史写入不一致 | 持有新 tid 时长中位数 / 最长 |',
           '|---|---:|---:|---:|---:|---:|']
    for a in PROFILES_FOR_REPORT:
        f=checks['flag_totals'][a]; h=checks['hold_by_arm'][a]
        rows.append(f"| {a} | {checks['idsw_totals'][a]:,} | {f['no_candidate']:,} | {f['raw_collision']:,} | {f['prior_write_disagreement']:,} | {h['median']:g} / {h['max']} 帧 |")
    rows+=['',f"共 {checks['clear_gt_rows']:,} 条逐 GT 记录、{checks['hold_rows']:,} 条切换后持有记录和 {checks['pair_cases']} 个冻结抽样案例。标记允许重叠。持有长度统计连续匹配的新 tid，末帧右删失另作标记。案例记录两端检测分数及其他人的 CLEAR 连续性。",'',
           '[逐 GT 持有](evidence/clear_gt_duration.csv) · [切换后持有](evidence/clear_new_tid_holds.csv) · [持有时长分布](evidence/clear_hold_distribution.json) · [ID 双向映射](evidence/clear_id_maps.json) · [抽样清单](evidence/pair_case_sampling.json)','',
           '## 执行与交接','',
           f"CPU 尝试 `{run['attempt_id']}` 用时 {run['wall_s']:.2f} 秒，核验时增补累计墙钟 {cutoff:.2f} 秒，限额 2,700 秒。实耗 0 GPUh。S47 原始成绩和原停机档案继续有效。S48 v1 原轮的 `PARTIAL / INCONCLUSIVE` 保留。新增 B 证据来自重复使用的开发集，历史检测器训练包含八段。",'',
           '下一步由研究端用四组逐段配对和残余画像审阅长期记忆的身份代价。此增补在 B 封存后结束。','',
           '[增补协议](../../../manifests/protocols/s48_identity_diagnostics_b_completion_20261217.yaml) · [原停机档案](../s48_identity_diagnostics_v1_20261217/README.md) · [原官方总体](../../feasibility/s47_online_lifecycle_v2_20261217/aggregate_metrics.csv) · [核验](checks.json)','']
    (root/'README.md').write_text('\n'.join(rows),encoding='utf-8')


PROFILES_FOR_REPORT=('S0','S7','S4')


def main(name):
    source=RUN/'attempts'/name
    lock_dir=RUN/'locks'/name
    acceptance=read_json(lock_dir/'acceptance.json')
    assert acceptance['status']=='PASS'
    lock=read_json(lock_dir/'amendment_lock.json')
    assert lock['protocol_sha256']==sha256_file(AMENDMENT)
    assert read_json(source/'summary.json')['status']=='PASS'
    attempt=read_json(source/'attempt.json')
    assert attempt['status']=='COMPLETED'
    original=read_json(source/'b_lock.json')
    assert check_inventory(source,original)==11
    assert sha256_file(source/'b_lock.json')==acceptance['b_lock_sha256']
    staging=ADDENDUM_REPORT.with_name('.'+ADDENDUM_REPORT.name+'.in_progress')
    assert not ADDENDUM_REPORT.exists()
    staging.mkdir(exist_ok=False)
    evidence=staging/'evidence'
    evidence.mkdir()
    for filename in original:
        shutil.copyfile(source/filename,evidence/filename)
    assert check_inventory(evidence,original)==11
    for path in [source/'b_lock.json',source/'summary.json',source/'attempt.json',source/'stdout.log',
                 lock_dir/'amendment_lock.json',lock_dir/'source_lock.json',lock_dir/'acceptance.json']:
        shutil.copyfile(path,evidence/path.name)
    for filename in ('coverage.csv','k_age_and_recovery_crosstab.csv'):
        assert sha256_file(evidence/filename)==sha256_file(REPORT/'evidence'/filename)
    checks=check_evidence(evidence)
    assert checks['pair_cases']==read_json(source/'summary.json')['pair_cases']
    idmaps=get_id_maps(source,evidence,lock)
    assert idmaps==24
    hold_distribution(evidence)
    write_json(evidence/'recomputed_summary.json',checks)
    parent={p:{'path':str((OLD_REPORT/p).relative_to(ROOT)),'sha256':sha256_file(OLD_REPORT/p)}
            for p in ('aggregate_metrics.csv','per_sequence_metrics.csv','evidence/scores_all_34_compact.json')}
    elapsed=check_reporting_budget(lock)
    write_readme(staging,checks,elapsed,attempt)
    write_json(staging/'omissions.json',[
        {'status':'OUTSIDE_AUTHORIZED_SCOPE','stages':['G0','G1','D'],'reason':'User approved the bounded CPU B completion'},
        {'status':'REUSED_BY_REFERENCE','files':list(parent),'reason':'Original S47 v2 official scores. No new scoring'},
        {'status':'NOT_APPLICABLE','files':['learning_curves.csv'],'reason':'Zero training'},
    ])
    manifest={'run_id':name,'parent_attempt':'b_r0','status':'COMPLETED','decision':'B_ACCEPTED','stage_completed':'B',
              'protocol':str(AMENDMENT.relative_to(ROOT)),'protocol_sha256':sha256_file(AMENDMENT),
              'parent_original_outcome':'S48 v1 PARTIAL / INCONCLUSIVE retained',
              'scope':'Stage B retrospective CPU diagnostics on the original motion_dev8 runs',
              'resources':{'gpu_s':0.0,'b_worker_wall_s':attempt['wall_s'],'wall_through_handoff_s':elapsed,
                           'host_rss_gib_peak_worker_tree':acceptance['peak_host_rss_gib']},
              'attempts':[attempt],'inherited_scores':parent,'score_runs':0,'tracking_runs':0, 'checkpoints':0,
              'next_action':'Research-side review of B evidence, stop after publication'}
    write_json(staging/'run_manifest.json',manifest)
    write_json(staging/'report.json',manifest)
    write_json(staging/'findings.json',{'stage':'B','decision':'B_ACCEPTED','diagnostic_summary':checks,
                                     'confirmatory_claim':'NONE'})
    write_json(staging/'diagnostics.json',{'kind':'post-hoc observational identity diagnostics','data':'reused motion_dev8',
               'definition':'Paired within-arm tid continuity on shared GT-mapped consecutive detections; CLEAR uses original ID mapping',
               'summary':checks,'id_map_coverage':idmaps})
    write_json(staging/'checks.json',{'locked_B_files':len(original),'parent_prediction_cache_ledger_rehash':448,
      'reused_tables_byte_identical':2,'coverage_rows':88,'common_detection_rows':88,'acm_pairs':32,'residual_rows':192,
      'idsw_rows':2585,'per_arm_video_idsw_reconciled':24,'bidirectional_id_maps':idmaps,'case_rows':checks['pair_cases'],
      'independent_rollout_reproduction':'NOT_RUN','new_trackeval_score':'NOT_RUN'})
    (staging/'EXPERIMENT_AUDIT.md').write_text('''# S48 B 完整性记录

确定性核验覆盖 448 个父预测、缓存和账本，复用的两张表逐字节一致。B 重新核对 24 个逐臂逐段 CLEAR 切换计数，导出 24 份原 ID 双向映射。确认 32 对四格边际、一致率分母、2,585 个时长记录及 28 个案例的选择键。保留官方原分数，未进行新的正式评测。

[核验记录](checks.json) · [B 运行锁](evidence/b_lock.json) · [尝试](evidence/attempt.json)
''',encoding='utf-8')
    (staging/'CLAIMS_FROM_RESULTS.md').write_text('''# S48 B 主张边界

复用 `motion_dev8` 的已有独立闭环可描述共同检测连续性的改善与损伤，以及 CLEAR 切换标签和持有长度。标签可重叠，持有新 tid 的时长只度量连续匹配。尚无同状态 ON/OFF 结果，本次不裁决切换规则。
''',encoding='utf-8')
    files=inventory(staging,sorted(p for p in staging.rglob('*') if p.is_file()))
    write_json(staging/'artifacts.json',{'files':[{'path':k,**v} for k,v in files.items()],
      'data_source':str(source),'source_b_lock_sha256':acceptance['b_lock_sha256']})
    final=replay(staging)
    check_reporting_budget(lock)
    staging.rename(ADDENDUM_REPORT)
    print(json.dumps(final,ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('attempt')
    main(cli.parse_args().attempt)
