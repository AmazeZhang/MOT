"""Read-only replay of sealed S50 results and report-only handoff completion."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import time

from s50_report import index, read_csv, verify
from s50_runtime import ID, REPORT, ROOT, RUN, now, read_json, rehash, sha256_file, spec, write_csv, write_json


def verify_inputs(attempt):
    out = {}
    base = attempt/'stage_a0'
    if (base/'execution_source_lock.json').is_file():
        a = read_json(base/'execution_source_lock.json')
        out['frozen_sources_verified'] = rehash(ROOT,a['source_files'])
        out['A0_runtime_files_verified'] = rehash(base,a['runtime_files'])
        assert a['input_lock_sha256']==sha256_file(base/'input_lock.json')
    for relative, label in [('stage_b/fit_lock.json','B_fit_files_verified'),
                             ('stage_c/blind_lock.json','C_blind_files_verified')]:
        path = attempt/relative
        if path.is_file():
            out[label] = rehash(attempt,read_json(path)['files'])
    d=attempt/'stage_d'
    if (d/'gt_boundary.json').is_file():
        lock=attempt/'stage_c/blind_lock.json'
        boundary=read_json(d/'gt_boundary.json')
        assert boundary['blind_lock_sha256']==sha256_file(lock)
        assert read_json(lock)['at'] < boundary['at']
        assert boundary['files_rehashed']==out['C_blind_files_verified']
        out['C_before_GT_boundary']=True
    if (d/'scores.json').is_file():
        assert sha256_file(d/'scores.json')==sha256_file(REPORT/'evidence/scores.json')
        out['raw_score_snapshot_equal']=True
    return out


def historical():
    refs=ROOT/'reports/feasibility/s49_ownership_v1_20261217/evidence'
    results=read_json(refs/'scores.json')['scores']
    other=read_json(refs/'reference_scores.json')
    lookups=[('S49 SELF_MIX',results['SELF_MIX']['COMBINED_SEQ'],'S49 scores.json'),
             ('S47 SAM-based S4_MIX',other['S4_MIX']['COMBINED_SEQ'],'S49 historical reference scores.json'),
             ('S47 REF_MK3',other['REF_MK3']['COMBINED_SEQ'],'S49 historical reference scores.json')]
    rows=[{'condition':name,'split':'motion_dev8 prior','seed_label':73,'HOTA':score['HOTA'],'AssA':score['AssA'],
          'IDF1':score['IDF1'],'IDSW':score['IDSW'],'source':src} for name,score,src in lookups]
    earlier = [('S31', 's31_hybrid_motion_occ_mechanism_and_mot17_20261210', 'dance_val',
                {'B2_HYBRID_PAFPN_RT', 'B2_PAFPN_RT_SAM2_DISTILL'}),
               ('S27', 's27_pafpn_rt_multiseed_test35_and_motip_v2_20261209', 'DanceTrack_val25', {'B2_PAFPN_RT'})]
    for series, path, scope, conditions in earlier:
        old=ROOT/'reports/feasibility'/path/'aggregate_metrics.csv'
        for row in read_csv(old):
            condition=row['condition']
            if row['scope_id']==scope and condition in conditions and row['status']=='COMPLETED':
                rows.append({'condition':series+' '+condition,'split':scope,'seed_label':row['seed'],'HOTA':float(row['HOTA']),
                    'AssA':float(row['AssA']),'IDF1':float(row['IDF1']),'IDSW':int(row['IDSW']),'source':str(old.relative_to(ROOT))})
    return rows


def comparison_table(scores, reference):
    result=[]
    for arm in spec()['model']['evaluate']:
        for ref in dict.fromkeys((reference,'LOCAL')) if arm=='FULL' else (reference,):
            base=scores[ref]
            here=scores[arm]
            values=here['COMBINED_SEQ']
            old=base['COMBINED_SEQ']
            per={seq:here['per_sequence'][seq]['HOTA']-base['per_sequence'][seq]['HOTA'] for seq in spec()['data']['dev']}
            result.append({'arm':arm,'reference':ref,'delta_HOTA':values['HOTA']-old['HOTA'],'delta_AssA':values['AssA']-old['AssA'],
                'delta_IDF1':values['IDF1']-old['IDF1'],'delta_DetA':values['DetA']-old['DetA'],
                'delta_IDSW':values['IDSW']-old['IDSW'],'wins':sum(x>0 for x in per.values()),
                'ties':sum(x==0 for x in per.values()),'losses':sum(x<0 for x in per.values()),
                'median_video_HOTA_delta':median(per.values()),'worst_video':min(per,key=per.get),
                'worst_video_delta':min(per.values())})
    return result


def reverify_blind(attempt):
    out=attempt/'stage_c/rollouts'
    assert (out/'FULL/config.json').is_file() and (out/'FULL_OFF/config.json').is_file()
    a,b=[read_json(out/arm/'config.json') for arm in ('FULL','FULL_OFF')]
    for key in ('parameters','checkpoint_sha256','STRICT_HIGH_EMIT','seed'):
        assert a[key]==b[key],key
    assert not a['disabled_source'] and b['disabled_source'] and not a['gt_read'] and not b['gt_read']
    return True


def enrich(attempt):
    folder=REPORT
    first=verify(folder)
    manifest=read_json(folder/'run_manifest.json')
    e=folder/'evidence'
    verification=verify_inputs(attempt)
    verification['report_artifacts_before_refresh']=first['artifacts_verified']
    before=manifest['coverage']['rollouts']
    if before==64:
        verification['full_off_shares_full_checkpoint_and_calibration']=reverify_blind(attempt)
    write_json(e/'artifact_replay.json',verification)
    known=historical()
    write_csv(e/'historical_reference_only.csv',list(known[0]),known)
    m=folder/'README.md'
    text=m.read_text()
    if manifest['status']=='COMPLETED':
        scores=read_json(e/'scores.json')['scores']
        conclusion=manifest['results']
        ref=conclusion['system_reference']
        comparisons=comparison_table(scores,ref)
        write_csv(e/'paired_deltas.csv',list(comparisons[0]),comparisons)
        main, matched=[r for r in comparisons if r['arm']=='FULL']
        f=scores['FULL']['COMBINED_SEQ']
        p=conclusion['recommended_for_review']
        rank=max(scores,key=lambda arm:scores[arm]['COMBINED_SEQ']['HOTA'])
        speed=''
        if (e/'efficiency.csv').is_file():
            raw=read_csv(e/'efficiency.csv')
            rates={r['arm']:r for r in raw}
            speed='。'.join(f"{arm} {float(r['fps']):.2f} FPS、{int(r['peak_vram_allocated_bytes'])/2**30:.3f} GiB"
                           for arm,r in rates.items())+'。'
        if not speed:
            speed='端到端测速证据缺失。'
        text+=f"""\n## 主臂、参照与配对项

闭环 HOTA 数值最高的组为 `{rank}`。冻结系统参照为 `{ref}`，主臂 `FULL` 保持独立报告。FULL 的 HOTA 为 {f['HOTA']:.5f}，相对参照 HOTA {main['delta_HOTA']:+.5f}、AssA {main['delta_AssA']:+.5f}、IDF1 {main['delta_IDF1']:+.5f}、DetA {main['delta_DetA']:+.5f} 点，并伴随 IDSW {main['delta_IDSW']:+d} 次。逐段 HOTA 胜/平/负为 {main['wins']}/{main['ties']}/{main['losses']}。 [全精度配对差](evidence/paired_deltas.csv)

FULL 对 LOCAL 的 HOTA、AssA 差分别为 {matched['delta_HOTA']:+.5f}、{matched['delta_AssA']:+.5f} 点。科学裁决为 `{conclusion['decision']}`，按冻结排序推荐审阅的候选为 `{p or '无'}`。 [逐门记录](evidence/gates.csv)

0012 原图端到端测速使用 GPU 1，前 20 帧预热。{speed} [效率表](evidence/efficiency.csv)

同状态只比较 FULL 当前历史上的两套分配。跨臂共同检测按实际发射的原始检测键对齐，在各自轨迹内判连续。 [同状态](evidence/same_state.csv) · [共同检测](evidence/common_detection.csv) · [病例](cases.jsonl)
"""
        if not (e/'efficiency.csv').is_file():
            text=text.replace(' [效率表](evidence/efficiency.csv)','')
    text+='\n[输入与输出复验](evidence/artifact_replay.json) · [历史结果旁列](evidence/historical_reference_only.csv)\n'
    m.write_text(text,encoding='utf-8')
    manifest['code']['post_report_exporter']={'path':'scripts/s50_handoff.py','sha256':sha256_file(Path(__file__))}
    manifest['resources']['wall_seconds_through_verification']=time.monotonic()-manifest['start']['monotonic']
    manifest['posthoc_source_replay']=verification
    write_json(folder/'run_manifest.json',manifest)
    checks=read_json(folder/'checks.json')
    checks.update(replayed_input_and_result_artifacts=verification)
    write_json(folder/'checks.json',checks)
    index(folder,attempt)
    return verify(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--attempt',type=Path,default=RUN/'attempts/r0')
    print(json.dumps(enrich(parser.parse_args().attempt),ensure_ascii=False))
