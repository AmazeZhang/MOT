#!/usr/bin/env python3
"""Export actual S29 engineering outcomes and the unresolved comparison-policy issue."""

import csv
import json
import shutil

from s29_common import ROOT, RUN, REPORT, PROTOCOL, SPEC, BASE, OURS, read, sha, write, now, guard


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    gate=read(RUN/'engineering_gate.json') if (RUN/'engineering_gate.json').exists() else None
    for name in ('preflight.json','cpu_adapter_acceptance.json','cpu_sampler.json','step0_gate.json',
                 'repair1_static_rendezvous.json','engineering_gate.json'):
        if (RUN/name).exists(): shutil.copyfile(RUN/name,REPORT/name)
    shutil.copyfile(PROTOCOL,REPORT/'protocol_snapshot.yaml')
    issue=dict(status='PENDING_USER_CHOICE',question='S29 explicit inference thresholds conflict with the historical S16 baseline operating point',
        s29=dict(det_thresh=.50,newborn_thresh=.50,id_thresh_primary=.30,id_thresh_secondary=.20,
                 source='model_and_training_policy.inference_policy.fixed_protocols'),
        s16=dict(det_thresh=.30,newborn_thresh=.60,hungarian030_hota=64.52034115791321,
                 objectmax020_hota=64.48502540588379,
                 source='run_s15_motip.py:make_tracker, configs/r50_deformable_detr_motip_dancetrack.yaml, S16 B1 source_lock'),
        choices=['Use S29 .50/.50 and measure same-policy zero-FT reference before the +0.8 gate',
                 'Use historical S16 .30/.60 in all S29 arms to retain64.520 as like-for-like reference'],
        recommendation='Use explicit S29 .50/.50 and same-policy freshly measured official reference',
        user_answer_received=False,s29_val25_metrics_seen=False,
        execution_boundary='Engineering gates may proceed; baseline eval, final runtime lock and full fit wait for scientific resolution')
    write(REPORT/'protocol_issue.json',issue)
    attempts=[]
    for path in sorted((RUN/'guards').glob('*/result.json')):
        result=read(path)
        attempts.append(dict(result,launch=read(path.with_name('launch.json')) if path.with_name('launch.json').exists() else None))
    write(REPORT/'run_manifest.json',dict(schema_version='mot-report-v1',experiment_id=SPEC['protocol_id'],status='PARTIAL',
        stage='A_ENGINEERING_COMPLETE_POLICY_PENDING' if gate else read(RUN/'status.json')['stage'],created_at=now(),
        decision='ENGINEERING_ONLY',scientific_runs_completed=0,baseline_evaluations_completed=0,
        protocol=dict(path='protocol_snapshot.yaml',sha256=sha(PROTOCOL),scientific_issue='protocol_issue.json'),
        code_commit=read(RUN/'preflight.json')['code_commit'],dirty_sources=True,
        source_snapshots=str(RUN/'sources'),attempts=attempts,
        scopes=dict(train_sequences=40,train_frames=41796,val_sequences=25,val_frames=25508,test_read=False,sportsmot_read=False),
        engineering=dict(step0='PASS',six_rank_50steps='PASS' if gate else 'RUNNING_OR_FAILED',
            capacity=read(RUN/'cpu_adapter_acceptance.json'),sampler=read(RUN/'cpu_sampler.json')),
        resources=guard.resources(),repairs_used=1,repair_budget=2,
        omissions=[dict(file=n,reason='No S29 benchmark evaluation or final fit yet; policy conflict pending') for n in ('aggregate_metrics.csv','per_sequence_metrics.csv','cases.jsonl')],
        limitations=['CPU fixtures and bounded train40 smoke are engineering evidence, not HOTA gains.',
            'Encoder/adapter gradients use native supervised matched queries in training; inference selection is prediction-only.',
            'Visibility supervision is geometry-derived pseudo-labels plus synthetic cut-paste, not official human visibility annotations.',
            'Actual native total parameter count59,141,664 differs from approximate41.8M task estimate; cap checked against actual model.'],
        next_action='Resolve .50/.50 versus .30/.60 inference policy and official reference; freeze revised protocol before baseline metrics and full fit',
        no_commit_push=True))
    curves=[]
    for p in sorted((RUN/'attempts').glob('*/rank*.jsonl')):
        arm=BASE if BASE in p.parent.name else OURS
        rank=int(p.stem.removeprefix('rank'))
        for line in p.read_text().splitlines():
            row=json.loads(line)
            curves.append(dict(run_id=p.parent.name,condition=arm,seed=13,rank=rank,epoch=row['epoch'],step=row['step'],
                split='train40_engineering_smoke',loss=row['loss'],native_id_loss=row.get('native_id_loss',''),
                visibility=row.get('visibility',''),separation=row.get('separation',''),
                detr_grad_norm=row['detr_grad_norm'],tracking_grad_norm=row['tracking_grad_norm'],
                elapsed_seconds=row['seconds'],residual_ratio=row.get('residual_ratio','')))
    if curves:
        with (REPORT/'learning_curves.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,list(curves[0]),lineterminator='\n');writer.writeheader();writer.writerows(curves)
    write(REPORT/'checks.json',dict(checks=[
        dict(name='CPU official checkpoint/upstream commit/train40-val25 hashes and frame inventory',status='PASS',evidence='preflight.json'),
        dict(name='CPU common initialization, adapter capacity and zero residual',status='PASS',evidence='cpu_adapter_acceptance.json'),
        dict(name='real-image Step0 embedding/box/ID-logit/online equivalence and physical prefix',status='PASS',evidence='step0_gate.json'),
        dict(name='both arms 6rank x50 finite steps and first VDA step nonzero module gradients',status='PASS' if gate else 'NOT_RUN',evidence='engineering_gate.json'),
        dict(name='scientific inference-policy alignment and zero-FT baseline gate',status='NOT_RUN',evidence='protocol_issue.json'),
        dict(name='long fit and closed-loop research results',status='NOT_RUN',evidence='pending')]))
    text='''# S29 · Stage A工程验收与评测口径待决

已同步远端 `f66c5a0`。本次只执行S29的CPU核验、真实图像Step-0逐位等价和六卡50步工程短测；正式零微调基线、长训与科研评测尚未执行。

官方MOTIP权重SHA与S16一致，上游commit为`ffc0e905`；train40共41,796帧，val25共25,508帧，名单无交集。GPU仅使用物理1/2/3/4/6/7的固定UUID，0/5禁用。未读取test35或SportsMOT。

Adapter新增478,785参数，占实际原模型59,141,664参数的0.8096%，低于3%上限。719个共享状态张量一致。真实220帧中两臂的目标嵌入、预测框、ID logits与在线轨迹一致，物理截断到200帧的输出前缀也一致。

首次六卡启动在PyTorch2.2/Python3.12的elastic rendezvous阶段SIGSEGV，优化器更新为0。已保留失败尝试并用静态单机rendezvous修复，计兼容修复1/2。两臂均使用BF16，编译MSDA算子前将value、locations、attention_weights显式桥接FP32，上游仓库未修改。

训练日程为上游30帧片段、4帧DETR反传、锚点步长4，每轮10,179片段、每rank1,697步；DDP每轮包含3个补齐片段。同一官方起点、同一原生slot增强和样本日程。辅助可见性是GT几何代理与cut-paste监督，不能当作官方可见性标注。

必须先解决一处科学比较冲突：S29协议写det/newborn为0.50/0.50，但所引用S16的64.520 HOTA实际用0.30/0.60。已向用户请求选择；建议遵守S29的0.50/0.50，并重测同口径官方零微调基线，再作相对+0.8门。此选择涉及比较与晋级参照，不能由执行端静默改动。详情见[待决项](protocol_issue.json)。

'''
    if gate:
        text+=f'两臂各6rank×50步均有限，VDA首步指定模块梯度同时非零。预算暂选{gate["tentative_epochs"]}轮，正式轮数仍待评测口径、基线验收和运行锁完成后确定。[工程门](engineering_gate.json)\n\n'
    text+='[运行清单](run_manifest.json) · [实际检查](checks.json) · [曲线](learning_curves.csv) · [工件哈希](artifacts.json)\n\n下一步仅明确评测口径、修订冻结协议并验收官方基线，再进入授权长训。未自动commit/push。\n'
    (REPORT/'README.md').write_text(text)
    files=[]
    for path in sorted(REPORT.iterdir()):
        if path.is_file() and path.name!='artifacts.json':
            files.append(dict(location='git',path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path)))
    for path in sorted(RUN.rglob('*')):
        if path.is_file() and not path.is_symlink() and path.name not in ('status.json','controller_a.log','controller_a_retry1.log') and not path.name.startswith('.gpu'):
            files.append(dict(location='server',path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    write(REPORT/'artifacts.json',dict(files=files,verification_boundary='source and format/hash checks; no independent experiment reproduction'))
    print('S29 Stage A partial report exported',REPORT)


if __name__=='__main__':main()
