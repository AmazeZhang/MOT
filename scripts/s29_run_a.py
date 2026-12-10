#!/usr/bin/env python3
"""Complete bounded engineering gates while the scientific inference-policy conflict is resolved."""

import json
import time
import traceback

from s29_common import RUN, ARMS, OURS, GPU, guard, command, freeze, read, write, now


def main():
    repair=read(RUN/'repair1_static_rendezvous.json') if (RUN/'repair1_static_rendezvous.json').exists() else None
    versions={arm:(2 if repair and arm==ARMS[0] else 1) for arm in ARMS}
    first=RUN/'guards/s29_a_step0_v1/result.json'
    while not first.exists(): time.sleep(3)
    if read(first)['status']!='COMPLETED': raise RuntimeError('Step0 GPU engineering attempt failed')
    if read(RUN/'step0_gate.json')['status']!='PASS': raise RuntimeError('Step0 exact equality gate failed')
    freeze('six_gpu_smoke_retry1' if repair else 'six_gpu_smoke',('s29_common','s29_adapter','s29_train','s29_run_a'),dict(
        steps=50,precision='bf16 with upstream FP32 MSDA compiled-op bridge',
        continuation='engineering only; no long training or benchmark until inference conflict resolved',
        timing_projection='max-rank median seconds/update over steps11..50, 15% headroom, reserve2h for eval/report; existing elapsed included',
        candidate_epochs=[4,3,2],checkpoint_init='fresh official checkpoint for each smoke and later full fit'))
    for arm in ARMS:
        write(RUN/'status.json',dict(stage='A_6GPU_SMOKE',arm=arm,at=now(),scientific_policy_pending=True))
        run_id=f's29_a_50_{arm}_v{versions[arm]}'
        guard.launch(run_id,GPU,command('s29_train',arm,run_id,'--smoke',ddp=6))
    records={}
    speeds={}
    for arm in ARMS:
        dest=RUN/'attempts'/f's29_a_50_{arm}_v{versions[arm]}'
        ranks=[]
        for rank in range(6):
            summary=read(dest/f'rank{rank}_summary.json')
            rows=[json.loads(line) for line in (dest/f'rank{rank}.jsonl').read_text().splitlines()]
            if len(rows)!=50 or summary['steps']!=50:
                raise RuntimeError('six-rank 50-step coverage differs')
            if not all(v>0 for v in summary['gradients'].values()):
                raise RuntimeError('a required native/adapter module never received a nonzero gradient')
            if arm==OURS and not all(v>0 for v in rows[0]['module_grad_l1'].values()):
                raise RuntimeError('first VDA backward did not pass every required module gradient gate')
            durations=[b['seconds']-a['seconds'] for a,b in zip(rows[9:-1],rows[10:])]
            durations.sort()
            median=(durations[19]+durations[20])/2
            ranks.append(dict(rank=rank,median_seconds_per_update=median,gradients=summary['gradients'],steps=50))
        records[arm]=ranks
        speeds[arm]=max(r['median_seconds_per_update'] for r in ranks)
    usage=guard.resources()
    steps=read(RUN/'cpu_sampler.json')['steps_per_rank_per_epoch']
    candidates=[]
    for epochs in (4,3,2):
        train_hours=sum(speeds.values())*steps*epochs*1.15/3600
        wall=usage['wall_hours']+train_hours+2.
        gpuh=usage['gpu_hours']+train_hours*6+2.
        candidates.append(dict(epochs=epochs,projected_wall_hours=wall,projected_gpu_hours=gpuh,
            fits_target=wall<=11 and gpuh<=66))
    selected=next((r for r in candidates if r['fits_target']),None)
    if selected is None: raise RuntimeError('no allowed epoch in [4,3,2] fits frozen target budget')
    write(RUN/'engineering_gate.json',dict(status='PASS',at=now(),step0='PASS',six_rank_smoke=records,
        measured_max_rank_seconds_per_update=speeds,budget_candidates=candidates,
        tentative_epochs=selected['epochs'],runtime_epoch_lock_pending_baseline_and_policy=True,
        scientific_policy_pending=True,baseline_metrics_not_run=True))
    write(RUN/'status.json',dict(stage='A_ENGINEERING_COMPLETE_POLICY_PENDING',at=now(),
        tentative_epochs=selected['epochs'],next='resolve frozen inference policy and baseline comparison, then baseline and full runtime lock'))
    print('S29 engineering gates PASS; policy/baseline resolution pending',flush=True)


if __name__=='__main__':
    try: main()
    except BaseException as error:
        write(RUN/f'stage_a_controller_failure_{int(time.time())}.json',dict(status='FAILED',at=now(),error=str(error),traceback=traceback.format_exc()))
        write(RUN/'status.json',dict(stage='A_FAILED_STOPPED',at=now(),reason=str(error)))
        raise
