#!/usr/bin/env python3
"""Continue the user-resolved S29 protocol through fixed-final training, evaluation and export."""

import shutil
import subprocess
import time
import traceback

from s29_common import (ROOT, RUN, PROTOCOL, GPU, ZERO, ARMS, guard, command,
                        env_for, freeze, now, read, sha, write)
from s29_scoring import name


def cpu(label,module,*args):
    path=RUN/f'{label}.log'
    with path.open('xb') as stream:
        subprocess.run(command(module,*args),env=env_for(),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def phase(stage,**extra):
    write(RUN/'status.json',dict(stage=stage,at=now(),**extra))


def main():
    if not read(RUN/'evaluation_resolution.json')['user_authorized']:
        raise RuntimeError('S29 requires user-resolved .50/.50 reference policy')
    baseline_result=RUN/'guards/s29_a_zero_ft_val25_v1/result.json'
    while not baseline_result.exists():
        guard.assert_budget()
        time.sleep(3)
    if read(baseline_result)['status']!='COMPLETED': raise RuntimeError('official ZERO_FT baseline rollout failed')
    phase('A_ZERO_FT_PROFILE')
    guard.launch('s29_a_zero_ft_profile_v1',(1,),command('s29_eval','profile',ZERO))
    freeze('baseline_scoring',('s29_scoring',),dict(stage='A',same_policy_reference=True))
    cpu('s29_a_baseline_scoring','s29_scoring','baseline')
    baseline=read(RUN/'official/baseline/bundle.json')
    primary=baseline['scores'][name(ZERO,'hungarian_030')]['COMBINED_SEQ']
    write(RUN/'stage_a_gate.json',dict(status='PASS',at=now(),engineering_gate_sha256=sha(RUN/'engineering_gate.json'),
        baseline_bundle_sha256=sha(RUN/'official/baseline/bundle.json'),operating_point=read(RUN/'evaluation_resolution.json'),
        same_policy_official_primary=primary,reference_hota=primary['HOTA'],
        historical_s16_score_is_not_gate_reference=True,fps=read(RUN/'profiles'/f'{ZERO}.json'),
        baseline_coverage=dict(conditions=2,sequences_each=25,frames_each=25508)))
    usage=guard.resources()
    speeds=read(RUN/'engineering_gate.json')['measured_max_rank_seconds_per_update']
    schedule=read(RUN/'full_epoch_schedule.json')['epochs']
    baseline_secs=read(baseline_result)['elapsed_seconds']+read(RUN/'guards/s29_a_zero_ft_profile_v1/result.json')['elapsed_seconds']
    reserve_hours=max(1.,baseline_secs*2/3600*1.15)+.20
    candidates=[]
    for epochs in (4,3,2):
        steps=sum(row['steps_per_rank'] for row in schedule[:epochs])
        training_hours=sum(speeds.values())*steps*1.15/3600
        wall=usage['wall_hours']+training_hours+reserve_hours
        gpuh=usage['gpu_hours']+training_hours*6+reserve_hours
        candidates.append(dict(epochs=epochs,steps_per_arm=steps,projected_wall_hours=wall,
            projected_gpu_hours=gpuh,reserved_eval_export_hours=reserve_hours,fits=wall<=11. and gpuh<=66.))
    chosen=next((row for row in candidates if row['fits']),None)
    if chosen is None: raise RuntimeError('no epoch choice in [4,3,2] fits frozen target budget after baseline')
    choices=dict(**chosen,epoch_schedule=schedule[:chosen['epochs']],seed=13,precision='bf16_autocast_with_FP32_MSDA_bridge',
        clip_length=30,detr_train_frames=4,anchor_stride=4,native_sampler_seed=1025,
        optimizer='AdamW',weight_decay=.0005,grad_clip=.1,learning_rates=dict(backbone=1e-5,pretrained=3e-5,adapter=2e-4),
        lr_schedule='ceil(5% total updates) linear warmup, then cosine to0.1x',
        global_clip_exposures_per_arm=sum(row['global_exposures'] for row in schedule[:chosen['epochs']]),
        primary_reference_hota=primary['HOTA'],full_epoch_candidates=candidates,
        checkpoint_selection='fixed final epoch only',no_val_tuning=True,autocontinue='B both arms -> C dualval/profile -> D/E export -> STOP')
    freeze('runtime',('s29_common','s29_adapter','s29_train','s29_eval','s29_scoring','s29_pipeline',
        's29_report','verify_s29_report'),choices)
    shutil.copyfile(PROTOCOL,RUN/'protocol_runtime.yaml')
    patch=subprocess.check_output(['git','diff','--','scripts','manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml'],cwd=ROOT,text=True)
    write(RUN/'dirty_source_record.json',dict(recorded_at=now(),tracked_patch=patch,
        untracked_sources='exact copies and hashes under sources/runtime',
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    # A matching report for this transition is created before long training starts.
    cpu('s29_a_running_handoff','s29_report','running')
    for arm in ARMS:
        run_id=f's29_b_{arm}_v1'
        phase('B_TRAIN',arm=arm,epochs=chosen['epochs'],steps_per_arm=chosen['steps_per_arm'])
        guard.launch(run_id,GPU,command('s29_train',arm,run_id,ddp=6))
        folder=RUN/'attempts'/run_id
        summary=read(folder/'summary.json')
        if summary['steps']!=chosen['steps_per_arm']: raise RuntimeError('fixed total optimizer steps differ')
        checkpoint=folder/f'epoch{chosen["epochs"]}.pth'
        final=read(folder/f'epoch{chosen["epochs"]}.json')
        if not final['cpu_reload_exact'] or sha(checkpoint)!=final['sha256']:
            raise RuntimeError('final CPU reload/hash gate failed')
        for rank in range(6):
            record=read(folder/f'rank{rank}_summary.json')
            if record['steps']!=chosen['steps_per_arm']: raise RuntimeError('per-rank step coverage incomplete')
            if [row['sampler_sha256'] for row in record['epochs']]!=[row['sampler_sha256'] for row in choices['epoch_schedule']]:
                raise RuntimeError('per-rank clip schedule differs from frozen plan')
        write(RUN/'full_fit'/f'{arm}.json',dict(status='COMPLETED',run_id=run_id,checkpoint=str(checkpoint),
            sha256=final['sha256'],epoch=chosen['epochs'],steps=summary['steps'],cpu_reload_exact=True))
    for arm in ARMS:
        phase('C_VAL25',arm=arm)
        guard.launch(f's29_c_{arm}_val25_v1',(1,),command('s29_eval','eval',arm))
        phase('C_PROFILE',arm=arm)
        guard.launch(f's29_c_{arm}_profile_v1',(1,),command('s29_eval','profile',arm))
    phase('D_E_SCORING_AND_EXPORT')
    cpu('s29_c_final_scoring','s29_scoring','final')
    write(RUN/'execution_complete.json',dict(status='COMPLETED',at=now(),usage=guard.resources(),
        conditions=3,policies_each=2,sequences_each=25,frames_each=25508,full_fit_seed=13,
        no_test35=True,no_sportsmot=True,no_multiseed=True,no_commit_push=True))
    cpu('s29_e_report','s29_report','final')
    cpu('s29_e_verification','verify_s29_report')
    phase('E_EXPORTED_STOPPED',next='research-side report and claim review; no automatic new experiments',usage=guard.resources())


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write(RUN/f'pipeline_failure_{int(time.time())}.json',dict(status='FAILED',at=now(),error=str(error),traceback=traceback.format_exc()))
        phase('FAILED_STOPPED',reason=str(error),next='preserve attempts and review failure, no automatic scientific rerun')
        raise
