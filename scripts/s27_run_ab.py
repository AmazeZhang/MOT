#!/usr/bin/env python3
"""Immutable S27 Stage A/B controller. The operator continues Stage C after B."""

import traceback

import numpy as np
import torch

from s27_common import (RUN, PART1, PART2, GPU, initialize, freeze, command, parallel,
                        launch, cpu, read, write, now, resources)
from s27_motip import MOTIPv2


def main():
    initialize()
    if read(RUN/'preflight_v3.json')['test_inventory']['status'] != 'PASS':
        raise RuntimeError('official test frame amendment has not passed preflight')
    models = []
    for arm in PART2:
        torch.manual_seed(13)
        models.append(MOTIPv2(arm))
    shared = set(models[0].state_dict()) & set(models[1].state_dict())
    identical = all(torch.equal(models[0].state_dict()[k],models[1].state_dict()[k]) for k in shared)
    counts = [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models]
    delta = abs(counts[1]-counts[0])/counts[0]
    if not identical or delta > .05:
        raise RuntimeError('MOTIP v2 initialization/capacity mismatch')
    del models
    choices = dict(identity_smoke_gate='100 steps; last20 arithmetic-mean CE < 1.20 and < first20 mean in BOTH arms',
        clips=dict(length=18,strides=[1,2],anchor_stride=32,history_dropout=.10,slot_permutation=True),
        part2_epochs=16,part2_lr=3e-4,part2_loss=dict(identity=1.,visibility=.35,separation=.10),
        part2_steps_per_rank=421*16,part2_trainable_params=dict(zip(PART2,counts)),
        common_tensors=len(shared),shared_initialization_identical=identical,parameter_difference_fraction=delta,
        part1_recipe='exact S26 6 epochs, batch3, 40710 steps, 122130 examples/arm, fixed final checkpoint',
        part1_strict_high_emit=True,matched_motion_policy=[0.,.35,.30],
        part1_budget_projection_gpu_hours=4*3300/3600, scientific_results_seen='S26 only; no S27 CUDA results')
    freeze('runtime',('s27_common','s27_run_ab','s27_prepare','s27_motip','s27_v2_train','s27_pair',
        's26_guard','s26_trackers','s26_detector','s26_assets','s25_association','s24_track','s22_train','s22b_train'),choices)
    write(RUN/'status.json',dict(stage='A_SMOKE',at=now()))
    parallel([(f's27_a_smoke_{i}_v1',(card,),command('s27_v2_train','smoke',arm,card),None)
              for i,(arm,card) in enumerate(zip(PART2,(1,2)))])
    parallel([(f's27_a_prefix_{i}_v1',(card,),command('s27_v2_train','prefix',arm,card),None)
              for i,(arm,card) in enumerate(zip(PART2,(1,2)))])
    records = {}
    for arm in PART2:
        record = read(RUN/'v2_smoke'/arm/'rank0_summary.json')
        grads = record['gradients']
        record['gate_passed'] = (record['steps']==100 and record['identity_last20_mean']<1.20
            and record['identity_last20_mean']<record['identity_first20_mean']
            and all(np.isfinite(v) and v>0 for v in grads.values())
            and read(RUN/'v2_smoke'/arm/'prefix.json')['status']=='PASS')
        records[arm]=record
    passed=all(r['gate_passed'] for r in records.values())
    write(RUN/'stage_a_gate.json',dict(status='PASS' if passed else 'PART2_SANITY_GATE_NOT_MET',
        stage_d_authorized=passed,part1_continues=True,arms=records,choices=choices,at=now()))
    write(RUN/'status.json',dict(stage='B_TRAIN',at=now(),stage_d_eligible=passed))
    configs=[(arm,seed,card) for (arm,seed),card in zip(((a,s) for s in (37,73) for a in PART1),GPU)]
    parallel([(f's27_b_fit_{arm}_s{seed}_v1',(card,),
        command('s27_pair','train',card,'--arm',arm,'--seed',seed),None) for arm,seed,card in configs])
    write(RUN/'status.json',dict(stage='B_CALIBRATE',at=now(),stage_d_eligible=passed))
    parallel([(f's27_b_cal_{arm}_s{seed}_v1',(card,),
        command('s27_pair','calibrate',card,'--arm',arm,'--seed',seed),None) for arm,seed,card in configs])
    write(RUN/'status.json',dict(stage='B_VAL25',at=now(),stage_d_eligible=passed))
    jobs=[(f's27_b_val_{arm}_s{seed}_v1',(card,),command('s27_pair','eval',card,'--arm',arm,'--seed',seed),None)
          for arm,seed,card in configs]
    jobs.append(('s27_b_motion_v1',(6,),command('s27_pair','motion',6),None))
    parallel(jobs)
    launch('s27_b_motion_fps_v1',(1,),command('s27_pair','profile_motion',1))
    freeze('stage_b_scoring',('s27_scoring',))
    cpu('stage_b_score',command('s27_scoring',python='/media/imc/data/mot-data/envs/s01-motip/bin/python'))
    write(RUN/'status.json',dict(stage='B_COMPLETED_READY_C',at=now(),usage=resources(),stage_d_eligible=passed))


if __name__=='__main__':
    try:
        main()
    except BaseException as e:
        write(RUN/'controller_ab_failure.json',dict(at=now(),reason=str(e),traceback=traceback.format_exc()))
        raise
