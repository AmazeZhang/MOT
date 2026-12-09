#!/usr/bin/env python3
"""Continue S27 B->C->E autonomously; fail closed on any failed attempt."""

from concurrent.futures import ThreadPoolExecutor
import time
import traceback

from s27_common import (RUN, GPU, PART1, B0, freeze, command, parallel, cpu,
                        distribute, read, write, now, resources)
from s27_test import inventory, SUBMISSIONS


def main():
    while True:
        if (RUN/'controller_ab_failure.json').exists():
            raise RuntimeError('Stage A/B failed; continuation suppressed')
        if (RUN/'status.json').exists() and read(RUN/'status.json')['stage']=='B_COMPLETED_READY_C':
            break
        time.sleep(5)
    gate=read(RUN/'stage_a_gate.json')
    if gate['stage_d_authorized']:
        raise RuntimeError('This continuation is locked to the observed Part 2 sanity failure; unexpected gate state')
    write(RUN/'stage_d_omission.json',dict(status='NOT_RUN',reason='S27 predeclared identity CE sanity gate failed',
        scope='both 16-epoch MOTIP v2 fits, calibration, val25 eval and FPS',at=now(),
        same_round_smoke_preserved=True,no_tuning_retry=True))
    metas=inventory()
    freeze('stage_c',('s27_test','s27_pair','s27_run_ce'),dict(test_frames=38551,sequences=metas,
        gt_read=False,stage_d='gated off by completed Stage A smoke',zip_status='READY_NOT_SUBMITTED'))
    write(RUN/'status.json',dict(stage='C_EXTRACT',at=now()))
    shards=distribute(metas,weight_fn=lambda seq:metas[seq]['frames'])
    parallel([(f's27_c_extract_gpu{card}_v1',(card,),command('s27_test','extract','--physical',card,'--sequences',*names),None)
        for card,names in shards.items()])
    cpu('stage_c_feature_verification',command('s27_test','verify'))
    write(RUN/'status.json',dict(stage='C_ROLLOUT',at=now()))
    arms=[(arm,seed,card) for (arm,seed),card in zip(((a,s) for a in PART1 for s in (13,37,73)),GPU)]
    jobs=[(f's27_c_test_{arm}_s{seed}_v1',(card,),command('s27_test','rollout','--physical',card,'--arm',arm,'--seed',seed),None)
        for arm,seed,card in arms]
    with ThreadPoolExecutor(max_workers=2) as pool:
        native=pool.submit(cpu,'stage_c_native',command('s27_test','rollout','--arm',B0))
        learned=pool.submit(parallel,jobs)
        for future in (native,learned):
            future.result()
    write(RUN/'status.json',dict(stage='C_PACKAGING',at=now()))
    cpu('stage_c_packaging',command('s27_test','package'))
    zipped=sum(p.stat().st_size for p in SUBMISSIONS.glob('*') if p.is_file())
    write(RUN/'stage_c_gate.json',dict(status='PASS',bundles=7,sequences=35,frames=38551,zip_bytes=zipped,
        gt_read=False,submitted=False,at=now(),usage=resources()))
    freeze('stage_e_export',('s27_report','verify_s27_report'),dict(audit='pending fresh-agent review; no independent audit claim'))
    write(RUN/'terminal.json',dict(status='COMPLETED',stage='E',part1_status='COMPLETED',
        part2_status='STOPPED_AT_SANITY_GATE',ended_at=now(),resources=resources(),
        audit_status='NOT_RUN_PENDING_FRESH_REVIEW',automatic_commit=False,automatic_push=False))
    cpu('stage_e_export',command('s27_report'))
    cpu('stage_e_verify',command('verify_s27_report'))
    write(RUN/'status.json',dict(stage='E_EXPORTED_STOPPED',at=now(),next='research-side review of S27 report',usage=resources()))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        write(RUN/'controller_ce_failure.json',dict(at=now(),reason=str(error),traceback=traceback.format_exc()))
        raise
