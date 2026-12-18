"""S51 v1.2 guarded dispatcher for the frozen learning and scoring stages."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

from s47r_common import targeted_gpu_preflight
from s47v2_runtime import bytes_in, check_kernel, stop_workers, worker_env
from s51_common import DET_PY, LEARNED, PROTOCOL, PROTOCOL_SHA, PUBLIC, REPORT, ROOT, RUN, S26, S34, SCORE_PY, SPEC, cpu_env, now, read_json, sha, validate_attempt, write_json


GIB = 2**30
LIMITS = SPEC['budgets']
ALLOWED = SPEC['gpu_safety']['physical_gpu_allowed']
UUID = SPEC['gpu_safety']['six_gpu_uuids']


class Worker:
    def __init__(self, location, command, environment, mapping=None, preflight=None):
        self.location = location
        location.mkdir(parents=True, exist_ok=False)
        self.mapping = mapping
        self.peak = 0
        self.start = time.monotonic()
        self.end = None
        self.log = location / 'stdout.log'
        self.record = dict(status='RUNNING', at=now(), command=command, cwd=str(ROOT),
                           cuda_visible_devices=environment['CUDA_VISIBLE_DEVICES'],
                           cuda_device_order=environment.get('CUDA_DEVICE_ORDER'),
                           pythonpath=environment.get('PYTHONPATH'), logical_devices={'cuda:0': mapping} if mapping else {},
                           preflight=str(preflight) if preflight else None)
        write_json(location/'receipt.json',self.record)
        with self.log.open('xb') as stream:
            self.process = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True,
                                            stdout=stream, stderr=subprocess.STDOUT)
        self.record['pid'] = self.process.pid
        write_json(location/'receipt.json',self.record)

    def cost(self):
        return (self.end if self.end is not None else time.monotonic()) - self.start

    def poll(self):
        code = self.process.poll()
        if code is not None and self.end is None:
            self.end = time.monotonic()
            self.record.update(status='COMPLETED' if code == 0 else 'FAILED', ended_at=now(), exit_code=code,
                               wall_seconds=self.cost(), gpu_seconds=self.cost() if self.mapping else 0,
                               peak_process_mib=self.peak, log_sha256=sha(self.log))
            write_json(self.location/'receipt.json',self.record)
        return code


class Dispatch:
    def __init__(self, attempt, phase):
        validate_attempt(attempt)
        self.attempt = attempt
        self.phase = phase
        self.lock_phase = 'ab' if phase == 'resume' else phase
        self.start = read_json(RUN/'dispatch.json')
        self.kernel_since = datetime.fromisoformat(self.start['dispatch_at']).strftime('%Y-%m-%d %H:%M:%S')
        self.workers = []
        self.previous_gpu = 0
        self.stage = 'A0'
        self.last_limit = 0
        self.hardware_fault = False
        self.next_preflight = 0
        receipt = read_json(attempt/'stage_a0/preflight.json')
        assert receipt['status'] == 'PASS_ASSET_LOCKS' and receipt['protocol_sha256'] == PROTOCOL_SHA
        receipt_sha = sha(attempt/'stage_a0/asset_locks.json')
        assert receipt_sha == receipt['asset_locks_sha256'] and receipt_sha == sha(ROOT/SPEC['retry']['reference_assets'])
        for p in sorted(RUN.glob('attempts/*/processes/*/receipt.json')):
            prior = read_json(p)
            if prior['status'] == 'RUNNING':
                raise RuntimeError(f'Unresolved prior worker {p}')
            self.previous_gpu += prior['gpu_seconds']
        if phase == 'cd':
            assert read_json(attempt/'terminal_ab.json')['status'] == 'PASS'
        self.sources = self.freeze()

    def freeze(self):
        lock_path = self.attempt / f'execution_lock_{self.lock_phase}.json'
        if lock_path.exists():
            raise FileExistsError(lock_path)
        fixed = {**SPEC['locks'], SPEC['handoff_checker']:'275cce0e1244cdec19ac78da848f6bd21094930057816c1ff3a3a85f8678982e',
                 str(PROTOCOL.relative_to(ROOT)):PROTOCOL_SHA}
        for path, digest in fixed.items():
            assert sha(ROOT/path) == digest, f'Frozen source changed: {path}'
        code = {'scripts/s51_run.py','scripts/s26_guard.py','scripts/s26_vit.py','scripts/s25_association.py'}
        if self.phase == 'cd':
            code.update(('scripts/s51_baselines.py','scripts/s51_score.py','scripts/run_s15_motip.py',
                         'scripts/export_s16_c.py','scripts/run_s16_b1.py'))
        current = {**fixed, **{p:sha(ROOT/p) for p in sorted(code)}}
        revisions = self.attempt / 'sources' / self.lock_phase
        revisions.mkdir(parents=True, exist_ok=False)
        for p in sorted(code):
            shutil.copyfile(ROOT/p,revisions/Path(p).name)
        asset_loc = self.attempt/'stage_a0/asset_locks.json'
        source_git = ['git','rev-parse','HEAD']
        write_json(lock_path,dict(at=now(), head=subprocess.check_output(source_git,cwd=ROOT,text=True).strip(),
            asset_lock_sha256=sha(asset_loc), protocol_sha256=PROTOCOL_SHA, sources=current, phase=self.phase,
            pythonpath=os.environ.get('PYTHONPATH'), python_no_user_site=os.environ.get('PYTHONNOUSERSITE')))
        return current

    def elapsed(self):
        return time.monotonic()-self.start['monotonic_start']

    def gpu(self):
        return self.previous_gpu+sum(w.cost() for w in self.workers if w.mapping)

    def limits(self, throttle=False):
        elapsed = self.elapsed()
        if elapsed > LIMITS['max_wall_clock_hours']*3600-LIMITS['reserve_R_minutes']*60:
            raise RuntimeError('Wall budget reached the frozen R reserve')
        if self.gpu() > LIMITS['max_total_gpu_hours']*3600:
            raise RuntimeError('Cumulative GPU budget exhausted')
        if throttle and time.monotonic() < self.last_limit:
            return
        self.last_limit = time.monotonic()+5
        disk = bytes_in(self.attempt)+bytes_in(REPORT)
        disk += sum(bytes_in(p) for p in (RUN/'attempts').iterdir() if p != self.attempt)
        if disk >= LIMITS['max_extra_data_disk_gib']*GIB or shutil.disk_usage(RUN).free < LIMITS['minimum_remaining_free_gib']*GIB:
            raise RuntimeError('Frozen storage budget reached')

    def preflight(self, label, persist=True):
        self.limits(throttle=True)
        try:
            snapshot = targeted_gpu_preflight(attempt_id=label)
            assert snapshot['allowed_order'] == ALLOWED
            assert all(snapshot['probed_by_uuid'][str(card)]['uuid'] == UUID[card] for card in ALLOWED)
            snapshot['kernel'] = check_kernel(self.kernel_since)
        except Exception:
            self.hardware_fault = True
            raise
        path = self.attempt/'preflight'/f'{label}.json'
        if persist:
            assert not path.exists()
            write_json(path,snapshot)
        return snapshot, path

    def start_worker(self, name, command, mapping=None, preflight=None):
        if any(sha(ROOT/path) != digest for path,digest in self.sources.items()):
            raise RuntimeError('Locked runtime source changed')
        env = worker_env(mapping,2) if mapping else cpu_env(2)
        worker = Worker(self.attempt/'processes'/name,command,env,mapping,preflight)
        self.workers.append(worker)
        return worker

    def gpu_worker(self, name, action, arm, seed, physical):
        checked, path = self.preflight(name)
        state = checked['probed_by_uuid'][str(physical)]
        if not state['idle_eligible']:
            raise RuntimeError(f'GPU {physical} is currently allocated; no process was started')
        command = [str(DET_PY),'-B','scripts/s51_worker.py',action,str(self.attempt),arm,str(seed),str(physical)]
        return self.start_worker(name,command,state,path)

    def monitor(self, jobs):
        self.limits(throttle=True)
        alive = [w for w in jobs if w.poll() is None]
        if any(w.mapping for w in jobs) and time.monotonic() >= self.next_preflight:
            self.next_preflight = time.monotonic()+12
            state, _ = self.preflight(f'{self.stage}_monitor',persist=False)
            for worker in alive:
                if worker.mapping:
                    card = state['probed_by_uuid'][str(worker.mapping['physical_index'])]
                    for process in card['compute_apps']:
                        pid, _, memory = process.split(',',2)
                        if int(pid) != worker.process.pid:
                            self.hardware_fault = True
                            raise RuntimeError(f'Unexpected concurrent allocation on {card["physical_index"]}')
                        worker.peak = max(worker.peak,int(memory))
            monitor_path = self.attempt/f'{self.stage.lower()}_monitor.jsonl'
            with monitor_path.open('a') as file:
                file.write(json.dumps(dict(at=now(),gpu_seconds=self.gpu(),allowed=state['allowed_order'],kernel=state['kernel'],
                    active={w.location.name:state['probed_by_uuid'][str(w.mapping['physical_index'])] for w in alive if w.mapping}))+'\n')
        for worker in jobs:
            code = worker.poll()
            if code is not None and code != 0:
                lines = worker.log.read_text(errors='replace').splitlines()[-35:]
                raise RuntimeError(f'{worker.location.name} exited {code}\n'+'\n'.join(lines))
        return alive

    def wait(self, job):
        while self.monitor([job]):
            time.sleep(1)

    def stage_ab(self, reuse=None):
        self.stage = 'A1'
        print(f'{now()} A1 start',flush=True)
        self.wait(self.gpu_worker('a1_smoke','smoke','PAFPN_B2_K0',73,1))
        smoke = read_json(self.attempt/'stage_a1/PAFPN_B2_K0/seed_73/smoke.json')
        assert smoke['status']=='PASS' and smoke['fit_items']==20355 and smoke['estimated_fit_steps']==40710
        if reuse is not None:
            self.stage = 'B'
            self.seal_b(reuse)
            return
        resources, _ = self.preflight('b_availability')
        cards = resources['idle_eligible_gpus']
        if not cards:
            raise RuntimeError('No verified idle GPUs for B')
        historical = [read_json(p)['elapsed_seconds'] for p in S34.glob('part1a/*/pair_fit/*/summary.json')]
        prior_fit_seconds = max(historical)
        measured_fit = smoke['fit_seconds']*smoke['estimated_fit_steps']/12
        est_per_job = max(prior_fit_seconds,measured_fit)+540
        wall_est = self.elapsed()+math.ceil(len(LEARNED)/len(cards))*est_per_job+900+LIMITS['reserve_R_minutes']*60
        gpu_est = (self.gpu()+len(LEARNED)*est_per_job)/3600
        forecast = dict(at=now(), historical_max_fit_seconds=prior_fit_seconds, smoke_fit_estimate_seconds=measured_fit,
            cal_infer_reserve_seconds_per_job=540, cpu_cd_reserve_seconds=900, idle_cards=cards,
            cumulative_gpu_hours=gpu_est, cumulative_wall_seconds=wall_est,
            pass_budget=gpu_est<=LIMITS['max_total_gpu_hours'] and wall_est<=LIMITS['max_wall_clock_hours']*3600)
        write_json(self.attempt/'stage_a1/forecast.json',forecast)
        if not forecast['pass_budget']:
            raise RuntimeError(f'A1 frozen budget gate failed: {forecast}')
        print(f'{now()} A1 PASS projection {gpu_est:.3f} GPUh; B start',flush=True)
        self.stage = 'B'
        todo = deque(LEARNED)
        jobs = []
        while todo or self.monitor(jobs):
            running = {w.mapping['physical_index'] for w in self.monitor(jobs)}
            for card in cards:
                if todo and card not in running:
                    arm, seed = todo.popleft()
                    jobs.append(self.gpu_worker(f'b_{arm}_s{seed}','fit',arm,seed,card))
            time.sleep(1)
        self.seal_b()

    def seal_b(self, reuse=None):
        parent = self.attempt if reuse is None else reuse
        prior = None
        if reuse is not None:
            validate_attempt(reuse)
            assert (self.attempt.name,reuse.name)==('r5','r4')
            assert read_json(reuse/'terminal_ab.json')['status']=='PASS' and not read_json(reuse/'terminal_cd.json')['hardware_fault']
            assert read_json(reuse/'terminal_cd.json')['stage']=='C' and not (reuse/'stage_d').exists()
            assert sha(reuse/'stage_a0/asset_locks.json')==sha(self.attempt/'stage_a0/asset_locks.json')
            old_sources=read_json(reuse/'execution_lock_ab.json')['sources']
            assert {k:v for k,v in self.sources.items() if k!='scripts/s51_run.py'}=={k:v for k,v in old_sources.items() if k!='scripts/s51_run.py'}
            prior_path=reuse/'stage_b/blind_lock_b.json'
            prior=read_json(prior_path)
            assert prior['closed_loops']==175 and not prior['gt_read']
        results = {}
        for arm, seed in LEARNED:
            root = parent/arm/f'seed_{seed}'
            rec = read_json(root/'receipt.json')
            sequences = rec['sequences']
            assert rec['status'] == 'COMPLETED' and rec['prefix']['status'] == 'PASS' and not rec['gt_read']
            assert rec['fit']['steps'] == 40710 and rec['fit']['samples'] == 122130 and len(sequences) == 25
            assert rec['fit']['epochs'] == 6 and rec['calibration_policy'] == 'STRICT_HIGH_EMIT'
            assert sha(Path(rec['fit']['checkpoint']))==rec['fit']['checkpoint_sha256']
            assert sha(root/'calibration'/arm/'summary.json')==rec['calibration_sha256']
            assert all(sha(Path(rec['trackers'])/f'{seq}.txt') == row['sha256'] for seq, row in sequences.items())
            results[f'{arm}_s{seed}'] = {'receipt':str(root/'receipt.json'),'sha256':sha(root/'receipt.json'),
                                        'predictions':{seq:row['sha256'] for seq,row in sequences.items()}}
        if prior is not None:
            assert prior['arms']==results
            write_json(self.attempt/'stage_a1/forecast.json',dict(at=now(),pass_budget=True,
                reused_stage_B_attempt=reuse.name,previous_gpu_hours=self.gpu()/3600,new_fit_attempts=0,
                budget_wall_seconds=LIMITS['max_wall_clock_hours']*3600,remaining_wall_seconds=LIMITS['max_wall_clock_hours']*3600-self.elapsed(),
                limit_gpu_hours=LIMITS['max_total_gpu_hours']))
        write_json(self.attempt/'stage_b/blind_lock_b.json',dict(at=now(),arms=results,closed_loops=175,gt_read=False,
            reused_from=parent.name if prior is not None else None,source_blind_lock_sha256=sha(prior_path) if prior is not None else None))
        print(f'{now()} B PASS (7 fits, 175 blind rollouts)',flush=True)

    def stage_cd(self):
        self.stage = 'C'
        self.wait(self.start_worker('c_cpu_baselines',[str(DET_PY),'-B','scripts/s51_baselines.py',str(self.attempt)]))
        blind = read_json(self.attempt/'stage_c/blind_lock_all.json')
        assert set(PUBLIC) <= set(blind['conditions']) and len(blind['conditions']) >= 9
        print(f'{now()} C PASS ({len(blind["conditions"])} conditions sealed)',flush=True)
        self.stage = 'D'
        self.wait(self.start_worker('d_cpu_trackeval',[str(SCORE_PY),'-B','scripts/s51_score.py',str(self.attempt)]))
        score = read_json(self.attempt/'stage_d/score_acceptance.json')
        assert score['status']=='PASS'
        print(f'{now()} D PASS',flush=True)

    def run(self):
        failure = None
        try:
            if self.phase in ('ab','resume'):
                self.stage_ab(RUN/'attempts/r4' if self.phase=='resume' else None)
            else:
                self.stage_cd()
        except BaseException:
            failure = traceback.format_exc()
            print(failure,flush=True)
        finally:
            stop_workers(self.workers)
            write_json(self.attempt/f'terminal_{self.lock_phase}.json',dict(at=now(), status='FAIL' if failure else 'PASS',
                phase=self.phase, stage=self.stage, failure=failure, gpu_seconds=self.gpu(), hardware_fault=self.hardware_fault,
                elapsed_seconds=self.elapsed(), processes=[w.location.name for w in self.workers]))
        return 1 if failure else 0


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt',type=Path)
    parser.add_argument('phase',choices=['ab','cd','resume'])
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Dispatcher must remain CPU-only')
    def request_stop(signum, frame):
        raise KeyboardInterrupt(f'dispatcher received signal {signum}')
    signal.signal(signal.SIGTERM,request_stop)
    raise SystemExit(Dispatch(args.attempt,args.phase).run())
