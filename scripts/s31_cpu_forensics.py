"""One bounded CPU-only replay of failed MOT17 train-tail calibration; no score/repair."""
import json
import math
import time
import warnings
from pathlib import Path
import numpy as np
import torch
import s26_trackers as native
import s31_hybrid as hybrid
from s31_common import *
from s31_mot17_worker import bind
from s31_runtime import load_frozen


def safe(value):
    if isinstance(value,np.ndarray):return safe(value.tolist())
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not math.isfinite(value):return 'NaN' if math.isnan(value) else '+Inf' if value>0 else '-Inf'
    return value


def state(track):
    k=track.native.kf
    return safe(dict(identity=track.identity,last=track.last,real_observations=track.real_observations[-8:],
          x=k.x,P=k.P,last_observation=track.native.last_observation,
          observed=k.observed,frozen_state_present=k.attr_saved is not None,
          time_since_update=track.native.time_since_update,history_obs=k.history_obs[-8:]))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU forensics requires CUDA disabled')
    dest=RUN/'forensics/s31_poststop_cpu_nan_replay_v1';dest.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic();limit=120.;events=[];context={};outcome=None;checked=0
    write(dest/'protocol.json',dict(run_id=dest.name,frozen_at=now(),question='Locate first nonfinite geometry state in unchanged failed MOT17 train-tail Hybrid calibration.',
          classification='engineering CPU fault replay, not a tracking research experiment',inputs='same cached train-half tail proposals/ROIs, frozen Dance B1 seed13, original calibration grid/order',
          cuda_visible_devices='',gpu_workloads=0,optimizer_steps=0,tracking_scores_computed=0,repair_applied=False,
          limits=dict(wall_seconds=limit,torch_threads=2,rounds=1),source_sha256=sha(__file__),
          gate='capture invalid state with source frame/config, or report not reproduced within bound; never tune/rerun GPU'))
    torch.set_num_threads(2);dev=torch.device('cpu')
    model,digest=load_frozen('dance','B1',13,dev)
    original_root=RUN/'mot17_heads/transfer/B1/seed13/hybrid'
    inv=bind(original_root,13)
    original_update=hybrid.State.update
    def inspect_update(self,*args,**kwargs):
        before=state(self);original_update(self,*args,**kwargs)
        x=self.native.kf.x.ravel()
        if not np.isfinite(x).all() or x[2]<=0 or x[3]<=0:
            events.append(dict(event='invalid_filter_state_after_real_update',context=dict(context),before=before,after=state(self)))
    hybrid.State.update=inspect_update
    class Inspect(hybrid.HybridTracker):
        def prediction(self,frame):
            retained=[];predicted=[]
            for track in self.entries:
                if frame-track.last>self.max_age:continue
                before=state(track)
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter('always');box=track.native.predict().reshape(-1)[:4]
                if not np.isfinite(box).all():
                    event=dict(event='nonfinite_prediction_reproduced',context=dict(context),before=before,after=state(track),
                               returned_box=safe(box),warnings=[str(w.message) for w in seen])
                    events.append(event)
                    raise FloatingPointError('CPU reproduced original nonfinite Hybrid Kalman prediction')
                if box[2]>box[0] and box[3]>box[1]:retained.append(track);predicted.append(box)
            self.entries=retained
            return np.array(predicted,np.float32).reshape(-1,4)
    try:
        with torch.inference_mode():
            for seq,(first,last) in sorted(inv['train40_calibration_suffixes'].items()):
                reader=native.FeatureReader('train',seq);cache=[]
                for frame in range(first,last+1):
                    if time.monotonic()-begin>limit:raise TimeoutError('CPU120sec bound')
                    sel=reader.slice_indices(frame,frame);raw=reader.get_boxes(sel)
                    cache.append((raw,native.encode_pair_frame(model,raw,reader.get_tokens(sel),dev)))
                for cfg in native.CALIBRATION_GRID:
                    tracker=Inspect(model,cfg,True)
                    for index,(raw,encoded) in enumerate(cache,1):
                        if time.monotonic()-begin>limit:raise TimeoutError('CPU120sec bound')
                        context.update(sequence_alias=seq,sequence_path=inv['sequences']['train'][seq]['path'],
                          original_train_frame=first+index-1,relative_calibration_frame=index,calibration=list(cfg))
                        tracker.step(index,raw,encoded,False);checked+=1
        outcome='NOT_REPRODUCED'
    except FloatingPointError:outcome='REPRODUCED'
    except TimeoutError:outcome='BOUNDED_INCOMPLETE'
    finally:hybrid.State.update=original_update
    result=dict(status=outcome,at=now(),elapsed_seconds=time.monotonic()-begin,steps_replayed=checked,events=events,
          original_failed_attempt='s31_d_transfer_B1_s13_v1',weight_sha256=digest,
          cuda_workloads=0,optimizer_steps=0,tracking_scores_computed=0,repair_applied=False,
          limitations=['CPU FP32 head arithmetic may differ slightly from GPU FP32; a replay is engineering evidence, not an independent result reproduction.',
                       'No state clipping, track removal, threshold change, fallback or new GPU attempt was applied.'])
    write(dest/'result.json',safe(result));print(json.dumps(safe(result),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
