"""Frozen S31 custom Hybrid-OC policy (not an official Hybrid-SORT reproduction)."""
from copy import deepcopy
import numpy as np
import torch
from s22_model import numpy_iou
from s22_train import one_to_one
from s22b_model import score_parts
from s23_track import Tracker as Parent,TrackState


def hmiou(a,b):
    iou=numpy_iou(a,b)
    overlap=np.maximum(0,np.minimum(a[:,None,3],b[None,:,3])-np.maximum(a[:,None,1],b[None,:,1]))
    union=np.maximum(1e-6,np.maximum(a[:,None,3],b[None,:,3])-np.minimum(a[:,None,1],b[None,:,1]))
    return iou*overlap/union


def centers(box):return (box[...,:2]+box[...,2:4])*.5


class State(TrackState):
    def __init__(self,det,feature,quality,frame,kalman,history_size):
        super().__init__(det,feature,quality,frame,kalman,history_size)
        self.last_observed=det.copy();self.real_observations=[(frame,det.copy())]
    def update(self,det,feature,quality,frame,weighted):
        # The inherited OC-SORT KalmanFilterNew already performs freeze/unfreeze ORU.
        # Never add a second virtual update to that state.
        super().update(det,feature,quality,frame,weighted)
        self.last_observed=det.copy();self.real_observations.append((frame,det.copy()))
        self.real_observations=self.real_observations[-32:]


class HybridTracker(Parent):
    def __init__(self,model,calibration,strict=True):
        super().__init__(model,calibration);self.strict=strict
        self.stats=dict(oru_gap_reconnections=0,ocr_matches=0,high_matches=0,low_matches=0,births=0)
    def direction_cost(self,raw):
        out=np.zeros((len(raw),len(self.entries)),np.float32)
        for j,track in enumerate(self.entries):
            observations=track.real_observations;last_frame,last=observations[-1]
            # Last observation and the closest available observation at/before delta_t=3.
            prior=None
            for delta in (3,2,1):
                prior=next((box for f,box in reversed(observations[:-1]) if f==last_frame-delta),None)
                if prior is not None:break
            if prior is None and len(observations)>1:prior=observations[-2][1]
            if prior is None:continue
            velocity=centers(last)-centers(prior);norm=np.linalg.norm(velocity)
            if norm<=1e-6:continue
            delta=centers(raw)-centers(last);length=np.linalg.norm(delta,axis=1)
            cosine=(delta@velocity)/np.maximum(length*norm,1e-6)
            # OC-SORT association.py's published angular normalization of cosine alignment.
            out[:,j]=.20*(.5-np.arccos(np.clip(cosine,-1,1))/np.pi)*raw[:,4]
        return out
    def prediction(self,frame):
        retained=[];predicted=[]
        for track in self.entries:
            if frame-track.last>self.max_age:continue
            box=track.native.predict().reshape(-1)[:4]
            if not np.isfinite(box).all():raise RuntimeError('Nonfinite Hybrid-OC Kalman prediction')
            if box[2]>box[0] and box[3]>box[1]:retained.append(track);predicted.append(box)
        self.entries=retained
        return np.array(predicted,np.float32).reshape(-1,4)
    @torch.inference_mode()
    def step(self,frame,raw,encoded,collect=False):
        predicted=self.prediction(frame);boxes,feature,quality=encoded;n=len(self.entries)
        if not np.isfinite(raw).all() or not torch.isfinite(feature).all() or not torch.isfinite(quality).all():raise RuntimeError('Nonfinite Hybrid-OC input/embedding')
        geom=distance=scores=np.zeros((len(raw),n),np.float32)
        last_boxes=np.array([t.last_observed[:4] for t in self.entries],np.float32).reshape(-1,4)
        cosine=np.zeros((len(raw),n),np.float32)
        if n and len(raw):
            memory=self.temporal_representation(self.entries,frame,feature.device)
            pred=torch.as_tensor(predicted,device=feature.device)
            cosine=((feature@memory.T+1)*.5).clamp(0,1).cpu().numpy()
            residual=0
            if self.model is not None:
                age=torch.tensor([frame-t.last for t in self.entries],device=feature.device)
                _,_,res=score_parts(self.model,feature,memory,boxes,pred,torch.as_tensor(raw[:,4],device=feature.device),quality,age)
                residual=res.cpu().numpy()
            geom=numpy_iou(raw[:,:4],predicted)
            height_geo=hmiou(raw[:,:4],predicted)
            w=self.calibration[0]
            scores=(1-w)*height_geo+w*cosine+residual
            scale=np.maximum(1,predicted[:,2:]-predicted[:,:2])
            distance=np.linalg.norm((centers(raw)[:,None]-centers(predicted)[None])/scale[None],axis=-1)
        high=np.flatnonzero(raw[:,4]>.60);low=np.flatnonzero((raw[:,4]>.10)&(raw[:,4]<=.60))
        remaining=list(range(n));candidates={}
        high_score=scores.copy()
        if n and len(raw):
            high_score+=self.direction_cost(raw)
            high_score-=.10*np.abs(raw[:,4,None]-np.array([t.last_observed[4] for t in self.entries])[None])
        for indices,legal,score,minimum,tag in (
            (high,(geom>=.05)|(distance<=1.25),high_score,self.calibration[1],'high'),
            (low,geom>=.30,scores,self.calibration[2],'low')):
            if not len(indices) or not remaining:continue
            sub=np.ix_(indices,remaining);pairs=one_to_one(np.where(legal[sub],score[sub],-1),minimum)
            used=set()
            for a,b in pairs:
                i,j=int(indices[a]),remaining[b];candidates[i]=(j,float(score[i,j]),tag);used.add(j)
            remaining=[j for j in remaining if j not in used]
        recover=[int(i) for i in high if i not in candidates]
        if recover and remaining:
            geo_last=numpy_iou(raw[:,:4],last_boxes)
            scale=np.maximum(1,last_boxes[:,2:]-last_boxes[:,:2])
            distance_last=np.linalg.norm((centers(raw)[:,None]-centers(last_boxes)[None])/scale[None],axis=-1)
            legal=(geo_last>=.05)|(distance_last<=1.50)
            w=self.calibration[0];recovery=(1-w)*hmiou(raw[:,:4],last_boxes)+w*cosine
            minimum=.25 if self.model is None else self.calibration[1]
            sub=np.ix_(recover,remaining);pairs=one_to_one(np.where(legal[sub],recovery[sub],-1),minimum)
            used=set()
            for a,b in pairs:
                i,j=recover[a],remaining[b];candidates[i]=(j,float(recovery[i,j]),'ocr');used.add(j)
            remaining=[j for j in remaining if j not in used]
        output=[];events=[]
        for i,(j,score,stage) in sorted(candidates.items()):
            track=self.entries[j]
            if frame-track.last>1:self.stats['oru_gap_reconnections']+=1
            track.update(raw[i].copy(),feature[i],float(quality[i]),frame,self.model is not None and self.model.quality_memory)
            self.stats['ocr_matches' if stage=='ocr' else stage+'_matches']+=1
            output.append((i,track));events.append([i,track.identity,score,stage])
        for j in remaining:self.entries[j].native.update(None)
        for i in high:
            if i in candidates:continue
            track=State(raw[i].copy(),feature[i],float(quality[i]),frame,self.kalman,self.history_size)
            self.entries.append(track);output.append((i,track));events.append([int(i),track.identity,None,'birth']);self.stats['births']+=1
        rows=[];observations=[]
        for i,track in sorted(output):
            if track.total_hits<3 and frame>3:continue
            if self.strict and raw[i,4]<=.60:continue
            x1,y1,x2,y2=raw[i,:4];rows.append(f'{frame},{track.identity},{x1:.9g},{y1:.9g},{x2-x1:.9g},{y2-y1:.9g},1,-1,-1,-1\n')
            observations.append((track.identity,*raw[i,:4]))
        return rows,events if collect else [],observations
