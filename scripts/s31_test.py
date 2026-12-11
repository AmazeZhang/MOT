"""Hybrid test35 local packages after the frozen Stage C gate; never upload."""
import argparse
import hashlib
import zipfile
import torch
from s31_common import *
from s31_track import configure,root_for,identity
from s31_acceptance import rollout,truncate

@torch.inference_mode()
def run(target,seed,physical):
    if not read(RUN/'decision.json')['test35_trigger']:raise RuntimeError('Test35 promotion gate not met')
    dev=worker_device(physical);model,digest,root,_=configure('dance',target,seed,dev)
    cfg=read(root/'calibration.json')['selected']
    import s27_test
    metas=s27_test.inventory();dest=RUN/'test_trackers'/f'{target}_s{seed}';dest.mkdir(parents=True,exist_ok=False);records={}
    for seq,meta in metas.items():
        cached=read(s27_test.folder(seq)/'summary.json')
        if cached['gt_read']:raise RuntimeError('Test35 cache read GT')
        for name,digest_cache in cached['sha256'].items():
            if name=='roi.bin' and model is None:continue
            if sha(s27_test.folder(seq)/name)!=digest_cache:raise RuntimeError('Test cache changed')
        reader=s27_test.reader(seq,features=model is not None);lines,stats=rollout(model,cfg,reader,meta['frames'],dev)
        prefix=None
        if seq==min(metas):
            short,_=rollout(model,cfg,truncate(reader,200),200,dev)
            if short!=[r for r in lines if int(r.split(',')[0])<=200]:raise RuntimeError('Test35 physical prefix failed')
            prefix=dict(status='PASS',frames=200,sha256=hashlib.sha256(''.join(short).encode()).hexdigest())
        path=dest/f'{seq}.txt';path.write_text(''.join(lines));records[seq]=dict(frames=meta['frames'],sha256=sha(path),rows=len(lines),stats=stats,prefix=prefix)
    write(dest/'receipt.json',dict(status='COMPLETED',condition=identity(target),seed=seed,sequences=records,gt_read=False,checkpoint_sha256=digest))

def package():
    import s27_test
    metas=s27_test.inventory();SUBMISSIONS.mkdir(parents=True,exist_ok=True);bundles={}
    for root in sorted((RUN/'test_trackers').iterdir()):
        rec=read(root/'receipt.json')
        if set(rec['sequences'])!=set(metas) or rec['gt_read']:raise RuntimeError('Test35 incomplete coverage')
        path=SUBMISSIONS/f"{rec['condition']}_s{rec['seed']}.zip"
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for seq,meta in metas.items():
                body=(root/f'{seq}.txt').read_bytes();s27_test.validate_text(body,meta)
                if hashlib.sha256(body).hexdigest()!=rec['sequences'][seq]['sha256']:raise RuntimeError('Test source changed')
                z.writestr(zipfile.ZipInfo(f'{seq}.txt',date_time=(1980,1,1,0,0,0)),body,compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None or sorted(z.namelist())!=[f'{s}.txt' for s in sorted(metas)]:raise RuntimeError('ZIP CRC/coverage failed')
            for seq,meta in metas.items():
                body=z.read(f'{seq}.txt');s27_test.validate_text(body,meta)
                if hashlib.sha256(body).hexdigest()!=rec['sequences'][seq]['sha256']:raise RuntimeError('ZIP source digest mismatch')
        bundles[root.name]=dict(status='READY_NOT_SUBMITTED',path=str(path),sha256=sha(path),bytes=path.stat().st_size,sequences=35,frames=38551,gt_read=False,prefix=rec['sequences'][min(metas)]['prefix'])
    if len(bundles) not in (5,6):raise RuntimeError('Expected five fixed packages plus optional sixth OCC')
    write(RUN/'test35_submissions.json',dict(status='READY_NOT_SUBMITTED',bundles=bundles,uploaded=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rollout','package']);p.add_argument('--target');p.add_argument('--seed',type=int);p.add_argument('--physical',type=int);a=p.parse_args()
    if a.action=='package':package()
    else:run(a.target,a.seed,a.physical)
