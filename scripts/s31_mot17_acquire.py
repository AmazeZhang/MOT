"""Bounded official MOT17 acquisition, independent of the unresolved detector choice."""
import configparser
import argparse
from pathlib import PurePosixPath
import time
import urllib.request
import zipfile
from s31_common import *


def main(resume=False):
    start=time.monotonic();dest=RUN/'acquisition/MOT17';dest.mkdir(parents=True,exist_ok=resume)
    archive=dest/('MOT17_v2.zip' if resume else 'MOT17.zip');url='https://motchallenge.net/data/MOT17.zip';expected=5860214001
    partial=archive.with_suffix('.partial');offset=0
    if resume:
        shutil.copyfile(RUN/'mot17_availability.json',RUN/'mot17_availability_v1.json')
        old=dest/'MOT17.partial';offset=old.stat().st_size
        prefix_sha=sha(old);shutil.copyfile(old,partial)
        write(dest/'resume_v2_lock.json',dict(at=now(),source_failed_partial=str(old),prefix_bytes=offset,prefix_sha256=prefix_sha,
             source_url=url,expected_total_bytes=expected,original_failed_attempt='mot17_availability_v1.json',strategy='HTTP Range resume into new attempt file; original partial preserved'))
        write(RUN/'mot17_availability.json',dict(status='ACQUISITION_RESUMING',at=now(),previous_attempt='mot17_availability_v1.json',prefix_bytes=offset))
    try:
        request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{expected-1}','User-Agent':'MOT-S31/1.0'})
        with urllib.request.urlopen(request,timeout=60) as source,partial.open('ab' if resume else 'xb') as stream:
            if resume and not source.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise RuntimeError('Server ignored resume offset')
            total=offset
            while data:=source.read(4*1024*1024):
                stream.write(data);total+=len(data)
                if total>expected:raise RuntimeError('MOT17 archive exceeds pinned length')
                if time.monotonic()-start>1800:raise TimeoutError('30min CPU acquisition limit')
                if total%(64*1024*1024)<4*1024*1024:write(dest/'download_progress.json',dict(bytes=total,expected=expected,elapsed_seconds=time.monotonic()-start))
        if total!=expected:raise RuntimeError(f'Short MOT17 download {total}/{expected}')
        partial.rename(archive)
        names={f'MOT17-{i:02d}-FRCNN' for i in (2,4,5,9,10,11,13)}
        root=dest/'data'
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                parts=PurePosixPath(item.filename).parts
                if '..' in parts or PurePosixPath(item.filename).is_absolute():raise RuntimeError('Unsafe archive member')
                index=next((j for j,p in enumerate(parts) if p in names),None)
                if index is None:continue
                relative=parts[index:]
                if len(relative)<2 or not (relative[1]=='img1' or '/'.join(relative[1:]) in ('gt/gt.txt','seqinfo.ini')):continue
                target=root.joinpath(*relative)
                if item.is_dir():target.mkdir(parents=True,exist_ok=True);continue
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as src,target.open('xb') as out:shutil.copyfileobj(src,out)
        sequences={}
        for seq in sorted(names):
            folder=root/seq;parser=configparser.ConfigParser();parser.read(folder/'seqinfo.ini');info=parser['Sequence'];n=info.getint('seqLength')
            if len(list((folder/'img1').glob('*.jpg')))!=n:raise RuntimeError('MOT17 image coverage mismatch')
            sequences[seq]=dict(path=str(folder),frames=n,width=info.getint('imWidth'),height=info.getint('imHeight'),digits=6,
                gt_sha256=sha(folder/'gt/gt.txt'),seqinfo_sha256=sha(folder/'seqinfo.ini'),train_frames=[1,n//2],val_frames=[n//2+1,n])
        write(RUN/'mot17_availability.json',dict(status='DATA_AVAILABLE_DETECTOR_RESOLUTION_PENDING',at=now(),source=url,archive_sha256=sha(archive),sequences=sequences,
              elapsed_seconds=time.monotonic()-start,detector='full-train test model forbidden for clean half-val; waiting for user scientific-input resolution',gt_role='archive acquisition/hash only; no evaluation'))
    except Exception as exc:
        write(RUN/'mot17_availability.json',dict(status='BLOCKED_UNAVAILABLE_MOT17',at=now(),source=url,error=repr(exc),elapsed_seconds=time.monotonic()-start,independent_tracks_continue=True))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args();main(a.resume)
