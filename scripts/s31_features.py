"""Rebuild exact S30v2 Sports PAFPN bytes into S31 anonymous RAM; no detector training."""
import argparse
from s31_common import *

def main(scope,names,physical):
    import s30_v2_features as old
    old.RUN=RUN;old.worker_device=worker_device
    old.extract(scope,names,physical)
    for seq in names:
        fresh=read(RUN/'sports_features'/scope/seq/'summary.json');prior=read(S30/'sports_features'/scope/seq/'summary.json')
        for key in ('boxes.bin','roi.bin'):
            if fresh['sha256'][key]!=prior['sha256'][key]:raise RuntimeError('Regenerated frozen Sports feature bytes differ from S30v2')
    print('Exact S30v2 Sports detections/ROI SHA identity PASS',scope,physical,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--sequences',required=True);p.add_argument('--physical',type=int,required=True);a=p.parse_args();main(a.scope,a.sequences.split(','),a.physical)
