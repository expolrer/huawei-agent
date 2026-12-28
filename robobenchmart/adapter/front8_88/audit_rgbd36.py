"""Offline standby segmentation diagnostic; no labels enter prediction."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,'code.fSViFJ9m')
from rgbd_segment import Segment, sha


def screen(root):
    data=root/'front400_v2'
    model=data/'rgbd_front01'
    assert sha(model/'model.json')=='4a62464a409b7111ec892f2c9007a801edcf90dbb893243ae16fdcdbdc3089b1'
    assert sha(root/'code.fSViFJ9m/rgbd_segment.py')==json.loads((model/'model.json').read_bytes())['source']
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    known={r['actor'] for r in csv.DictReader((data/'planned.csv').open())}
    assert sha(root/'aligned_stations.json')=='f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878'
    poses=json.loads((root/'aligned_stations.json').read_bytes())['poses']
    segment=Segment(model)
    x,y,w,h=segment.box
    seen=set()
    for i,p in enumerate(poses):
        folder=root/'liftD'/f'{i:02}'
        st=json.loads((folder/'station.json').read_bytes())
        j=st['job']
        actor=j['actor']
        assert j['id']==i and actor not in seen and actor.endswith(f":0:{p['level']-1}:{p['column']-1}:0")
        assert st['lock']['trace_sha256']==p['profile']['trace_sha256']
        seen.add(actor)
        with np.load(folder/'initial.npz') as obs:
            pred=segment(obs['head_rgb'],obs['head_depth_raw_mm']).astype(bool)
            gt=obs['head_mask'].astype(bool)
            error=np.rad2deg(abs(obs['state'][:7]-p['profile']['measured_arm_rad'])).max()
        hit=int((pred & gt).sum())
        yield dict(i=i,sku=j['sku'],trained=int(actor in known),idle_deg=float(error),
                   gt=int(gt.sum()),hit=hit,extra=int((pred&~gt).sum()),
                   missed=int((gt&~pred).sum()),outside=int(gt.sum()-gt[y:y+h,x:x+w].sum()),
                   iou=hit/max(1,int((pred|gt).sum())),sha256=sha(folder/'initial.npz'))
    assert len(seen)==36 and len(known)==8 and known<=seen


if __name__=='__main__':
    rows=list(screen(Path.cwd()))
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
