"""Locate possible alignment interventions in recorded validation clips, not successes."""
import csv
import json
from pathlib import Path
import numpy as np


def inspect(folder,finish):
    result=json.loads((folder/'result.json').read_bytes())
    with np.load(folder/'movie.npz') as z:
        state=z['state'][:,:7]
        action=z['action']
        ok=z['held'] & (z['clearance']>=.017)
    if len(state)!=len(ok) or len(action)!=len(state) or not np.isfinite(state).all():
        raise ValueError(folder)
    err=np.rad2deg(state-finish)
    peak=abs(err).max(axis=1)
    # state[t] precedes tick t; the six completed events end at t-1.
    t=np.arange(92,len(state))
    t=t[np.convolve(ok.astype(int),np.ones(6),'valid')[t-6]==6]
    row=dict(id=int(folder.name),mode=folder.parent.name,passed=result['passed'],
             reason=result.get('reason'),first_frame=None,closest_frame=None)
    if len(t):
        closest=int(t[peak[t].argmin()])
        row.update(closest_frame=closest,axis=int(abs(err[closest]).argmax())+1,
                   error_deg=float(peak[closest]))
        speed=abs(action[t-1,:7].astype(float)-action[t-2,:7]).max(axis=1)*20
        window=t[(speed<=.2)&(action[t-1,7]<0)&(peak[t]<=2)&
                 (abs(action[t-1,:7]-finish).max(axis=1)<=np.deg2rad(2))]
        if len(window):
            row['first_frame']=int(window[0])
    return row


def audit(root,partial=False):
    data=root/'front400_v2'
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=[i for i,row in enumerate(rows) if row['split']=='val']
    assert ids==[50*k+j for k in range(8) for j in range(40,45)]
    with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as ref:
        finish=ref['state'][265,:7]
    for i in ids:
        for mode in ('c16','lift8'):
            folder=data/'dev_retrained01'/mode/f'{i:03}'
            if partial and not (folder/'result.json').exists():
                continue
            station=json.loads((folder/'station.json').read_bytes())
            assert station==json.loads((data/'accepted'/folder.name/'station.json').read_bytes())
            assert station['job']['seed']==int(rows[i]['seed'])
            yield inspect(folder,finish)


if __name__=='__main__':
    print(json.dumps(list(audit(Path.cwd())),allow_nan=False))
