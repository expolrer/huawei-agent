"""Read-only palm displacement in the locked torso frame, rotated to shelf axes."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET


def read(path):
    return json.loads(path.read_bytes())


def prefix(folder,job,fk,tool):
    assert read(folder/'station.json')['job']==job
    result=read(folder/'result.json')
    start=read(folder/'start.json')
    assert start['actor']==job['actor'] and start['start']==86
    mount=np.array(start['mount'])
    p,r=fk(np.array(start['start_q']))
    palm=np.array(start['links']['gripper_link'])
    np.testing.assert_allclose(mount[:3,:3]@p+mount[:3,3],palm[:3,3],atol=2e-6,rtol=0)
    np.testing.assert_allclose(mount[:3,:3]@r@tool,palm[:3,:3],atol=2e-6,rtol=0)
    trace=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
    first=next(i for i,v in enumerate(trace) if v['attached'])
    assert trace[first]['held']==6
    n=94+first
    with np.load(folder/'post_step.npz') as z,np.load(folder/'movie.npz') as m:
        post=z['after'].astype(float)
        sent=m['action']
        held=m['held']
        clearance=m['clearance']
    assert held[n-14:n].all() and len(post)>=n
    anchor=fk(post[n-1,:7])[0]
    def delta(q):
        return mount[:3,:3]@(fk(q)[0]-anchor)*1000
    assert len(sent)-len(post) in (0,1)
    for k,v in enumerate(trace[first:first+12]):
        assert v['step']==first+k
        i=n+k
        q=np.array(v['limited'])
        if i<len(sent):
            np.testing.assert_allclose(q,sent[i,:7],atol=1e-6,rtol=0)
        if i>=len(post):
            assert not result['passed'] and i==len(post)
        row=dict(id=job['id'],sku=job['sku'],seed=job['seed'],handoff=result['passed'],
                 step=k+1,frame=i,attached=v['attached'],held_count=v['held'],
                 sent=i<len(sent),observed=i<len(post),reason=result.get('reason',''))
        for label,xyz in [('cmd',delta(q)),('actual',delta(post[i,:7]) if i<len(post) else [None]*3)]:
            row.update({label+'_'+axis+'_mm':val for axis,val in zip('xyz',xyz)})
        row['clearance_delta_mm']=(clearance[i]-clearance[n-1])*1000 if i<len(post) else None
        yield row


if __name__=='__main__' and __debug__:
    root=Path.cwd()
    sys.path.insert(0,str(root/'code.b4FNQRad'))
    from lift_path import kinematics
    fk,_=kinematics(root)
    origin=ET.parse(root/'fetch_basket_lift800.urdf').find("joint[@name='gripper_axis']/origin")
    tool=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy'),sep=' ')).as_matrix()
    base=root/'front400_v2/dev_controls/matched_base03'
    plan=read(base/'protocol.json')
    rows=[]
    for j in plan['rows']:
        if j['sku'] not in ('MilkCoffeeCan','CherrySodaCan','DuffBeerCan'):
            continue
        folders=[base/c/'lift8'/format(j['id'],'03') for c in plan['conditions']]
        paired=all((d/'result.json').exists() for d in folders)
        for scale,d in enumerate(folders,1):
            if (d/'result.json').exists():
                rows.extend(dict(scale=scale,paired=paired,**r) for r in prefix(d,j,fk,tool))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
