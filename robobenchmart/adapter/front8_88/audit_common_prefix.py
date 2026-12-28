"""Compare two completed dev trials up to, but not including, the first unequal command."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation


def snapshot(d):
    def read(name):
        return json.loads((d/name).read_bytes())
    station=read('station.json')
    job=station['job']
    start=read('start.json')
    if (job['split']!='transfer_dev' or start['actor']!=job['actor']
            or start['start']!=86 or job['id']!=int(d.name)):
        raise ValueError('wrong trial')
    with np.load(d/'movie.npz') as m,np.load(d/'post_step.npz') as z:
        after=z['after']
        n=len(after)
        commands=m['action']
        initial=np.r_[m['state'][0],z['before']]
        measured=np.vstack((initial,after))
        if (n<86 or measured.shape!=(n+1,18) or commands.shape not in ((n,8),(n+1,8))
                or not np.isfinite(measured).all() or not np.isfinite(commands).all()):
            raise ValueError('bad trace')
        np.testing.assert_array_equal(measured[86,:7],start['start_q'])
    return (job,station['errors'],read('alignment.json')['variation_m']),commands[:n],measured,np.array(start['foot'])


def compare(a,b):
    left,x,u,p=snapshot(a)
    right,y,v,q=snapshot(b)
    if left!=right or a.parents[1].name!=b.parents[1].name:
        raise ValueError('different job, scale or perturbation')
    n=min(len(x),len(y))
    unequal=np.flatnonzero((x[:n]!=y[:n]).any(axis=1))
    k=int(unequal[0]) if len(unequal) else n
    if k<86:
        raise ValueError('different preparation')
    u,v=u[:k+1],v[:k+1]
    def rot(z):
        return Rotation.from_quat(np.roll(z[:,-4:],-1,axis=1))
    error=np.abs(u-v)
    t,j=np.unravel_index(error[:,:7].argmax(),(k+1,7))
    return dict(common=k,diverged=bool(len(unequal)),frame=int(t),joint=int(j+1),
                arm_rad=float(error[t,j]),jaw_mm=1000*error[:,7].max(),
                lift_mm=1000*error[:,10].max(),foot86_mm=1000*np.linalg.norm(p-q),
                base_mm=1000*np.linalg.norm(error[:,11:14],axis=1).max(),
                rotation_deg=np.rad2deg((rot(u).inv()*rot(v)).magnitude().max()))
