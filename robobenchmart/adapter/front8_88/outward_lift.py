"""Milk coffee development probe, generated without simulator object poses."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def deeper(fk, q, step, *, lower=False):
    # Only modify the last open-loop approach chunk; the next observes actual joints.
    if not 96<=step<112:
        raise ValueError('outside last approach chunk')
    u=min((step-95)/9.,1.)
    p,r=fk(q)
    delta=np.array([0.,0.,-.008] if lower else [.004,0.,0.])
    goal=p+delta*u*u*(3-2*u)
    def error(x):
        pos,rot=fk(x)
        return np.r_[pos-goal,.2*Rotation.from_matrix(rot@r.T).as_rotvec(),.0001*(x-q)]
    fit=least_squares(error,q,gtol=1e-12,max_nfev=35)
    if not fit.success or not np.isfinite(fit.x).all() or abs(fit.fun[:6]).max()>1e-6:
        raise ValueError('approach IK')
    return fit.x


def outward(fk, origin, *, diagonal=False,wide=False):
    assert not wide or diagonal
    origin=np.asarray(origin,dtype=float)
    p,r=fk(origin)
    q=origin.copy()
    path=[]
    for step in range(1,9):
        u=min(step/4,1.)
        v=max((step-3)/5,0.)
        # Relieve rear clearance while unloading the deck, then lift vertically.
        goal=p+np.array([-.003*u*u*(3-2*u),0,.001*u+.009*v*v*(3-2*v)])
        if diagonal:
            t=step/8
            goal=p+np.array([-.011 if wide==11 else -.007 if wide else -.003,0,.010])*t*t*(3-2*t)
        def error(x):
            point,rotation=fk(x)
            return np.r_[point-goal,.2*Rotation.from_matrix(rotation@r.T).as_rotvec(),.0001*(x-origin)]
        fit=least_squares(error,q,gtol=1e-12,max_nfev=35)
        if not fit.success or abs(fit.fun[:6]).max()>1e-6:
            raise ValueError('outward lift IK')
        q=fit.x
        path.append(q-origin)
    return np.asarray(path)


def screen(root,batch,index=19,*,diagonal=False,measured=False,wide=False):
    import json
    from lift_path import kinematics
    fk,_=kinematics(root)
    for c in ('transfer_nominal','transfer_double'):
        d=batch/c/'lift8'/f'{index:03}'
        trace=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
        first=next(r['step'] for r in trace if r['attached'])
        q=np.asarray(trace[first-1]['limited'])
        initial=q
        if measured:
            with np.load(d/'post_step.npz') as log:
                initial=log['after'][93+first,:7].astype(float)
            assert np.max(abs(initial-q))<.01
        path=outward(fk,initial,diagonal=diagonal,wide=wide)
        velocity=np.diff(np.vstack([np.zeros((2,7)),path+(initial-q)]),axis=0)*20
        acceleration=np.diff(velocity,axis=0)*20
        xyz=np.array([fk(initial+row)[0]-fk(initial)[0] for row in path])
        print(c,abs(velocity).max(),abs(acceleration).max(),np.round(xyz*1000,3))
        assert abs(velocity).max()<=.9 and abs(acceleration).max()<=2.5
