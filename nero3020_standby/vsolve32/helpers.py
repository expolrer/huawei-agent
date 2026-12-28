"""29 diagnostic only: partial pre-close waypoint on archived insert05 approaches.
No sim or current object poses. The existing plan is a development baseline
with catalog priors. Only the visual fit, shape profile and finger geometry decide
the incremental depth. Final clamp opening is not changed.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from skill_path96 import BASE_X, DY, fk, solve


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pad_support(points, pad, sign):
    # First touch as the pad translates along its local closing axis.
    from scipy.spatial import ConvexHull
    eq = ConvexHull(pad).equations
    x, y, z = points.T
    low = np.full(len(x),-np.inf)
    high = np.full(len(x),np.inf)
    for a,b,c,d in eq:
        v = a*x+b*y+c*z+d
        if sign*b > 1e-8:
            low = np.maximum(low,v/(sign*b))
        elif sign*b < -1e-8:
            high = np.minimum(high,v/(sign*b))
        else:
            high[v>1e-9] = -np.inf
    assert np.count_nonzero(high>=low) > 50
    return float(np.max(high[high>=low]))


def balance(i, row, t, tip, depth, pads):
    from ground import register
    with np.load(f'views/v{i:03}.npz') as view, np.load(f'profiles/m{i%36:02}.npz') as model:
        fit, center, R = register(view, model)
        assert np.max(np.abs(center-row['fit']['center'])) < 1e-6
        points = (model['xyz'] @ R.T + center - tip) @ t[:3,:3] - [0,0,depth]
    support = [pad_support(points,pad,sign) for sign,pad in zip((1,-1),pads)]
    return .5*(support[0]-support[1]),sum(support)

def probe(row, pads):
    i = row['idx']
    assert digest(f'views/v{i:03}.npz') == row['view']
    fit = row['fit']
    align, close, lift = row['steps'][7:10]
    assert [s[0] for s in [align,close,lift]] == ['align','close','lift']
    t = fk(align[1])
    tip = t[:3,3] + [BASE_X,-DY,-.18]
    center = (fit['center'] - tip) @ t[:3,:3]
    width = fit['band_mm']*.001
    # Keep a margin on each side of the visually estimated section.
    gap = width + 2*abs(center[1]) + (.0055 if row['sku']==31 else .008)
    result = dict(idx=i, old_z_mm=round(float(center[2]*1000),3))
    if not close[2] < gap < align[2]:
        return dict(result,status='no_room')
    floor = min(((pad+[0,sign*gap*.5,0]) @ t[2,:3]).min() for sign,pad in zip((1,-1),pads))
    depth = min(.003,(floor+tip[2]-(.00310 if row['sku']==31 else .00435))/(-t[2,2]))
    if depth < .0005:
        return dict(result,status='shallow')
    shift, section = balance(i,row,t,tip,depth,pads)
    if abs(shift) > .004 or section > gap-.005:
        return dict(result,status='span')
    depth -= max(0.,-shift*t[2,1]/(-t[2,2]))
    if depth < .0005:
        return dict(result,status='height')
    result['shift_mm'] = round(shift*1000,3)
    patch, errs = [], []
    for step, g, ratio, duration in [(align,gap,1,.20),(close,close[2],1,close[3]),(lift,lift[2],.65,lift[3])]:
        target = fk(step[1])
        dest = target[:3,3] + ratio*(depth*target[:3,2]+shift*target[:3,1])
        q,err,angle = solve(dest,target[:3,:3],step[1],.001,60)
        if angle > .004 or err > .0001:
            return dict(result,status='ik')
        patch.append([step[0],q.round(10).tolist(),float(g),duration,float(err)])
        errs.append(err)
    return dict(result,status='probe',depth_mm=round(float(depth*1000),3),
                ik_mm=round(float(max(errs)*1000),5),steps=patch)



"""29 CPU-only carry IK probe. From nero3020, pass section29_10e624fd3266.json.
The five partial visual candidates share the insert05 development baseline.
No physics, hidden target poses or grasp constraint. Outputs are offsets
and replacement knots, never a ready-to-dispatch job.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from skill_path96 import fk, solve, lo, hi



def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extend(plan, change):
    i = plan['idx']
    assert change['idx'] == i and digest(f'views/v{i:03}.npz') == plan['view']
    out = dict(idx=i, status=change['status'])
    if change['status'] != 'probe':
        return out
    src = plan['steps']
    align, close, _ = change['steps']
    assert [p[0] for p in src[7:10]] == ['align','close','lift']
    assert close[2] == src[8][2] and align[2] < src[7][2]
    # Keep the measured visual section offset fixed in tool coordinates.
    ref = fk(src[8][1])
    updated = fk(close[1])
    offset = ref[:3,:3].T @ (updated[:3,3]-ref[:3,3])
    assert np.linalg.norm(offset) < .005
    patch = [align,close]
    errors, rotations = [], []
    prev = np.array(close[1])
    for j in range(9,len(src)):
        phase, old, g, duration, _ = src[j]
        original = fk(old)
        ratio = (1.,.5,0.)[j-25] if j>=25 else 1.
        goal = original[:3,3]+ratio*(original[:3,:3]@offset)
        q, e, a = solve(goal, original[:3,:3], old, .001, 80)
        errors.append(e)
        rotations.append(a)
        if e > .0001 or a > .004 or not np.isfinite(q).all() or (q < lo).any() or (q > hi).any():
            return dict(out,status='ik_reject',knot=j,error_mm=float(e*1000),rad=float(a))
        duration = max(duration,float(.95*np.max(abs(q-prev))))
        patch.append([phase,q.round(10).tolist(),g,duration,float(e)])
        prev = q
    assert len(patch)==21
    assert all(0<=s[2]<=.1 and s[3]>0 and np.all((lo<=s[1]) & (hi>=s[1])) for s in patch)
    wrist = [np.degrees(np.arccos(np.clip(-fk(s[1])[2,0],-1,1))) for s in patch if s[0] in ('place','release')]
    if max(wrist)>5:
        return dict(out,status='wrist_reject')
    return dict(out,local_mm=(offset*1000).round(4).tolist(),max_ik_mm=round(float(max(errors)*1000),6),
                max_ik_deg=round(float(np.degrees(max(rotations))),6),wrist_deg=round(float(max(wrist)),5),patch=patch)



"""29 offline IK probe on insert05. Run from nero3020; never launches physics.
Only prior visual estimates, profile envelope, and the existing plan are inputs.
The variant is for development: test the two directions of the same long bottle.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from skill_path96 import fk, solve, lo, hi, BASE_X, DY


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lower(row, cap):
    i = row['idx']
    assert sha(f'views/v{i:03}.npz') == row['view']
    fit, src = row['fit'], row['steps']
    assert src[21][0] == 'turn' and src[22][0] == 'insert'
    with np.load(f"profiles/m{row['sku']:02}.npz") as p:
        height = np.ptp(p['bounds'],axis=0)[2]
        radius = np.max(np.ptp(p['bounds'],axis=0)[:2])*.5
    ref = fk(src[8][1])
    v = ref[:3,:3].T @ fit['axis']
    offset = [BASE_X,-DY,-.18]
    c = ref[:3,:3].T @ (fit['center']-(ref[:3,3]+offset))
    def envelope(T):
        axis = T[2,:3]@v
        return (T[2,3]+offset[2]+T[2,:3]@c+height*.5*abs(axis)
                +radius*np.sqrt(max(0.,1-axis**2)))
    patch, drops, errors = [], [], []
    prev = np.array(src[18][1])
    for k in range(19,24):
        label,old,g,dur,_ = src[k]
        T = fk(old)
        dz = max(envelope(T)-cap,0.) if k!=23 else 0.
        if dz > .075:
            return dict(idx=i,status='drop_limit',knot=k)
        if dz > 0:
            q,e,a = solve(T[:3,3]-[0.,0.,dz],T[:3,:3],old,.001,95)
        else:
            q,e,a = np.array(old),0.,0.
        if e>.0001 or a>.004 or not np.isfinite(q).all() or (q<lo).any() or (q>hi).any():
            return dict(idx=i,status='ik_reject',knot=k,mm=float(e*1e3),deg=float(np.degrees(a)))
        # Keep the last knot fixed. Do not increase the original segment peak joint speed.
        ratio = max(abs(q-prev))/max(abs(np.array(old)-src[k-1][1]))
        dur = float(dur*max(1.,ratio))
        drops.append(round(float(dz*1e3),4))
        errors.append([float(e*1000),float(np.degrees(a))])
        patch.append([label,q.tolist(),g,dur,float(e)])
        prev = q
    return dict(idx=i,status='probe',cap_mm=cap*1e3,drops_mm=drops,
                errors=np.max(errors,axis=0).round(6).tolist(),patch=patch)


