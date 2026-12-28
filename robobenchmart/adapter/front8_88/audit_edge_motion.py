"""Decompose the inward support change about the target bounding-box center."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_bytes())


def measure(folder):
    trace=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
    n=94+next(r['step'] for r in trace if r['attached'])
    p=np.load(folder/'poses.npy')
    with np.load(folder/'movie.npz') as m,np.load(folder/'geometry.npz') as g:
        assert len(p)==len(m['action'])+1 and m['held'][n-14:n].all()
        axis=g['shelf'][:3,1]
        points=(g['front']-p[0,1,:3,3])@p[0,1,:3,:3]
        rear=(g['rear']-p[0,2,:3,3])@p[0,2,:3,:3]
        assert p.shape[1:]==(3,4,4) and np.isfinite(p).all()
        assert abs(np.linalg.norm(axis)-1)<1e-6
        gap=m['clearance']
    center=(points.min(0)+points.max(0))/2
    def origin(t):
        return t[:3,:3]@center+t[:3,3]
    def support(t):
        return (points@(t[:3,:3].T@axis)).max()+t[:3,3]@axis
    initial=p[n,1]
    rel=np.linalg.solve(p[n,0],initial)
    def near_edge(t):
        return (rear@(t[:3,:3].T@axis)).min()+t[:3,3]@axis
    initial_gap=near_edge(p[n,2])-support(initial)
    for k,(hand,actual,back) in enumerate(p[n+1:n+13],1):
        rigid=hand@rel
        carry=support(rigid)-support(initial)
        offset=origin(actual)-origin(rigid)
        slide=offset@axis
        angle=Rotation.from_matrix(rigid[:3,:3].T@actual[:3,:3]).magnitude()
        total=support(actual)-support(initial)
        rotation=total-carry-slide
        # A negative projection alone is not proof of physical contact.
        projected=near_edge(back)-support(actual)
        rear_shift=near_edge(back)-near_edge(p[n,2])
        np.testing.assert_allclose(projected,initial_gap+rear_shift-total,atol=1e-10,rtol=0)
        if n+k<=len(gap):
            np.testing.assert_allclose(total,gap[n-1]-gap[n+k-1],atol=3e-6,rtol=0)
        yield dict(step=k,rigid_mm=1000*carry,translation_mm=1000*slide,
                   rotation_mm=1000*rotation,inward_mm=1000*total,
                   relative_deg=np.rad2deg(angle),center_slip_mm=1000*np.linalg.norm(offset),
                   rear_shift_mm=1000*rear_shift,initial_gap_mm=1000*initial_gap,
                   projected_gap_mm=1000*projected,feedback=n+k<=len(gap))


def pairs(root):
    for names in [('carry_measured01','carry_wide11','carry_lower01'),('carry_coverage01','carry_lowcoverage01')]:
        plans=[read(root/name/'protocol.json') for name in names]
        a=plans[0]
        assert all(x['development_only'] and x['measured'] and x['diagonal'] for x in plans)
        assert all(a[k]==b[k] for b in plans[1:] for k in ('run_ids','conditions','rows'))
        assert all(x['wide']==11 for x in plans[-2:])
        assert plans[-1]['lower_m']==.008 and not any(x.get('lower_m') for x in plans[:-1])
        for i in a['run_ids']:
            j=a['rows'][i]
            if j['sku'] not in ('MilkCoffeeCan','CherrySodaCan'):
                continue
            assert j['seed']==2026140000+i
            for scale,c in enumerate(a['conditions'],1):
                dirs=[root/name/c/'lift8'/format(i,'03') for name in names]
                for other in dirs[1:]:
                    for key in ('station.json','alignment.json','start.json'):
                        assert (dirs[0]/key).read_bytes()==(other/key).read_bytes()
                    for file in ('movie.npz','post_step.npz'):
                        with np.load(dirs[0]/file) as x,np.load(other/file) as y:
                            for key in (('action','state','held','clearance') if file=='movie.npz' else ('after',)):
                                np.testing.assert_array_equal(x[key][:182],y[key][:182])
                for name,d in zip(names,dirs):
                    assert read(d/'station.json')['job']==j
                    result=read(d/'result.json')
                    for row in measure(d):
                        yield dict(id=i,seed=j['seed'],sku=j['sku'],scale=scale,run=name,
                                   handoff=result['passed'],**row)


if __name__=='__main__' and __debug__:
    rows=list(pairs(Path('front400_v2/dev_controls')))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
