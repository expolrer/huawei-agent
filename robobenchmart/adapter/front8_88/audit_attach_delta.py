"""Read-only first lift command analysis. FK estimates are not collision tests."""
from pathlib import Path
import json
import sys
import numpy as np

root=Path.cwd()
sys.path.insert(0,str(root/'code.b4FNQRad'))
from lift_path import kinematics


def read(path):
    return json.loads(path.read_bytes())


def inspect(d,job,fk):
    assert read(d/'station.json')['job']==job
    result=read(d/'result.json')
    assert int(d.name)==job['id']
    if not result['passed']:
        assert result['id']==job['id']
    trace=[json.loads(s) for s in (d/'trace.jsonl').read_text().splitlines()]
    first=next((s for s in trace if s['attached']),None)
    if first is None:
        return None
    n=86+8+first['step']
    assert first['held']==6 and trace[first['step']]==first
    with np.load(d/'movie.npz') as movie,np.load(d/'post_step.npz') as post:
        cmd=movie['action']
        missing=len(cmd)-len(post['after'])
        if missing:
            assert missing==1 and not result['passed'] and result['reason'].startswith('unexpected physical contact')
        assert len(post['after'])>=n and movie['held'][n-14:n].all()
        np.testing.assert_allclose(cmd[n-8:n],np.tile(cmd[n-9],(8,1)),rtol=0,atol=1e-6)
        prev=cmd[n-1,:7].astype(float)
        actual=post['after'][n-1,:7].astype(float)
        proposed=np.asarray(first['limited'])
        if len(cmd)>n:
            np.testing.assert_allclose(cmd[n,:7],proposed,atol=1e-6,rtol=0)
        else:
            assert not result['passed']
    p=fk(actual)[0]
    delta=proposed-prev
    offsets=np.stack([fk(q)[0]-p for q in (prev,proposed,actual+delta)])*1000
    assert np.isfinite(offsets).all()
    return dict(id=job['id'],sku=job['sku'],passed=result['passed'],sent=len(cmd)>n,
                step=first['step'],missing_final=missing,lag_mm=offsets[0],first_mm=offsets[1],rebased_mm=offsets[2])


def main():
    fk,_=kinematics(root)
    base=root/'front400_v2/dev_controls/matched_base03'
    plan=read(base/'protocol.json')
    for c in plan['conditions']:
        rows=[]
        for j in plan['rows']:
            d=base/c/'lift8'/format(j['id'],'03d')
            if not (d/'result.json').exists() or not (d/'trace.jsonl').exists():
                continue
            r=inspect(d,j,fk)
            if r:
                rows.append(r)
                if not r['passed'] or r['sku']=='DuffBeerCan':
                    print(c,j['id'],j['sku'],'sent',r['sent'],'missing',r['missing_final'],
                          r['first_mm'].round(4),r['rebased_mm'].round(4))
        if rows:
            for key in ('first_mm','rebased_mm'):
                z=np.array([r[key][2] for r in rows])
                print(c,key,len(z),'nonpositive',sum(z<=0),'min/median/max',np.percentile(z,[0,50,100]))


if __name__=='__main__':
    main()
