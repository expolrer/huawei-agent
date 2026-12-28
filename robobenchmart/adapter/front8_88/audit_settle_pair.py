"""Development-only paired audit of measured handoff motion."""
from pathlib import Path
import hashlib
import json
import numpy as np
from audit_post_station import checked, reference


def audit(root):
    base = root/'front400_v2'
    old, new = base/'dev_post01', base/'dev_settle01'
    prior = checked(old/'validation.json','c40f2032dad428a372822d98446e919ed85b25b94fbf46d3b798b9d52b92248e')
    config = checked(new/'protocol.json','41fcea5dceb03fb9363be6355a44941dabd1636baa0c3eb8ce76dcdeb2f2c9d6')
    ids = sorted(map(int,config['windows']))
    assert ids == sorted(map(int,prior['post'])) and len(ids)==40
    assert prior['checkpoint_sha256']==config['checkpoint'] and config['split']=='val'
    source = root/'episode-000-agl3qvy9/ep_000.npz'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    with np.load(source) as z:
        ref=z['state'][264:266,:7].astype(float)
    limit=abs(np.diff(ref,axis=0)).max()
    for i in ids:
        a,b=[p/'lift8'/f'{i:03}' for p in (old,new)]
        if not (b/'post_metrics.json').exists():
            continue
        row,*_=reference(root,i,new)
        for k,digest in prior['post'][str(i)].items():
            assert hashlib.sha256((a/k).read_bytes()).hexdigest()==digest
        result=json.loads((b/'result.json').read_bytes())
        if not result['passed']:
            yield dict(id=i,sku=row['sku'],passed=False,reason=result.get('reason'))
            continue
        with np.load(a/'post_step.npz') as u,np.load(b/'post_step.npz') as v:
            x,y=u['after'],v['after']
            np.testing.assert_array_equal(u['before'],v['before'])
            np.testing.assert_array_equal(x,y[:len(x)])
        n=len(x)
        with np.load(a/'movie.npz') as u,np.load(b/'movie.npz') as v:
            for k in ('state','action','held','clearance'):
                assert len(u[k])==n and len(v[k])==len(y)
                np.testing.assert_array_equal(u[k],v[k][:n])
            clearance=v['clearance'][n-6:]
            assert v['held'][n-6:].all() and clearance.min()>=.017
            assert (v['action'][n:,7]<0).all()
        q=y[:,:7].astype(float)
        error=np.rad2deg(abs(q-ref[1])).max(axis=1)
        motion=abs(np.diff(q,axis=0)).max(axis=1)
        assert error[-2:].max()<=.5 and motion[-2:].max()<=limit
        yield dict(id=i,sku=row['sku'],passed=True,extra_ms=50*(len(y)-n),
                   min_clear_mm=float(clearance.min()*1000),error_deg=error[[n-1,-1]].tolist(),
                   speed_deg_s=np.rad2deg(20*motion[[n-2,-1]]).tolist())


if __name__=='__main__':
    for item in audit(Path.cwd()):
        print(json.dumps(item,allow_nan=False))
