"""Read-only station audit; separate commanded perturbations from measured drift."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(root):
    data=root/'front400_v2'
    assert digest(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert digest(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    manifest=json.loads((data/'gate.json').read_bytes())['manifest']
    def verified(path):
        assert digest(path)==manifest[str(path.relative_to(data))],path
        return json.loads(path.read_bytes())
    poses=json.loads((root/'aligned_stations.json').read_bytes())['poses']
    assert hashlib.sha256(json.dumps(poses,sort_keys=True).encode()).hexdigest()=='ffb1bf27f5d92c915a87c62d4b2c0f1b94b75dce15d7b0bba4a87f6425df1f4f'
    ref=np.array(json.loads((root/'liftD/00/start.json').read_bytes())['mount'])
    source=root/'episode-000-agl3qvy9/ep_000.npz'
    assert digest(source)=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    with np.load(source) as z:
        q0,q1=z['state'][[86,265],:7]
    rows=list(csv.DictReader((data/'planned.csv').open()))
    assert len(rows)==len({r['seed'] for r in rows})==400
    base=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    groups={}
    for i,row in enumerate(rows):
        folder=data/'accepted'/f'{i:03}'
        station=json.loads((folder/'station.json').read_bytes())
        lock=station['lock']
        r=verified(folder/'result.json')
        p=poses[(int(row['level'])-2)*12+int(row['column'])-1]
        assert r['case']==p['case'] and r['passed'] and (r['start'],r['end'])==(86,265)
        assert lock['trace_sha256']==p['profile']['trace_sha256']
        for x in (r,station['job']):
            assert (x['id'],x['actor'],x['seed'],x['sku'])==(i,row['actor'],int(row['seed']),row['sku'])
        rng=np.random.default_rng(int(row['seed']))
        offset=rng.uniform(-1,1,2)*[.006,.002]
        err=base+rng.uniform(-1,1,4)*[.001,.001,np.deg2rad(.05),.001]
        np.testing.assert_allclose(err,station['errors'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(offset,r['offset_m'],atol=1e-12,rtol=0)
        relative=np.linalg.inv(r['mount'])[:3,3]-np.linalg.inv(ref)[:3,3]
        np.testing.assert_allclose(relative,r['relative_delta'],atol=1e-9,rtol=0)
        assert r['sha256']==manifest[str((folder/'ep.npz').relative_to(data))]
        with np.load(folder/'ep.npz') as ep:
            np.testing.assert_allclose(ep['state'][0,:7],r['start_q'],atol=1e-5,rtol=0)
            np.testing.assert_allclose(ep['handoff_state'].reshape(-1)[:7],r['end_q'],atol=1e-5,rtol=0)
        replay=data/'replay'/folder.name/'result.json'
        if replay.exists():
            t=verified(replay)
            assert t['exact'] and t['passed'] and t['source_sha256']==r['sha256']
            for k in ('id','seed','actor','mount','start_q','end_q','foot'):
                assert t[k]==r[k],(i,k)
        groups.setdefault(row['sku'],[]).append([*offset*1000,err[0]*1000,err[1]*1000,
            np.degrees(err[2]),err[3]*1000,*relative*1000,np.degrees(abs(q0-r['start_q']).max()),
            np.degrees(abs(q1-r['end_q']).max()),r['max_base_drift_m']*1000,r['max_lift_drift_m']*1000,
            int(replay.exists())])
    assert len(groups)==8 and all(len(g)==50 and sum(x[-1] for x in g)==5 for g in groups.values())
    return groups

if __name__=='__main__':
    groups=audit(Path.cwd())
    for sku,g in groups.items():
        print(sku,np.round(np.abs(g).max(0)[6:13],6))
    a=np.vstack(list(groups.values()))
    print('offset_xy_mm, base_xy_mm, yaw_deg, lift_mm, bottom_in_mount_xyz_mm, start_end_deg, base_lift_drift_mm')
    print(np.round([a.min(0)[:-1],a.max(0)[:-1]],6))
