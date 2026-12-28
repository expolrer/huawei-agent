"""Read-only development diagnostics, one row per complete offset pair."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation


def checked(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return json.loads(path.read_bytes())


def table(root):
    base=root/'front400_v2/dev_controls/matched_base03'
    plan=checked(base/'protocol.json','821cef2b4703617b447e48d77f51780da10637f5f7c5083ec44e8fedcfd18870')
    poses=checked(root/'aligned_stations.json','f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878')['poses']
    src=root/'episode-000-agl3qvy9/ep_000.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    with np.load(src) as z:
        cmd=z['action'][:86]
        start=z['state'][86,:7]
    assert plan['conditions']==['transfer_nominal','transfer_double']
    for i,j in enumerate(plan['rows']):
        assert j['id']==i and j['seed']==2026150000+i
        dirs=[base/c/'lift8'/f'{i:03}' for c in plan['conditions']]
        if not all((d/'result.json').exists() for d in dirs):
            continue
        pose=poses[(j['level']-2)*12+j['column']-1]
        profile=pose['profile']
        row=dict(id=i,seed=j['seed'],sku=j['sku'],level=j['level'],column=j['column'])
        body,arm,refs=[],[],[]
        for scale,d in enumerate(dirs,1):
            st=json.loads((d/'station.json').read_bytes())
            assert st['job']==j and st['lock']['trace_sha256']==profile['trace_sha256']
            refs.append(st['lock']['lift_reference_m'])
            rng=np.random.default_rng(j['seed'])
            delta=rng.uniform(-1,1,2)*[.006,.002]*scale
            np.testing.assert_array_equal(delta,json.loads((d/'alignment.json').read_bytes())['variation_m'])
            with np.load(d/'movie.npz') as m,np.load(d/'post_step.npz') as z:
                np.testing.assert_array_equal(m['action'][:86],cmd)
                body.append(np.vstack([z['before'],z['after'][:86,8:]]).astype(float))
                arm.append(np.vstack([m['state'][0,:7],z['after'][:86,:7]]).astype(float))
            assert arm[-1].shape==(87,7) and np.isfinite(arm[-1]).all() and np.isfinite(body[-1]).all()
            row[f'idle{scale}_vs_station_deg']=np.rad2deg(abs(arm[-1][0]-profile['measured_arm_rad']).max())
            row[f'start{scale}_vs_demo_deg']=np.rad2deg(abs(arm[-1][-1]-start).max())
        diff=abs(arm[1]-arm[0])
        t,k=np.unravel_index(diff[1:].argmax(),diff[1:].shape)
        rot=[Rotation.from_quat(np.roll(b[:,-4:],-1,axis=1)) for b in body]
        yield dict(row,lift_ref_double_minus_nom_um=(refs[1]-refs[0])*1e6,
                   lift_idle_double_minus_nom_um=(body[1][0,2]-body[0][0,2])*1e6,
                   base_peak_um=np.linalg.norm(body[1][:,-7:-4]-body[0][:,-7:-4],axis=1).max()*1e6,
                   base_rotation_peak_deg=np.rad2deg((rot[0].inv()*rot[1]).magnitude().max()),
                   idle_rad=diff[0].max(),peak_step=t+1,peak_joint=k+1,peak_rad=diff[t+1,k],
                   start_rad=diff[-1].max(),arm_pair_ok=bool(diff[1:].max()<=1e-5))


if __name__=='__main__':
    rows=list(table(Path.cwd()))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
