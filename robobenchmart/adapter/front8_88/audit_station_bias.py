"""Read-only reconstruction at frame 86; zero-bias estimates are not rollouts."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def read(path):
    return json.loads(path.read_bytes())

def diagnose(root):
    data=read(root/'aligned_stations.json')
    poses=data['poses']
    assert len(poses)==36 and hashlib.sha256(json.dumps(poses,sort_keys=True).encode()).hexdigest()=='ffb1bf27f5d92c915a87c62d4b2c0f1b94b75dce15d7b0bba4a87f6425df1f4f'
    bias=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    rows=[]
    development={}
    for f in (root/'front400_v2/dev_retrained01/c16').glob('*/station.json'):
        job=read(f)['job']
        assert job['split']=='val'
        development.setdefault((int(job['level']),int(job['column'])),[]).append(f)
    assert sum(map(len,development.values()))==40
    for i,p in enumerate(poses):
        d=root/'liftD'/f'{i:02}'
        station=read(d/'station.json')
        assert station['job']['id']==i and station['lock']['trace_sha256']==p['profile']['trace_sha256']
        np.testing.assert_allclose(station['errors'],bias,atol=1e-12,rtol=0)
        profile=p['profile']
        rot=Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1)).as_matrix()
        arm=rot.T@(np.array(p['target_world_m'])-profile['base_world_xyz'])
        baseline=np.array(p['measured_reference_in_mount_m'])-[0,0,.060]
        def predict(err,offset):
            xy=rot.T@np.r_[err[:2],0.]
            # Shelf Y points forward; shelf X points to robot right.
            shift=np.r_[offset[1],-offset[0],0.]
            turn=Rotation.from_rotvec([0,0,-err[2]]).as_matrix()
            yaw=(turn-np.eye(3))@(arm-xy+shift)
            return baseline-xy+shift+yaw-[0,0,err[3]],-xy,yaw
        expected,trans,yaw=predict(bias,[0,0])
        row=dict(id=i,case=p['case'],translation_mm=trans*1000,yaw_mm=yaw*1000,lift_mm=-1000*bias[3],predicted_mm=expected*1000)
        if (d/'start.json').exists():
            start=read(d/'start.json')
            assert start['start']==86 and start['actor']==station['job']['actor']
            measured=np.linalg.inv(start['mount'])[:3,3]
            row.update(residual_mm=(measured-expected)*1000,delta_mm=(measured-baseline)*1000)
        row['dev']=[]
        for f in sorted(development.get((p['level'],p['column']),[])):
            station=read(f)
            job=station['job']
            rng=np.random.default_rng(job['seed'])
            offset=rng.uniform(-1,1,2)*[.006,.002]
            noise=rng.uniform(-1,1,4)*[.001,.001,np.deg2rad(.05),.001]
            np.testing.assert_allclose(station['errors'],bias+noise,atol=1e-12,rtol=0)
            start=read(f.parent/'start.json')
            assert start['start']==86 and start['actor']==job['actor']
            measured=np.linalg.inv(start['mount'])[:3,3]
            predicted=predict(bias+noise,offset)[0]
            unbiased=predict(noise,offset)[0]
            row['dev'].append(dict(id=job['id'],residual_mm=(measured-predicted)*1000,
                nominal_mm=np.linalg.norm(unbiased-baseline)*1000,reference_mm=np.linalg.norm(unbiased-expected)*1000))
        rows.append(row)
    return rows

if __name__=='__main__':
    rows=diagnose(Path('.'))
    print({k:v for k,v in rows[0].items() if k!='dev'})
    dev=[z for r in rows for z in r['dev']]
    assert len(set(z['id'] for z in dev))==40
    for key in ('residual_mm','nominal_mm','reference_mm'):
        vals=[np.linalg.norm(z[key]) for z in dev]
        print('dev',key,min(vals),max(vals))
    print('missing',[r['id'] for r in rows if 'delta_mm' not in r])
    for key in ('delta_mm','residual_mm'):
        a=np.array([r[key] for r in rows if key in r])
        print(key,a.min(0),a.max(0),np.linalg.norm(a,axis=1).min(),np.linalg.norm(a,axis=1).max())
