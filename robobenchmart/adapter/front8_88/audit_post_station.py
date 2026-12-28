"""Read-only station reconstruction for the development post-step run."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def checked(path,digest):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest,path
    return json.loads(raw)


def reference(root,i,out):
    data=root/'front400_v2'
    d=out/'lift8'/f'{i:03}'
    station=json.loads((d/'station.json').read_bytes())
    assert hashlib.sha256((data/'planned.csv').read_bytes()).hexdigest()=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    row=list(csv.DictReader((data/'planned.csv').open()))[i]
    assert row['split']=='val' and station['job']==dict(row,id=i,seed=int(row['seed']),row=1)
    record=checked(root/'aligned_stations.json','f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878')['poses'][
        (int(row['level'])-2)*12+int(row['column'])-1]
    profile=record['profile']
    gap=checked(root/'row_gap3.json','81013ba454b828178908f490c802683499d3ca5c262b33497a2cc243cdf40691')
    tail=f":0:{record['level']-1}:{record['column']-1}:0"
    actor,=[name for name in gap['rows'] if name.endswith(tail)]
    gate=checked(data/'gate.json','61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033')
    name=f'accepted/{i:03}/result.json'
    original=checked(data/name,gate['manifest'][name])
    start=json.loads((d/'start.json').read_bytes())
    assert original['passed'] and original['id']==i and original['seed']==int(row['seed'])
    assert record['case']==original['case']==start['case']
    assert actor==row['actor']==original['actor']==start['actor']
    assert original['sku']==row['sku']==actor.split(':')[0].split('.')[-1]
    assert (d/'station.json').read_bytes()==(data/name).with_name('station.json').read_bytes()
    for key in ('start','end','start_q','foot','mount','links'):
        assert start[key]==original[key],(i,key)
    assert profile['trace_sha256']==station['lock']['trace_sha256']
    rng=np.random.default_rng(int(row['seed']))
    variation=rng.uniform(-1,1,2)*[.006,.002]
    bias=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    jitter=rng.uniform(-1,1,4)*[.001,.001,np.deg2rad(.05),.001]
    err=bias+jitter
    np.testing.assert_allclose(err,station['errors'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(variation,original['offset_m'],rtol=0,atol=1e-12)
    return row,profile,variation,bias,jitter


def handoff_motion(root, d):
    """Compare measured final 20 Hz intervals, not a zero-speed assumption."""
    with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as z:
        ref = z['state'][264:266,:7].astype(float)
    with np.load(d/'post_step.npz') as z:
        arm = z['after'][-2:,:7].astype(float)
    if arm.shape != (2,7) or ref.shape != arm.shape or not np.isfinite([arm,ref]).all():
        raise ValueError('invalid handoff interval')
    delta = np.rad2deg(arm[-1]-ref[-1])
    np.testing.assert_allclose(abs(delta),json.loads((d/'post_metrics.json').read_bytes())[
        'standby_start_end_deg'][2],atol=1e-6,rtol=0)
    velocities = np.rad2deg(np.diff([arm,ref],axis=1)[:,0,:])*20
    return dict(error_deg=delta.tolist(), measured_deg_s=velocities[0].tolist(),
                reference_deg_s=velocities[1].tolist())


def check(root,i):
    out=root/'front400_v2/dev_post01'
    d=out/'lift8'/f'{i:03}'
    row,profile,variation,bias,jitter=reference(root,i,out)
    err=bias+jitter
    line,=[s for s in (out/f'{i:03}.log').read_text().splitlines() if s.startswith('foot correction [')]
    correction=np.fromstring(line.split('[')[1].split(']')[0],sep=' ')
    assert correction.shape==(3,) and abs(correction).max()<.03
    xy=profile['base_world_xyz'][:2]+correction[:2]+err[:2]
    rotation=Rotation.from_rotvec([0,0,err[2]])*Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1))
    lift=profile['lift_m']+correction[2]+err[3]
    with np.load(d/'post_step.npz') as z:
        body=np.vstack([z['before'],z['after'][:,8:]])
    angles=(rotation.inv()*Rotation.from_quat(np.roll(body[:,-4:],-1,axis=1))).magnitude()
    residual=np.array([np.linalg.norm(body[:,-7:-5]-xy,axis=1).max()*1000,
                       np.rad2deg(angles.max()),abs(body[:,2]-lift).max()*1000])
    assert np.isfinite(residual).all()
    return dict(id=i,sku=row['sku'],handoff=handoff_motion(root,d),
                variation_m=variation.tolist(),correction_m=correction.tolist(),
                bias=bias.tolist(),jitter=jitter.tolist(),max_xy_mm_rotation_deg_lift_mm=residual.tolist())


if __name__=='__main__':
    for i in range(400):
        if (Path('front400_v2/dev_post01/lift8')/f'{i:03}'/'post_metrics.json').exists():
            print(json.dumps(check(Path.cwd(),i),allow_nan=False))
