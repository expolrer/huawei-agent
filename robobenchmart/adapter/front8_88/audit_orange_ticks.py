"""Offline contact chronology. Keep the guard-triggering step even without a post-state."""
import hashlib
import json
from pathlib import Path
import numpy as np


def timeline(ticks,hz,actions,completed,front,rear):
    ratio=hz//20
    n=len(actions)
    if hz%20 or ratio<1 or len(ticks)!=n*ratio or completed not in (n,n-1) or n<=86:
        raise ValueError('incomplete clock or unexpected termination')
    poses=np.asarray([t['poses'] for t in ticks])
    if poses.shape!=(n*ratio,5,4,4) or not np.isfinite(poses).all():
        raise ValueError('invalid substep transforms')
    origin=poses[86*ratio-1,:2,:3,3]
    first={}
    for i,t in enumerate(ticks):
        if t['frame']!=i//ratio:
            raise ValueError('substep frame mismatch')
        for x,y,impulse in t['pairs']:
            if not np.isfinite(impulse) or impulse<0:
                raise ValueError('invalid impulse')
            if y==front:
                x,y=y,x
            if x!=front or impulse<=5e-4:
                continue
            if y==rear:
                kind='rear'
            elif y.endswith('finger_link'):
                kind='finger'
            elif y.endswith('gripper_link'):
                kind='palm'
            else:
                continue
            if kind not in first:
                delta=poses[max(0,i-1),:2,:3,3]-origin
                first[kind]=dict(tick=i,policy_step=i//ratio-86,substep=i%ratio,
                                 body=y,impulse_Ns=impulse,jaw=float(actions[i//ratio,7]),
                                 before_mm=(delta*1000).tolist())
    if completed<n and first.get('rear',{}).get('policy_step')!=n-1-86:
        raise ValueError('missing terminal front/rear collision')
    return first


def audit(folder):
    job=json.loads((folder/'station.json').read_bytes())['job']
    if job['sku']!='OrangeJuicePET' or job['split']!='transfer_dev' or job['row']!=1:
        raise ValueError('wrong target')
    front='scene-0_'+job['actor']
    if not front.endswith(':0'):
        raise ValueError('wrong row')
    raw=(folder/'substeps.jsonl').read_bytes()
    clock=json.loads((folder/'clock.json').read_bytes())
    if clock['control']!=20:
        raise ValueError('control frequency')
    with np.load(folder/'movie.npz') as m, np.load(folder/'post_step.npz') as z:
        actions=m['action']
        done=len(z['after'])
        if len(m['held'])!=done or len(m['clearance'])!=done:
            raise ValueError('state count mismatch')
    first=timeline(list(map(json.loads,raw.splitlines())),clock['hz'],actions,done,front,front[:-1]+'1')
    result=json.loads((folder/'result.json').read_bytes())
    summary=(folder.parents[2]/'results.json').read_bytes()
    if hashlib.sha256(summary).hexdigest()!='1a402ff9396f701c17cecac81006c0ef73181c2474bdb768c44aaa98e4a9b174':
        raise ValueError('wrong orange control summary')
    record,=[r for r in json.loads(summary)[folder.parents[1].name] if r['id']==job['id']]
    if (folder.name!=format(job['id'],'03') or record['seed']!=job['seed']
            or record['sku']!=job['sku'] or record['handoff']!=result['passed']
            or any(hashlib.sha256((folder/k).read_bytes()).hexdigest()!=v for k,v in record['hashes'].items())
            or result['passed']!=('rear' not in first)
            or ('id' in result or not result['passed']) and result['id']!=job['id']):
        raise ValueError('unexpected orange outcome')
    return dict(id=job['id'],first=first,completed=done,commands=len(actions),
                hz=clock['hz'],sha256=hashlib.sha256(raw).hexdigest())
