"""Offline Sprite audit only: reconstruct torso from logged transforms, never for control."""
import sys, json
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, 'code.pYLPT2lE')
from lift_path import kinematics
from paired_holdout import root, data
from rgbd_segment import Segment
from lateral_rgbd import estimate

fk, _ = kinematics(root)
segment = Segment(data/'rgbd_front01')
for i in range(1,180,36):
    jobs = []
    for regime in ['transfer_nominal','transfer_double']:
        d = data/'fleet36_v01'/regime/'lift8'/f'{i:03}'
        if not (d/'result.json').exists():
            continue
        job = json.loads((d/'station.json').read_bytes())['job']
        assert job['sku']=='SpritePETProxy' and job['id']==i
        jobs.append(job)
        if len(jobs)==2:
            assert jobs[0]==jobs[1]
        start = json.loads((d/'start.json').read_bytes())
        with np.load(d/'initial.npz') as obs:
            fit = estimate(*(obs['head_'+k] for k in ('rgb','depth_raw_mm','intrinsic_cv','cam2world_gl')),segment)
        if fit is None:
            print(i,regime,'no fit')
            continue
        center,ratio,radius = fit
        mount = np.array(start['mount'])
        offset = center - np.array(start['foot'][:2])*1000
        target = mount[:2,:2].T @ (-offset - mount[:2,3]*1000)
        trace = list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
        close = next((r['step'] for r in trace if r['jaw']<0),None)
        k = close if close is not None else trace[-1]['step']
        with np.load(d/'post_step.npz') as p:
            z = p['after']
            assert np.allclose(z[85,:7],start['start_q'],atol=1e-5)
            gap = target - 1000*fk(z[85+k,:7])[0][:2]
            if regime=='transfer_double' and k>=114:
                assert trace[114]['step']==114
                p,r=fk(z[85+114,:7])
                cmd,_=fk(np.asarray(trace[114]['limited']))
                print(i,'step114 delta_mm',((cmd-p)*1000).round(2),
                      'rpy_deg',Rotation.from_matrix(r).as_euler('xyz',degrees=True).round(2),
                      'command_gap_mm',(target-cmd[:2]*1000).round(2))
        print(i,regime[9],close,'fit',round(ratio,2),round(radius,1),'offset',offset.round(2),'gap',gap.round(2),json.loads((d/'result.json').read_bytes())['passed'])
