"""20 Hz pose-based hull gaps. Diagnostics only; physics contact guards decide acceptance."""
import csv
import hashlib
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(root):
    scene=root/'mjcf36_t6wxb1sx'
    assert sha(scene/'shelf.xml')=='8e498ce3754b5234ca8c38304b1f0ea7f801d172872164e618895ab477fd01a9'
    assert sha(scene/'reference.npz')=='12ce720753cb9c162b3185c7412eebbd5865aafbf602207875f90eb9aceeefdd'
    model=mj.MjModel.from_xml_path(str(scene/'shelf.xml'))
    return model,list(np.load(scene/'reference.npz')['sku'])

def gaps(model,index,sku,poses):
    assert poses.shape==(267,4,4,4) and np.isfinite(poses).all()
    r=poses[:,:,:3,:3]
    np.testing.assert_allclose(np.linalg.det(r),1.,atol=2e-6,rtol=0)
    assert abs(r.swapaxes(-1,-2)@r-np.eye(3)).max()<2e-6
    data=mj.MjData(model)
    groups=[]
    for j in range(3):
        body=model.body(f'{index:02}_{j}_{sku}')
        ids=np.flatnonzero(model.geom_bodyid==body.id)
        assert len(ids)>0 and all(model.geom(g).name.startswith(f'sku_{index:02}_{j}_') for g in ids)
        groups.append(ids)
    geoms=np.concatenate(groups)
    lane=np.repeat([1,2,3],list(map(len,groups)))
    local=Rotation.from_quat(np.roll(model.geom_quat[geoms],-1,axis=1)).as_matrix()
    result=[]
    for pose in poses:
        rot=pose[lane,:3,:3]
        data.geom_xpos[geoms]=pose[lane,:3,3]+(rot@model.geom_pos[geoms,:,None]).squeeze(-1)
        data.geom_xmat[geoms]=(rot@local).reshape(-1,9)
        result.append([min(mj.mj_geomDistance(model,data,a,b,1.,None)
                           for a in first for b in second) for first,second in zip(groups,groups[1:])])
    return np.asarray(result)*1000

def audit(root):
    model,skus=load(root)
    d=root/'front400_v2'
    assert sha(d/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert sha(d/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    manifest=json.loads((d/'gate.json').read_bytes())['manifest']
    rows=list(csv.DictReader((d/'planned.csv').open()))
    for i in range(40,400,50):
        f=d/f'dev_slip01/{i:03}'
        ref=d/'accepted'/f.name
        rec=json.loads((f/'result.json').read_bytes())
        row=rows[i]
        assert row['split']=='val' and rec['id']==i and rec['actor']==row['actor']
        assert rec['seed']==int(row['seed']) and rec['exact'] and rec['passed']
        assert rec['source_sha256']==sha(ref/'ep.npz')==manifest[f'accepted/{i:03}/ep.npz']
        assert sha(f/'station.json')==sha(ref/'station.json')
        p=np.load(f/'poses.npy')
        gap=gaps(model,skus.index(row['sku']),row['sku'],p)
        relative=np.linalg.solve(p[209:,0],p[209:,1])
        rigid=p.copy()
        rigid[209:,1]=p[209:,0]@relative[0]
        frozen=gaps(model,skus.index(row['sku']),row['sku'],rigid)
        np.testing.assert_allclose(frozen[:210],gap[:210],rtol=0,atol=1e-5)
        np.testing.assert_array_equal(frozen[:,1],gap[:,1])
        excess=frozen[:,0]-gap[:,0]
        slip=np.linalg.norm(relative[:,:3,3]-relative[0,:3,3],axis=1)*1000
        rear=np.linalg.norm(p[:,2:,:3,3]-p[0,2:,:3,3],axis=2)*1000
        metrics=dict(id=i,sku=row['sku'],pose_sha=sha(f/'poses.npy'),slip_mm=slip.max(),
                     rear_mm=rear.max(0).tolist(),rear_pair_mm=gap[:,1].min(),initial_mm=gap[0,0])
        for phase,a,b in [('prepare',0,87),('approach',87,196),('close',196,210),('lift',210,222),('withdraw',222,267)]:
            t=a+int(gap[a:b,0].argmin())
            metrics[phase]=dict(frame=t,gap_mm=gap[t,0],rigid_min_mm=frozen[a:b,0].min(),
                                worst_overestimate_mm=max(0.,excess[a:b].max()))
        yield metrics

if __name__=='__main__':
    print(json.dumps(list(audit(Path.cwd())),allow_nan=False))
