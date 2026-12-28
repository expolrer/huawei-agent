"""Development geometry screen only. Rigid carry assumption, not a grasp test."""
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from nominal_fk_check import check, ids

root=Path(__file__).resolve().parent.parent
scene=root/'mjcf36_t6wxb1sx'

def sweep(i,path):
    folder=root/f'front400_v2/dev_station02/{i:03}'
    case=json.loads((folder/'result.json').read_bytes())
    sku=case['actor'].split(':')[0].split('.')[-1]
    idx=list(np.load(scene/'reference.npz')['sku']).index(sku)
    model=mj.MjModel.from_xml_path(str(scene/'shelf.xml'))
    data=mj.MjData(model)
    assert model.nbody==120 and model.nq==9
    dx,dy=np.random.default_rng(case['seed']).uniform(-1,1,2)*[.006,.002]
    for j in [1,2]:
        model.body(f'{idx:02}_{j}_{sku}').pos[1]+=dy
    target=model.body(f'{idx:02}_0_{sku}')
    slot=np.load(folder/'initial.npz')['slot_in_arm']
    mount=np.array(case['mount'])
    foot=np.load(scene/'reference.npz')['feet'][idx]+[dx,dy,0]
    mount[:3,3]+=foot
    for body,t in [(model.body('torso_lift_link'),mount),(target,mount@slot)]:
        body.pos[:]=t[:3,3]
        body.quat[:]=np.roll(Rotation.from_matrix(t[:3,:3]).as_quat(),1)
    names=[model.geom(g).name for g in range(model.ngeom)]
    carried=np.flatnonzero(model.geom_bodyid==target.id)
    arm=np.array([g for g,n in enumerate(names) if n.startswith('arm_')])
    stock=np.array([g for g,n in enumerate(names) if n.startswith('sku_') and g not in carried])
    decks=np.array([g for g,n in enumerate(names) if n.startswith('deck_')])
    assert len(arm)==11 and len(decks)==5 and len(stock)+len(carried)==model.ngeom-18
    jaw=np.load(root/f'liftD/{idx:02}/movie.npz')['state'][:,7]
    data.qpos[:7]=case['q']
    mj.mj_fwdPosition(model,data)
    for name,pose in case['links'].items():
        body=data.body(name)
        np.testing.assert_allclose(body.xpos-foot,np.array(pose)[:3,3],atol=1e-5)
        np.testing.assert_allclose(body.xmat.reshape(3,3),np.array(pose)[:3,:3],atol=2e-5)
    best={}
    def distance(label,group,other):
        limit=best.get(label,(.15,))[0]
        for g in group:
            delta=data.geom_xpos[other]-data.geom_xpos[g]
            near=np.linalg.norm(delta,axis=1)<model.geom_rbound[g]+model.geom_rbound[other]+max(0,limit)
            for h in other[near]:
                dist=mj.mj_geomDistance(model,data,g,h,max(.001,limit),None)
                if dist<limit:
                    limit=dist
                    best[label]=(dist,t,names[g],names[h])
    for k in range(86*2,265*2+1):
        t=k/2
        u=k//2
        q=(path[u,:7]+path[(k+1)//2,:7])*.5
        finger=(jaw[u]+jaw[(k+1)//2])*.5
        data.qpos[:]=np.r_[q,finger,finger]
        mj.mj_fwdPosition(model,data)
        if t>=208:
            palm=data.body('gripper_link')
            r=palm.xmat.reshape(3,3)
            if t==208:
                offset=(data.geom_xpos[carried]-palm.xpos)@r
                rot=r.T@data.geom_xmat[carried].reshape(-1,3,3)
            data.geom_xpos[carried]=offset@r.T+palm.xpos
            data.geom_xmat[carried]=(r@rot).reshape(-1,9)
            distance('load_stock',carried,stock)
            distance('load_deck' if t>=221 else 'lifting',carried,decks)
        distance('arm_stock',arm,stock)
        distance('arm_deck',arm,decks)
    print(sku,{k:[round(v[0]*1000,3),*v[1:]] for k,v in best.items()},flush=True)
    return dict(id=i,seed=case['seed'],sku=sku,minima_m_frame_pair=best)

if __name__=='__main__':
    path=check(root)
    results=[sweep(i,path) for i in ids]
    with Path(__file__).with_name('sweep_report.json').open('x') as f:
        json.dump(dict(scope='offline validation only; rigid carry, proxy jaws and static neighbors',
                       scene=scene.name,results=results),f,allow_nan=False,indent=2)
