"""Offline comparison only: keep the exact-station motion gate separate."""
import json
import sys
from pathlib import Path

import numpy as np

job=Path('coffeePlanner29.7DzhKdF6').resolve()
sys.path.insert(0,str(job))
import can_visual_closure as visual
from audit_multi_pose import sources
from audit_shape_falls import inspect_trial
from coffee_reference import reference


def estimate(folder,t,model):
    frame=np.asarray(t['shelf_from_world'])
    nominal=np.asarray(t['nominal_box_shelf_m'])
    search=np.asarray(t['search_box_shelf_m'])
    before=visual.read_views(folder/'upright.npz',frame)
    views={k:visual.read_views(folder/(k+'.npz'),frame) for k in visual.FRAMES}
    shelf=visual.load_mesh(folder.parent/'scene/shelf_metal_lateral_gap2.glb')
    region=search.copy()
    region[:,0]+=np.array([-1,1])*model.z[-1]
    for packets in views.values():
        visual.exclude_shelf(packets,shelf,region)
    fit,_=visual.track(before,views,nominal,search,model,frontal=True)
    half=model.z[-1]/2
    axial=half-min(.026,max(0.,half-.038))
    axis=np.asarray(fit['upright'])
    return axis,np.asarray(fit['origin_m'])+axial*axis


def compare(i):
    old,t=reference(job.parent/'canPoses29.mjScBIzb',i)
    new=job/f'fixture_{i}/vision/BlackCoffeeCan_tip'
    def packet(d):
        rows=json.loads((d.parent/'full_shelf_visual_readback.json').read_bytes())['trials']
        item,=[r for r in rows if r['case']=='BlackCoffeeCan']
        return item
    a,b=packet(old),packet(new)
    assert all(a[k]==b[k] for k in ('case','slot','shelf_from_world','nominal_box_shelf_m',
                                    'search_box_shelf_m','imposed_disturbance','fixture_audit_only'))
    assert all(a['station'][k]==b['station'][k] for k in a['station'] if k!='max_readback_errors')
    assert inspect_trial(b,new.parent)=='clear' and b['active_view']['arm_commands']==0
    model=visual.Meridian.from_rings(visual.load_mesh(visual.package_asset(
        job.parents[2]/'shelf_recovery_assets_v01',t['case'])))
    u,x=estimate(old,t,model)
    v,y=estimate(new,t,model)
    changed=total=0
    for name in ('upright',*visual.FRAMES):
        with np.load(old/(name+'.npz')) as p,np.load(new/(name+'.npz')) as q:
            for k in p.files:
                if k.endswith('_depth_m'):
                    changed+=int(np.count_nonzero(p[k]!=q[k]))
                    total+=p[k].size
                elif k.endswith('_intrinsic_cv'):
                    np.testing.assert_array_equal(p[k],q[k])
    return dict(index=i,exact_station=a['station']==b['station'],depth_changes=changed,pixels=total,
                point_delta_mm=float(np.linalg.norm(x-y)*1000),
                axis_delta_deg=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u,v)),u@v))),
                motion_authorized=False)


if __name__=='__main__':
    sources(job,'b519e525b9d504defcf81ed71fcf1db50a632c78f0c0438c95876e506dd56e9f')
    for index in range(5):
        if (job/f'fixture_{index}/vision/full_shelf_visual_readback.json').exists():
            print(json.dumps(compare(index),allow_nan=False),flush=True)
