"""Offline bilateral pad and collision screening; never issue commands."""
from pathlib import Path
import sys
import json
import numpy as np

here=Path(__file__).resolve().parent
parent=here.parent
src=parent/'berrySlowSweep29.Y8eCupEZ'
sys.path.insert(1,str(src))
from audit_multi_pose import checked,sources
from audit_shape_falls import inspect_trial
from audit_can_arm import evaluate_arm
from can_visual_closure import (Meridian,load_mesh,package_asset,FRAMES,read_views,
        exclude_shelf,track,closure_screen,hand_mesh,reach)
from payload_geometry import visual_matrix
from recovery import Rejected


def main():
    sources(src,'94ca44d9ab00687a1649494901a402122dffccc0c4002b3690323b0b10890844')
    for run,n,digest in [
            ('tonicLift29.9ntWIBPJ',55,'d2601e56bb8f728204bb264ea7907fc9e2ec8807fdf872ef67356e35e22e29b7'),
            ('tonicPreload29.zHZeQ4lW',62,'9d85d2a9ac0da88df4ecbeba900fd3b4cc8956df00a4417c8332b852c0d67adc')]:
        path=parent/run/'vision/TonicWaterCan_tip/pad_audit.npz'
        checked(path,digest)
        with np.load(path) as data:
            poses=data['poses'][-n-1:]
            for j in (1,2):
                axis=np.linalg.solve(poses[:,j],poses[:,0])
                u,p=axis[:,:3,2],axis[:,:3,3]
                distance=(p-u*np.sum(p*u,axis=1)[:,None])[:,2]
                assert .0028<distance[-1]-distance[0]<.0033
    vision=parent/'multiPose29.Y0Kjbs1o/fixture_0/vision'
    folder=vision/'TonicWaterCan_tip'
    assets=parent.parents[1]/'shelf_recovery_assets_v01'
    t=json.loads(checked(folder/'visual_trial.json','04e7ae784e3b1210f13e4bce7b4e8419635064cc1e1d4edbdefff9171a7b98cf'))
    checked(folder/'posthoc_geometry.json','d47989796c0682a7900ddda27a355ea6e3bf892b790c74cc3b229b75d23855db')
    assert t['case']=='TonicWaterCan' and inspect_trial(t,vision)=='clear'
    model=Meridian.from_rings(load_mesh(package_asset(assets,t['case'])))
    shelf=load_mesh(vision/'scene/shelf_metal_lateral_gap2.glb')
    frame=np.array(t['shelf_from_world'])
    before=read_views(folder/'upright.npz',frame)
    frames={k:read_views(folder/(k+'.npz'),frame) for k in FRAMES}
    region=np.array(t['search_box_shelf_m'])
    region[:,0]+=np.array([-1,1])*model.z[-1]
    for views in frames.values():
        exclude_shelf(views,shelf,region)
    fit,cloud=track(before,frames,np.array(t['nominal_box_shelf_m']),
                    np.array(t['search_box_shelf_m']),model,frontal=True)
    pts=model.support_points(128)
    pts[:,:2]/=np.cos(np.pi/128)
    shape=dict(target='fit',poses={'fit':visual_matrix(fit)},parts=[pts],
               hand=hand_mesh(vision/'fetch_basket_lift800.urdf'))
    half=model.z[-1]/2
    grid=[(s,o) for s in (.020,.018,.016) for o in (-min(.026,half-.038),-.012,0.)]
    assert half>=.055 and len(set(grid))==9
    print(json.dumps(grid),flush=True)
    if sys.argv[1]=='--check':
        return
    for s,o in grid:
        row=dict(setback=s,offset=o,motion_authorized=False)
        radius=float(np.interp(half+o,model.z,model.radius))
        def score(fk,joints,q,path,jaw):
            palm=fk(path[-1])
            return closure_screen(shape,palm[:3,3],palm[:3,:3],radius,dense=True)
        try:
            paths=row['paths']=reach(folder,t,fit,cloud,model,65,o,reverse=True,tilt=-8,score=score,setback=s)
            if any(list(p[1:3])==[24,0] and len(p[3])==3 and all(
                    v['status']=='bilateral' for v in p[3]) for p in paths):
                for key,lift in [('entry',False),('departure',True)]:
                    row[key]=evaluate_arm(folder,assets,t,fit,cloud,model,fine=True,transfer=True,
                                          setback=s,diagnostic_band=(65,o,-8),lift=lift)
        except Rejected as exc:
            row['reason']=str(exc)
        print(json.dumps(row,allow_nan=False),flush=True)
    print('complete',flush=True)


if __name__=='__main__':
    if not __debug__ or Path.cwd()!=here or sys.argv[1:] not in (['--check'],['--offline']):
        raise RuntimeError('wrong invocation')
    main()
