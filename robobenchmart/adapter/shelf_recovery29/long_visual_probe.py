"""Offline visual long-neck preflight; no robot commands or simulator pose labels."""
import json
from pathlib import Path
import numpy as np
from audit_can_axis import FRAMES,track
from audit_can_pixels import exclude_shelf,load_mesh
from audit_can_pads import closure_screen
from audit_can_reach import reach
from audit_search_extent import read_views
from can_visual_closure import hand_mesh
from full_shelf_visual_probe import package_asset
from payload_geometry import visual_matrix
from radial_pose import RadialProfile

def observation(folder,assets,case,station,frame,nominal,search):
    model=RadialProfile.from_glb(package_asset(assets,case))
    before=read_views(folder/'upright.npz',frame)
    frames={k:read_views(folder/(k+'.npz'),frame) for k in FRAMES}
    shelf=load_mesh(folder.parent/'scene/shelf_metal_lateral_gap2.glb')
    region=search.copy()
    region[:,0]+=np.array([-1,1])*model.z[-1]
    for views in frames.values():
        exclude_shelf(views,shelf,region)
    fit,cloud=track(before,frames,nominal,search,model,frontal=True,bridge=True,canonical=True)
    return fit,cloud,model

def probe(folder,assets,case,station,frame,nominal,search,height=.090,*,angle=65):
    if angle not in (54,55,65):
        raise ValueError('unsupported long-neck angle')
    fit,cloud,model=observation(folder,assets,case,station,frame,nominal,search)
    trial=dict(case=case,station=station,shelf_from_world=frame)
    return screen_visual(folder,trial,fit,cloud,model,height,angle,.025 if angle==54 else .022)


def screen_visual(folder,trial,fit,cloud,model,height,angle,setback,*,tilt=-8,margin=.002,dense=False):
    if margin!=.002 and not (margin in (.001,.0015) and (height,angle,setback,tilt)==(.065,56,.025,-8)):
        raise ValueError('unregistered opening')
    mid=(trial['case']=='SakeBottle' and dense and tilt==-5 and height==.060
         and angle in (56.25,56.5) and setback in (.0235,.024,.0245,.025125,.025375,.025625))
    mid=mid or (trial['case']=='SakeBottle' and dense and tilt==-5 and height==.060
                and angle in (55.75,56) and setback in (.024875,.025,.025125))
    if tilt not in (-4,-6,-8,-10,-12) and not mid:
        raise ValueError('unregistered visual tilt')
    if not (.060<=height<=.090 and .022<=setback<=.026 and 49<=angle<=70):
        raise ValueError('outside offline long-neck grid')
    pose=visual_matrix(fit)
    points=model.support_points(128)
    points[:,:2]/=np.cos(np.pi/128)
    shape=dict(target='fit',poses={'fit':pose},parts=[points],
               hand=hand_mesh(folder.parent/'fetch_basket_lift800.urdf'))
    radius=float(np.interp(height,model.z,model.radius))
    assert .028<=radius<=.034
    def score(fk,joints,q,path,jaw):
        palm=fk(path[-1])
        return closure_screen(shape,palm[:3,3],palm[:3,:3],radius,margin,dense=dense)
    return reach(folder,trial,fit,cloud,model,angle,height-model.z[-1]/2,reverse=True,tilt=tilt,
                 score=score,setback=setback)

def offline(run,case,i,height):
    folder=run/f'fixture_{i}/vision'/f'{case}_tip'
    t=json.loads((folder/'visual_trial.json').read_bytes())
    assert t['case']==case
    paths=probe(folder,run.parents[2]/'shelf_recovery_assets_v01',case,t['station'],
                np.array(t['shelf_from_world']),np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']),height)
    return dict(case=case,index=i,height_m=height,paths=paths,motion_authorized=False)

if __name__=='__main__':
    from audit_multi_pose import audit
    from recovery import Rejected
    run=Path(__file__).resolve().parent.parent/'trimPulse29.hh5FhcUY'
    groups=list(audit(run))
    assert len(groups)==3 and all(len(g['trials'])==5 for g in groups)
    for g in groups:
        for row in g['trials']:
            case,i=g['case'],row['index']
            if row['contact']!='clear' or row['root_below_deck']:
                print(json.dumps(dict(case=case,index=i,contact=row['contact'],
                      below=row['root_below_deck'],motion_authorized=False)),flush=True)
                continue
            for height in (.075,.090):
                try:
                    result=offline(run,case,i,height)
                except Rejected as exc:
                    result=dict(case=case,index=i,height_m=height,rejection=str(exc),motion_authorized=False)
                print(json.dumps(result,allow_nan=False),flush=True)
