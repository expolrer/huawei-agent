"""Offline camera-only repeat of the tonic hold, not a lift authorization."""
from pathlib import Path
import json
import hashlib
from audit_can_pixels import load_mesh,exclude_shelf,package_asset,read_views,Meridian,FRAMES,track,detect
from radial_pose import RadialProfile
from full_shelf_temporal_track import expand_reference_rays,confirm_visible_rays,confirm_wrist_against_offsets
from tonic_aperture import changed_surface_rays
import numpy as np
from audit_tonic_close import review


def verify(parent):
    parent=parent.resolve()
    review(parent,phase_fix=True)
    d=parent/'tonicClose29.VENx5ECv/vision/TonicWaterCan_tip'
    for name,expected in {
        'closed.npz':'c26c85cd6424854171fec0f8bbe3848961e042e3f4589a19fa5d40baa602a7c1',
        'open.json':'dc7cba35605ea3b562fb6bc53664f2fbe52b65d0e3528f8e45717bc59b68ce6e',
        'visual_trial.json':'f61d2db05e4356fd87bb4b187453513908dbb5f4ce15a7e8f7fc7e5062fc9b37',
        'recovery_contacts.json':'7ee2ba7c37ab3f900922f15568e805a4ee7b45a00816f560aefbb39f2abbe8b1'
    }.items():
        if hashlib.sha256((d/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(name)
    t=json.loads((d/'visual_trial.json').read_bytes())
    report=json.loads((d/'open.json').read_bytes())
    assets=d.parents[4]/'shelf_recovery_assets_v01'
    asset=package_asset(assets,'TonicWaterCan')
    model=RadialProfile.from_glb(asset)
    profile=Meridian.from_rings(load_mesh(asset))
    scene=load_mesh(d.parent/'scene/shelf_metal_lateral_gap2.glb')
    def read(k):return read_views(d/(k+'.npz'),np.array(t['shelf_from_world']))
    before=read('upright')
    ref=read('disturbed_100')
    frames={k:read(k) for k in FRAMES}
    nominal=np.array(t['nominal_box_shelf_m'])
    search=np.array(t['search_box_shelf_m'])
    region=search.copy()
    region[:,0]+=np.array([-1,1])*profile.z[-1]
    for v in frames.values():exclude_shelf(v,scene,region)
    fit,_=track(before,frames,nominal,search,profile,frontal=True)
    _,pixels,_=detect(before,ref,nominal,search)
    rays=expand_reference_rays(ref,pixels,fit,model)
    extended=changed_surface_rays(before,ref,rays,fit,assets,scene)
    if [len(rays),len(extended)]!=report['reference_counts']:
        raise ValueError('reference rays changed')
    result={}
    palette=np.asarray([ref[c][1][y,x] for c,y,x in pixels])
    for tag in ['open_1125','closed']:
        v=read(tag)
        fixed=confirm_visible_rays(ref,v,extended,surface_span_m=(.040,.012))
        wrist=confirm_wrist_against_offsets(v['wrist'],fit,model,palette,exact_profile=True)
        if fixed['status']!='visible_target_pose_confirmed' or wrist['status']!='wrist_pose_confirmed_against_offsets':
            raise ValueError('ambiguous pose')
        result[tag]=([r['matching'] for r in fixed['views']],wrist['score_margin'])
        if tag=='open_1125':
            prev=report['observations'][-1]
            if prev['wrist']!=json.loads(json.dumps(wrist)) or prev['fixed']!=json.loads(json.dumps(fixed)):
                raise ValueError('approach mismatch')
    return result
