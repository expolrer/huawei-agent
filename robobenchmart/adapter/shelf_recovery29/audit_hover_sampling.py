"""Compare equal-density wrist samples at the same pose. Diagnostic only."""
import json
from pathlib import Path
import sys

import numpy as np


def phases(view):
    depth,rgb,k,cam=view
    if depth.shape!=(512,512) or rgb.shape!=(512,512,3):
        raise ValueError("expected native 512 wrist")
    for y in range(2):
        for x in range(2):
            sub=k.astype(float).copy()
            sub[:2,2]-=[x,y]
            sub[:2]/=2
            yield f"{y}{x}",(depth[y::2,x::2],rgb[y::2,x::2],sub,cam)


def check_pair(base,fine):
    for name in ('head','right_head'):
        for a,b in zip(base[name],fine[name]):
            np.testing.assert_array_equal(a,b)
    lo,hi=base['wrist'],fine['wrist']
    if lo[0].shape!=(256,256):
        raise ValueError("expected baseline 256 wrist")
    np.testing.assert_allclose(lo[3],hi[3],atol=1e-6,rtol=0)
    expected=np.diag([2.,2.,1.])@lo[2]
    expected[:2,2]+=.5
    np.testing.assert_allclose(hi[2],expected,atol=.001,rtol=0)


def audit(folder):
    from short_bottle_upright_audit import read_views
    from radial_pose import RadialProfile
    from full_shelf_temporal_track import confirm_wrist_against_offsets,axial_witness

    with np.load(folder/'hover_visual_inputs.npz') as z:
        model=RadialProfile(z['z'],z['radius'])
        pose,colors,frame=z['pose'],z['colors'],z['shelf_from_world']
    fit=dict(origin_m=pose[:3,3].tolist(),upright=pose[:3,2].tolist())
    base=read_views(folder/'unresolved_detail.npz',frame,match_sensor=True)
    fine=read_views(folder/'hover_native512.npz',frame,match_sensor=True)
    check_pair(base,fine)
    result=dict(motion_authorized=False,views={})
    for key,wrist in [('base',base['wrist']),('native',fine['wrist']),*phases(fine['wrist'])]:
        check=confirm_wrist_against_offsets(wrist,fit,model,colors,exact_profile=True)
        if check['score_margin'] is None or any(a['score'] is None for a in check['alternatives']):
            raise ValueError(f"offset score missing: {key}")
        closest=max(check['alternatives'],key=lambda a:a['score'])
        result['views'][key]=dict(status=check['status'],margin=check['score_margin'],
            closest_axis=closest['axis'],offset_m=closest['offset_m'],
            matched=check['nominal']['matching'],observable=check['nominal']['observable'],
            joint=axial_witness(dict(base,wrist=wrist),fit,model,colors,check,standing=True))
    result['native_margin_per_quarter']=result['views']['native']['margin']/4
    return result


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),allow_nan=False))
