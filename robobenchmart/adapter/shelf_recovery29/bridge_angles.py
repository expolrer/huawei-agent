"""CPU diagnostic: compare fixed hand paths, not robot commands or recovery passes."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_can_axis import FRAMES, Meridian, track
from audit_can_pixels import archived_scene, exclude_shelf, load_mesh
from audit_can_pads import compare_pads
from audit_search_extent import read_views
from full_shelf_visual_probe import package_asset
from review_bridge import classify, read, review


def observation(root,sku,index):
    vision=root/f'canCouple29.V4nIPzT1/fixture_{index}/vision'
    folder=vision/(sku+'_tip')
    trial,=[t for t in json.loads((vision/'full_shelf_visual_readback.json').read_bytes())['trials']
            if t['case']==sku]
    assets=root.parents[1]/'shelf_recovery_assets_v01'
    frame=np.array(trial['shelf_from_world'])
    model=Meridian.from_rings(load_mesh(package_asset(assets,sku)))
    before=read_views(folder/'upright.npz',frame)
    frames={k:read_views(folder/(k+'.npz'),frame) for k in FRAMES}
    box=np.array(trial['search_box_shelf_m'])
    region=box.copy()
    region[:,0]+=np.array([-1,1])*model.z[-1]
    shelf=load_mesh(vision/'scene/shelf_metal_lateral_gap2.glb')
    for views in frames.values():
        exclude_shelf(views,shelf,region)
    fit,xyz=track(before,frames,np.array(trial['nominal_box_shelf_m']),box,model,frontal=True,bridge=True)
    return folder,assets,trial,fit,xyz,model


def evaluate(root,sku,index):
    folder,assets,trial,fit,xyz,model=observation(root,sku,index)
    half=model.z[-1]/2
    _,scene=archived_scene(folder,assets,trial['neighbor_audit']['target'])
    from itertools import product
    for angle,sign,tilt in product((50,55,60,65),(-1,1),(-8,0,12)):
        for mm in (22,23,24,25):
            params=dict(angle=angle,offset=sign*min(.026,max(0.,half-.038)),
                        tilt=tilt,setback=mm*.001)
            gap=compare_pads(folder,fit,xyz,model,obstacles=scene,**params)[-1]
            pads=compare_pads(folder,fit,xyz,model,closure=True,**params) if gap[1]>0 else []
            ok=sorted(p['offset_mm'] for p in pads)==[-1,0,1] and all(
                p['status']=='bilateral' and p['peak_mm']<=3 for p in pads)
            yield dict(case=sku,index=index,angle=angle,mm=mm,sign=sign,tilt=tilt,gap=gap,pads=pads,screen=ok)


def main(root):
    review(root)
    rows=read(root/'canBridge29.D6jmC0VN/screen.jsonl',
              '7c688146a543d6520f89db60d922ff24b7cebdaf21efdf022da7468f720c94e3')
    if len(rows)!=55:
        raise ValueError('wait for complete bridge screen')
    counts=Counter()
    for key,row in sorted(rows.items()):
        if not any(s.startswith('insert:') for s in classify(row)):
            continue
        for item in evaluate(root,*key):
            print(json.dumps(item,allow_nan=False),flush=True)
            if item['screen']:
                counts[item['angle'],item['mm'],item['sign'],item['tilt']]+=1
    print(counts)


if __name__=='__main__':
    main(Path.cwd())
