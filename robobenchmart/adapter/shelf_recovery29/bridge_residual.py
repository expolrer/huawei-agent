"""Offline residual screens. No actuation or recovery authorization."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

from audit_can_arm import evaluate_arm
from bridge_angles import observation, archived_scene, compare_pads
from review_bridge import review


def screen(args, angle, off, tilt, mm, scene):
    folder,_,_,fit,xyz,model=args
    kw=dict(angle=angle,offset=off,tilt=tilt,setback=mm*.001)
    gap=compare_pads(folder,fit,xyz,model,obstacles=scene,**kw)[-1]
    pads=compare_pads(folder,fit,xyz,model,closure=True,**kw) if gap[1]>0 else []
    ok=sorted(p['offset_mm'] for p in pads)==[-1,0,1] and all(
        p['status']=='bilateral' and 0<=p['peak_mm']<=3 for p in pads)
    return dict(angle=angle,offset=off,tilt=tilt,mm=mm,gap=gap,pads=pads,screen=ok)


def run(root,check):
    review(root)
    raw=(root/'bridgeOut29.Y8ZPOypQ/arm.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='081dcae1566f6fae9110827b0a118ffe7f604219c397ce64459d2dd8664ea8fc'
    rejected=[r for r in map(json.loads,raw.splitlines()) if not r['candidate']['screen']]
    assert len(rejected)==4
    for r in rejected:
        c=r['candidate']
        sku,i=c['case'],c['index']
        folder=root/f'canCouple29.V4nIPzT1/fixture_{i}/vision'
        assert hashlib.sha256((folder/'full_shelf_visual_readback.json').read_bytes()).hexdigest()==r['source']
        if check:
            continue
        args=observation(root,sku,i)
        _,scene=archived_scene(args[0],args[1],args[2]['neighbor_audit']['target'])
        extent=min(.026,max(0.,float(args[-1].z[-1])/2-.038))
        assert extent>0
        old=screen(args,65,extent,-8,22,scene)
        assert not old['screen'] and list(old['gap'])==c['gap']
        for angle,ratio,tilt,mm in product((55,60,65,70,75),(-1,-.5,0,.5,1),(-8,-16,0),(24,25,22)):
            if abs(ratio)==1 and angle<=65 and tilt!=-16 and (angle,ratio,tilt,mm)!=(55,-1,-8,24):
                continue
            cand=screen(args,angle,ratio*extent,tilt,mm,scene)
            cand.update(case=sku,index=i,ratio=ratio)
            record=dict(candidate=cand,motion_authorized=False,source=r['source'])
            print(json.dumps(record,allow_nan=False),flush=True)
            if cand['screen'] and (angle,ratio,tilt,mm)==(55,-1,-8,24):
                for label,mode in [('entry',False),('exit','outward_exit')]:
                    record[label]=evaluate_arm(*args,fine=True,transfer=True,setback=mm*.001,
                        lift=mode,diagnostic_band=(angle,ratio*extent,tilt))
                with (Path(__file__).parent/f'{sku}_{i}.json').open('x') as f:
                    json.dump(record,f,allow_nan=False)


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--run'])
    run(Path.cwd(),sys.argv[1]=='--check')
