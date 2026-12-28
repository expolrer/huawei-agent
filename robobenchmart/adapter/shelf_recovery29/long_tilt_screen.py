"""Predeclare visual attempts. Compare against archived geometry only after screening."""
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from long_visual_probe import observation,screen_visual
from long_fine_score import candidates
from audit_long_bands import sides
from audit_fine_scores import stages
from audit_can_arm import evaluate_arm
from recovery import Rejected

grid=list(product((.065,.060),(56,56.5),(-10,-6,-12,-4)))


def bilateral(paths):
    return sorted(p[0] for p in paths)==[-1,1] and all(
        len(p)==4 and list(p[1:3])==[24,0] and len(p[3])==3
        and sorted(v['offset_mm'] for v in p[3])==[-1,0,1]
        and all(v['status']=='bilateral' for v in p[3]) for p in paths)


def schedule(parent):
    ref=parent/'longAngle29.MIwYjIsj/screen.jsonl'
    cases=candidates(parent,False,steeper=True)
    assert hashlib.sha256(ref.read_bytes()).hexdigest()=='18ddfe474f9e2d8f0cc58d889f1611d0a04e4aa18d024a98dbf172fb280b581f'
    rows=list(map(json.loads,ref.read_bytes().splitlines()))
    assert len(rows)==15 and len(cases)==8
    for r in rows:
        r['eligible']=(r['case'],r['index']) in cases
    return sorted(rows,key=lambda r:(r['case'],r['index'])!=('AmberLagerBottle',3))


def inputs(parent,row):
    case=row['case']
    folder=parent/'trimPulse29.hh5FhcUY'/f"fixture_{row['index']}"/'vision'/(case+'_tip')
    t=json.loads((folder/'visual_trial.json').read_bytes())
    assert t['case']==case
    assets=parent.parents[1]/'shelf_recovery_assets_v01'
    obs=observation(folder,assets,case,t['station'],np.array(t['shelf_from_world']),
                    np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']))
    return folder,assets,t,obs


def run(here):
    rows=schedule(here.parent)
    plan=[(r['case'],r['index'],r['eligible']) for r in rows]
    with (here/'plan.json').open('x') as f:
        json.dump(dict(rows=plan,grid=grid,setback=.025,motion_authorized=False),f)
    with (here/'visual.jsonl').open('x') as f:
        for row in rows:
            result=dict(case=row['case'],index=row['index'],motion_authorized=False,candidates=[])
            if not row['eligible']:
                result.update(contact=row['contact'],below=row['below'])
            else:
                folder,_,t,obs=inputs(here.parent,row)
                for height,angle,tilt in grid:
                    item=dict(height=height,angle=angle,tilt=tilt,setback=.025)
                    try:
                        paths=screen_visual(folder,t,*obs,height,angle,.025,tilt=tilt)
                        item.update(paths=paths,both=bilateral(paths))
                    except Rejected as exc:
                        item.update(both=False,reason=str(exc))
                    result['candidates'].append(item)
            print(json.dumps(result,allow_nan=False),file=f,flush=True)
    raw=(here/'visual.jsonl').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    print('visual',digest,flush=True)
    with (here/'score.jsonl').open('x') as f:
        for row in map(json.loads,raw.splitlines()):
            viable=[v for v in row['candidates'] if v['both']]
            if not viable:
                continue
            folder,assets,t,obs=inputs(here.parent,row)
            for v in viable:
                assert bilateral(v['paths'])
                r=dict(case=row['case'],index=row['index'],motion_authorized=False,visual_sha=digest,
                       height=v['height'],tilt=v['tilt'],angle=v['angle'],setback=.025)
                try:
                    for k,lift in [('entry',False),('exit','outward_exit')]:
                        r[k]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                            long_neck=f"entry{v['angle']}",setback=.025,lift=lift,
                            band_height=v['height'],neck_tilt=v['tilt'])
                except Rejected as exc:
                    r['rejection']=str(exc)
                r=json.loads(json.dumps(r,allow_nan=False))
                r['sides']=sides(r)
                r['failures']=stages(json.loads(json.dumps(r)))
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    assert raw==(here/'visual.jsonl').read_bytes()
    print('finished',hashlib.sha256((here/'score.jsonl').read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--offline'] and Path.cwd()==Path(__file__).resolve().parent
    run(Path.cwd())
