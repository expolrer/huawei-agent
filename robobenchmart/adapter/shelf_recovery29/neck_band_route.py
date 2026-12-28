"""Recheck axial contact shifts for the deeper visual route; archived audit only."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
base = here.parent
assert Path.cwd() == base and __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
sys.path.insert(1, str(base/'sakeFacet29.UUn2MsWv'))
import sake_facet as f
from neck_access_arm import evaluate_arm
from audit_fine_scores import stages
from audit_long_bands import sides

f.sources(f.src, '699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
prior = base/'neckDepth29.V0KbosPQ'
f.checked(prior/'neck_depth_route.py','6a1dd342bf565c3e673d65ff86fc50b7af6abd6bef54b8cc25fbe60eeb9217b0')
raw = (prior/'screen.log').read_bytes()
lines = raw.splitlines()
assert lines[-1] == b'complete'
rows = [json.loads(x) for x in lines if b'"geometry_only"' in x]
assert len(rows) == 12 and all(x['motion_authorized'] is False for x in rows)
screen = f.checked(base/'neckSlope29.JQcwj6s3/screen.log',
    'ff649a1339156b8400ee7a70f47e8da7b4e1c8635b151d2118073b44fac49c70')
controls = [r for r in map(json.loads,screen.splitlines()[2:-1]) if r.get('params') == [60,59,-2,24.5,0]]
cases = [r for r in f.schedule(base) if r['case'] in ('SakeBottle', 'AmberLagerBottle')]
assert len(cases) == 10
print(json.dumps(dict(prior=hashlib.sha256(raw).hexdigest(), arm_commands=0,
    evaluator=hashlib.sha256((here/'neck_access_arm.py').read_bytes()).hexdigest(),
    heights=[54, 57, 51], motion_authorized=False)), flush=True)

queue = []
for r in cases:
    entry = dict(case=r['case'], index=r['index'], motion_authorized=False)
    if not r['eligible']:
        print(json.dumps(dict(entry, precheck=False, contact=r['contact'], below=r['below'])))
        continue
    folder, assets, trial, obs = f.inputs(base, r)
    band = np.asarray(obs[0]['origin_m']) + .060*np.asarray(obs[0]['upright'])
    depth = float(1000*(band[1]-np.mean(np.asarray(trial['nominal_box_shelf_m'])[:,1])))
    old, = [x for x in rows if (x['case'],x['index'],x['control']) == (r['case'],r['index'],False)]
    assert abs(depth-old['depth_mm']) < .001
    if depth < -3:
        assert old['params'] == [60,57,-2,22.5,0] and old['geometry_only']
        print(json.dumps(dict(entry, unchanged=old['params'], depth_mm=depth)))
        continue
    assert old['params'] == [60,59,-2,24.5,0]
    queue.append((dict(entry, depth_mm=depth),folder,assets,trial,obs))
assert len(queue) == 2
frozen = []
for h in (54, 57, 51):
    for entry, folder, assets, trial, obs in queue:
        record = dict(entry, params=[h,59,-2,24.5,0])
        try:
            paths, ends, radius = f.plan(folder, trial, obs, record['params'])
        except f.Rejected as exc:
            print(json.dumps(dict(record, rejected=str(exc), geometry_only=False)), flush=True)
            continue
        record.update(visual=paths, visual_ok=f.bilateral(paths))
        frozen.append((record, folder, assets, trial, obs, ends, radius))
print(json.dumps(dict(visual_plan=[(r['case'],r['params'],r['visual_ok']) for r,*_ in frozen])),flush=True)
for row, folder, assets, trial, obs, ends, radius in frozen:
    if row['visual_ok']:
        assert len(ends)==2
        original, = [x for x in controls if (x['case'],x['index']) == (row['case'],row['index'])]
        archive=json.loads(f.checked(folder/'posthoc_geometry.json',original['archive_sha']))
        f.checked(folder.parent/'scene/shelf_metal_lateral_gap2.glb',original['shelf_sha'])
        assert len(archive['poses'])==108 and archive['target']==trial['neighbor_audit']['target']
        row['hull']=[[p[0],24,0,f.closure_screen(archive,m[:3,3],m[:3,:3],radius,dense=True)]
                     for p,m in zip(row['visual'],ends,strict=True)]
        row['hull_ok']=f.bilateral(row['hull'])
        try:
            for key, lift in [('entry',False),('exit','outward_exit')]:
                row[key]=evaluate_arm(folder,assets,trial,*obs,fine=True,transfer=True,
                    long_neck='entry59',setback=.0245,lift=lift,band_height=row['params'][0]/1000,neck_tilt=-2)
        except f.Rejected as exc:
            row['rejection']=str(exc)
        row=json.loads(json.dumps(row,allow_nan=False))
        row['sides']=sides(row)
        row['failures']=stages(json.loads(json.dumps(row)))
    row['geometry_only']=row['visual_ok'] and row['hull_ok'] and len(row['sides'])==2 and all(
        side['clear'] for side in row['sides'].values())
    print(json.dumps(row,allow_nan=False),flush=True)
print('complete',flush=True)
