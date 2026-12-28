"""Offline input perturbations for the frozen band routes. Never export commands."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

base = Path.cwd()
here = Path(__file__).resolve().parent
assert __debug__ and here.parent == base and os.environ['CUDA_VISIBLE_DEVICES'] == ''
sys.path.insert(1, str(base/'sakeFacet29.UUn2MsWv'))
import sake_facet as f
from audit_long_bands import sides
from neck_access_arm import evaluate_arm


def inspect(folder, assets, trial, obs, index, delta, yaw):
    fit, cloud, model = obs
    # A calibration error acts on the observed points as well as the fitted axis.
    center = np.asarray(fit['origin_m']) + .060*np.asarray(fit['upright'])
    shift = np.array([0., delta*.001, 0.])
    rot = Rotation.from_euler('z', yaw, degrees=True)
    noisy = dict(fit, origin_m=(center+shift+rot.apply(fit['origin_m']-center)).tolist(),
                 upright=rot.apply(fit['upright']).tolist())
    obs = noisy, center+shift+rot.apply(cloud-center), model
    depth = float(1000*(center[1]+shift[1]-np.mean(np.asarray(trial['nominal_box_shelf_m'])[:, 1])))
    tests = [(60,57,22.5)] if depth < -3 else [(57,59,24.5), (51,59,24.5)]
    frozen = []
    for height, angle, setback in tests:
        params = [height,angle,-2,setback,0]
        row = dict(case=trial['case'], index=index, delta_mm=delta, yaw_deg=yaw,
                   depth_mm=depth, params=params, visual_ok=False, geometry_only=False,
                   motion_authorized=False, fit_error_mm=1000*fit['error_m'])
        try:
            paths, ends, radius = f.plan(folder, trial, obs, params)
            row.update(visual=paths, visual_ok=f.bilateral(paths))
        except f.Rejected as exc:
            row['rejection'] = str(exc)
            ends, radius = [], None
        frozen.append((row, ends, radius))
    # Register a visual-only branch before looking at either archived clearance.
    branch = next((r['params'] for r,_,_ in reversed(frozen) if r['visual_ok']), None)
    key = trial['case'], index
    ref = hashes[key]
    archive = json.loads(f.checked(folder/'posthoc_geometry.json', ref['archive_sha']))
    f.checked(folder.parent/'scene/shelf_metal_lateral_gap2.glb', ref['shelf_sha'])
    assert len(archive['poses']) == 108 and archive['target'] == trial['neighbor_audit']['target']
    for row, ends, radius in frozen:
        row['visual_choice'] = row['params'] == branch
        if row['visual_ok']:
            height,angle,_,setback,_ = row['params']
            assert len(ends) == 2
            row['hull'] = [[p[0],24,0,f.closure_screen(archive,m[:3,3],m[:3,:3],radius,dense=True)]
                           for p,m in zip(row['visual'], ends, strict=True)]
            row['hull_ok'] = f.bilateral(row['hull'])
            try:
                for stage,lift in [('entry',False),('exit','outward_exit')]:
                    row[stage] = evaluate_arm(folder,assets,trial,*obs,fine=True,transfer=True,
                        long_neck=f'entry{angle}',setback=setback/1000,lift=lift,
                        band_height=height/1000,neck_tilt=-2)
            except f.Rejected as exc:
                row['rejection'] = str(exc)
            row = json.loads(json.dumps(row,allow_nan=False))
            row['sides'] = sides(row)
            row['geometry_only'] = (row['hull_ok'] and len(row['sides'])==2
                                    and all(v['clear'] for v in row['sides'].values()))
        print(json.dumps(row,allow_nan=False),flush=True)


f.sources(f.src,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
f.checked(here/'neck_access_arm.py','b57bfcc0aa04c36a47713373e6fa890853ca288d07320584b603cb912ba8bf89')
f.checked(base/'sakeFacet29.UUn2MsWv/sake_facet.py','f72303bbc93ebbd64806b9ac00fb223f5dc55c95818538029979ee773468ef0e')
ref = f.checked(base/'neckBand29.XdosyUha/screen.log',
                'e9127b9efed4512e672d25bd4d1bcdfd8c73bef29069f64225ed4bcfc94f6ffd')
assert ref.splitlines()[-1] == b'complete'
raw = f.checked(base/'neckSlope29.JQcwj6s3/screen.log',
                'ff649a1339156b8400ee7a70f47e8da7b4e1c8635b151d2118073b44fac49c70')
hashes = {(r['case'],r['index']):r for r in map(json.loads,raw.splitlines()[2:-1])
          if r.get('params') == [60,59,-2,24.5,0]}
cases = [r for r in f.schedule(base) if r['case'] in ('AmberLagerBottle','SakeBottle')]
assert len(cases) == 10 and len(hashes) == 6
cases.sort(key=lambda r: (r['case']!='SakeBottle' or r['index']!=1,
                          r['case']!='AmberLagerBottle' or r['index']!=3))
errors = [(1,0),(-1,0),(0,.5),(0,-.5)]
print(json.dumps(dict(schedule=[(r['case'],r['index'],r['eligible']) for r in cases],
    errors=errors, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    motion_authorized=False)),flush=True)
jobs = []
for r in cases:
    if r['eligible']:
        jobs.append((*f.inputs(base,r),r['index']))
    else:
        print(json.dumps(dict(case=r['case'],index=r['index'],contact=r['contact'],
                              below=r['below'],precheck=False,motion_authorized=False)),flush=True)
assert len(jobs) == 6
for delta,yaw in errors:
    for job in jobs:
        inspect(*job, delta, yaw)
print('complete',flush=True)
