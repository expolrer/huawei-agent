"""Offline two-depth routing from the observed band, before archive scoring."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

base = Path.cwd()
here = Path(__file__).resolve().parent
src = base / 'longSplitPlan29.tvwEx5OA'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == '' and here.parent == base
sys.path.insert(1, str(src))
from audit_multi_pose import checked, sources
from long_tilt_screen import inputs, schedule, bilateral
from neck_access_arm import evaluate_arm
from audit_long_bands import sides
from audit_fine_scores import stages
from recovery import Rejected


def route(fit, slot):
    band = np.asarray(fit['origin_m']) + .060 * np.asarray(fit['upright'])
    depth_mm = float(1000 * (band[1] - np.mean(np.asarray(slot)[:, 1])))
    assert np.isfinite(depth_mm)
    return depth_mm, (57, 22.5) if depth_mm < -3 else (59, 24.5)


sources(src, '699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
digest = 'ff649a1339156b8400ee7a70f47e8da7b4e1c8635b151d2118073b44fac49c70'
jobs = [r for r in schedule(base) if r['case'] in ('AmberLagerBottle', 'SakeBottle')]
assert len(jobs) == 10 and sum(r['eligible'] for r in jobs) == 6
pending = []
for r in jobs:
    if r['eligible']:
        folder, assets, trial, obs = inputs(base, r)
        depth, choice = route(obs[0], trial['nominal_box_shelf_m'])
        pending.append((folder, assets, trial, obs, depth, choice, r['index']))
    else:
        print(json.dumps(dict(case=r['case'], index=r['index'], contact=r['contact'],
                              below=r['below'], precheck=False, motion_authorized=False)))
print(json.dumps(dict(arm_commands=0, motion_authorized=False, source=digest,
    evaluator=hashlib.sha256((here/'neck_access_arm.py').read_bytes()).hexdigest(),
    frozen=[(t['case'], i, d, c) for _, _, t, _, d, c, i in pending])), flush=True)

raw = checked(base/'neckSlope29.JQcwj6s3/screen.log', digest).splitlines()
assert raw[-1] == b'complete'
rows = [json.loads(x) for x in raw[2:-1] if b'"params"' in x]
assert len(rows) == 246
# Compare both constants on every eligible fixture, even when hull checks fail.
for control in (False, True):
    for folder, assets, trial, obs, depth, choice, index in pending:
        angle, setback = choice if not control else ((59, 24.5) if choice[0] == 57 else (57, 22.5))
        params = [60, angle, -2, setback, 0]
        prior, = [r for r in rows if (r['case'], r['index'], r['params']) ==
                  (trial['case'], index, params)]
        assert not prior['motion_authorized'] and bilateral(prior['visual']) == prior['visual_ok']
        checked(folder/'posthoc_geometry.json', prior['archive_sha'])
        checked(folder.parent/'scene/shelf_metal_lateral_gap2.glb', prior['shelf_sha'])
        item = {k: prior[k] for k in ('case','index','params','visual_ok','motion_authorized')}
        item.update(control=control, depth_mm=depth, hull_ok=bilateral(prior['hull']),
                    endpoint_mm=min(map(min, prior['endpoint_mm'])))
        assert item['hull_ok'] == prior['hull_ok']
        if item['visual_ok']:
            try:
                for key, lift in [('entry', False), ('exit', 'outward_exit')]:
                    item[key] = evaluate_arm(folder, assets, trial, *obs, fine=True, transfer=True,
                        long_neck=f'entry{angle}', setback=setback/1000, lift=lift,
                        band_height=.060, neck_tilt=-2)
            except Rejected as exc:
                item['rejection'] = str(exc)
            item = json.loads(json.dumps(item, allow_nan=False))
            item['sides'] = sides(item)
            item['failures'] = stages(json.loads(json.dumps(item)))
        item['geometry_only'] = (item['visual_ok'] and item['hull_ok'] and item['endpoint_mm'] > 0
            and len(item.get('sides', {})) == 2 and all(s['clear'] for s in item['sides'].values()))
        print(json.dumps(item, allow_nan=False), flush=True)
print('complete', flush=True)
