"""Static shelf depth calibration on frozen fixtures, offline diagnostics only."""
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


def inspect(folder, assets, trial, obs, index, delta, yaw, *, inset=False, trim=False, fallback=False):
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
    if fallback and depth < -3:
        # Keep the original first choice. Use the steeper approach only on visual rejection.
        tests.append((60,59,24.5))
    if inset and depth >= -3:
        # Compare the intermediate band and shallower approach on the same burst.
        tests = [(54,59,24.5), (60,57,22.5)]
    if trim and depth >= -3:
        # Change one dimension at a time around the 51 mm band.
        tests = [(51,58.5,24.5), (51,59,24)]
    frozen = []
    for height, angle, setback in tests:
        if fallback and depth < -3 and frozen and frozen[-1][0]['visual_ok']:
            break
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
f.checked(here/'neck_access_arm.py','86c079994db133dafb2ffdb9d1dd2fe43fd80784be2c055bb507d7d214f3a611')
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
from audit_can_axis import FRAMES, track
from audit_can_pixels import exclude_shelf, load_mesh, first_depth
from audit_search_extent import read_views


def centered(folder, trial, model):
    frame = np.asarray(trial['shelf_from_world'])
    nominal = np.asarray(trial['nominal_box_shelf_m'])
    search = np.asarray(trial['search_box_shelf_m'])
    shelf = load_mesh(folder.parent/'scene/shelf_metal_lateral_gap2.glb')
    before = read_views(folder/'upright.npz', frame)
    report = {}
    for cam, (z, _, k, c) in before.items():
        # Only the known crossbar face, away from object silhouettes.
        y, x = np.where(z > .08)
        rays = (c[:3,:3] @ np.linalg.solve(k, np.vstack([x,y,np.ones_like(x)]))).T
        pts = c[:3,3]+rays*z[y,x,None]
        select = (abs(pts[:,1]+.26447)<.004) & (abs(pts[:,0])<1.2)
        depths = z[y,x][select]
        rays = rays[select]
        exp = first_depth(shelf,np.eye(4),c[:3,3],rays,depths+.02)
        good = (abs(exp-depths)<.003) & (abs(c[1,3]+rays[:,1]*exp+.26447)<.0001)
        if good.sum()<100 or np.ptp(pts[select][good,0])<.7:
            raise f.Rejected(f'{cam}: insufficient static support')
        bias = float(np.median(depths[good]-exp[good])*1000)
        report[cam] = [int(good.sum()),bias]
        if not -.65 <= bias <= -.35:
            raise f.Rejected(f'{cam}: depth bias {bias}')
    frames = {key: read_views(folder/(key+'.npz'),frame) for key in FRAMES}
    for views in [before,*frames.values()]:
        for z,_,_,_ in views.values():
            z[z>.08] += .0005
    region = search.copy()
    region[:,0] += np.array([-1,1])*model.z[-1]
    for views in frames.values():
        exclude_shelf(views,shelf,region)
    fit,cloud = track(before,frames,nominal,search,model,frontal=True,bridge=True,canonical=True)
    return (fit,cloud,model),report


if __name__ == '__main__':
    errors = [(0,0),(1,0),(-1,0),(0,.5),(0,-.5)]
    print(json.dumps(dict(schedule=[(r['case'],r['index'],r['eligible']) for r in cases],
        errors=errors, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        motion_authorized=False)),flush=True)
    jobs = []
    for r in cases:
        if r['eligible']:
            folder, assets, trial, old = f.inputs(base,r)
            key = r['case'],r['index']
            f.checked(folder.parent/'scene/shelf_metal_lateral_gap2.glb', hashes[key]['shelf_sha'])
            try:
                new,report = centered(folder,trial,old[2])
            except f.Rejected as exc:
                print(json.dumps(dict(fixture=key,rejected=str(exc),motion_authorized=False)),flush=True)
                continue
            jobs.append((folder,assets,trial,new,r['index']))
            centers = np.array([np.asarray(v['origin_m'])+.060*np.asarray(v['upright'])
                                for v,_,_ in (old,new)])
            archive = json.loads(f.checked(folder/'posthoc_geometry.json',hashes[key]['archive_sha']))
            pose = np.asarray(archive['poses'][archive['target']])
            err = (centers - (pose[:3,3]+.060*pose[:3,2]))*1000
            print(json.dumps(dict(fixture=key,static=report,before_after_error_mm=err.tolist(),
                                  motion_authorized=False),allow_nan=False),flush=True)
        else:
            print(json.dumps(dict(case=r['case'],index=r['index'],contact=r['contact'],
                                  below=r['below'],precheck=False,motion_authorized=False)),flush=True)
    print('eligible_after_calibration',len(jobs),flush=True)
    for delta,yaw in errors:
        for job in jobs:
            inspect(*job, delta, yaw)
    print('complete',flush=True)
