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


def inspect(folder, assets, trial, obs, index, delta, yaw, *, inset=False, trim=False, fallback=False, pitched=False, span=False, middle=False, recess=False, high_front=False, front_seat=False, mid_band=False, deep_angle=False):
    fit, cloud, model = obs
    # A calibration error acts on the observed points as well as the fitted axis.
    center = np.asarray(fit['origin_m']) + .060*np.asarray(fit['upright'])
    shift = np.array([0., delta*.001, 0.])
    rot = Rotation.from_euler('z', yaw, degrees=True)
    noisy = dict(fit, origin_m=(center+shift+rot.apply(fit['origin_m']-center)).tolist(),
                 upright=rot.apply(fit['upright']).tolist())
    obs = noisy, center+shift+rot.apply(cloud-center), model
    depth = float(1000*(center[1]+shift[1]-np.mean(np.asarray(trial['nominal_box_shelf_m'])[:, 1])))
    if recess or high_front or front_seat or mid_band or deep_angle:
        # Avoid a one-ulp metres-to-mm conversion error at the bin boundary.
        depth = round(depth, 12)
    # One frozen route per measured depth bin. No archive-based retries.
    assert not inset and not trim and not fallback
    tests = [(60,59,24.5)] if depth < -3 else [(51,59,24.5)]
    tilt = -2
    if pitched:
        # Reduce jaw projection of shelf-normal drift behind the lip.
        # At the front keep the entry angle and move the contact band up 3 mm.
        tests = [(60,56.5,22.5)] if depth < -3 else [(54,59,24.5)]
        if depth < -3:
            tilt = -6
    if span:
        assert not pitched
        # Same depth bins as pitch: reduce tilt behind the lip; raise the front band.
        tests = [(60,56.5,22.5)] if depth < -3 else [(57,59,24.5)]
        if depth < -3:
            tilt = -4
    if middle:
        assert span
        # At intermediate setback, preserve the 60 mm band but avoid the steep entry.
        if -6.5 <= depth < -3:
            tests = [(60,59,24.5)]
            tilt = -2
    if recess:
        assert middle
        # Shift the deepest entry away from the palm without changing tilt or aperture.
        if depth < -6.5:
            tests = [(60,56.5,23.5)]
    if high_front:
        assert middle and not recess
        if depth >= -3:
            tests = [(60,59,24.5)]
    if front_seat:
        assert middle and not (recess or high_front)
        if depth >= -3:
            # Keep the 57 mm band; move the pad contact 0.5 mm in from its edge.
            tests = [(57,59,24)]
    if mid_band:
        assert middle and not (recess or high_front or front_seat)
        if -6.5 <= depth < -3:
            # Test the front band at intermediate depths, with the original approach.
            tests = [(57,59,24.5)]
    if deep_angle:
        assert middle and not (recess or high_front or front_seat or mid_band)
        if depth < -6.5:
            tests = [(60,56,22.5)]
    frozen = []
    for height, angle, setback in tests:
        params = [height,angle,tilt,setback,0]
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
                        band_height=height/1000,neck_tilt=tilt)
            except f.Rejected as exc:
                row['rejection'] = str(exc)
            row = json.loads(json.dumps(row,allow_nan=False))
            row['sides'] = sides(row)
            row['geometry_only'] = (row['hull_ok'] and len(row['sides'])==2
                                    and all(v['clear'] for v in row['sides'].values()))
        print(json.dumps(row,allow_nan=False),flush=True)


f.sources(f.src,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
f.checked(here/'neck_access_arm.py','1c517e200bc516fc40f5aff8e39dee2da138baeb227bba12011621ad39f4b27b')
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
