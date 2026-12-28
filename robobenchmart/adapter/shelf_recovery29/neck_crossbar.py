"""Offline sensor perturbations. No robot command or release authorisation."""
import neck_midbin as m
from pathlib import Path
import hashlib
import json
import numpy as np


def column(x, width):
    return 2*x/(width-1)-1


def distort(views, drift):
    for cam, (z, _, _, _) in views.items():
        # The estimator cannot exactly undo this nonlinear field with a line.
        u = column(np.arange(z.shape[1]), z.shape[1])
        error = drift[cam]*(.85*u+.15*u**3)
        z += (z > .08)*error[None, :]*.001


def calibrate(views, shelf):
    coeff, status = {}, {}
    for cam, (z, _, k, c) in views.items():
        y, x = np.where(z > .08)
        rays = (c[:3, :3] @ np.linalg.solve(k, np.vstack([x, y, np.ones_like(x)]))).T
        pts = c[:3, 3]+rays*z[y, x, None]
        select = (abs(pts[:, 1]+.26447) < .004) & (abs(pts[:, 0]) < 1.2)
        depths = z[y, x][select]
        rays = rays[select]
        exp = m.first_depth(shelf, np.eye(4), c[:3, 3], rays, depths+.02)
        good = (abs(exp-depths) < .003) & (abs(c[1, 3]+rays[:, 1]*exp+.26447) < .0001)
        if good.sum() < 100 or np.ptp(pts[select][good, 0]) < .7:
            raise m.f.Rejected(f'{cam}: sparse crossbar')
        cols = x[select][good]
        train = (cols//12) % 2 == 0
        u = column(cols, z.shape[1])
        err = 1000*(depths[good]-exp[good])
        if min(train.sum(), (~train).sum()) < 40 or np.ptp(u[train]) < .3:
            raise m.f.Rejected(f'{cam}: poor calibration spread')
        line = np.polyfit(u[train], err[train], 1)
        residual = err[~train]-np.polyval(line, u[~train])
        med = float(np.median(residual))
        p95 = float(np.percentile(abs(residual), 95))
        if not (-.65 <= line[1] <= -.35 and abs(med) <= .15 and p95 <= .60):
            raise m.f.Rejected(f'{cam}: {line} holdout {med} {p95}')
        coeff[cam] = line
        status[cam] = [int(train.sum()), int((~train).sum()), *line.tolist(), med, p95]
    return coeff, status


def observe(folder, trial, model, drift):
    frame = np.asarray(trial['shelf_from_world'])
    nominal = np.asarray(trial['nominal_box_shelf_m'])
    search = np.asarray(trial['search_box_shelf_m'])
    shelf = m.load_mesh(folder.parent/'scene/shelf_metal_lateral_gap2.glb')
    before = m.read_views(folder/'upright.npz', frame)
    frames = {key: m.read_views(folder/(key+'.npz'), frame) for key in m.FRAMES}
    for views in [before, *frames.values()]:
        distort(views, drift)
    coeff, report = calibrate(before, shelf)
    for views in [before, *frames.values()]:
        for cam, (z, _, _, _) in views.items():
            correction = np.polyval(coeff[cam], column(np.arange(z.shape[1]), z.shape[1]))
            z -= (z > .08)*correction[None, :]*.001
    region = search.copy()
    region[:, 0] += np.array([-1, 1])*model.z[-1]
    for views in frames.values():
        m.exclude_shelf(views, shelf, region)
    fit, cloud = m.track(before, frames, nominal, search, model, frontal=True, bridge=True, canonical=True)
    return (fit, cloud, model), report


patterns = [dict(head=a, wrist=-a, right_head=a) for a in (0, 1, -1)]
print(json.dumps(dict(patterns=patterns, unit='mm_at_right_image_edge', motion_authorized=False,
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    schedule=[(r['case'], r['index'], r['eligible']) for r in m.cases])), flush=True)
fixtures = []
for r in m.cases:
    key = r['case'], r['index']
    if not r['eligible']:
        print(json.dumps(dict(fixture=key, precheck=False, contact=r['contact'], below=r['below'])), flush=True)
        continue
    folder, assets, trial, old = m.f.inputs(m.base, r)
    m.f.checked(folder.parent/'scene/shelf_metal_lateral_gap2.glb', m.hashes[key]['shelf_sha'])
    fixtures.append((key, folder, assets, trial, old[2]))
for drift in patterns:
    for key, folder, assets, trial, model in fixtures:
        print(json.dumps(dict(fixture=key, injected_mm=drift, motion_authorized=False)), flush=True)
        try:
            obs, report = observe(folder, trial, model, drift)
        except m.f.Rejected as exc:
            print(json.dumps(dict(fixture=key, rejected=str(exc))), flush=True)
            continue
        print(json.dumps(dict(fixture=key, calibration=report), allow_nan=False), flush=True)
        m.inspect(folder, assets, trial, obs, key[1], 0, 0)
print('complete', flush=True)
