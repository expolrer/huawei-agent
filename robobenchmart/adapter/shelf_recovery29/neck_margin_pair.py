"""Re-estimate crossbar calibration at each capture as the sensor drift reverses."""
import neck_margin as m
import sys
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


def register(views, shelf):
    """Estimate shelf-normal extrinsic translation using the crossbar alone."""
    status = {}
    for cam, (z, _, k, c) in views.items():
        y, x = np.where(z > .08)
        rays = (c[:3, :3] @ np.linalg.solve(k, np.vstack([x, y, np.ones_like(x)]))).T
        pts = c[:3, 3]+rays*z[y, x, None]
        select = (abs(pts[:, 1]+.26447) < .004) & (abs(pts[:, 0]) < 1.2)
        depths = z[y, x][select]
        rays = rays[select]
        # A grazing wrist ray can move >3 mm along the ray for 1 mm of mount drift.
        # Initialise in the plane normal using only fitting bands, then re-raycast.
        even = (x[select]//12) % 2 == 0
        if even.sum() < 40:
            raise m.f.Rejected(f'{cam}: sparse initial plane')
        seed = float(np.median(pts[select][even, 1]+.26447))
        if not abs(seed) <= .0015:
            raise m.f.Rejected(f'{cam}: implausible initial plane')
        origin = c[:3, 3].copy()
        origin[1] -= seed
        exp = m.first_depth(shelf, np.eye(4), origin, rays, depths+.02)
        good = (abs(exp-depths) < .003) & (abs(origin[1]+rays[:, 1]*exp+.26447) < .0001)
        train = (x[select][good]//12) % 2 == 0
        face = pts[select][good]
        if len(face) < 100 or any(mask.sum() < 40 or np.ptp(face[mask, 0]) < .7
                                 for mask in (train, ~train)):
            raise m.f.Rejected(f'{cam}: insufficient registration coverage')
        errors = 1000*(face[:, 1]+.26447)
        bias = float(np.median(errors[train]))
        residual = errors[~train]-bias
        med = float(np.median(residual))
        p95 = float(np.percentile(abs(residual), 95))
        if not (abs(bias) <= 1.5 and abs(med) <= .15 and p95 <= .60):
            raise m.f.Rejected(f'{cam}: registration {bias} holdout {med} {p95}')
        c[1, 3] -= .001*bias
        status[cam] = [int(train.sum()), int((~train).sum()), bias, med, p95, 1000*seed]
    return status


def observe(folder, trial, model, drift, extrinsic_mm=None):
    frame = np.asarray(trial['shelf_from_world'])
    nominal = np.asarray(trial['nominal_box_shelf_m'])
    search = np.asarray(trial['search_box_shelf_m'])
    shelf = m.load_mesh(folder.parent/'scene/shelf_metal_lateral_gap2.glb')
    before = m.read_views(folder/'upright.npz', frame)
    frames = {key: m.read_views(folder/(key+'.npz'), frame) for key in m.FRAMES}
    report = {}
    burst = {'upright': before, **frames}
    # No amplitude or timing information is available to calibrate().
    for name, amp in zip(burst, np.linspace(-1., 1., len(burst)), strict=True):
        distort(burst[name], {cam: amp*v for cam, v in drift.items()})
    for name, views in burst.items():
        try:
            coeff, report[name] = calibrate(views, shelf)
        except m.f.Rejected as exc:
            raise m.f.Rejected(f'{name}: {exc}') from exc
        for cam, (z, _, _, _) in views.items():
            correction = np.polyval(coeff[cam], column(np.arange(z.shape[1]), z.shape[1]))
            z -= (z > .08)*correction[None, :]*.001
    if extrinsic_mm is not None:
        # Separate camera mount drift from the unobservable post-fit offset test.
        for name, views in burst.items():
            for _, _, _, c in views.values():
                c[1, 3] += .001*extrinsic_mm
            try:
                report[name+'_registration'] = register(views, shelf)
            except m.f.Rejected as exc:
                raise m.f.Rejected(f'{name}: {exc}') from exc
    region = search.copy()
    region[:, 0] += np.array([-1, 1])*model.z[-1]
    for views in frames.values():
        m.exclude_shelf(views, shelf, region)
    fit, cloud = m.track(before, frames, nominal, search, model, frontal=True, bridge=True, canonical=True)
    return (fit, cloud, model), report


assert len(sys.argv)==2 and sys.argv[1] in (
    '--residual','--cross-residual','--pitch','--cross-pitch','--span','--cross-span',
    '--middle','--cross-middle','--recess','--cross-recess','--high-front','--cross-high-front',
    '--front-seat','--cross-front-seat','--mid-band','--cross-mid-band',
    '--deep-angle','--cross-deep-angle')
cross=sys.argv[1].startswith('--cross-')
recess=sys.argv[1] in ('--recess','--cross-recess')
high_front=sys.argv[1] in ('--high-front','--cross-high-front')
front_seat=sys.argv[1] in ('--front-seat','--cross-front-seat')
mid_band=sys.argv[1] in ('--mid-band','--cross-mid-band')
deep_angle=sys.argv[1] in ('--deep-angle','--cross-deep-angle')
middle=deep_angle or mid_band or front_seat or high_front or recess or sys.argv[1] in ('--middle','--cross-middle')
span=middle or sys.argv[1] in ('--span','--cross-span')
if deep_angle or recess or high_front or front_seat or mid_band:
    from audit_neck_margin import decode
    old, a0 = decode(m.base/'neckMiddle29.f1bbdc37f1ee', False, False, quiet=True, span=True, middle=True)
    rev, b0 = decode(m.base/'neckCrossMiddle29.f1bbdc37f1ee', True, False, quiet=True, span=True, middle=True)
    assert old.keys()==rev.keys() and a0==b0 and sum(old[k]['geometry_only'] and rev[k]['geometry_only'] for k in old)==33
if middle:
    from audit_neck_margin import decode
    a, first = decode(m.base/'neckSpan29.33f62c910052', False, False, quiet=True, span=True)
    b, second = decode(m.base/'neckCrossSpan29.33f62c910052', True, False, quiet=True, span=True)
    assert a.keys()==b.keys() and first==second and sum(r['geometry_only'] for r in a.values())==26
if span:
    from audit_neck_margin import decode
    normal, sa = decode(m.base/'neckPitch29.045f46a2fb62', False, True, quiet=True)
    opposite, sb = decode(m.base/'neckCrossPitch29.045f46a2fb62', True, True, quiet=True)
    assert normal.keys()==opposite.keys() and sa==sb
    assert sum(r['geometry_only'] for r in normal.values())==28
pitched=sys.argv[1] in ('--pitch','--cross-pitch')
if pitched:
    previous = m.f.checked(m.base/'neckMargin29.25cd188e89c2/screen.log',
        'e251a210f8b0fc243b6c9d012f16ffe3a53b93073a5b044b8d0f45e8978078f4')
    assert previous.splitlines()[-1] == b'complete'
    rows = [json.loads(x) for x in previous.splitlines()[:-1]]
    assert sum('params' in r for r in rows)==48 and sum(bool(r.get('geometry_only')) for r in rows)==23
registered=True
depth_offsets=(-.5,.5)
for name,h in [('neckResidual29','6f59489345ca93f484d1f2ebb8a17679907141c14d0fe0f9e7fb1447116fde34'),
               ('neckCrossResidual29','6d263bc1afba255bbc9b4fe4eafde02ef5780d5758eb90c756b83c257a97f2da')]:
    log=m.f.checked(m.base/(name+'.bb7bb0fa3c00')/'screen.log',h)
    assert log.splitlines()[-1]==b'complete'
patterns = [dict(head=a, wrist=-a, right_head=a) for a in (1, -1)]
print(json.dumps(dict(patterns=patterns, unit='final_mm_at_right_edge_linear_ramp_from_negated_start', yaw_deg=[-.5,.5], motion_authorized=False,
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    inset=False, trim=False, depth_offsets_mm=depth_offsets, registered=registered, cross=cross, fallback=False, pitched=pitched, span=span,
    evaluator=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(), middle=middle, recess=recess, high_front=high_front,
    front_seat=front_seat, mid_band=mid_band, deep_angle=deep_angle,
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
    mount = (-drift['head'] if cross else drift['head']) if registered else None
    for key, folder, assets, trial, model in fixtures:
        print(json.dumps(dict(fixture=key, injected_mm=drift, mount_mm=mount, motion_authorized=False)), flush=True)
        try:
            obs, report = observe(folder, trial, model, drift, mount)
        except m.f.Rejected as exc:
            print(json.dumps(dict(fixture=key, rejected=str(exc))), flush=True)
            continue
        print(json.dumps(dict(fixture=key, calibration=report), allow_nan=False), flush=True)
        for depth in depth_offsets:
            for offset in (-.5, .5):
                m.inspect(folder, assets, trial, obs, key[1], depth, offset, inset=False, trim=False,
                          fallback=False, pitched=pitched, span=span, middle=middle, recess=recess,
                          high_front=high_front, front_seat=front_seat, mid_band=mid_band,
                          deep_angle=deep_angle)
print('complete', flush=True)
