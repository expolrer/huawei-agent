"""Read-only audit of the guarded 76 mm departure, never a recovery verdict."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_multi_pose import sources, checked
from audit_pear75_departure import inspect_ticks
from pear76_hold import HOLD_JOB, STOP_JOB, STOP_OPEN, checked_hold, checked_stop, checked_static, checked_dwell, checked_sync


def center_shift():
    # Independent 72-command reconstruction, also used to recover the unshifted knots.
    t = np.linspace(0.,1.,73)[1:]
    return (16*t**2*(1-t)**2)[:,None]*np.array(
        [-23.299,-468.911,-181.458,922.535,-100.311,-444.089,354.486])*1e-6


def verify_sync(trial, original, centered=False, opposite=False, seven=False):
    assert not opposite or centered
    assert not (seven and centered)
    assert not trial.get('static_control') and 'dwell76_sha' not in trial
    t = np.arange(1,24,dtype=float)/24
    for key in ('measured','drive'):
        direct, route = original[key], trial[key]
        origin = np.array(direct['origin'])
        np.testing.assert_array_equal(origin, route['origin'])
        expected = np.array(direct['path'])
        assert expected.shape == (72,7)
        for axis in (range(7) if seven else (1,5)):
            expected[:23,axis] = origin[axis] + (expected[23,axis]-origin[axis])*(3*t**4-2*t**6)
        if centered:
            expected += -center_shift() if opposite else center_shift()
        np.testing.assert_allclose(route['path'],expected,atol=1e-12,rtol=0)


def verify_dwell(trial, original):
    assert trial['dwell_commands'] == 8 and not trial.get('static_control')
    for key in ('measured','drive'):
        direct = trial['undelayed_'+key]
        assert direct['shelf_arm_frames']['status'] == 'shelf_arm_frames_passed'
        assert [p['lateral_mm'] for p in direct['payload']] == [0,1,-1]
        np.testing.assert_array_equal(direct['origin'], original[key]['origin'])
        np.testing.assert_array_equal(direct['path'], original[key]['path'])
        assert np.shape(direct['path']) == (72,7)
        route = trial[key]
        np.testing.assert_array_equal(route['origin'], direct['origin'])
        np.testing.assert_array_equal(route['path'][:8], np.tile(direct['origin'],(8,1)))
        np.testing.assert_array_equal(route['path'][8:], direct['path'])


def verify_ramp(trial, original):
    assert 'dwell76_sha' not in trial and 'sync76_sha' not in trial and not trial.get('static_control')
    verify_sync({key: trial['undelayed_'+key] for key in ('drive','measured')}, original,
                centered='center76_sha' in trial, opposite='opposite76_sha' in trial, seven='seven76_sha' in trial)
    for key in ('drive','measured'):
        direct = trial['undelayed_'+key]
        assert direct['shelf_arm_frames']['status'] == 'shelf_arm_frames_passed'
        assert [p['lateral_mm'] for p in direct['payload']] == [0,1,-1]
        route = trial[key]
        np.testing.assert_array_equal(route['origin'],direct['origin'])
        np.testing.assert_array_equal(route['path'][:8],np.tile(direct['origin'],(8,1)))
        np.testing.assert_array_equal(route['path'][8:],direct['path'])


def review(job, bundle):
    static = job.name.startswith('pear76StaticGroup29.')
    dwell = job.name.startswith('pear76DwellGroup29.')
    sync = job.name.startswith('pear76SyncGroup29.')
    opposite = job.name.startswith('pear76OppositeGroup29.')
    centered = opposite or job.name.startswith('pear76CenterGroup29.')
    seven = job.name.startswith('pear76SevenGroup29.')
    firm = seven or centered or job.name.startswith('pear76FirmGroup29.')
    ramp = firm or job.name.startswith('pear76RampGroup29.')
    if not __debug__ or not (static or dwell or sync or ramp or job.name.startswith('pear76LiftGroup29.')):
        raise ValueError('expected a 76 mm departure job with assertions')
    sources(job, bundle)
    assert (job/'batch.log').read_text().splitlines()[-1:] == ['observed 3 errors 0']
    proof = checked_hold(job.parent)
    old = job.parent/HOLD_JOB/'vision'
    new = job/'vision'
    raw = (new/'full_shelf_visual_readback.json').read_bytes()
    base = json.loads(checked(old/'full_shelf_visual_readback.json', proof['batch_sha']))
    doc = json.loads(raw)
    assert doc['loaded_product_actors'] == 108 and doc['row_gap3']['counts'] == [36]*3
    assert doc['aligned_stations_sha256'] == base['aligned_stations_sha256']
    assert len(doc['trials']) == 3
    for trial, ref in zip(doc['trials'], base['trials'], strict=True):
        assert 'error' not in trial and trial['disturbance_source'] == 'external_impulse'
        for key in ('case','slot','station','hold','imposed_disturbance','shelf_from_world',
                    'nominal_box_shelf_m','search_box_shelf_m','fixture_audit_only'):
            assert trial[key] == ref[key], key
        view = trial['active_view']
        assert not view['task_success']
        if trial['case'] == 'PearCiderBottle':
            pear = view
        else:
            assert not view['arm_commands'] and not view.get('closure_commands')

    folder, prior = new/'PearCiderBottle_tip', old/'PearCiderBottle_tip'
    report = json.loads((folder/'open.json').read_bytes())
    ref = json.loads(checked(prior/'open.json', proof['open_sha']))
    assert not report['motion_authorized'] and all(pear[k] == v for k,v in report.items())
    for k,v in ref.items():
        if k not in ('status','trace_sha256','neighbor_peak_m'):
            assert report[k] == v, k
    frames = [p for p in prior.glob('*.npz') if p.name not in ('hold76_trace.npz','pad_audit.npz')]
    assert len(frames) == 16 and all((folder/p.name).read_bytes() == p.read_bytes() for p in frames)
    c = json.loads((folder/'recovery_contacts.json').read_bytes())
    end = proof['substeps']
    assert c['supported'] == 108 and c['hz'] == 100 and c['disturbance_steps'] == 800
    assert not c['initial_collisions'] and not c['disturbance_collisions']
    assert c['steps'] == c['touch_history']['observed_steps'] == c['surface']['steps']-800
    assert c['surface']['tests'] > 0
    trace = folder/'hold76_trace.npz'
    checked(trace, report['trace_sha256'])
    with np.load(trace) as z, np.load(prior/'hold76_trace.npz') as ref_trace:
        for k in ref_trace.files:
            a = ref_trace[k]
            val = z[k][:len(a)] if k in ('actual','requested_arm7_drive') else z[k]
            np.testing.assert_array_equal(val, a)
        assert str(z['reference_hold']) == proof['open_sha']
        actual = z['actual'][end:]
        cmd = z['requested_arm7_drive'][end//5:]
        z_last_drive = z['requested_arm7_drive'][end//5-1,:7]
        z_last_actual = z['actual'][end-1,5:12]
        assert len(actual)+end == c['steps'] and len(cmd) == (len(actual)+4)//5
        np.testing.assert_array_equal(actual[:,0], np.arange(len(actual))//5 + end//5 + 1)
        if ramp:
            initial = ref['encoder_trace'][-1][0]
            expected = initial - .00005*np.minimum(6 if firm else 4, np.arange(1,len(cmd)+1))
            np.testing.assert_allclose(cmd[:,7]*.03+.02, expected, atol=1e-12, rtol=0)
            assert (expected >= ref['floor_m']).all()
        else:
            assert (cmd[:,7] == ref_trace['requested_arm7_drive'][-1,7]).all()
    info = dict(ticks=0)
    u = report.get('departure')
    if static:
        assert report['status'] == 'departure_stopped' and u['static_control'] is True
        assert u['static76_sha'] == checked_stop(job.parent)
        assert not (folder/'lifted.npz').exists()
        if report['reason'] == 'diagnostic only: stationary hold completed':
            assert len(actual) == 420 and len(u['steps']) == 84
    elif u:
        assert not u.get('static_control')
    if u is not None:
        assert u['hold76_sha'] == proof['open_sha'] and u['segment_steps'] == 24
        assert ('dwell76_sha' in u) == dwell
        assert ('sync76_sha' in u) == sync
        assert ('ramp76_sha' in u) == ramp
        assert ('firm76_sha' in u) == firm
        assert ('center76_sha' in u) == centered
        assert ('opposite76_sha' in u) == opposite
        assert ('seven76_sha' in u) == seven
    if seven:
        from pear76_hold import checked_opposite
        assert u and u['seven76_sha'] == checked_opposite(job.parent)
    if opposite:
        from pear76_hold import checked_center
        assert u and u['opposite76_sha'] == checked_center(job.parent)
    if centered:
        from pear76_hold import checked_firm
        assert u and u['center76_sha'] == checked_firm(job.parent)
    if firm:
        from pear76_hold import checked_ramp
        assert u and u['firm76_sha'] == checked_ramp(job.parent)
    if ramp:
        assert u and u['ramp76_sha'] == checked_sync(job.parent) and u['floor_m'] == ref['floor_m']
        if len(actual):
            original = json.loads(checked(job.parent/STOP_JOB/'vision/PearCiderBottle_tip/open.json', STOP_OPEN))
            verify_ramp(u, original['departure'])
        if len(actual)>40:
            assert (folder/'preloaded.npz').is_file()
            assert u['preload_fixed']['status']=='visible_target_pose_confirmed'
            assert u['preload_wrist']['status']=='wrist_pose_confirmed_against_offsets'
    if sync:
        assert u and u['sync76_sha'] == checked_dwell(job.parent)
        original = json.loads(checked(job.parent/STOP_JOB/'vision/PearCiderBottle_tip/open.json', STOP_OPEN))
        if len(actual):
            verify_sync(u, original['departure'])
    if dwell:
        assert u and u['dwell76_sha'] == checked_static(job.parent)
        original = json.loads(checked(job.parent/STOP_JOB/'vision/PearCiderBottle_tip/open.json', STOP_OPEN))
        if len(actual):
            verify_dwell(u, original['departure'])
    if len(actual):
        info = inspect_ticks(u, actual, cmd)
        assert info['requested'] == (92 if dwell or ramp else 84)
        if ramp:
            info['preload_ticks'] = min(40,len(actual))
            info['motion_ticks'] = max(0,len(actual)-40)
            info['min_jaw_mm'] = float(1000*actual[:,12:14].min())
            if actual[:,12:14].min()<u['floor_m']:
                info['first']['floor'] = int(np.flatnonzero((actual[:,12:14]<u['floor_m']).any(axis=1))[0])+1
        if dwell:
            info['dwell_ticks'] = min(40,len(actual))
            info['motion_ticks'] = max(0,len(actual)-40)
            info['dwell_peak_ns'] = max((h['peak_ns'] for v in u['support_audit_only'][:40]
                                         for h in v['deck']), default=None)
        # Recompute the eased segments from the endpoints on both trajectories.
        for key in ('measured','drive'):
            path = np.asarray(u[key]['path'])
            origin = np.asarray(u[key]['origin'])
            if dwell or ramp:
                path = path[8:]
            if centered:
                path = path + center_shift() if opposite else path - center_shift()
            if static:
                np.testing.assert_array_equal(path, np.broadcast_to(origin, (72,7)))
                if key == 'drive':
                    np.testing.assert_array_equal(origin, z_last_drive)
                else:
                    np.testing.assert_array_equal(origin, z_last_actual)
            nodes = path[23::24]
            start = np.vstack([origin,nodes[:-1]])
            t = np.arange(1,25)/24
            curve = start[:,None,:]+(t*t*(3-2*t))[None,:,None]*(nodes-start)[:,None,:]
            if sync or ramp:
                for axis in (range(7) if seven else (1,5)):
                    curve[0,:,axis] = origin[axis]+(3*t**4-2*t**6)*(nodes[0,axis]-origin[axis])
            np.testing.assert_allclose(path,curve.reshape(-1,7),atol=1e-12,rtol=0)
        info['peak_N'] = float(actual[:,14:].max()*100)
        info['first_clear_tick'] = next((v['tick'] for v in u['support_audit_only'] if not v['deck']),None)
        if static:
            info['stationary'] = True
            info['deck_peak_ns'] = max((h['peak_ns'] for v in u['support_audit_only']
                                        for h in v['deck']),default=None)
    if report['status'] == 'lift_only':
        assert not report.get('reason') and u['status'] == 'lift_only'
        total = 92 if dwell or ramp else 84
        assert len(actual) == total*5 and len(u['steps']) == total and not info['first']
        assert not c['surface']['hits'] and report['neighbor_peak_m'] <= .0015
        assert info['peak_N'] <= 50 and (actual[:,14:] > 0).all()
        assert all(h['kind']=='arm_target' and
                   {'l_gripper_finger_link','r_gripper_finger_link'}.intersection(h['pair'])
                   for h in c['hits'])
        assert u['last']['continuous_clear_substeps'] >= 40 and .006 <= u['last']['rise_m'] <= .012
        assert (folder/'lifted.npz').is_file()
    else:
        assert report['status'] == 'departure_stopped' and report['reason']
    return dict(status=report['status'], reason=report.get('reason'), recovery_passed=False,
                departure=info, surface=c['surface'], neighbor_mm=1000*report['neighbor_peak_m'],
                trace_sha256=report['trace_sha256'], sha256=hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    import sys
    print(json.dumps(review(Path.cwd(),sys.argv[1]),allow_nan=False))
