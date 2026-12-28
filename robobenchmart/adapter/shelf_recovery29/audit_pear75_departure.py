"""Read-only comparison of the 75 mm linear and eased departures."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_multi_pose import sources
from pear75 import checked_hold


def inspect_ticks(trial, actual, commands):
    n = len(actual)
    assert n and len(commands) == (n+4)//5
    assert len(trial['contacts']) == len(trial['support_audit_only']) == n
    assert trial['substeps'] in (n-1, n)
    assert np.isfinite(actual).all() and np.isfinite(commands).all()
    path = np.array(trial['drive']['path'])
    assert 0 < len(path) <= 300 and len(commands) <= len(path)+12
    request = np.vstack((path, np.repeat(path[-1:], 12, axis=0)))
    np.testing.assert_array_equal(request[:len(commands)], commands[:, :7])
    for key in ('drive', 'measured'):
        route = trial[key]
        assert route['shelf_arm_frames']['status'] == 'shelf_arm_frames_passed'
        assert [v['lateral_mm'] for v in route['payload']] == [0, 1, -1]
    assert trial['fixed']['status'] == 'visible_target_pose_confirmed'
    assert trial['wrist']['status'] == 'wrist_pose_confirmed_against_offsets'
    first = {}
    loads = []
    for j, row in enumerate(trial['support_audit_only'], 1):
        assert row['tick'] == j
        forces = [row['forces'][side] for side in ('left','right')]
        load = [x['force_n'] for x in forces]
        assert np.isfinite(load).all()
        loads.append(load)
        if min(load) < .35 or max(load) > 50:
            first.setdefault('force_window', j)
        if trial['contacts'][j-1] != 2:
            first.setdefault('pad_loss', j)
        if not all(x['passes_grasp_check'] for x in forces):
            first.setdefault('grasp_check', j)
        for hit in row['deck']:
            ref = hit['initial_ns']
            if ref is None or row['clear_before'] >= 3 or hit['peak_ns'] > ref+.015:
                first.setdefault('deck', j)
        if j%5 == 0:
            q = actual[j-1, 5:12]
            if abs(q - np.asarray(trial['measured']['path'][min(j//5,len(path))-1])).max() > .004:
                first.setdefault('tracking', j)
    return dict(ticks=n, first=first, last=trial['last'], final_support=trial['support_audit_only'][-1],
                pad_peak_N=np.max(loads, axis=0).tolist(), requested=len(request))


def compare_paths(prior, trial, *, phased=False, lead=False, dwell=False, lag=False, sync=False, cubic=False, side=False, rise=False, ramp=False, late=False, flex=False):
    assert not flex or late
    assert not late or ramp
    assert not ramp or (side and not rise and not dwell)
    assert not rise or side
    assert not side or cubic
    assert not (lead or lag or sync or cubic) or phased
    assert sum((lead,lag,dwell,sync,cubic))<=1
    assert trial['segment_steps']==24
    for key in ('drive','measured'):
        start = np.array(prior[key]['origin'])
        np.testing.assert_array_equal(start, trial[key]['origin'])
        nodes = np.array(prior[key]['path'])[5::6]
        assert nodes.shape==(3,7)
        origin = np.vstack((start,nodes[:-1]))
        t = np.arange(1,25,dtype=float)/24
        path = origin[:,None,:]+(t*t*(3-2*t))[None,:,None]*(nodes-origin)[:,None,:]
        if phased:
            x=t**2
            if flex:
                x=.36*t**2+1.28*t**3-.64*t**4
            path[0,:,5]=start[5]+(nodes[0,5]-start[5])*x**2*(3-2*x)
        if sync:
            path[0,:,1]=start[1]+(nodes[0,1]-start[1])*(3*t**4-2*t**6)
        if cubic:
            path[0,:,1]=start[1]+(nodes[0,1]-start[1])*(3*t**6-2*t**9)
        if side:
            pulse=729./16.*(t**4-2.*t**5+t**6)
            if late:
                pulse+=12.*(4./3.)**6*(t**6-2*t**7+t**8)
            correction=np.array([11515,234481,90969,-461241,50473,221843,-178106])*1.e-9
            if rise:
                correction+=np.array([-89072,-346168,247977,-126833,146308,498494,-250771])*1.e-9
            path[0]+=pulse[:,None]*correction
        if lead or lag:
            x=1.65*t-.65*t**2 if lead else .35*t+.65*t**2
            path[0,:,1]=start[1]+(nodes[0,1]-start[1])*x**2*(3-2*x)
        expected=path.reshape(-1,7)
        if dwell or ramp:
            expected=np.vstack((np.tile(start,(16,1)),expected))
        np.testing.assert_allclose(expected,trial[key]['path'],atol=1e-12,rtol=0)


def review(parent, *, eased=False, phased=False, lead=False, stationary=False, dwell=False, lag=False, sync=False, cubic=False, side=False, rise=False, ramp=False, late=False, flex=False):
    base = parent/'pear75LiftGroup29.wGUMkqCN'
    if phased and not eased:
        raise ValueError('phase branch requires the eased reference')
    job = parent/'pear75EaseGroup29.3SmQdZ80' if eased else base
    if phased:
        job = parent/'pear75PhaseGroup29.UD2eZB79'
    if lead:
        assert phased
        job = parent/'pear75LeadGroup29.dkLEZAG6'
    if stationary:
        assert eased and not phased and not lead
        job = parent/'pear75StaticGroup29.M7YoOBpd'
    if dwell:
        assert phased and not lead and not stationary
        job = parent/'pear75DwellGroup29.m5mZPiF9'
    if lag:
        assert phased and not (lead or dwell or stationary)
        job = parent/'pear75LagGroup29.29KM62ac'
    if sync:
        assert phased and not (lead or dwell or stationary or lag)
        job = parent/'pear75SyncGroup29.fWwIaTp3'
    if cubic:
        assert phased and not (lead or dwell or stationary or lag or sync)
        job = parent/'pear75CubicGroup29.5pvM7HDH'
    if side:
        assert cubic
        job = parent/'pear75SideGroup29.owPkx3Ou'
    if rise:
        assert side
        job = parent/'pear75RiseGroup29.oJ9bQjj7'
    if ramp:
        assert side and not rise
        job = parent/'pear75RampGroup29.qDeAxNJT'
    if late:
        assert ramp
        job = parent/'pear75LateGroup29.ojSh8SZu'
    if flex:
        assert late
        job = parent/'pear75FlexGroup29.2MhZy7qa'
    if not __debug__ or (job/'batch.log').read_text().splitlines()[-1:] != ['observed 3 errors 0']:
        raise ValueError('incomplete departure batch')
    sources(job,'7933a87345034406877347b58d490959f889cbfaeb9579704a540edb09115d33' if flex else
                'ceb9c255fd65e73b304539db983ff46c7ad5fa4ef20f2594b93e8783f162b80a' if late else
                'f86cb32c876d83595ddd1917dbe09e98743fda6e15eb2e4f70311d05c87f69c3' if ramp else
                'bdcc01190ed9a5298fb6b1f966150fb826f39c4b3c957afc4a7a497be80f9916' if rise else
                '8e724ce90de722b8434b8fb21329fdcab1f1ff0d7fce27dfba1ef58d3edf54f7' if side else
                '3324d0a43c56b31983f0254c88baf35de2efada4b360071aa256c9b58a3ab8f1' if cubic else
                'c09c571eede785c33da5fc2442e0878db58034aa09c420d56d89d57389c06041' if sync else
                'dd87145608589b488fb439bad699ec91f42e34a437c424a3cff420c581d9018d' if lag else
                '9ce2d8172efd0b5866bc6ad8bf0ee902f9b036477428442937267de7e5369983' if dwell else
                '4c355a8cca4a39ece63754c5dd8fecb4c7de1f52769a80cf53618006ff105d40' if stationary else
                '0fdab2a4507f4832f33585ca0911440bfa6c5171fcdc903b76e229db2680bc3f' if lead else
                'e957aa80e4ec3a751869090ed16523744c252eca5863e10dbbfd11addb100984' if phased else
                '88e8ef1623d63b0094d0b45d000528eaf211875b0c8f9e5d6092521c7c2b6b03' if eased else
                'ea6df23e5854cef8d0aa2a4556cd6da61541c344a5f07c828b639ca3e84982fb')
    proof = checked_hold(parent)
    old = parent/'pear75HoldGroup29.0Ocs0VwU/vision'
    folder = job/'vision'
    name = 'full_shelf_visual_readback.json'
    raw = (folder/name).read_bytes()
    doc, ref = json.loads(raw), json.loads((old/name).read_bytes())
    assert doc['loaded_product_actors'] == 108 and doc['row_gap3']['counts'] == [36]*3
    assert doc['aligned_stations_sha256'] == ref['aligned_stations_sha256']
    for t, prior in zip(doc['trials'],ref['trials'],strict=True):
        assert 'error' not in t and t['disturbance_source']=='external_impulse'
        assert all(t[k]==prior[k] for k in ('case','slot','station','hold','imposed_disturbance','shelf_from_world'))
        assert not t['active_view']['task_success']
        if t['case'] == 'PearCiderBottle':
            view = t['active_view']
        else:
            assert not t['active_view']['arm_commands']
    folder, old = folder/'PearCiderBottle_tip', old/'PearCiderBottle_tip'
    r = json.loads((folder/'open.json').read_bytes())
    c = json.loads((folder/'recovery_contacts.json').read_bytes())
    prior = json.loads((old/'open.json').read_bytes())
    assert all(view[k]==v for k,v in r.items()) and not r['motion_authorized']
    assert all(r[k]==v for k,v in prior.items() if k not in ('status','neighbor_peak_m'))
    for f in old.glob('*.npz'):
        if f.name not in ('hold75_trace.npz','pad_audit.npz'):
            assert (folder/f.name).read_bytes()==f.read_bytes()
    u = r['departure']
    assert u['hold75_sha']==proof['open_sha']
    if flex:
        from pear75 import checked_late_stop
        assert u['flex75_sha']==checked_late_stop(parent)
    else:
        assert 'flex75_sha' not in u
    if late:
        from pear75 import checked_ramp_stop
        assert u['late75_sha']==checked_ramp_stop(parent)
    else:
        assert 'late75_sha' not in u
    if ramp:
        from pear75 import checked_rise_stop
        assert u['ramp75_sha']==checked_rise_stop(parent) and u['floor_m']==prior['floor_m']
    else:
        assert 'ramp75_sha' not in u
    if dwell:
        from pear75 import checked_static_stop
        assert u['dwell75_sha']==checked_static_stop(parent)
    else:
        assert 'dwell75_sha' not in u
    if stationary:
        from pear75 import checked_phase_stop
        assert u['static_control'] is True and u['static75_sha']==checked_phase_stop(parent)
        assert r['status']=='departure_stopped' and not (folder/'lifted.npz').exists()
        reference=json.loads((base/'vision/PearCiderBottle_tip/open.json').read_bytes())['departure']
        # A stationary path can be rejected at the midpoint before the drive sweep exists.
        stopped_in_plan = u['status']=='planning' and 'drive' not in u
        if stopped_in_plan:
            assert r['reason'].startswith('payload sweep step 72: new or non-separating contact ')
            assert not u['steps'] and 'substeps' not in u and 'payload' not in u['measured']
            assert u['measured']['shelf_arm_frames']['status']=='shelf_arm_frames_passed'
        for key in (('measured',) if stopped_in_plan else ('measured','drive')):
            origin=reference[key]['origin']
            np.testing.assert_array_equal(u[key]['origin'],origin)
            np.testing.assert_array_equal(u[key]['path'],np.tile(origin,(72,1)))
    else:
        assert 'static75_sha' not in u and not u.get('static_control')
    if lag:
        from pear75 import checked_dwell_stop
        assert u['lag75_sha']==checked_dwell_stop(parent)
    else:
        assert 'lag75_sha' not in u
    if sync:
        from pear75 import checked_lag_stop
        assert u['sync75_sha']==checked_lag_stop(parent)
    else:
        assert 'sync75_sha' not in u
    if cubic:
        from pear75 import checked_sync_stop
        assert u['cubic75_sha']==checked_sync_stop(parent)
    else:
        assert 'cubic75_sha' not in u
    if side:
        from pear75 import checked_cubic_stop
        assert u['side75_sha']==checked_cubic_stop(parent)
    else:
        assert 'side75_sha' not in u
    if rise:
        from pear75 import checked_side_stop
        assert u['rise75_sha']==checked_side_stop(parent)
    else:
        assert 'rise75_sha' not in u
    if lead:
        from pear75 import checked_phase_stop
        assert u['lead75_sha']==checked_phase_stop(parent)
    else:
        assert 'lead75_sha' not in u
    assert c['disturbance_steps']==800 and c['hz']==100 and c['supported']==108
    assert not c['initial_collisions'] and not c['disturbance_collisions']
    assert c['surface']['steps']==c['steps']+800 and c['touch_history']['observed_steps']==c['steps']
    with np.load(folder/'hold75_trace.npz') as a, np.load(old/'hold75_trace.npz') as b:
        for k in b.files:
            if k in ('requested_arm7_drive','actual'):
                np.testing.assert_array_equal(a[k][:len(b[k])],b[k])
            else:
                np.testing.assert_array_equal(a[k],b[k])
        end = proof['substeps']
        assert len(a['actual'])==c['steps']
        cmds = a['requested_arm7_drive'][end//5:]
        ticks = a['actual'][end:]
        np.testing.assert_array_equal(ticks[:,0],np.arange(len(ticks))//5+end//5+1)
        if ramp:
            base_cmd=prior['encoder_trace'][-1][0]
            expected=base_cmd-np.minimum(np.arange(1,len(cmds)+1),6)*.00005
            np.testing.assert_allclose(cmds[:,7]*.03+.02,expected,atol=1e-12,rtol=0)
            assert (expected>=u['floor_m']).all()
            if len(ticks)>80:
                assert (folder/'preloaded.npz').is_file()
                assert u['preload_fixed']['status']=='visible_target_pose_confirmed'
                assert u['preload_wrist']['status']=='wrist_pose_confirmed_against_offsets'
        else:
            assert (cmds[:,7]==b['requested_arm7_drive'][-1,7]).all()
    info = inspect_ticks(u,ticks,cmds) if len(ticks) else dict(ticks=0)
    if eased:
        from pear75 import checked_departure_stop
        assert u['ease75_sha']==checked_departure_stop(parent)
        if phased:
            from pear75 import checked_ease_stop
            assert u['phase75_sha']==checked_ease_stop(parent)
        else:
            assert 'phase75_sha' not in u
        if stationary and stopped_in_plan:
            assert not len(ticks) and not len(cmds) and c['steps']==5430
            info.update(rejected_in_plan=True, probe=72)
        elif stationary:
            assert len(ticks) and info['requested']==84
            np.testing.assert_array_equal(cmds,np.tile(np.r_[u['drive']['origin'],cmds[0,7]],(len(cmds),1)))
            if r['reason']=='diagnostic only: stationary hold completed':
                assert len(ticks)==420 and len(u['steps'])==84 and not info['first']
        elif len(ticks):
            linear = json.loads((base/'vision/PearCiderBottle_tip/open.json').read_bytes())
            compare_paths(linear['departure'],u,phased=phased,lead=lead,dwell=dwell,lag=lag,sync=sync,cubic=cubic,side=side,rise=rise,ramp=ramp,late=late,flex=flex)
            assert info['requested']==(100 if dwell or ramp else 84)
            if dwell or ramp:
                count=min(16,len(cmds))
                np.testing.assert_array_equal(cmds[:count,:7],np.tile(u['drive']['origin'],(count,1)))
                info['preload_ticks' if ramp else 'dwell_ticks']=min(80,len(ticks))
            if ramp:
                ref=parent/'pear75SideGroup29.owPkx3Ou/vision/PearCiderBottle_tip/open.json'
                origin=json.loads(ref.read_bytes())['departure']['support_audit_only'][0]['deck']
                assert u['support_audit_only'][0]['deck'][0]['initial_ns']==origin[0]['initial_ns']
                if info['first']:
                    assert not r['status']=='lift_only'
                info['first_floor']=next((i+1 for i,row in enumerate(ticks) if min(row[12:14])<u['floor_m']),None)
                assert not info['first_floor'] or r['status']=='departure_stopped'
    if r['status']=='lift_only':
        assert not r.get('reason') and u['status']=='lift_only'
        assert len(ticks)==5*info['requested'] and len(u['steps'])==info['requested']
        assert not c['surface']['hits'] and not info['first']
        assert all(hit['kind']=='arm_target' for hit in c['hits']) and r['neighbor_peak_m']<=.0015
        assert u['last']['continuous_clear_substeps']>=40 and .006<=u['last']['rise_m']<=.012
    else:
        assert r['status']=='departure_stopped' and r['reason']
    return dict(status=r['status'], reason=r.get('reason'), recovery_passed=False, departure=info,
                surface=c['surface'], neighbor_mm=1000*r['neighbor_peak_m'], sha256=hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    print(json.dumps(review(Path.cwd()),allow_nan=False))
