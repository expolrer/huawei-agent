"""Verify the two matched pear closure trials, never authorize recovery."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_berry_slow import sweep_verdict
from audit_multi_pose import checked, sources
from audit_pear_open import review as open_review


def check_hold(report, contacts, offset):
    n = report['closure_commands']
    ticks = report['closure_pad_counts']
    trace = report['encoder_trace']
    widths = np.asarray(report['predicted_m'])
    assert widths.shape == (3, 2) and np.isfinite(widths).all()
    assert np.all((widths >= .025) & (widths < .034))
    floor = max(widths.max() - .0014, widths.min())
    assert abs(floor - report['floor_m']) < 1e-10
    assert 8 <= n <= 100 and len(trace) == n and len(ticks) == 5*n
    assert all(x in (0, 1, 2) for x in ticks) and ticks[-40:] == [2]*40
    assert 0 < report['peak_ns'] <= .5 and 0 <= report['neighbor_peak_m'] <= .0015
    previous = .034
    for i, (cmd, left, right, hold) in enumerate(trace):
        expected = previous if i >= n-8 else max(floor, previous - .00005)
        assert hold is (i >= n-8) and abs(cmd - expected) < 1e-8
        assert np.isfinite([left, right, cmd]).all()
        assert max(abs(left-cmd), abs(right-cmd), abs(left-right)) <= .0015
        if hold:
            assert min(left, right) - cmd >= .00065
        previous = cmd
    end = offset + 5*n
    assert end == contacts['steps'] == report['substeps'] == contacts['touch_history']['observed_steps']
    assert contacts['supported'] == 108 and contacts['hz'] == 100 and contacts['disturbance_steps'] == 800
    assert not contacts['initial_collisions'] and not contacts['disturbance_collisions']
    assert contacts['surface']['steps'] == end + 800
    assert contacts['surface']['tests'] > 0 and not contacts['surface']['hits']
    pads = {'l_gripper_finger_link', 'r_gripper_finger_link'}
    for hit in contacts['hits']:
        assert hit['kind'] == 'arm_target' and any('PearCiderBottle:' in v for v in hit['pair'])
        finger, = pads.intersection(hit['pair'])
        pads.remove(finger)
        assert offset < hit['first'] <= end-39 and hit['last'] == end
    assert not pads and contacts['touch_history']['first_touch'] > offset
    return end


def check_trace75(z, report, station, calibration, *, band76=False):
    approach = 1026 if band76 else 1025
    route_end = approach-8
    offset = 5*approach
    n = report['closure_commands']
    fields = ['command_1based', *station['locked_joints'], *station['arm_joints'],
              'l_gripper_finger_joint', 'r_gripper_finger_joint', 'left_ns', 'right_ns']
    assert z['actual_fields'].tolist() == fields
    assert int(z['sim_hz']) == 100 and abs(float(z['control_s'])-.05) < 1e-7
    assert str(z['reference_open']) == report['open_sha']
    q0, cmd, a = z['initial_q'], z['requested_arm7_drive'], z['actual']
    assert q0.shape == (13,) and cmd.shape == (approach+n, 8) and a.shape == (5*len(cmd), 16)
    assert all(np.isfinite(x).all() for x in (q0, cmd, a))
    np.testing.assert_array_equal(a[:, 0], np.repeat(np.arange(1, len(cmd)+1), 5))
    np.testing.assert_allclose(q0[4:11], station['arm_reference_rad'], atol=.00025, rtol=0)
    assert abs(q0[3]-station['lift_reference_m']) < .00025
    route = np.ascontiguousarray(cmd[:route_end, :7])
    assert hashlib.sha256(route.tobytes()).hexdigest() == report['sweeps'][0]['route_sha256']
    assert (cmd[route_end:, :7] == route[-1]).all()
    drives = [x['drive'] for x in calibration['readback']]
    assert len(drives) == 88
    np.testing.assert_allclose(cmd[:approach, 7], np.pad(drives, (0, approach-88), mode='edge'), atol=1e-8, rtol=0)
    actual = a[4::5]
    widths = .02 + .03*cmd[:, 7]
    arm_err = abs(actual[:, 5:12]-cmd[:, :7]).max(axis=1)
    jaw_err = abs(actual[:, 12:14]-widths[:, None]).max(axis=1)
    assert arm_err.max() <= .025 and arm_err[approach-1:].max() <= .004
    assert jaw_err[:40].max() <= .00042 and jaw_err[40:approach].max() <= .000287
    assert abs(arm_err[approach-1]-report['tracking_rad']) < 1e-8
    assert abs(jaw_err[approach-1]-report['jaw_error_m']) < 1e-8
    trace = np.asarray(report['encoder_trace'])
    np.testing.assert_allclose(widths[approach:], trace[:, 0], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(actual[approach:, 12:14], trace[:, 1:3])
    forces = a[:, 14:]*100
    assert (forces >= 0).all() and forces.max() <= 50 and not forces[:offset].any()
    assert (forces[-40:] > 0).all()
    assert abs(forces.max()-100*report['peak_ns']) < 1e-6
    np.testing.assert_array_equal((forces[offset:] > 0).sum(axis=1), report['closure_pad_counts'])
    return dict(max_arm_rad=float(arm_err.max()), pad_peaks_N=forces.max(axis=0).tolist())


def review(parent, *, reverse=True, band75=False, hold76=None):
    if not __debug__:
        raise RuntimeError('assertions required')
    if hold76 is not None:
        from pear76_hold import OPEN_JOB, checked_open
        assert not reverse and not band75
        job, digest = hold76
        assert job.parent == parent and job.name.startswith('pear76HoldGroup29.')
        sources(job, digest)
        prior = parent/OPEN_JOB
    elif band75:
        assert not reverse
        job = parent/'pear75HoldGroup29.0Ocs0VwU'
        prior = parent/'pear75OpenGroup29.Hp3hgDG1'
        sources(job, '7a1a9f267eb183d8cf9983a423c7f45a528a77a1d139e7375277331195a0c4d3')
    elif reverse:
        job = parent/'pearReverseCloseGroup29.TKuHKJk2'
        prior = parent/'pearReverseGroup29.NG7kcJYb'
        sources(job, '07b4551ac8422bf78ba1c4a259d75f9aefe10228dc0be094f913fcecec5258ce')
    else:
        job = parent/'pearSlowCloseGroup29.qQjemVq9'
        prior = parent/'pearSlowOpenGroup29.Qq9rpX8O'
        sources(job, '24cad0b203db3b876820a754ae0abf3cde1de58e4e94ac6dc0f77071849eb66a')
    assert (job/'batch.log').read_text().splitlines()[-1] == 'observed 3 errors 0'
    proof = (checked_open(parent) if hold76 is not None else
             open_review(parent, slow=True, reverse=reverse, band75=band75))
    if band75:
        assert proof['sha256'] == '4213878d309846b725edb626cba36cc7fdbca2a6b8b53407b749ebff55aeebf1'
    name = 'vision/full_shelf_visual_readback.json'
    base = json.loads(checked(prior/name, proof['sha256']))
    raw = (job/name).read_bytes()
    doc = json.loads(raw)
    assert doc['loaded_product_actors'] == 108 and doc['row_gap3']['counts'] == [36]*3
    assert doc['aligned_stations_sha256'] == base['aligned_stations_sha256']
    assert len(doc['trials']) == 3
    for t, ref in zip(doc['trials'], base['trials'], strict=True):
        assert 'error' not in t and t['disturbance_source'] == 'external_impulse'
        for key in ('case', 'slot', 'station', 'hold', 'imposed_disturbance', 'shelf_from_world',
                    'nominal_box_shelf_m', 'search_box_shelf_m'):
            assert t[key] == ref[key], key
        view = t['active_view']
        assert not view['task_success']
        if hold76 is not None:
            assert t['fixture_audit_only'] == ref['fixture_audit_only']
        if t['case'] != 'PearCiderBottle':
            assert not view['arm_commands'] and not view.get('closure_commands')
            continue
        folder = job/'vision/PearCiderBottle_tip'
        old = prior/'vision'/folder.name
        frames = [p for p in old.glob('*.npz') if p.name not in ('pad_audit.npz','open76_trace.npz')]
        assert len(frames) == 15 and all((folder/f.name).read_bytes() == f.read_bytes() for f in frames)
        packet = (folder/'open.json').read_bytes()
        r = json.loads(packet)
        assert r['status'] == 'encoder_hold_only' and not r.get('reason') and not r['motion_authorized']
        assert r['open_sha'] == proof['sha256'] and all(view[k] == v for k,v in r.items())
        for key, value in json.loads((old/'open.json').read_bytes()).items():
            if hold76 is not None and key == 'trace_sha256':
                assert value == proof['trace']
                continue
            if key not in ('status', 'closure_commands', 'neighbor_peak_m'):
                assert r[key] == value, key
        c = json.loads((folder/'recovery_contacts.json').read_bytes())
        assert view['contact_verdict'] == sweep_verdict(c)
        offset = 5125 if band75 else (5395 if reverse else 5100)
        if hold76 is not None:
            offset = 5130
        assert 5*r['arm_commands'] == offset
        end = check_hold(r, c, offset)
        with np.load(folder/'closed.npz', allow_pickle=False) as z:
            assert z.files and all(z[k].size for k in z.files)
        with np.load(folder/'pad_audit.npz') as z, np.load(old/'pad_audit.npz') as o:
            assert z['poses'].shape == (end, 3, 4, 4) and z['gaps'].shape == (end, 2)
            assert np.array_equal(z['poses'][:offset], o['poses'])
            assert np.array_equal(z['gaps'][:offset], o['gaps'], equal_nan=True)
            assert np.isfinite(z['gaps'][-40:]).all()
        result = dict(open_sha=hashlib.sha256(packet).hexdigest(), batch_sha=hashlib.sha256(raw).hexdigest(),
                      substeps=end, closure_commands=r['closure_commands'], peak_N=100*r['peak_ns'],
                      neighbor_mm=1000*r['neighbor_peak_m'], recovery_passed=False)
        if hold76 is not None:
            from pear_plan import slow76
            calibration, summary = slow76(parent)
            assert r['stationary'] == summary and not c['passed'] and not c['recovery_only_passed']
            new_trace = folder/'hold76_trace.npz'
            checked(new_trace, r['trace_sha256'])
            with np.load(new_trace, allow_pickle=False) as z, np.load(old/'open76_trace.npz', allow_pickle=False) as o:
                for field in ('initial_q','route','drives','actual_fields','reference_sweep'):
                    np.testing.assert_array_equal(z[field], o[field])
                np.testing.assert_array_equal(z['actual'][:offset], o['actual'])
                np.testing.assert_array_equal(z['requested_arm7_drive'][:1026], o['requested_arm7_drive'])
                result.update(check_trace75(z, r, t['station'], calibration, band76=True),
                              trace_sha256=r['trace_sha256'])
        if band75:
            calibration = json.loads(checked(parent/'pear75SlowGroup29.tP2n77OI/vision/PearCiderBottle_tip/calibration.json',
                                             '1cb3c0992db8081a3a8aef22d119dff09cf14f652cbf619bc8963f2931ba1421'))
            with np.load(folder/'hold75_trace.npz', allow_pickle=False) as z:
                result.update(check_trace75(z, r, t['station'], calibration))
    return result


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--band75']:
        print(json.dumps(review(Path.cwd(), reverse=False, band75=True), allow_nan=False))
    else:
        print(review(Path.cwd(), reverse=False))
        print(review(Path.cwd()))
