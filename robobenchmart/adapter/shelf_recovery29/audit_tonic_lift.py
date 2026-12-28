"""Read-only check of the 9 mm departure; never credits a recovery."""
import hashlib
import json
import numpy as np


def require(ok, label):
    if not ok:
        raise ValueError(label)


def fingers(row):
    require(set(row['forces']) == {'left','right'}, 'finger count')
    for f in row['forces'].values():
        vector = np.asarray(f['force_world_n'])
        require(vector.shape == (3,) and abs(np.linalg.norm(vector)-f['force_n']) < 1e-5
                and .5 <= f['force_n'] <= 50 and 0 <= f['opening_axis_angle_deg'] <= 85
                and f['passes_grasp_check'] is True, 'finger')


def preload_origin(report, ref):
    rows = report['preload']
    require(len(rows) == 16 and report['preload_contacts'] == [2]*80, 'preload ticks')
    original = np.asarray(ref['encoder_trace'][-1][1:3])
    for i, row in enumerate(rows,1):
        target = ref['encoder_trace'][-1][0] - .00005*min(i,6)
        jaws = np.asarray(row['jaws'])
        require(row['command_m'] == target and ref['floor_m'] <= target <= .036
                and jaws.shape == (2,) and abs(jaws-original).max() <= .0015
                and .00065 <= min(jaws-target) <= max(jaws-target) <= .0015
                and abs(jaws[0]-jaws[1]) <= .0015, 'preload tracking')
        fingers(row)
    return jaws


def inspect(report, ref, contacts, *, preload=False):
    require('reason' not in report, report.get('reason'))
    require(all(report[k] == v for k, v in ref.items() if k != 'neighbor_peak_m')
            and 0 <= report['neighbor_peak_m'] <= .0015, 'closure or neighbor')
    require(('preload' in report) == ('preload_contacts' in report) == preload, 'version')
    jaws = preload_origin(report, ref) if preload else np.array(ref['encoder_trace'][-1][1:3])
    first = 6005 if preload else 5925
    t = report['departure']
    require(t['status'] == 'lift_only' and t['fixed']['status'] == 'visible_target_pose_confirmed'
            and t['wrist']['status'] == 'wrist_pose_confirmed_against_offsets', 'phase')
    deltas = []
    for key in ('drive', 'measured'):
        record = t[key]
        path, origin = np.array(record['path']), np.array(record['origin'])
        require(origin.shape == (7,) and path.shape == (len(path), 7)
                and 1 <= len(path) <= 300, key)
        v = np.diff(np.vstack([origin, path]), axis=0) * 20
        require(abs(v).max() <= .9 and abs(np.diff(np.vstack([np.zeros(7), v, np.zeros(7)]),
                axis=0)).max()*20 <= 2.5, 'dynamics')
        require(record['shelf_arm_frames']['status'] == 'shelf_arm_frames_passed'
                and [p['lateral_mm'] for p in record['payload']] == [0, 1, -1]
                and all(p['samples'] > 0 for p in record['payload']), 'sweeps')
        deltas.append(path-origin)
    require(deltas[0].shape == deltas[1].shape and abs(deltas[0]-deltas[1]).max() < 1e-12
            and abs(origin-np.array(t['drive']['origin'])).max() <= .004, 'drive offset')
    n = 5*(len(path)+12)
    require(len(t['steps']) == n//5 and t['substeps'] == n and t['contacts'] == [2]*n
            and ref['peak_ns'] <= t['peak_ns'] <= .5, 'contact history')
    hits = contacts['hits']
    require(contacts['steps'] == first+n and len(hits) == 2
            and {h['pair'][0] for h in hits} == {'l_gripper_finger_link','r_gripper_finger_link'}
            and all(h['kind'] == 'arm_target' and 'TonicWaterCan:0:1:6:0' in h['pair'][1]
                    and h['last'] == first+n for h in hits), 'unexpected contacts')
    for i, step in enumerate(t['steps']):
        m = step['audit']
        require(m['substep'] == 5*(i+1) and len(step['arm']) == 7 and len(step['jaws']) == 2
                and abs(step['arm']-path[min(i,len(path)-1)]).max() <= .004
                and abs(step['jaws']-jaws).max() <= .0015, 'tracking')
        fingers(step)
    require(m == t['last'] and not m['touching_deck'] and 40 <= m['continuous_clear_substeps'] <= n
            and .006 <= m['rise_m'] <= .012, 'clearance')
    return dict(status='lift_only', rise_mm=1000*m['rise_m'], peak_n=100*t['peak_ns'],
                clear_ticks=m['continuous_clear_substeps'])


def check(parent, *, preload=False):
    sub = 'vision/TonicWaterCan_tip'
    job = parent/('tonicPreload29.zHZeQ4lW' if preload else 'tonicLift29.9ntWIBPJ')
    d = job/sub
    if preload:
        from audit_multi_pose import sources, checked
        sources(job,'2c39e1324d42096a469b049e8019ca3687a63daf3e2625400c97fa609a47181b')
        checked(d/'closed.npz','c26c85cd6424854171fec0f8bbe3848961e042e3f4589a19fa5d40baa602a7c1')
    raw = (parent/'tonicClose29.VENx5ECv'/sub/'open.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() ==
            'dc7cba35605ea3b562fb6bc53664f2fbe52b65d0e3528f8e45717bc59b68ce6e', 'reference')
    result = inspect(json.loads((d/'open.json').read_bytes()), json.loads(raw),
                     json.loads((d/'recovery_contacts.json').read_bytes()),preload=preload)
    with np.load(d/'closed.npz',allow_pickle=False) as closed:
        for name in (['preloaded','lifted'] if preload else ['lifted']):
            with np.load(d/(name+'.npz'),allow_pickle=False) as frames:
                require(set(frames.files)==set(closed.files) and all(
                    frames[k].size and frames[k].shape==closed[k].shape for k in closed.files), 'capture')
    return result
