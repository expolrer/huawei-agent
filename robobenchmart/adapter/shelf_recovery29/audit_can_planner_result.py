"""Post-run only. Never authorize motion from a virtual jaw screen."""
import hashlib
import json
from pathlib import Path

from audit_shape_falls import inspect_trial


def candidates(view):
    if (view.get('motion_authorized') is not False or view.get('arm_commands') != 0
            or view.get('closure_commands') != 0 or view.get('status') != 'screen_only'):
        raise ValueError('not a completed no-motion screen')
    routes = view['routes']
    if sorted(r[0] for r in routes) != [-1, 1]:
        raise ValueError('missing or duplicate approach direction')
    result = {}
    for route in routes:
        side = int(route[0])
        if tuple(route[1:3]) != (24, 0) or len(route) != 4:
            result[side] = ['IK rejected', route[1:]]
            continue
        row = route[3]
        if row['status'] == 'rejected' and row['reason']:
            result[side] = ['rejected', row['reason']]
            continue
        pads = row['pad_checks']
        if not (row['status'] == 'approach_and_pads_screened'
                and row['shelf_arm_frames']['status'] == 'shelf_arm_frames_passed'
                and row['probes'] >= 2*461 and row['probes'] % 2 == 0
                and 0 <= row['fk_delta_m'] <= .0005
                and [p['offset_mm'] for p in pads] == [0, 1, -1]
                and all(p['status'] == 'bilateral_pads' and p['sampled_jaw_positions'] > 0
                        and 'first_conflict' not in p and 0 <= p['max_depth_m'] <= .003
                        for p in pads)):
            raise ValueError('incomplete route or contact evidence')
        result[side] = ['screen_only', row['probes'], max(p['max_depth_m'] for p in pads)]
    return result


def audit(vision, root, sku, index):
    if sku == 'BlackCoffeeCan' and type(index) is int and 0 <= index < 5:
        from coffee_reference import PACKETS
        source, digest = 'canPoses29.mjScBIzb', PACKETS[index]
    elif sku == 'TonicWaterCan' and index == 0:
        source = 'multiPose29.Y0Kjbs1o'
        digest = '81dcb75203c9a7444858205b915068707e7491c40e18b7dfe9262b0e8bed4553'
    else:
        raise ValueError('unknown fixture')
    packet = (Path(root)/source/f'fixture_{index}/vision/full_shelf_visual_readback.json').read_bytes()
    if hashlib.sha256(packet).hexdigest() != digest:
        raise ValueError('changed fixture')
    reference = json.loads(packet)
    raw = (vision/'full_shelf_visual_readback.json').read_bytes()
    t, = json.loads(raw)['trials']
    prior, = [x for x in reference['trials'] if x['case'] == sku]
    if (t['case'] != sku or t['station'] != prior['station']
            or t['imposed_disturbance'] != prior['imposed_disturbance']
            or prior['fixture_audit_only']['index'] != index
            or (sku == 'BlackCoffeeCan' and t['fixture_audit_only']['index'] != index)):
        raise ValueError('unmatched fixture or station')
    status = inspect_trial(t, vision)
    routes = candidates(t['active_view']) if status == 'clear' else {}
    return dict(case=sku, fixture=index, contact=status, directions=routes,
                sha256=hashlib.sha256(raw).hexdigest(), motion_authorized=False)
