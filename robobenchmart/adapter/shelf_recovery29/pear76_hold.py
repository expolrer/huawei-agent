"""Separate encoder hold and guarded lift trials with exact prefix replay."""
import hashlib
import json

import numpy as np

from audit_multi_pose import checked

OPEN_JOB = 'pear76OpenGroup29.1OPE68Zj'
AUDIT = 'pear76Scope29.402a2d94c770'
AUDITOR_SHA = '402a2d94c7704506f12a17eb930ec54454a3e085d23dd5dc5ce0ccbdd2a287d7'
RECEIPT_SHA = 'ea7a9d5100db6c345485ea6ad05bf366ed582b169397b398af2b437477538012'


def checked_open(parent):
    import audit_pear_open
    from pathlib import Path
    if not __debug__:
        raise ValueError('assertions required')
    checked(parent/AUDIT/'audit_pear_open.py', AUDITOR_SHA)
    checked(Path(audit_pear_open.__file__), AUDITOR_SHA)
    prior = json.loads(checked(parent/AUDIT/'audit.log', RECEIPT_SHA))
    proof = audit_pear_open.review(parent, slow=True, band76=True, pear_only=True)
    if (json.loads(json.dumps(proof, allow_nan=False)) != prior
            or proof['scope'] != 'PearCiderBottle' or proof['batch_reproduced'] is not False
            or proof['excluded']['case'] != 'SakeBottle' or proof['excluded']['passed'] is not False
            or proof['status'] != 'open_approach_only' or proof['steps'] != 1026
            or proof['ticks'] != 5130 or proof['reason'] or proof['first_tracking_stop']
            or proof['motion_authorized'] is not False):
        raise ValueError('76 mm approach not independently cleared')
    return proof


def compare_open(old, out, proof, report, q0, commands, actual):
    if (len(commands) != 1026 or len(actual) != 5130
            or proof['trace'] != hashlib.sha256((old/'open76_trace.npz').read_bytes()).hexdigest()):
        raise ValueError('missing 76 mm open trace')
    ref = json.loads((old/'open.json').read_bytes())
    if (ref.pop('trace_sha256') != proof['trace']
            or json.loads(json.dumps(report, allow_nan=False)) != ref):
        raise ValueError('76 mm open report mismatch')
    with np.load(old/'open76_trace.npz', allow_pickle=False) as z:
        for key, value in [('initial_q',q0), ('requested_arm7_drive',commands), ('actual',actual)]:
            if not np.array_equal(z[key], value):
                raise ValueError('76 mm open replay mismatch: '+key)
    frames = [p for p in old.glob('*.npz') if p.name not in ('pad_audit.npz','open76_trace.npz')]
    if len(frames) != 15 or any((out/p.name).read_bytes() != p.read_bytes() for p in frames):
        raise ValueError('76 mm camera replay mismatch')


def close_only(guard, checker, pose, width, arm, report, root, out, digest, q0, commands, actual):
    from recovery import Rejected
    from tonic_close import encoder_hold
    parent = root/'audits/recovery_v02'
    proof = checked_open(parent)
    if (not digest or proof['sha256'] != digest or out.name != 'PearCiderBottle_tip'
            or not abs(width-.034) < 1e-8 or guard.env.sim_freq != 100
            or not abs(float(guard.env.control_timestep)-.05) < 1e-7
            or len(guard.tonic_ticks) != 5130 or any(guard.tonic_ticks)
            or not 0 <= guard.peak_neighbor_m <= .0015
            or any((parent/name).exists() for name in ('PAUSE','BUILDING','MIGRATING'))):
        raise Rejected('unmatched 76 mm forward approach')
    old = parent/OPEN_JOB/'vision'/out.name
    try:
        compare_open(old, out, proof, dict(report,neighbor_peak_m=guard.peak_neighbor_m),
                     q0, commands, actual)
    except (OSError, ValueError, KeyError) as exc:
        raise Rejected(str(exc)) from exc
    return encoder_hold(guard, checker, pose, width, arm, report, out, proof, 5130, pear=True)


HOLD_JOB = 'pear76HoldGroup29.m9VY6aK6'
HOLD_SOURCE = '328529e34aad33207fc08d40a214e465607f03f30c9306201701e74e2b1eeecc'
HOLD_AUDIT = 'pear76ScopeVerify29.328529e34aad/audit.log'
HOLD_RECEIPT = 'ac84a50af51f2370d29a3df281e20b9f2141822c59df68e77527553e1b2a4051'


def checked_hold(parent):
    from audit_pear_closure import review
    job = parent/HOLD_JOB
    receipt = json.loads(checked(parent/HOLD_AUDIT, HOLD_RECEIPT))
    proof = review(parent, reverse=False, hold76=(job, HOLD_SOURCE))
    if (not __debug__ or proof != receipt or proof['substeps'] != 5435
            or proof['closure_commands'] != 61 or proof['recovery_passed']
            or proof['peak_N'] > 50 or proof['neighbor_mm'] > 1.5):
        raise ValueError('unverified 76 mm encoder hold')
    checked(job/'vision/PearCiderBottle_tip/closed.npz',
            'f843c09f8262937ad56e578b5d00b7d9857f72bf6ed93bd69f1fd0c934fb163e')
    return proof


def check_prefix(folder, report, initial, actual, commands, proof):
    ref = json.loads(checked(folder/'open.json', proof['open_sha']))
    if (ref.pop('trace_sha256') != proof['trace_sha256']
            or ref != json.loads(json.dumps(report, allow_nan=False))):
        raise ValueError('hold report mismatch')
    with np.load(folder/'hold76_trace.npz', allow_pickle=False) as z:
        if (not np.array_equal(initial,z['initial_q']) or not np.array_equal(actual,z['actual'])
                or not np.array_equal(commands,z['requested_arm7_drive'])):
            raise ValueError('hold substep mismatch')


STOP_JOB = 'pear76LiftGroup29.Ac7coygc'
STOP_OPEN = 'bb27bca496ca3ebeae4f2a386f68e02341796a0ced08bdef413769d6f6df2ca2'
STOP_BUNDLE = 'f9d81dda95366ad5f9311f00de46361783e015d4797a867879ee07a5b8d287af'
STOP_RECEIPT = 'e7b9b837833870f5ea5a17e09b05f3bdca443235d4a96d4a6696de4786a5a748'


def checked_stop(parent):
    from audit_multi_pose import sources
    job = parent/STOP_JOB
    sources(job, STOP_BUNDLE)
    checked(job/'vision/PearCiderBottle_tip/open.json', STOP_OPEN)
    audit = parent/'pear76LiftVerify29.f9d81dda9536'
    checked(audit/'audit_pear76_departure.py',
            '62eaab5ab8d8bc7d78bd6ae6de29c118764553266e20f41f52e10dafd5367883')
    receipt = json.loads(checked(audit/'audit.log', STOP_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', receipt['sha256'])
    checked(job/'vision/PearCiderBottle_tip/hold76_trace.npz', receipt['trace_sha256'])
    if (not __debug__ or receipt['status'] != 'departure_stopped' or receipt['recovery_passed']
            or receipt['departure']['first'] != {'deck':26}
            or receipt['departure']['ticks'] != 26):
        raise ValueError('unverified 76 mm deck stop')
    return STOP_RECEIPT


STATIC_RECEIPT = '68d965fd0d4f060238eae74c31c143211c514096b28dbc7a096741b9f8704c21'


def checked_static(parent):
    from audit_multi_pose import sources
    checked_stop(parent)
    job = parent/'pear76StaticGroup29.q055Wqgt'
    sources(job, 'd378f8b3d9f385bde24ccbf979890d05ef2786644540191aadc9a7d382dfb5e9')
    proof = json.loads(checked(parent/'pear76StaticVerify29.d378f8b3d9f3/audit.log', STATIC_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        'ad3a65e979d5a91a19c77680a06e7541ef9c31d38eb4dcb9e9f7ec09a6aeb682'))
    route = report['departure']
    if (not __debug__ or proof['recovery_passed'] or proof['departure'] != {'ticks':0}
            or not proof['reason'].startswith('payload sweep step 72:')
            or report['reason'] != proof['reason'] or route['static76_sha'] != STOP_RECEIPT
            or not route['static_control'] or route['steps'] or 'drive' in route):
        raise ValueError('unverified 76 mm stationary preflight rejection')
    return STATIC_RECEIPT


DWELL_RECEIPT = '2bc20b9b6e7259114e14dc9fe0ac783f3c4c38c2f1cf1d926b35f512ac675714'


def checked_dwell(parent):
    from audit_multi_pose import sources
    checked_static(parent)
    job = parent/'pear76DwellGroup29.lFbwCLe7'
    sources(job, 'eb76d065f8486457fda70ae8285fe61f50ad7c7decf56db6590bbb5e4e2abce9')
    checked(job/'audit_pear76_departure.py',
            '51619189963b3ab0064a1fca77b332cc8abc7a1f471d8ac07c6ffa018536040a')
    proof = json.loads(checked(parent/'pear76DwellVerify29.eb76d065f848/audit.log', DWELL_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        '4d33f4d2569bb1a55afb69cf34fcf8c36e69c39fffca746fcbbd9d96f24031c3'))
    diag = proof['departure']
    if (not __debug__ or proof['status'] != 'departure_stopped' or proof['recovery_passed']
            or report['departure']['dwell76_sha'] != STATIC_RECEIPT or diag['first'] != {'deck': 66}
            or (diag['ticks'], diag['dwell_ticks'], diag['motion_ticks']) != (66,40,26)
            or diag['first_clear_tick'] is not None or report['reason'] != proof['reason']):
        raise ValueError('unverified 76 mm dwell stop')
    return DWELL_RECEIPT


SYNC_RECEIPT = '7646e1e5c5dca042366485a8b608dd9d271537e2908b85b65cd6a87f4a6d7fae'


def checked_sync(parent):
    from audit_multi_pose import sources
    checked_dwell(parent)
    job = parent/'pear76SyncGroup29.cLMfQ2hc'
    sources(job, 'c7bd178f4eaaea84cfec83d5ab66c2d50a1661d7a8ac76f1da396325c32685c0')
    checked(job/'audit_pear76_departure.py',
            'd4c0875bacbdb4b2ecea81e32a541eb6c93422aa64492f500b1ff4ca1696f6b6')
    proof = json.loads(checked(parent/'pear76SyncVerify29.c7bd178f4eaa/audit.log', SYNC_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        '22b900f9286e2fa9c6d325e0348725826138a4dfd8ccd1b8096038849c4a3d71'))
    diag = proof['departure']
    if (not __debug__ or proof['status'] != 'departure_stopped' or proof['recovery_passed']
            or report['departure']['sync76_sha'] != DWELL_RECEIPT or diag['ticks'] != 85
            or diag['first'] != {'grasp_check':85} or diag['first_clear_tick'] is not None
            or diag['final_support']['forces']['right']['passes_grasp_check']
            or report['reason'] != proof['reason']):
        raise ValueError('unverified 76 mm sync stop')
    return SYNC_RECEIPT


RAMP_RECEIPT = '30f1fbb002e4b9dd1f766da5dda400e67491a86320804ba20736bdf8ee701a2c'


def checked_ramp(parent):
    from audit_multi_pose import sources
    job = parent/'pear76RampGroup29.fecTH9cb'
    sources(job, '29b3c0e5a0d2a3637b28f5685e0c44bee1db116ffc1591f47f05490d3bf1f723')
    checked(job/'audit_pear76_departure.py',
            'b2e78ba6b41bf73107f5b824b6f35bd080839d629346ab0532aed73c4e37a230')
    proof = json.loads(checked(parent/'pear76RampVerify29.29b3c0e5a0d2/audit.log', RAMP_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        'ee06790fafd8033149addfaa4b8e77754ca48ae2f108f04eae42f91279f9ce75'))
    diag = proof['departure']
    if (not __debug__ or proof['status'] != 'departure_stopped' or proof['recovery_passed']
            or report['departure']['ramp76_sha'] != checked_sync(parent)
            or (diag['ticks'], diag['preload_ticks'], diag['motion_ticks']) != (150,40,110)
            or diag['first'] != {'grasp_check':150} or diag['first_clear_tick'] is not None
            or any(diag['final_support']['forces'][k]['passes_grasp_check'] for k in ('left','right'))
            or proof['surface']['hits'] or diag['peak_N'] > 50 or proof['neighbor_mm'] > 1.5
            or report['reason'] != proof['reason']):
        raise ValueError('unverified 76 mm four-step preload stop')
    return RAMP_RECEIPT


FIRM_RECEIPT = '89c336026536684d7fdae9d75d6a26e9c1b55d2200da76cc1d529247c7340857'


def checked_firm(parent):
    from audit_multi_pose import sources
    job = parent/'pear76FirmGroup29.eeU4CGX8'
    sources(job, 'c5d8096c5a1513017386d5dddd0c384ec48167f3e4cd192c3c5989beb170ccc3')
    checked(job/'audit_pear76_departure.py',
            '95633d4a22887d9575a282659401c55be5c7bd16c299d771b0652e752aa1215d')
    proof = json.loads(checked(parent/'pear76FirmVerify29.c5d8096c5a15/audit.log', FIRM_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        '08abb9e65b026c76e04c647bf5e8b185063fa5c1ebea01668686c83e583e1a61'))
    diag = proof['departure']
    forces = diag['final_support']['forces']
    if (not __debug__ or proof['status'] != 'departure_stopped' or proof['recovery_passed']
            or report['departure']['firm76_sha'] != checked_ramp(parent)
            or (diag['ticks'], diag['preload_ticks'], diag['motion_ticks']) != (235,40,195)
            or diag['first'] != {'grasp_check':221,'force_window':235} or diag['first_clear_tick'] is not None
            or not forces['left']['passes_grasp_check'] or forces['right']['passes_grasp_check']
            or proof['surface']['hits'] or diag['peak_N'] > 50 or proof['neighbor_mm'] > 1.5
            or report['reason'] != proof['reason']):
        raise ValueError('unverified 76 mm six-step preload stop')
    return FIRM_RECEIPT


CENTER_RECEIPT = '0649ba0970dc1d7122bc82b5b9cf7dc60214e167c27e5fd11100f23a1cd3d3f6'


def checked_center(parent):
    from audit_multi_pose import sources
    job = parent/'pear76CenterGroup29.EHxsyneg'
    sources(job, '4239ecaa086f2aba5467813657fdb72bfe15f6c20070c34998a738751307dddf')
    checked(job/'audit_pear76_departure.py',
            '9957e7474c9db13086ec1c22f138192ee3bd7c249fd5911fb6fe660cfcc6b88a')
    proof = json.loads(checked(parent/'pear76CenterVerify29.4239ecaa086f/audit.log', CENTER_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        '248c735f3555dda22147d8fd597d2f6d22adca5870b0dd05b5363d7e756d7713'))
    diag = proof['departure']
    forces = diag['final_support']['forces']
    if (not __debug__ or proof['status'] != 'departure_stopped' or proof['recovery_passed']
            or report['departure']['center76_sha'] != checked_firm(parent)
            or (diag['ticks'], diag['preload_ticks'], diag['motion_ticks']) != (228,40,188)
            or diag['first'] != {'grasp_check':228,'force_window':228} or diag['first_clear_tick'] is not None
            or not forces['left']['passes_grasp_check'] or forces['right']['passes_grasp_check']
            or proof['surface']['hits'] or diag['peak_N'] > 50 or proof['neighbor_mm'] > 1.5
            or report['reason'] != proof['reason']):
        raise ValueError('unverified 76 mm center stop')
    return CENTER_RECEIPT


OPPOSITE_RECEIPT = 'd9623b9dca17c333b97f1cb6423246b2e3bdd5c8adae02f3a1c68cfcc6d7956e'


def checked_opposite(parent):
    from audit_multi_pose import sources
    job = parent/'pear76OppositeGroup29.fUvaz6YC'
    sources(job, 'b6c0e90b953b6f7fc007a29dfa7890206d6a2a2777b1a63613d4d76dd92c50cc')
    checked(job/'audit_pear76_departure.py',
            '4e905d2a5f9f9dac401ce88c3d5d49407583d5254ef596cb7b278e04a5a04c54')
    receipt = parent/'pear76OppositeVerify29.b6c0e90b953b/audit.log'
    proof = json.loads(checked(receipt, OPPOSITE_RECEIPT))
    checked(job/'vision/full_shelf_visual_readback.json', proof['sha256'])
    folder = job/'vision/PearCiderBottle_tip'
    checked(folder/'hold76_trace.npz', proof['trace_sha256'])
    report = json.loads(checked(folder/'open.json',
        '0fa8069761cee2797e4d942de710854c4c355e6752df772be22706f30ced55d6'))
    diag = proof['departure']
    forces = diag['final_support']['forces']
    if (not __debug__ or proof['status'] != 'departure_stopped' or proof['recovery_passed']
            or report['departure']['opposite76_sha'] != checked_center(parent)
            or (diag['ticks'], diag['preload_ticks'], diag['motion_ticks']) != (213,40,173)
            or diag['first'] != {'grasp_check':213,'force_window':213} or diag['first_clear_tick'] is not None
            or not forces['left']['passes_grasp_check'] or forces['right']['passes_grasp_check']
            or proof['surface']['hits'] or diag['peak_N'] > 50 or proof['neighbor_mm'] > 1.5
            or report['reason'] != proof['reason']):
        raise ValueError('unverified 76 mm opposite stop')
    return OPPOSITE_RECEIPT


def lift_only(guard, checker, pose, arm, report, root, out, fixed, wrist, initial, actual, digest, *, recheck=None):
    import os
    from recovery import Rejected
    from tonic_lift import guarded_departure
    parent = root/'audits/recovery_v02'
    old = parent/HOLD_JOB/'vision/PearCiderBottle_tip'
    proof = checked_hold(parent)
    offset = proof['substeps']
    if (digest != proof['open_sha'] or out.name != old.name or guard.phase != 'close'
            or report['status'] != 'encoder_hold_only' or report['motion_authorized']
            or report['side'] != 1 or report['band_m'] != .076
            or len(guard.tonic_ticks) != offset or guard.tonic_ticks[-40:] != [2]*40
            or not guard.held() or guard.water_load_cap != 50
            or (out/'closed.npz').read_bytes() != (old/'closed.npz').read_bytes()
            or any((parent/k).exists() for k in ('PAUSE','BUILDING','MIGRATING'))):
        raise Rejected('76 mm hold replay mismatch')
    try:
        check_prefix(old, dict(report,neighbor_peak_m=guard.peak_neighbor_m), initial,
                     actual, guard.hold76_commands, proof)
    except (OSError, ValueError, KeyError) as exc:
        raise Rejected(str(exc)) from exc
    report['status'] = 'departure_stopped'
    trial = report['departure'] = dict(status='planning', fixed=fixed, wrist=wrist,
                                       steps=[], hold76_sha=digest, segment_steps=24)
    static = out.resolve().parents[1].name.startswith('pear76StaticGroup29.')
    if static != ('SIM_LONG_STATIC76_SHA' in os.environ):
        raise Rejected('76 mm stationary control mismatch')
    dwell = out.resolve().parents[1].name.startswith('pear76DwellGroup29.')
    if dwell != ('SIM_LONG_DWELL76_SHA' in os.environ) or (dwell and static):
        raise Rejected('76 mm dwell control mismatch')
    sync = out.resolve().parents[1].name.startswith('pear76SyncGroup29.')
    if sync != ('SIM_LONG_SYNC76_SHA' in os.environ) or (sync and (dwell or static)):
        raise Rejected('76 mm sync control mismatch')
    if sync:
        if os.environ['SIM_LONG_SYNC76_SHA'] != checked_dwell(parent):
            raise Rejected('76 mm sync reference mismatch')
        trial.update(sync76_sha=DWELL_RECEIPT)
    opposite = out.resolve().parents[1].name.startswith('pear76OppositeGroup29.')
    if opposite != ('SIM_LONG_OPPOSITE76_SHA' in os.environ):
        raise Rejected('76 mm opposite control mismatch')
    center = opposite or out.resolve().parents[1].name.startswith('pear76CenterGroup29.')
    if center != ('SIM_LONG_CENTER76_SHA' in os.environ):
        raise Rejected('76 mm center control mismatch')
    seven = out.resolve().parents[1].name.startswith('pear76SevenGroup29.')
    if seven != ('SIM_LONG_SEVEN76_SHA' in os.environ) or (seven and center):
        raise Rejected('76 mm seven-axis control mismatch')
    firm = seven or center or out.resolve().parents[1].name.startswith('pear76FirmGroup29.')
    if firm != ('SIM_LONG_FIRM76_SHA' in os.environ):
        raise Rejected('76 mm firm control mismatch')
    ramp = firm or out.resolve().parents[1].name.startswith('pear76RampGroup29.')
    if ramp != ('SIM_LONG_RAMP76_SHA' in os.environ) or (ramp and (sync or static or dwell)):
        raise Rejected('76 mm ramp control mismatch')
    if ramp:
        if recheck is None or os.environ['SIM_LONG_RAMP76_SHA'] != checked_sync(parent):
            raise Rejected('76 mm ramp reference mismatch')
        trial.update(ramp76_sha=SYNC_RECEIPT, floor_m=report['floor_m'])
        if firm:
            if os.environ['SIM_LONG_FIRM76_SHA'] != checked_ramp(parent):
                raise Rejected('76 mm firm reference mismatch')
            trial.update(firm76_sha=RAMP_RECEIPT)
            if seven:
                if os.environ['SIM_LONG_SEVEN76_SHA'] != checked_opposite(parent):
                    raise Rejected('76 mm seven-axis reference mismatch')
                trial.update(seven76_sha=OPPOSITE_RECEIPT)
            if center:
                if os.environ['SIM_LONG_CENTER76_SHA'] != checked_firm(parent):
                    raise Rejected('76 mm center reference mismatch')
                trial.update(center76_sha=FIRM_RECEIPT)
                if opposite:
                    if os.environ['SIM_LONG_OPPOSITE76_SHA'] != checked_center(parent):
                        raise Rejected('76 mm opposite reference mismatch')
                    trial.update(opposite76_sha=CENTER_RECEIPT)
    if dwell:
        if os.environ['SIM_LONG_DWELL76_SHA'] != checked_static(parent):
            raise Rejected('76 mm dwell reference mismatch')
        trial.update(dwell76_sha=STATIC_RECEIPT, dwell_commands=8)
    if static:
        if os.environ['SIM_LONG_STATIC76_SHA'] != checked_stop(parent):
            raise Rejected('76 mm stationary reference mismatch')
        trial.update(static_control=True, static76_sha=STOP_RECEIPT)
    if (fixed['status'] != 'visible_target_pose_confirmed'
            or wrist['status'] != 'wrist_pose_confirmed_against_offsets'):
        raise Rejected('76 mm hold visual ambiguity')
    grip = (report['encoder_trace'][-1][0]-.02)/.03
    guarded_departure(guard,checker,pose,arm,grip,out,trial,offset,ease=True,recheck=recheck)
    report['status'] = trial['status']
