"""Simulation-only fixed-arm closure. Control uses jaw encoders, not actor poses."""
import json
import numpy as np
from recovery import Rejected


def record_contacts(guard,contacts):
    touched=set()
    for pair in contacts:
        if guard.target_names.intersection(pair):
            touched.update(guard.fingers.intersection(pair))
    guard.tonic_ticks.append(len(touched))


def advance(command, measured, floor, latched):
    jaws=np.asarray(measured,float)
    if (jaws.shape!=(2,) or not np.isfinite(jaws).all() or not .025<=floor<=command<=.036
            or np.max(abs(jaws-command))>.0015 or abs(jaws[0]-jaws[1])>.0015):
        raise Rejected('tonic encoder limits')
    if np.min(jaws-command)>=.00065:
        return command,True
    if latched or command<=floor+1e-10:
        raise Rejected('no sustained bilateral encoder deflection')
    return max(floor,command-.00005),False


def close_probe(guard,checker,pose,width,arm,report,root,out):
    from audit_tonic_open import review
    from full_shelf_recipe_close96 import verify_preclose_pads
    from full_shelf_visual_probe import capture
    parent=root/'audits/recovery_v02'
    proof=review(parent,changed=True)
    ref=json.loads((parent/'tonicRays29.irrgw1BI/vision/TonicWaterCan_tip/open.json').read_bytes())
    if (proof['sha256']!='4bf1a858331807b6200fb7557ed87e0713c0caa6c5bd069e4bc6adb36a36b79a'
            or not np.isclose(width,.035,atol=1e-8,rtol=0)
            or len(guard.tonic_ticks)!=5625 or any(guard.tonic_ticks) or guard.peak_neighbor_m>.0015
            or any(json.loads(json.dumps(report[k]))!=ref[k] for k in
                   ('routes','side','sweeps','scheduled','reference_counts','observations','arm_commands','status'))
            or abs(float(guard.env.control_timestep)-.05)>1e-7 or guard.env.sim_freq!=100):
        raise Rejected('unmatched tonic approach')
    return encoder_hold(guard,checker,pose,width,arm,report,out,proof,5625)


def pear_close(guard,checker,pose,width,arm,report,root,out,digest,*,reverse=False):
    from audit_pear_open import review
    parent=root/'audits/recovery_v02'
    proof=review(parent,slow=True,reverse=reverse)
    job,expected,offset=('pearReverseGroup29.NG7kcJYb','c6271dbdaaa4e1e4f9cf42616334345420e3b32d1b2d338f25cfd95023b2128a',5395) if reverse else (
        'pearSlowOpenGroup29.Qq9rpX8O','9af5d57412b0b1f4d2b7f4b8e6e9f41e770461b7f5d95e09b600af2311b21ffb',5100)
    ref=json.loads((parent/job/'vision/PearCiderBottle_tip/open.json').read_bytes())
    if (digest!=expected or proof['sha256']!=digest
            or proof['status']!='open_approach_only' or out.name!='PearCiderBottle_tip'
            or not np.isclose(width,.034,atol=1e-8,rtol=0)
            or len(guard.tonic_ticks)!=offset or any(guard.tonic_ticks) or guard.peak_neighbor_m>.0015
            or abs(float(guard.env.control_timestep)-.05)>1e-7 or guard.env.sim_freq!=100
            or any(json.loads(json.dumps(report[k]))!=ref[k] for k in
                   ('routes','side','sweeps','scheduled','observations','arm_commands','status','slow_ramp_steps','sweep_digest'))):
        raise Rejected('unmatched pear approach')
    return encoder_hold(guard,checker,pose,width,arm,report,out,proof,offset,pear=True)


def encoder_hold(guard,checker,pose,width,arm,report,out,proof,offset,*,pear=False):
    from full_shelf_recipe_close96 import verify_preclose_pads
    from full_shelf_visual_probe import capture
    terminal=checker.start.copy()
    terminal[checker.indices]=arm
    terminal[checker.jaws]=width
    pads=verify_preclose_pads(checker,pose,terminal,width-.002,step_m=.00015,long_screen=pear)
    widths=np.asarray([p['jaws_m'] for p in pads])
    if widths.shape!=(3,2) or not np.isfinite(widths).all() or widths.max()>=width:
        raise Rejected('invalid pad bracket')
    floor=max(float(widths.max())-.0014,float(widths.min()))
    command=width
    latched=False
    steady=0
    guard.phase='close'
    guard.water_load_cap=50
    report.update(status='closure_stopped',open_sha=proof['sha256'],floor_m=floor,
                  predicted_m=widths.tolist(),encoder_trace=[])
    try:
        for n in range(1,101):
            command,latched=advance(command,guard.hold.joints_now()[11:13],floor,latched)
            report['closure_commands']=n
            # Apply the bilateral load minimum only after both encoders latch.
            guard.second_closing=not latched
            if hasattr(guard,'hold75_commands'):
                guard.hold75_commands.append(np.r_[arm,(command-.02)/.03])
            if hasattr(guard,'hold76_commands'):
                guard.hold76_commands.append(np.r_[arm,(command-.02)/.03])
            guard.step(arm,(command-.02)/.03)
            q=guard.hold.joints_now()
            report['encoder_trace'].append([command,*map(float,q[11:13]),latched])
            if not np.isfinite(q).all() or np.max(abs(q[4:11]-arm))>.004:
                raise Rejected('arm drift in closure')
            if latched:
                advance(command,q[11:13],floor,True)
                steady+=1
                if steady==8:
                    if len(guard.tonic_ticks)!=offset+5*n or guard.tonic_ticks[-40:]!=[2]*40:
                        raise Rejected('incomplete bilateral contact audit')
                    capture(guard.env.get_obs(),out/'closed.npz',include_right_head=True)
                    report['status']='encoder_hold_only'
                    return
        raise Rejected('closure budget exhausted')
    finally:
        guard.second_closing=False
        report.update(peak_ns=guard.peak_finger_impulse_ns,substeps=len(guard.tonic_ticks),
                      closure_pad_counts=guard.tonic_ticks[offset:],
                      motion_authorized=False)
