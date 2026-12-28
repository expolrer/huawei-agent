"""One monitored departure from the verified tonic closure in simulation."""
import json
import numpy as np
from recovery import Rejected


def validate_path(start, path, limits):
    if (path.ndim!=2 or not 1<=len(path)<=300 or path.shape[1]!=7
            or not np.isfinite(path).all() or not np.isfinite(start).all()
            or (path<limits[:,0]).any() or (path>limits[:,1]).any()):
        raise Rejected('invalid tonic lift path')
    v=np.diff(np.vstack([start,path]),axis=0)*20
    if abs(v).max()>.9 or abs(np.diff(np.vstack([np.zeros(7),v,np.zeros(7)]),axis=0)).max()*20>2.5:
        raise Rejected('tonic lift dynamics')


def slip_evidence(parent):
    from audit_multi_pose import checked
    d=parent/'tonicLift29.9ntWIBPJ/vision/TonicWaterCan_tip'
    raw=checked(d/'open.json','4f9056e23156586065074646e8e348a63c6eb26b0ca315aed618850ca526bec4')
    checked(d/'recovery_contacts.json','1a68a1caf99c5d301ae5ab18ce86a4c3cf5624ba26e693f2916f5408101b3f53')
    checked(d/'visual_trial.json','56ee856000c7fe6b07e5ef1ef202c34b38cbb2a632fe0fa67bb7a356b58bc04f')
    r=json.loads(raw)
    t=r['departure']
    if (r['reason']!='object slipped relative to the gripper during held motion'
            or t['contacts']!=[2]*55 or not t['last']['touching_deck'] or t['last']['slip_m']<=.003):
        raise Rejected('unexpected tonic slip reference')


def ramp(guard,arm,ref,report,*,offset=5925,increments=6):
    from tonic_close import advance
    cmd,left,right,_=ref['encoder_trace'][-1]
    floor=ref['floor_m']
    if increments not in (6,8) or not floor<=cmd-.00005*increments or guard.water_load_cap!=50 or not guard.held():
        raise Rejected('invalid tonic preload origin')
    rows=report['preload']=[]
    for i in range(1,17):
        target=cmd-.00005*min(i,increments)
        guard.step(arm,(target-.02)/.03)
        q=guard.hold.joints_now()
        jaws=q[11:13]
        forces=guard.finger_readback()
        rows.append(dict(command_m=target,jaws=jaws.tolist(),forces=forces))
        if (not np.isfinite(q).all() or abs(q[4:11]-arm).max()>.004
                or not guard.held() or guard.tonic_ticks[-5:]!=[2]*5
                or abs(jaws-[left,right]).max()>.0015 or min(jaws)<floor
                or len(forces)!=2 or not all(.5<=x['force_n']<=50 for x in forces.values())):
            raise Rejected('tonic preload not stable')
        advance(target,jaws,floor,True)
    if len(guard.tonic_ticks)!=offset+80:
        raise Rejected('missing tonic preload ticks')
    report['preload_contacts']=guard.tonic_ticks[offset:]
    return (target-.02)/.03


def probe(guard,checker,pose,arm,report,root,out,fixed,wrist,recheck=None):
    from audit_tonic_hold import verify
    from full_shelf_visual_probe import capture
    parent=root/'audits/recovery_v02'
    verify(parent)
    ref=json.loads((parent/'tonicClose29.VENx5ECv/vision/TonicWaterCan_tip/open.json').read_bytes())
    if (any(json.loads(json.dumps(v))!=ref[k] for k,v in report.items())
            or len(guard.tonic_ticks)!=5925 or not guard.held() or guard.water_load_cap!=50
            or fixed['status']!='visible_target_pose_confirmed'
            or wrist['status']!='wrist_pose_confirmed_against_offsets'):
        raise Rejected('tonic hold not reproduced')
    grip=(ref['encoder_trace'][-1][0]-.02)/.03
    if recheck is not None:
        slip_evidence(parent)
        grip=ramp(guard,arm,ref,report)
        obs=guard.env.get_obs()
        capture(obs,out/'preloaded.npz',include_right_head=True)
        fixed,wrist=recheck(obs)
        if (fixed['status']!='visible_target_pose_confirmed'
                or wrist['status']!='wrist_pose_confirmed_against_offsets'):
            raise Rejected('tonic preload visual ambiguity')
    offset=len(guard.tonic_ticks)
    trial=report['departure']=dict(status='planning',fixed=fixed,wrist=wrist,steps=[])
    guarded_departure(guard,checker,pose,arm,grip,out,trial,offset)


def pear_departure(guard,checker,pose,arm,report,root,out,fixed,wrist,digest,*,reverse=False,recheck=None):
    import os
    from audit_multi_pose import checked
    parent=root/'audits/recovery_v02'
    if reverse:
        if (not __debug__ or digest!='57ac599f303430f2c58625d85c63cdab4cd492aee1ff1e524161143eac828f0f'
                or report.get('side')!=-1 or os.getenv('SIM_PEAR_REVERSE')!='1'
                or 'SIM_PEAR_PRELOAD' in os.environ or 'SIM_PEAR_EASE' in os.environ):
            raise Rejected('invalid reverse pear departure')
        from audit_pear_closure import review
        proof=review(parent,reverse=True)
        if (proof['open_sha']!=digest or proof['substeps']!=5700
                or proof['batch_sha']!='f5925f3a49fc71c20cf1791f6aa0f20cd689dc5b96c90b4f26785e6cb9e09906'):
            raise Rejected('unmatched reverse pear hold')
        folder=parent/'pearReverseCloseGroup29.TKuHKJk2/vision/PearCiderBottle_tip'
        offset=5700
    elif digest=='98f9a87c1e550bfa019502ef508590178759cd3fc5ddb00f24dddb52ff951623':
        folder=parent/'pearSlowCloseGroup29.qQjemVq9/vision/PearCiderBottle_tip'
        offset=5395
    else:
        raise Rejected('unknown pear hold')
    ref=json.loads(checked(folder/'open.json',digest))
    if (out.name!=folder.name or ref['status']!='encoder_hold_only'
            or json.loads(json.dumps(dict(report,neighbor_peak_m=guard.peak_neighbor_m)))!=ref
            or len(guard.tonic_ticks)!=offset or guard.tonic_ticks[-40:]!=[2]*40
            or not guard.held() or guard.water_load_cap!=50
            or fixed['status']!='visible_target_pose_confirmed'
            or wrist['status']!='wrist_pose_confirmed_against_offsets'):
        raise Rejected('pear closure or visual recheck mismatch')
    grip=(ref['encoder_trace'][-1][0]-.02)/.03
    trial=report['departure']=dict(status='planning',fixed=fixed,wrist=wrist,steps=[])
    if reverse:
        trial['reverse_hold_sha']=digest
    if recheck is not None:
        from full_shelf_visual_probe import capture
        key=os.getenv('SIM_PEAR_REVERSE_RAMP')
        if not reverse or guard.phase!='close' or key!='7be16afea576753caa6b7b96fb45f14b71d3c537c26eaf722478ed0a1e31cbf9':
            raise Rejected('reverse ramp requires verified stop')
        old=parent/'pearReverseLiftGroup29.jmDJErcw/vision/PearCiderBottle_tip'
        prior=json.loads(checked(old/'open.json',key))
        previous=prior['departure']
        contacts=json.loads(checked(old/'recovery_contacts.json',
            '2b886dddafef4baf615e3281cedbfba6f959fd567c473c206e8f045577ac8b41'))
        if (previous['reverse_hold_sha']!=digest or previous['contacts']!=[2]*20
                or previous['steps'][-1]['forces']['left']['passes_grasp_check']
                or contacts['steps']!=5720 or contacts['surface']['hits'] or contacts['disturbance_collisions']
                or prior['reason']!='tonic loaded tracking or contact lost'):
            raise Rejected('unexpected reverse departure stop')
        trial['reverse_ramp_reference']=key
        increments=6
        if 'SIM_PEAR_REVERSE_FIRM' in os.environ:
            ramp_key='7fe3239dbac6b6e6888e5ae9e17dcc079b702302d606650b94705457d1262de9'
            folder6=parent/'pearReverseRampGroup29.BZERZCmw/vision/PearCiderBottle_tip'
            stop=json.loads(checked(folder6/'open.json',ramp_key))
            check=json.loads(checked(folder6/'recovery_contacts.json',
                'ddfac6e76319ed8104d69a50eee70ce334a91d8f57b7fc8eac49de1f74fa8453'))
            dep=stop['departure']
            if (os.environ['SIM_PEAR_REVERSE_FIRM']!=ramp_key or dep['reverse_ramp_reference']!=key
                    or dep['reverse_hold_sha']!=digest or dep['contacts']!=[2]*45
                    or not dep['last']['touching_deck'] or dep['steps'][-1]['forces']['left']['passes_grasp_check']
                    or check['steps']!=5825 or check['surface']['hits'] or check['disturbance_collisions']
                    or stop['reason']!=prior['reason'] or stop['neighbor_peak_m']!=0):
                raise Rejected('reverse six-step preload evidence mismatch')
            trial['reverse_firm_reference']=ramp_key
            increments=8
            if 'SIM_PEAR_REVERSE_EASE' in os.environ:
                blocked=parent/'pearReverseFirmGroup29.liMC1HRP/vision/PearCiderBottle_tip'
                firm_sha='84ba30db23fef216e8a7f0b12a58837180850a7d6d718bbc557db27fb13d80e4'
                failed=json.loads(checked(blocked/'open.json',firm_sha))
                contact=json.loads(checked(blocked/'recovery_contacts.json',
                    'e2c65fddaa7217cafbddf43cfd6e9fa27d555601e33eef6415fd1c09912a816b'))
                margin=ref['encoder_trace'][-1][0]-ref['floor_m']
                if (os.environ['SIM_PEAR_REVERSE_EASE']!=firm_sha or not .0003<=margin<.0004
                        or failed['reason']!='invalid tonic preload origin' or contact['steps']!=offset
                        or contact['surface']['hits'] or contact['disturbance_collisions']
                        or failed['encoder_trace']!=ref['encoder_trace'] or failed['neighbor_peak_m']!=0):
                    raise Rejected('unexpected reverse preload stop')
                # Reuse the six-step preload and change only the lift time profile.
                increments=6
                trial.update(reverse_ease_reference=firm_sha,segment_steps=12)
                if 'SIM_PEAR_REVERSE_BALANCE' in os.environ:
                    old_ease=parent/'pearReverseEaseGroup29.W3kJDOlt/vision/PearCiderBottle_tip'
                    ease_sha='710de7041c628a0d874a6876609477b66366f868d196f07ccfe62213ffb53811'
                    stopped=json.loads(checked(old_ease/'open.json',ease_sha))
                    audit=json.loads(checked(old_ease/'recovery_contacts.json',
                        'a9cc082c196147238ae08685612da125ad55edcfd891712d352a0b8a7a94d9e1'))
                    ended=stopped['departure']
                    if (os.environ['SIM_PEAR_REVERSE_BALANCE']!=ease_sha or stopped['reason']!=prior['reason']
                            or ended['reverse_ease_reference']!=firm_sha or ended['contacts']!=[2]*95
                            or not ended['last']['touching_deck'] or ended['steps'][-1]['forces']['left']['passes_grasp_check']
                            or audit['steps']!=5875 or audit['surface']['hits']
                            or len(audit['hits'])!=2 or {h['pair'][0] for h in audit['hits']
                                if h['kind']=='arm_target' and h['last']==5875}!={
                                    'l_gripper_finger_link','r_gripper_finger_link'}
                            or audit['disturbance_collisions'] or stopped['neighbor_peak_m']!=0):
                        raise Rejected('unexpected reverse eased departure')
                    trial['reverse_balance_reference']=ease_sha
                    if 'SIM_PEAR_REVERSE_PULSE' in os.environ:
                        folder=parent/'pearReverseBalanceGroup29.6hRwfZyh/vision/PearCiderBottle_tip'
                        balance_sha='fa374f4cff168c1e67c478df455efa052c5b603b7a039e8f476f733899b32a5c'
                        record=json.loads(checked(folder/'open.json',balance_sha))
                        audit=json.loads(checked(folder/'recovery_contacts.json',
                            'c54e7954ebb2586dfc5c162ab59cd7dc8c1ea6693bbc1a91e80f9dfe71678e15'))
                        dep=record['departure']
                        if (os.environ['SIM_PEAR_REVERSE_PULSE']!=balance_sha
                                or record['reason']!='object slipped relative to the gripper during held motion'
                                or dep['reverse_balance_reference']!=ease_sha or dep['contacts']!=[2]*196
                                or not dep['last']['touching_deck'] or dep['last']['slip_m']<=.003
                                or audit['steps']!=5976 or audit['surface']['hits'] or audit['disturbance_collisions']
                                or record['neighbor_peak_m']!=0 or len(audit['hits'])!=2
                                or {h['pair'][0] for h in audit['hits'] if h['kind']=='arm_target'
                                    and h['last']==5976}!={'l_gripper_finger_link','r_gripper_finger_link'}):
                            raise Rejected('unexpected reverse balance slip evidence')
                        # Shorten the loaded transition, keeping all via points and the preload.
                        trial.update(reverse_pulse_reference=balance_sha,segment_steps=6)
        grip=ramp(guard,arm,ref,trial,offset=offset,increments=increments)
        offset+=80
        obs=guard.env.get_obs()
        capture(obs,out/'preloaded.npz',include_right_head=True)
        fixed,wrist=recheck(obs)
        trial.update(preload_fixed=fixed,preload_wrist=wrist)
        if (fixed['status']!='visible_target_pose_confirmed'
                or wrist['status']!='wrist_pose_confirmed_against_offsets'):
            raise Rejected('reverse preload visual ambiguity')
    ease=os.getenv('SIM_PEAR_EASE')
    if ease:
        if ease!='f6194375a1c7feee1696a15cf0db1221afa099a8f4778c340cb2c81b901d9a3f':
            raise Rejected('wrong pear departure reference')
        old=json.loads(checked(folder.parents[2]/'pearSlowLiftGroup29.6bI4Xum6/vision/PearCiderBottle_tip/open.json',ease))
        if old.get('reason')!='new or increasing deck contact during held motion':
            raise Rejected('unexpected departure reference')
        trial['ease_reference']=ease
        if os.getenv('SIM_PEAR_STATIC')=='1':
            prior=json.loads(checked(folder.parents[2]/'pearEasedLiftGroup29.ro69IMY2/vision/PearCiderBottle_tip/open.json',
                '6e85429449c69a5897853624bcfe012834aa3462d6c660517c4ef9424800143f'))
            if prior['reason']!=old['reason'] or prior['departure']['substeps']!=23:
                raise Rejected('unexpected static control reference')
            trial['static_control']=True
    if os.getenv('SIM_PEAR_PRELOAD')=='1':
        if not ease or trial.get('static_control') or guard.phase!='close':
            raise Rejected('invalid pear preload mode')
        firm=os.getenv('SIM_PEAR_FIRM')=='1'
        if firm:
            trial['preload_mm']=.4
            if os.getenv('SIM_PEAR_FINE')=='1':
                trial['segment_steps']=48
                if os.getenv('SIM_PEAR_SHOULDER_LEAD')=='1':
                    proof=folder.parents[2]/'pearFineGroup29.DQwTWyUP/vision/PearCiderBottle_tip/open.json'
                    digest='48f7c6e466bef8eacea782ef1b6ad50f3c8b937be688cc8a07404111395a6d75'
                    prior=json.loads(checked(proof,digest))
                    if prior['reason']!=old['reason'] or prior['departure']['substeps']!=57:
                        raise Rejected('unexpected pear shoulder reference')
                    trial['shoulder_reference']=digest
                    trial['shoulder_lead_rad']=-.0008
                if os.getenv('SIM_PEAR_WRIST_LAG')=='1':
                    proof=folder.parents[2]/'pearShoulderLeadGroup29.G8IXpSjJ/vision/PearCiderBottle_tip/open.json'
                    digest='306fc701714af876f781d8bf4bd66e97d7adbf20c6ad9ee1941aa3f7b0e9617a'
                    prior=json.loads(checked(proof,digest))
                    if ('shoulder_reference' in trial or prior['reason']!=old['reason']
                            or prior['departure']['support_audit_only'][-1]['tick']!=45):
                        raise Rejected('unexpected wrist lag reference')
                    trial['wrist_lag_reference']=digest
                    if os.getenv('SIM_PEAR_FLEX_EASE')=='1':
                        proof=folder.parents[2]/'pearWristLagGroup29.Kt0TrwVj/vision/PearCiderBottle_tip/open.json'
                        digest='e331ed2ad1a3a332d34978c2d8c11f988ddbde0477eb25bebfdd64d2a3c4854d'
                        prior=json.loads(checked(proof,digest))
                        if (prior['reason']!=old['reason'] or prior['departure']['substeps']!=58
                                or prior['departure']['support_audit_only'][-1]['tick']!=59):
                            raise Rejected('unexpected flex ease reference')
                        trial['flex_ease_reference']=digest
            if os.getenv('SIM_PEAR_TANGENT')=='1':
                trial['tangent_entry']=True
                if os.getenv('SIM_PEAR_TANGENT_RISE')=='1':
                    trial['tangent_rise_mm']=1.5
                    if os.getenv('SIM_PEAR_COUNTER_RISE')=='1':
                        proof=folder.parents[2]/'pearTangentRiseGroup29.cKnwiaqQ/vision/PearCiderBottle_tip/open.json'
                        digest='97a6a345b958e1100f60d8a96331fe1ddc75a0d5cd3f43160bae3cba19df5591'
                        prior=json.loads(checked(proof,digest))['departure']
                        if prior['substeps']!=56 or prior['support_audit_only'][-1]['tick']!=57:
                            raise Rejected('unmatched pear counter-rise reference')
                        trial['counter_rise_reference']=digest
        grip=ramp(guard,arm,ref,trial,offset=offset,increments=8 if firm else 6)
        offset+=80
        if os.getenv('SIM_PEAR_LINEAR')=='1':
            trial['linear_entry']=True
    guarded_departure(guard,checker,pose,arm,grip,out,trial,offset,
                      ease=bool(ease or trial.get('reverse_ease_reference')))


def tangent_entry(up,jaw,*,counter=False):
    # Reduce the opening-axis component of the first 0.4 mm of lift.
    projection=float(jaw@up)
    lateral=jaw-projection*up
    if not (np.isclose(np.linalg.norm(up),1.,atol=1e-5)
            and np.isclose(np.linalg.norm(jaw),1.,atol=1e-5)
            and .35<=abs(projection)<=.7):
        raise Rejected('unexpected pear opening axis')
    # The outward trial increased actual closing-axis drift. Pair it with half the
    # horizontal displacement in the opposite direction, at the same lift height.
    lateral_step=.0001 if counter else -.0002
    return .0004*up+lateral_step*np.sign(projection)*lateral/np.linalg.norm(lateral)


def shoulder_lead(path,lead):
    # Compensate the early shoulder lag, rejoining the original first waypoint at 48.
    if path.shape!=(144,7) or lead!=-.0008 or not np.isfinite(path).all():
        raise Rejected('unexpected pear shoulder path')
    t=np.arange(1,49,dtype=float)
    u=np.where(t<=18,t/18.,(48.-t)/30.)
    result=path.copy()
    result[:48,1]+=lead*u*u*(3.-2.*u)
    return result


def wrist_lag(start,path,*,flex_ease=False):
    # Delay wrist flex only on the first lift segment. Rejoin at the same waypoint.
    if path.shape!=(144,7) or start.shape!=(7,) or not np.isfinite(path).all():
        raise Rejected('unexpected pear wrist path')
    u=np.arange(1,49,dtype=float)/48.
    span=path[47,5]-start[5]
    if not (.005<span<.007 and np.allclose(path[:48,5],start[5]+span*u*u*(3.-2.*u),rtol=0,atol=1e-10)):
        raise Rejected('unexpected pear wrist interpolation')
    result=path.copy()
    # Keep the derivative positive while reducing early flex velocity.
    factor=2.75 if flex_ease else 1.5
    result[:48,5]-=span*factor*u**2*(1.-u)**2
    return result


def phase75(start,path,*,lead=False,lag=False,sync=False,cubic=False,side=False,rise=False,late=False,flex=False):
    # Shoulder encoders lag flex on the first segment. Delay flex only, meeting node 1 at tick 24.
    if start.shape!=(7,) or path.shape!=(72,7) or not np.isfinite(path).all():
        raise Rejected('unexpected 75 mm phase path')
    t=np.arange(1,25,dtype=float)/24
    delta=path[23]-start
    if (not -.0042<delta[1]<-.004 or not .0059<delta[5]<.0061
            or not np.allclose(path[:24],start+(t*t*(3-2*t))[:,None]*delta,atol=1e-12,rtol=0)):
        raise Rejected('unexpected 75 mm eased prefix')
    shifted=path.copy()
    shifted[:23,5]=start[5]+delta[5]*(t[:23]**4)*(3-2*t[:23]**2)
    if (sum((lead,lag,sync,cubic))>1 or (side and not cubic) or (rise and not side)
            or (late and (not side or rise)) or (flex and not late)):
        raise Rejected('incompatible shoulder timing')
    if flex:
        # Delay wrist flex inside the segment, preserving the endpoints and lateral pulse.
        s=t[:23]**2*(1.-.64*(1.-t[:23])**2)
        shifted[:23,5]=start[5]+delta[5]*s*s*(3.-2.*s)
    if cubic:
        s=t[:23]**3
        shifted[:23,1]=start[1]+delta[1]*s*s*(3.-2.*s)
    if side:
        # Fixed encoder-pose Jacobian: 80 um along the horizontal jaw projection.
        # Peak at 2/3 of segment one, zero slope at both knots.
        dq=np.array([11.515,234.481,90.969,-461.241,50.473,221.843,-178.106])*1e-6
        if rise:
            # Additional 250 um vertically with first-order rotation held fixed.
            dq+=np.array([-89.072,-346.168,247.977,-126.833,146.308,498.494,-250.771])*1e-6
        gain=(1.5*t[:23])**4*(3.*(1.-t[:23]))**2
        if late:
            # The jaw gap diverged after point 11. Add 60 um peaking at 18, zero at 24.
            gain+=.75*(t[:23]/.75)**6*(4.*(1.-t[:23]))**2
        shifted[:23]+=gain[:,None]*dq
    if sync:
        # Match shoulder lift to wrist flex progress only up to the first knot.
        shifted[:23,1]=start[1]+delta[1]*(t[:23]**4)*(3-2*t[:23]**2)
    if lead or lag:
        # Vary shoulder timing only. Both original knots retain zero speed.
        s=t[:23]+(-.65 if lag else .65)*t[:23]*(1.-t[:23])
        shifted[:23,1]=start[1]+delta[1]*s*s*(3.-2.*s)
    return shifted


def preload75(grip,floor):
    # Six 50 um increments, then ten stationary readings before moving the arm.
    start=.02+.03*grip
    if (not abs(start-.031350001829418224)<1e-10 or not .031<=floor<=start-.00030):
        raise Rejected('invalid 75 mm preload range')
    return grip-(.00005/.03)*np.minimum(6,np.arange(1,17))


def preload76(grip,floor,*,firm=False):
    start=.02+.03*grip
    increments=6 if firm else 4
    if not (type(firm) is bool and abs(start-.031350001829418224)<1e-10
            and abs(floor-.031020001829418296)<1e-10 and start-.00005*increments>=floor):
        raise Rejected('invalid 76 mm preload range')
    return grip-(.00005/.03)*np.minimum(increments,np.arange(1,9))


def seven76(start, path):
    # Give the other five axes the shoulder/wrist clock, with no lateral pulse.
    phased=phase75(start,path,sync=True)
    t=np.arange(1,24,dtype=float)/24
    span=path[23]-start
    if (not np.isfinite(start).all() or
            not np.allclose(path[:23],start+(t*t*(3-2*t))[:,None]*span,atol=1e-12,rtol=0)):
        raise Rejected('unexpected 76 mm lift prefix')
    phased[:23]=start+(t**4*(3-2*t*t))[:,None]*span
    return phased


def center76(start, path, *, opposite=False):
    # Fixed encoder Jacobian at the 76 mm hold: 160 um along horizontal -jaw Y.
    q0=np.array([-.06114417,-.57435799,.30456302,1.07797539,-.64020544,.56396139,-1.13557673])
    if (type(opposite) is not bool or start.shape!=(7,) or path.shape!=(72,7) or not np.isfinite(start).all()
            or not np.isfinite(path).all() or abs(start-q0).max()>.00001):
        raise Rejected('unexpected 76 mm center pose')
    dq=np.array([-23.299,-468.911,-181.458,922.535,-100.311,-444.089,354.486])*1e-6
    if opposite:
        dq=-dq
    t=np.arange(1,73,dtype=float)/72
    return path+((4*t*(1-t))**2)[:,None]*dq


def guarded_departure(guard,checker,pose,arm,grip,out,trial,offset,*,ease=False,recheck=None):
    from carry_check import point_segment,contact_depths
    from payload_geometry import support_only
    from shelf_arm_frames import require_arm_frames
    from full_shelf_recipe_close96 import check_lift_prefix,slow_interpolation,as_array
    from full_shelf_visual_probe import capture
    checker.start=as_array(checker.b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float).copy()
    full=checker.start.copy()
    start=full[checker.indices]
    jaws=full[checker.jaws]
    if (not np.isfinite(full).all() or abs(start-arm).max()>.004
            or abs(jaws-guard.hold.joints_now()[11:13]).max()>1e-6):
        raise Rejected('tonic measured joint mismatch')
    props=checker.scene.contacts(pose)
    if not support_only(props):
        raise Rejected('tonic unsupported departure')
    allowed={tuple(sorted((checker.label,c['obstacle']))):c['depth_m'] for c in props}
    checker.place(pose,full,attach=True)
    initial=contact_depths(checker.world)
    if any(k not in allowed or v>allowed[k]+.0001 for k,v in initial.items()):
        raise Rejected('tonic departure contact')
    pp=checker.pp
    pp.pinocchio_model.compute_forward_kinematics(full)
    tip=pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    up=checker.scene.plan_from_slot[:3,2]
    via=()
    if trial.get('reverse_balance_reference'):
        # Bring the unloading pad inward without altering the grip floor.
        jaw=tip.to_transformation_matrix()[:3,1]
        lateral=jaw-up*float(jaw@up)
        if not ease or not -.60<float(jaw@up)<-.50 or trial.get('tangent_entry'):
            raise Rejected('unexpected reverse balance frame')
        entry=.003*up+.00042*lateral/np.linalg.norm(lateral)
        trial['entry_slot_m']=(checker.scene.plan_from_slot[:3,:3].T@entry).tolist()
        via=(entry,)
    if trial.get('tangent_entry'):
        entry=tangent_entry(up,tip.to_transformation_matrix()[:3,1],
                            counter=bool(trial.get('counter_rise_reference')))
        if trial.get('tangent_rise_mm')==1.5:
            # Keep the tangent direction but separate from the deck before mid-sweep.
            entry*=1.5/.4
        trial['entry_slot_m']=(checker.scene.plan_from_slot[:3,:3].T@entry).tolist()
        via=(entry,)
    _,nodes,_=point_segment(checker.b,checker.planner,full,tip,up*.009,initial,via=via)
    path=slow_interpolation(start,nodes,6)
    if ease:
        # Preserve every original waypoint; start and stop each segment gently.
        count=trial.get('segment_steps',24)
        t=np.arange(1,count+1,dtype=float)/count
        origin=np.vstack([start,nodes[:-1]])
        alpha=t if trial.get('linear_entry') else t*t*(3-2*t)
        path=(origin[:,None,:]+alpha[None,:,None]*(nodes-origin)[:,None,:]).reshape(-1,7)
    if trial.get('shoulder_reference'):
        if not ease or trial.get('segment_steps')!=48 or trial.get('tangent_entry') or trial.get('linear_entry'):
            raise Rejected('incompatible pear shoulder path')
        path=shoulder_lead(path,trial['shoulder_lead_rad'])
    if trial.get('wrist_lag_reference'):
        if not ease or trial.get('segment_steps')!=48 or trial.get('tangent_entry') or trial.get('linear_entry') or trial.get('shoulder_reference'):
            raise Rejected('incompatible pear wrist path')
        path=wrist_lag(start,path,flex_ease=bool(trial.get('flex_ease_reference')))
    lead75='lead75_sha' in trial
    lag75='lag75_sha' in trial
    sync75='sync75_sha' in trial
    cubic75='cubic75_sha' in trial
    side75='side75_sha' in trial
    rise75='rise75_sha' in trial
    ramp75='ramp75_sha' in trial
    late75='late75_sha' in trial
    flex75='flex75_sha' in trial
    if flex75 and (not late75 or trial['flex75_sha']!='d083f0b30f56fb8dc3b293aa015f47ee1dd6a66ae4adcdb3c38d3acf68bdc3f7'):
        raise Rejected('invalid 75 mm wrist flex timing')
    if late75 and (not ramp75 or trial['late75_sha']!='e8e76d2b7e04866186c4a7776533366d3def21337ed9687df2c337269e024057'):
        raise Rejected('invalid 75 mm late correction')
    if ramp75 and (not side75 or rise75 or recheck is None or offset!=5430
            or trial['ramp75_sha']!='a2707158b19cd88c25e91af042771ffa23fbe3f369e8ac8eb9fba64a292658db'
            or guard.water_load_cap!=50 or not guard.held()):
        raise Rejected('invalid 75 mm preload branch')
    if rise75 and (not side75 or trial['rise75_sha']!='c106b40e385881e0f18071f60493d8de53c9e004f2c45d7a66cd03728848a447'):
        raise Rejected('invalid 75 mm departure rise')
    if side75 and (not cubic75 or trial['side75_sha']!='d4ed95136952c8d503424d7c6c4eb2ad7787d944fcb78ff3580d5db78460cd94'):
        raise Rejected('invalid 75 mm lateral correction')
    if cubic75 and (sync75 or lead75 or lag75 or 'phase75_sha' not in trial
            or 'dwell75_sha' in trial or 'static75_sha' in trial
            or trial['cubic75_sha']!='d7f8fc5c3f1dca1db6fa4cbd8381f898a7e76467864440d498720a7202411be3'):
        raise Rejected('invalid 75 mm cubic timing')
    if sync75 and (lead75 or lag75 or 'phase75_sha' not in trial or 'dwell75_sha' in trial
            or 'static75_sha' in trial
            or trial['sync75_sha']!='1ed9a54bc62ba4537a2235a39aa467329847610c02287658774cdad4d0f2eeff'):
        raise Rejected('invalid 75 mm shoulder sync')
    if lag75 and (lead75 or 'phase75_sha' not in trial or 'dwell75_sha' in trial
            or 'static75_sha' in trial
            or trial['lag75_sha']!='ad12f49a5582ce2d25d99a6c1aa0fcbbc09d159862e67d141ca7450df7eb44e9'):
        raise Rejected('invalid 75 mm shoulder lag')
    if lead75 and ('phase75_sha' not in trial or
            trial['lead75_sha']!='eb78cd2e02285bfaf12cfe149944888cae96981056ed36f4609a6575bdcb0735'):
        raise Rejected('invalid 75 mm shoulder branch')
    if 'phase75_sha' in trial:
        if (not ease or not trial.get('ease75_sha') or not trial.get('hold75_sha')
                or trial.get('segment_steps')!=24 or via or trial.get('static_control')
                or trial['phase75_sha']!='3fa033735facd5e84d44e75cdf6bfe9cd00dca723cbe9e12824647004ee59957'):
            raise Rejected('invalid 75 mm phase branch')
        path=phase75(start,path,lead=lead75,lag=lag75,sync=sync75,cubic=cubic75,side=side75,rise=rise75,late=late75,flex=flex75)
    if 'dwell75_sha' in trial:
        if ('phase75_sha' not in trial or lead75 or 'static75_sha' in trial
                or trial['dwell75_sha']!='3c55c8f1ba38c312963dffc6ef448577d608b97b291ddee10f364542829215d8'):
            raise Rejected('invalid 75 mm dwell branch')
        # Preserve the phased lift and check the entire dwell + departure as one sweep.
        path=np.vstack((np.tile(start,(16,1)),path))
    if ramp75:
        from tonic_close import advance
        preload=preload75(grip,trial['floor_m'])
        path=np.vstack((np.tile(start,(len(preload),1)),path))
    ramp76='ramp76_sha' in trial
    firm76='firm76_sha' in trial
    centered='center76_sha' in trial
    opposite='opposite76_sha' in trial
    seven='seven76_sha' in trial
    if seven and (not firm76 or centered or opposite):
        raise Rejected('incompatible seven-axis prefix')
    if opposite and not centered:
        raise Rejected('missing 76 mm center parent')
    if centered and not firm76:
        raise Rejected('missing 76 mm six-step preload')
    if firm76 and not ramp76:
        raise Rejected('missing 76 mm preload parent')
    if 'sync76_sha' in trial or ramp76:
        from pear76_hold import DWELL_RECEIPT, SYNC_RECEIPT, RAMP_RECEIPT
        extra={'ramp76_sha','floor_m'} if ramp76 else {'sync76_sha'}
        if firm76:
            if trial['firm76_sha']!=RAMP_RECEIPT:
                raise Rejected('invalid 76 mm preload receipt')
            extra.add('firm76_sha')
        if seven:
            from pear76_hold import OPPOSITE_RECEIPT
            if trial['seven76_sha']!=OPPOSITE_RECEIPT:
                raise Rejected('invalid 76 mm seven-axis receipt')
            extra.add('seven76_sha')
        if centered:
            from pear76_hold import FIRM_RECEIPT
            if trial['center76_sha']!=FIRM_RECEIPT:
                raise Rejected('invalid 76 mm center receipt')
            extra.add('center76_sha')
            if opposite:
                from pear76_hold import CENTER_RECEIPT
                if trial['opposite76_sha']!=CENTER_RECEIPT:
                    raise Rejected('invalid 76 mm opposite receipt')
                extra.add('opposite76_sha')
        if (not ease or not trial.get('hold76_sha') or via or offset!=5435
                or (ramp76 and (trial['ramp76_sha']!=SYNC_RECEIPT or recheck is None))
                or (not ramp76 and trial['sync76_sha']!=DWELL_RECEIPT) or trial.get('segment_steps')!=24
                or guard.water_load_cap!=50 or not guard.held()
                or set(trial)!={'status','fixed','wrist','steps','hold76_sha','segment_steps'}|extra):
            raise Rejected('invalid 76 mm synchronized departure')
        # Transfer only the two-joint timing, not the 75 mm waypoints or preload.
        path=seven76(start,path) if seven else phase75(start,path,sync=True)
        if centered:
            path=center76(start,path,opposite=opposite)
        if ramp76:
            from tonic_close import advance
            preload=preload76(grip,trial['floor_m'],firm=firm76)
    commands=arm+(path-start)
    if 'static75_sha' in trial or (trial.get('static_control') and trial.get('hold75_sha')):
        if (not ease or not trial.get('hold75_sha') or not trial.get('ease75_sha')
                or not trial.get('static_control') or via or path.shape!=(72,7)
                or trial.get('static75_sha')!='eb78cd2e02285bfaf12cfe149944888cae96981056ed36f4609a6575bdcb0735'):
            raise Rejected('invalid 75 mm stationary control')
    if trial.get('static_control'):
        path[:]=start
        commands[:]=arm
    if 'dwell76_sha' in trial:
        from pear76_hold import STATIC_RECEIPT
        if (not ease or not trial.get('hold76_sha') or trial.get('static_control') or via
                or trial.get('dwell_commands')!=8 or trial['dwell76_sha']!=STATIC_RECEIPT
                or offset!=5435 or path.shape!=(72,7) or trial.get('segment_steps')!=24
                or guard.water_load_cap!=50 or not guard.held()):
            raise Rejected('invalid 76 mm dwell')
    if 'dwell76_sha' in trial or ramp76:
        # Also check the original lift so a longer path cannot defer its clearance gate.
        for key,origin,route in [('measured',start,path),('drive',arm,commands)]:
            record=trial['undelayed_'+key]=dict(origin=origin.tolist(),path=route.tolist())
            validate_path(origin,route,np.asarray(pp.joint_limits)[checker.indices])
            require_arm_frames(checker,origin,route,record)
            record['payload']=check_lift_prefix(checker,pose,route,arm_reference=origin)
        path=np.vstack((np.tile(start,(8,1)),path))
        commands=np.vstack((np.tile(arm,(8,1)),commands))
    for key,origin,route in [('measured',start,path),('drive',arm,commands)]:
        record=trial[key]=dict(origin=origin.tolist(),path=route.tolist())
        validate_path(origin,route,np.asarray(pp.joint_limits)[checker.indices])
        require_arm_frames(checker,origin,route,record)
        record['payload']=check_lift_prefix(checker,pose,route,arm_reference=origin)
    trial['status']='guarded_lift'
    if (trial.get('hold75_sha') or trial.get('hold76_sha') or trial.get('counter_rise_reference') or trial.get('shoulder_reference')
            or trial.get('wrist_lag_reference') or trial.get('reverse_firm_reference')):
        from sapien.physx import PhysxRigidDynamicComponent
        entity,=guard.target._objs
        rigid=entity.find_component_by_type(PhysxRigidDynamicComponent)
        com=np.r_[rigid.cmass_local_pose.p,1.]
        audit=trial['lift_contact_audit_only']=dict(
            mass_kg=float(rigid.mass),com_local_m=com[:3].tolist(),rows=[],
            columns='actor axial_from_com_m delta_shelf_m force_shelf_n torque_shelf_nm')
        guard.lift_contact_audit=checker.frame[:3,:3].T,com,audit['rows']
    guard.begin_lift(checker.frame[:3,2])
    audit_support=bool(trial.get('hold75_sha') or trial.get('hold76_sha') or trial.get('tangent_entry') or trial.get('shoulder_reference')
                       or trial.get('wrist_lag_reference') or trial.get('reverse_hold_sha'))
    if audit_support:
        # The early stop precedes lift_measurement; retain the rejected tick too.
        observer=guard.row_observer
        rows=trial['support_audit_only']=[]
        def watch(g,contacts):
            observer(g,contacts)
            deck=[dict(pair=list(pair),peak_ns=value,initial_ns=g.lift_support.get(pair))
                  for pair,value in contacts.items()
                  if g.deck.intersection(pair) and g.target_names.intersection(pair)]
            rows.append(dict(tick=g.lift_substep+1,clear_before=g.deck_clear_substeps,
                             deck=deck,forces=g.finger_readback()))
        guard.row_observer=watch
    try:
        for i,q in enumerate(np.vstack([commands,np.repeat(commands[-1:],12,axis=0)])):
            if (ramp75 or ramp76) and i<len(preload):
                grip=float(preload[i])
            if trial.get('hold75_sha'):
                guard.hold75_commands.append(np.r_[q,grip])
            if trial.get('hold76_sha'):
                guard.hold76_commands.append(np.r_[q,grip])
            guard.step(q,grip)
            actual=guard.hold.joints_now()
            row=dict(arm=actual[4:11].tolist(),jaws=actual[11:13].tolist(),
                     forces=guard.finger_readback(),audit=guard.lift_measurement)
            trial['steps'].append(row)
            if (not guard.held() or guard.tonic_ticks[-5:]!=[2]*5 or not np.isfinite(actual).all()
                    or abs(actual[11:13]-jaws).max()>.0015
                    or abs(actual[4:11]-path[min(i,len(path)-1)]).max()>.004):
                raise Rejected('tonic loaded tracking or contact lost')
            if ramp75 or ramp76:
                if min(actual[11:13])<trial['floor_m']:
                    raise Rejected('76 mm preload below aperture floor' if ramp76 else '75 mm preload below aperture floor')
                if i<len(preload):
                    advance(.02+.03*grip,actual[11:13],trial['floor_m'],True)
                    if len(row['forces'])!=2 or not all(x['passes_grasp_check'] for x in row['forces'].values()):
                        raise Rejected('76 mm preload contact direction' if ramp76 else '75 mm preload contact direction')
                if i+1==len(preload):
                    obs=guard.env.get_obs()
                    capture(obs,out/'preloaded.npz',include_right_head=True)
                    fixed,wrist=recheck(obs)
                    trial.update(preload_fixed=fixed,preload_wrist=wrist)
                    if (fixed['status']!='visible_target_pose_confirmed'
                            or wrist['status']!='wrist_pose_confirmed_against_offsets'):
                        raise Rejected('76 mm preload visual ambiguity' if ramp76 else '75 mm preload visual ambiguity')
        if trial.get('static_control'):
            raise Rejected('diagnostic only: stationary hold completed')
        capture(guard.env.get_obs(),out/'lifted.npz',include_right_head=True)
        if guard.deck_clear_substeps<40 or not .006<=guard.lift_measurement['rise_m']<=.012:
            raise Rejected('tonic departure not sustained')
        trial['status']='lift_only'
    finally:
        if audit_support:
            guard.row_observer=observer
        trial.update(substeps=guard.lift_substep,last=guard.lift_measurement,
                     contacts=guard.tonic_ticks[offset:],peak_ns=guard.peak_finger_impulse_ns)
