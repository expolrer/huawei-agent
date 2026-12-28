"""Stationary gripper tracking after a matched external disturbance in simulation."""
import hashlib
import json
import numpy as np
from audit_can_planner_result import audit, candidates
from can_planner_screen import scan
from full_shelf_recipe_close96 import LiveGuard, verify_sim_preopen, as_array
from recovery import Rejected


def verify_reference(root, out):
    vision=root/'audits/recovery_v02/canPlanner29.smzPu4O2/vision'
    prior=audit(vision, vision.parents[1], 'TonicWaterCan', 0)
    if (prior['sha256']!='06f6e3f7847bbeaf06267309aaf70cf4bd24d5360d7eb122858f1ce99bfe2868'
            or prior['contact']!='clear' or len(prior['directions'])!=2
            or any(v[0]!='screen_only' for v in prior['directions'].values())):
        raise Rejected('missing tonic screen')
    digest=hashlib.sha256()
    for f in sorted(out.glob('*.npz')):
        digest.update(f.name.encode()+hashlib.sha256(f.read_bytes()).digest())
    if out.name!='TonicWaterCan_tip' or digest.hexdigest()!='df0624f9c1e5ff30404803cb4769533b7466979787e5c348fed2402c82cdb6a3':
        raise Rejected('different tonic sensor input')
    return prior


def measured_path(packet,route,width,*,slow=False):
    n=88 if slow else 48
    jaws=np.asarray([row['jaws_m'] for row in packet['readback']],float)
    if (jaws.shape!=(n,2) or not np.isfinite(jaws).all() or jaws.min()<=.02 or jaws.max()>.05
            or packet['opening_m']!=width or route.ndim!=2 or route.shape[1]!=7
            or len(route)<n or not np.isfinite(route).all()):
        raise ValueError('unmatched aperture or route')
    return np.vstack((jaws,np.repeat(jaws[-1:],len(route)-n,axis=0)))


def sweep(root,verified,report,digest,out):
    from audit_tonic_readback import check
    parent=root/'audits/recovery_v02'
    summary=check(parent)
    if summary['sha256']!=digest:
        raise Rejected('stationary evidence changed')
    packet=json.loads((parent/'tonicAperture29.pw3Zq3l2/vision/TonicWaterCan_tip/calibration.json').read_bytes())
    return sweep_paths(verified,report,packet,summary,out)


def sweep_paths(verified,report,packet,summary,out,*,slow=False):
    if packet['routes']!=json.loads(json.dumps(report['routes'])):
        raise Rejected('different approach screen')
    report.update(status='sweep_only',stationary=summary,sweeps=[])
    for (checker,pose,width,route),row in zip(verified,report['routes'],strict=True):
        if len(route)*2!=row[3]['probes']:
            raise Rejected('different sweep length')
        widths=measured_path(packet,route,width,slow=slow)
        checks=[('nominal',None),('measured_tail_held',widths)]
        if slow:
            drives=slow_aperture(checker.start[checker.jaws],width,pear=out.name=='PearCiderBottle_tip')
            desired=.02+.03*drives
            np.testing.assert_allclose([[r['drive'],r['desired_m']] for r in packet['readback']],
                                       np.column_stack((drives,desired)),rtol=0,atol=1e-12)
            full=np.pad(desired,(0,len(route)-len(desired)),mode='edge')
            checks.append(('slow_nominal',np.repeat(full[:,None],2,axis=1)))
        entry=dict(side=int(row[0]),steps=len(route),status='rejected',
                   route_sha256=hashlib.sha256(route.tobytes()).hexdigest(),checks=[])
        report['sweeps'].append(entry)
        try:
            for label,extra in checks:
                entry['checking']=label
                verify_sim_preopen(checker,pose,route,width,extra_widths=extra)
                entry['checks'].append(label)
            entry.pop('checking')
            entry['status']='sweep_clear'
        except Rejected as exc:
            entry['reason']=str(exc)
        finally:
            checker.place(pose,checker.start)
    (out/'sweep.json').write_text(json.dumps(report,allow_nan=False))
    return report


def changed_surface_rays(before,ref,rays,fit,assets,scene):
    """Extend the reference before motion, using only changed depth on the fitted can."""
    from audit_can_axis import Meridian
    from audit_can_pixels import load_mesh,exclude_shelf
    from full_shelf_visual_probe import fixed_view_pairs,package_asset
    from payload_geometry import visual_matrix
    profile=Meridian.from_rings(load_mesh(package_asset(assets,'TonicWaterCan')))
    pose=visual_matrix(fit)
    earlier,fixed,_=fixed_view_pairs(before,ref)
    selected=set(rays)
    for name in ('head','right_head'):
        depth,rgb,k,c=fixed[name]
        old=earlier[name][0]
        y,x=np.nonzero((old-depth>.003)&(depth>.08)&np.isfinite(old))
        xyz=np.linalg.solve(k,np.vstack((x,y,np.ones(len(x))))).T*depth[y,x,None]@c[:3,:3].T+c[:3,3]
        local=(xyz-pose[:3,3])@pose[:3,:3]
        near=profile.residual(np.c_[local[:,2],np.linalg.norm(local[:,:2],axis=1)])<=.003
        if not near.any():
            continue
        box=np.array([xyz[near].min(0)-.001,xyz[near].max(0)+.001])
        clean=depth.copy()
        exclude_shelf({name:(clean,rgb,k,c)},scene,box)
        keep=near&(clean[y,x]>.08)
        selected.update((name,int(v),int(u)) for v,u in zip(y[keep],x[keep]))
    return sorted(selected)


def approach(hold,shelf,target,before,settled,nominal,search,model,out,root,report,verified,tracked,digest,changed=False,close=False):
    from audit_tonic_readback import review_sweep
    from full_shelf_visual_probe import sensor_views, matrix, detect, capture
    from full_shelf_temporal_track import expand_reference_rays,confirm_visible_rays,confirm_wrist_against_offsets
    job=root/'audits/recovery_v02/tonicSweep29.4VKXLAW1'
    manifest=(job/'source.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!='5c457f54dce5a3bbe02cec0a92bbf6c62209be6dbde038ac25916de7a3a88b5d':
        raise Rejected('different sweep manifest')
    for line in manifest.decode().splitlines():
        sha,name=line.split(maxsplit=1)
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=sha:
            raise Rejected('changed sweep code')
    proof=review_sweep(job)
    return guarded_approach(hold,shelf,target,before,settled,nominal,search,model,out,root,report,verified,tracked,digest,proof,changed,close)


def berry_reference(before,ref,nominal,search,fit,scene,model):
    from audit_can_axis import bridge_depth
    from audit_can_pixels import exclude_shelf
    from full_shelf_visual_probe import detect
    from payload_geometry import visual_matrix
    clean={name:(d.copy(),rgb,k,p) for name,(d,rgb,k,p) in ref.items()}
    region=search.copy()
    region[:,0]+=np.array([-1,1])*model.z[-1]
    exclude_shelf(clean,scene,region)
    info,_,_=detect(before,clean,nominal,search)
    if info['status']!='no_unique_color_component':
        raise Rejected('different berry reference')
    pixels,xyz=bridge_depth(before,clean,nominal,search)
    pose=visual_matrix(fit)
    local=(xyz-pose[:3,3])@pose[:3,:3]
    near=model.residual(np.c_[local[:,2],np.linalg.norm(local[:,:2],axis=1)])<=.003
    pixels=[p for p,ok in zip(pixels,near,strict=True) if ok]
    if len(pixels)<65 or not {'head','right_head'}.issubset(p[0] for p in pixels):
        raise Rejected('insufficient berry surface')
    return pixels


def guarded_approach(hold,shelf,target,before,settled,nominal,search,model,out,root,report,verified,tracked,digest,proof,changed=False,close=False,*,slow=False,berry_reverse=False,hold75=None):
    from full_shelf_visual_probe import sensor_views, matrix, detect, capture
    from full_shelf_temporal_track import expand_reference_rays,confirm_visible_rays,confirm_wrist_against_offsets
    if (changed or close) and out.name!='TonicWaterCan_tip':
        raise Rejected('tonic-only extension')
    if digest!=proof['sha256'] or proof['sweeps']!=report['sweeps']:
        raise Rejected('different live sweep')
    i=next((i for i,s in enumerate(proof['sweeps']) if s['status']=='sweep_clear'),None)
    import os
    from long_planner_batch import APPROACH76,HOLD76,LIFT76
    open76=os.getenv('SIM_LONG_ENTRY') in APPROACH76
    hold76=os.getenv('SIM_LONG_ENTRY') in (HOLD76,LIFT76)
    lift76=os.getenv('SIM_LONG_ENTRY')==LIFT76
    if lift76!=('SIM_LONG_LIFT76_SHA' in os.environ) or (lift76 and not os.getenv('SIM_LONG_LIFT76_SHA')):
        raise Rejected('isolated 76 mm departure only')
    if hold76!=('SIM_LONG_HOLD76_SHA' in os.environ) or (hold76 and not os.getenv('SIM_LONG_HOLD76_SHA')):
        raise Rejected('isolated 76 mm hold only')
    if open76 and (not __debug__ or not slow or i!=0 or out.name!='PearCiderBottle_tip'
                   or close or hold75 is not None or changed or berry_reverse
                   or any(k.startswith('SIM_PEAR') or k=='SIM_STATIONARY_SWEEP' for k in os.environ)
                   or os.getenv('SIM_LONG_BAND_MM')!='76' or os.getenv('SIM_LONG_OPEN76_SHA')!=digest
                   or report['band_m']!=.076 or len(tracked)!=2 or proof['clear']!=[1,-1]):
        raise Rejected('isolated 76 mm forward open approach only')
    if hold75 is not None and (not hold75 or not slow or changed or close or berry_reverse
            or out.name!='PearCiderBottle_tip' or os.getenv('SIM_LONG_ENTRY')!='pearBand75'
            or os.getenv('SIM_PEAR75_HOLD')!=hold75 or not __debug__):
        raise Rejected('isolated 75 mm hold only')
    if 'SIM_TONIC_REVERSE' in os.environ:
        from audit_tonic_open import review
        if (not changed or close or slow or berry_reverse or i!=0 or out.name!='TonicWaterCan_tip'
                or digest!='817a83a71db3aa416b8af736974da7f7bf30026b73755b9c811427db51ebc00c'
                or [s['side'] for s in proof['sweeps']]!=[1,-1]
                or proof['sweeps'][1]['status']!='sweep_clear' or report['routes'][1][0]!=-1
                or proof['sweeps'][1]['steps']!=1141
                or hashlib.sha256(verified[1][3].tobytes()).hexdigest()!=proof['sweeps'][1]['route_sha256']):
            raise Rejected('invalid centered reverse route')
        stopped=review(root/'audits/recovery_v02',changed=True,center=True,stopped=True)
        if stopped['sha256']!=os.environ['SIM_TONIC_REVERSE']:
            raise Rejected('center stop proof mismatch')
        report['previous_stop']=stopped
        i=1
    if berry_reverse:
        from audit_berry_open import review_slow
        if (not slow or close or changed or out.name!='BerryEnergyCan_tip' or i!=0
                or [s['side'] for s in proof['sweeps']]!=[1,-1]
                or proof['sweeps'][1]['status']!='sweep_clear' or proof['sweeps'][1]['steps']!=1155
                or report['routes'][1][0]!=-1):
            raise Rejected('invalid berry reverse route')
        report['previous_stop']=review_slow(root/'audits/recovery_v02',stopped=True)
        i=1
    reverse_pear='SIM_PEAR_REVERSE' in os.environ
    reverse_ramp='SIM_PEAR_REVERSE_RAMP' in os.environ
    if 'SIM_PEAR_REVERSE_PULSE' in os.environ and ('SIM_PEAR_REVERSE_BALANCE' not in os.environ or
            os.environ['SIM_PEAR_REVERSE_PULSE']!='fa374f4cff168c1e67c478df455efa052c5b603b7a039e8f476f733899b32a5c'):
        raise Rejected('invalid reverse pulse route')
    if 'SIM_PEAR_REVERSE_BALANCE' in os.environ and ('SIM_PEAR_REVERSE_EASE' not in os.environ or
            os.environ['SIM_PEAR_REVERSE_BALANCE']!='710de7041c628a0d874a6876609477b66366f868d196f07ccfe62213ffb53811'):
        raise Rejected('invalid reverse balance route')
    if 'SIM_PEAR_REVERSE_EASE' in os.environ and ('SIM_PEAR_REVERSE_FIRM' not in os.environ or
            os.environ['SIM_PEAR_REVERSE_EASE']!='84ba30db23fef216e8a7f0b12a58837180850a7d6d718bbc557db27fb13d80e4'):
        raise Rejected('invalid reverse ease route')
    if 'SIM_PEAR_REVERSE_FIRM' in os.environ and (not reverse_ramp or
            os.environ['SIM_PEAR_REVERSE_FIRM']!='7fe3239dbac6b6e6888e5ae9e17dcc079b702302d606650b94705457d1262de9'):
        raise Rejected('unmatched reverse firm preload')
    if reverse_ramp and (not reverse_pear or 'SIM_PEAR_LIFT' not in os.environ or
            os.environ['SIM_PEAR_REVERSE_RAMP']!='7be16afea576753caa6b7b96fb45f14b71d3c537c26eaf722478ed0a1e31cbf9'):
        raise Rejected('unmatched reverse preload')
    if reverse_pear:
        if (not __debug__ or os.environ['SIM_PEAR_REVERSE']!='1' or not slow or close or changed or berry_reverse
                or i!=0 or out.name!='PearCiderBottle_tip' or 'SIM_TONIC_REVERSE' in os.environ
                or any(k.startswith('SIM_PEAR_') and k not in ('SIM_PEAR_REVERSE','SIM_PEAR_SLOW_OPEN',
                        'SIM_PEAR_SLOW_SWEEP','SIM_PEAR_APERTURE','SIM_PEAR_CLOSE','SIM_PEAR_LIFT',
                        'SIM_PEAR_REVERSE_RAMP','SIM_PEAR_REVERSE_FIRM','SIM_PEAR_REVERSE_EASE',
                        'SIM_PEAR_REVERSE_BALANCE','SIM_PEAR_REVERSE_PULSE') for k in os.environ)
                or ('SIM_PEAR_LIFT' in os.environ and ('SIM_PEAR_CLOSE' not in os.environ
                    or os.environ['SIM_PEAR_LIFT']!='57ac599f303430f2c58625d85c63cdab4cd492aee1ff1e524161143eac828f0f'))
                or ('SIM_PEAR_CLOSE' in os.environ and os.environ['SIM_PEAR_CLOSE']!='c6271dbdaaa4e1e4f9cf42616334345420e3b32d1b2d338f25cfd95023b2128a')
                or [s['side'] for s in proof['sweeps']]!=[1,-1]
                or proof['sweeps'][1]['status']!='sweep_clear' or proof['sweeps'][1]['steps']!=1071
                or proof['sweeps'][1]['route_sha256']!='d6baa10df5c04d257da1c26066a55718e51bbac14ba8651f342416c1fb1b125d'
                or report['routes'][1][0]!=-1 or len(tracked)!=2):
            raise Rejected('invalid pear reverse open route')
        from audit_multi_pose import checked
        previous=root/'audits/recovery_v02/pearWristLagGroup29.Kt0TrwVj/vision/PearCiderBottle_tip/open.json'
        digest_stop='e331ed2ad1a3a332d34978c2d8c11f988ddbde0477eb25bebfdd64d2a3c4854d'
        stop=json.loads(checked(previous,digest_stop))
        if (stop['side']!=1 or stop['sweeps']!=proof['sweeps']
                or stop['reason']!='new or increasing deck contact during held motion'):
            raise Rejected('pear departure stop mismatch')
        report['previous_stop']=digest_stop
        i=1
    if i is None:
        raise Rejected('no screened path')
    checker,pose,width,route=verified[i]
    drives=verify_sim_preopen(checker,pose,route,width)
    if slow:
        from audit_berry_slow import review_slow_sweep
        pear=out.name=='PearCiderBottle_tip'
        if pear and os.getenv('SIM_LONG_ENTRY')=='pearBand75':
            from pear75 import checked_sweep
            if (i!=0 or berry_reverse or reverse_pear or os.getenv('SIM_PEAR75_STAGE')!='open'
                    or os.getenv('SIM_PEAR75_PROOF')!=digest or os.getenv('SIM_LONG_BAND_MM')!='75'
                    or any(k.startswith('SIM_PEAR_') for k in os.environ)
                    or report['band_m']!=.075 or len(tracked)!=2):
                raise Rejected('invalid 75 mm open approach')
            expected=checked_sweep(root/'audits/recovery_v02')
        elif open76:
            from audit_pear76_sweep import checked76
            expected=checked76(root/'audits/recovery_v02')
        elif pear:
            from audit_center_sweep import pear_sweep
            if berry_reverse or digest!='adf71c957b4725032f759d6a7ef9a6fcae31ee99a90ab4b3f95c495eebcb10da' or i!=int(reverse_pear):
                raise Rejected('invalid pear slow approach')
            expected=pear_sweep(root/'audits/recovery_v02',deep=True,slow=True)
        elif out.name=='BerryEnergyCan_tip':
            expected=review_slow_sweep(root/'audits/recovery_v02')
        else:
            raise Rejected('unknown slow approach')
        if (changed or close or proof!=expected
                or proof['sweeps'][i]['checks']!=['nominal','measured_tail_held','slow_nominal']
                or proof['sweeps'][i]['route_sha256']!=hashlib.sha256(route.tobytes()).hexdigest()):
            raise Rejected('invalid slow approach')
        ramp=slow_aperture(checker.start[checker.jaws],width,pear=pear)
        drives=np.pad(ramp,(0,len(route)-len(ramp)),mode='edge')
        report['slow_ramp_steps']=80
    inverse=np.linalg.inv(matrix(shelf))
    ref=sensor_views(settled,inverse)
    _,pixels,_=detect(before,ref,nominal,search)
    if not pixels and out.name=='BerryEnergyCan_tip' and not (changed or close):
        from audit_can_axis import Meridian
        from audit_can_pixels import load_mesh
        from full_shelf_visual_probe import package_asset
        if not slow and digest!='7a8dd828011ccf5ef7873a8c93a6d04218df7164ed12930dbbd9c6e3ff0bc4be':
            raise Rejected('different berry sweep')
        model=Meridian.from_rings(load_mesh(package_asset(root/'shelf_recovery_assets_v01','BerryEnergyCan')))
        scene=load_mesh(out.parent/'scene/shelf_metal_lateral_gap2.glb')
        pixels=berry_reference(before,ref,nominal,search,tracked[i],scene,model)
        report['bridge_pixels']=len(pixels)
    if not pixels or model is None:
        raise Rejected('no visual reference')
    rays=expand_reference_rays(ref,pixels,tracked[i],model)
    if changed:
        from audit_can_pixels import load_mesh
        scene=load_mesh(out.parent/'scene/shelf_metal_lateral_gap2.glb')
        extended=changed_surface_rays(before,ref,rays,tracked[i],root/'shelf_recovery_assets_v01',scene)
        report['reference_counts']=[len(rays),len(extended)]
        if not set(rays)<set(extended):
            raise Rejected('no extra surface evidence')
        rays=extended
    palette=np.asarray([ref[c][1][y,x] for c,y,x in pixels])
    dt=float(hold.env.control_timestep)
    path=np.vstack([hold.joints_now()[4:11],route,route[-1]])
    if not (np.isfinite(path).all() and abs(dt-.05)<1e-7
            and np.max(abs(np.diff(path,axis=0)))<=.9*dt
            and np.max(abs(np.diff(path,n=2,axis=0)))<=2.5*dt**2):
        raise Rejected('open path dynamics')
    checkpoints=[int(len(route)*x) for x in (.48,.70)]+[len(route)+8]
    report.update(status='approach_stopped',sweep_digest=digest,side=proof['sweeps'][i]['side'],
                  scheduled=checkpoints,observations=[],closure_commands=0)
    with LiveGuard(hold,shelf,target) as guard:
        guard.shelf_arm_frames=checker.shelf_arm_frames
        pear_digest=os.getenv('SIM_PEAR_CLOSE')
        if pear_digest and (not slow or close or changed or out.name!='PearCiderBottle_tip'):
            raise Rejected('isolated slow pear closure only')
        if close or pear_digest or hold75 or hold76:
            from tonic_close import record_contacts
            guard.tonic_ticks=[]
            guard.row_observer=record_contacts
        if hold75 or open76:
            start_q=hold.joints_now().copy()
            actual=[]
            requested=[]
            if hold75:
                guard.hold75_commands=requested
            if hold76:
                guard.hold76_commands=requested
            def observe(g,contacts):
                if hold75 or hold76:
                    record_contacts(g,contacts)
                impulses=[sum(v for pair,v in contacts.items()
                              if finger in pair and g.target_names.intersection(pair))
                          for finger in sorted(g.fingers)]
                actual.append(np.r_[g.guard_commands,hold.joints_now(),impulses])
            guard.row_observer=observe
        try:
            for n in range(1,checkpoints[-1]+1):
                k=min(n,len(route))-1
                report['arm_commands']=n
                if hold75 or open76:
                    requested.append(np.r_[route[k],drives[k]])
                guard.step(route[k],float(drives[k]))
                q=hold.joints_now()
                err=float(np.max(abs(q[4:11]-route[k])))
                gap=float(np.max(abs(q[11:13]-(.02+.03*drives[k]))))
                report.update(tracking_rad=err,jaw_error_m=gap)
                if (not np.isfinite(q).all() or err>(.004 if n==checkpoints[-1] else .025)
                        or gap>(.00042 if n<=40 else .000287)):
                    raise Rejected('open path tracking')
                if n in checkpoints:
                    obs=hold.env.get_obs()
                    capture(obs,out/f'open_{n}.npz',include_right_head=True)
                    views=sensor_views(obs,inverse)
                    mark=confirm_visible_rays(ref,views,rays,surface_span_m=(.040,.012))
                    wrist=confirm_wrist_against_offsets(views['wrist'],tracked[i],model,palette,exact_profile=True)
                    report['observations'].append(dict(step=n,fixed=mark,wrist=wrist))
                    if (mark['status']!='visible_target_pose_confirmed'
                            or wrist['status']!='wrist_pose_confirmed_against_offsets'):
                        raise Rejected('open approach visual ambiguity')
            report['status']='open_approach_only'
            if hold76:
                from pear76_hold import close_only
                close_only(guard,checker,pose,width,route[-1],report,root,out,
                           os.environ['SIM_LONG_HOLD76_SHA'],start_q,requested,actual)
                if lift76:
                    from pear76_hold import lift_only
                    views=sensor_views(hold.env.get_obs(),inverse)
                    fixed=confirm_visible_rays(ref,views,rays,surface_span_m=(.040,.012))
                    wrist=confirm_wrist_against_offsets(views['wrist'],tracked[i],model,palette,exact_profile=True)
                    def check76(obs):
                        v=sensor_views(obs,inverse)
                        return (confirm_visible_rays(ref,v,rays,surface_span_m=(.040,.012)),
                                confirm_wrist_against_offsets(v['wrist'],tracked[i],model,palette,exact_profile=True))
                    lift_only(guard,checker,pose,route[-1],report,root,out,fixed,wrist,
                              start_q,actual,os.environ['SIM_LONG_LIFT76_SHA'],recheck=check76)
            if hold75:
                from pear75 import close_only
                close_only(guard,checker,pose,width,route[-1],report,root,out,hold75)
                if 'SIM_PEAR75_LIFT' in os.environ:
                    from pear75 import lift_only
                    views=sensor_views(hold.env.get_obs(),inverse)
                    fixed=confirm_visible_rays(ref,views,rays,surface_span_m=(.040,.012))
                    wrist=confirm_wrist_against_offsets(views['wrist'],tracked[i],model,palette,exact_profile=True)
                    def check75(obs):
                        v=sensor_views(obs,inverse)
                        return (confirm_visible_rays(ref,v,rays,surface_span_m=(.040,.012)),
                                confirm_wrist_against_offsets(v['wrist'],tracked[i],model,palette,exact_profile=True))
                    lift_only(guard,checker,pose,route[-1],report,root,out,fixed,wrist,
                              start_q,actual,os.environ['SIM_PEAR75_LIFT'],recheck=check75)
            if pear_digest:
                from tonic_close import pear_close
                pear_close(guard,checker,pose,width,route[-1],report,root,out,pear_digest,reverse=reverse_pear)
                if os.getenv('SIM_PEAR_LIFT'):
                    from tonic_lift import pear_departure
                    views=sensor_views(hold.env.get_obs(),inverse)
                    fixed=confirm_visible_rays(ref,views,rays,surface_span_m=(.040,.012))
                    wrist=confirm_wrist_against_offsets(views['wrist'],tracked[i],model,palette,exact_profile=True)
                    def pear_views(obs):
                        v=sensor_views(obs,inverse)
                        return (confirm_visible_rays(ref,v,rays,surface_span_m=(.040,.012)),
                                confirm_wrist_against_offsets(v['wrist'],tracked[i],model,palette,exact_profile=True))
                    pear_departure(guard,checker,pose,route[-1],report,root,out,fixed,wrist,
                                   os.environ['SIM_PEAR_LIFT'],reverse=reverse_pear,
                                   recheck=pear_views if reverse_ramp else None)
            if close:
                from tonic_close import close_probe
                close_probe(guard,checker,pose,width,route[-1],report,root,out)
                import os
                if os.environ.get('SIM_TONIC_LIFT')=='1':
                    from tonic_lift import probe
                    views=sensor_views(hold.env.get_obs(),inverse)
                    fixed=confirm_visible_rays(ref,views,rays,surface_span_m=(.040,.012))
                    wrist=confirm_wrist_against_offsets(views['wrist'],tracked[i],model,palette,exact_profile=True)
                    def recheck(obs):
                        v=sensor_views(obs,inverse)
                        return (confirm_visible_rays(ref,v,rays,surface_span_m=(.040,.012)),
                                confirm_wrist_against_offsets(v['wrist'],tracked[i],model,palette,exact_profile=True))
                    probe(guard,checker,pose,route[-1],report,root,out,fixed,wrist,
                          recheck if os.environ.get('SIM_TONIC_PRELOAD')=='1' else None)
        except Rejected as exc:
            if (hold75 or hold76) and report['status']=='open_approach_only':
                report['status']='closure_stopped'
            report['reason']=str(exc)
        finally:
            report['neighbor_peak_m']=guard.peak_neighbor_m
            if open76:
                trace=out/('hold76_trace.npz' if hold76 else 'open76_trace.npz')
                extra={'reference_open':os.environ['SIM_LONG_HOLD76_SHA']} if hold76 else {}
                if lift76:
                    extra['reference_hold']=os.environ['SIM_LONG_LIFT76_SHA']
                with trace.open('xb') as f:
                    np.savez_compressed(f,initial_q=start_q,route=route,drives=drives,
                        actual_fields=['command_1based',*hold.labels,'left_ns','right_ns'],
                        actual=np.asarray(actual).reshape(-1,len(start_q)+3),
                        requested_arm7_drive=np.asarray(requested).reshape(-1,8),
                        sim_hz=guard.env.sim_freq,control_s=dt,reference_sweep=digest,**extra)
                report['trace_sha256']=hashlib.sha256(trace.read_bytes()).hexdigest()
            (out/'open.json').write_text(json.dumps(report,allow_nan=False))
            if hold75:
                np.savez_compressed(out/'hold75_trace.npz',initial_q=start_q,
                    actual_fields=['command_1based',*hold.labels,'left_ns','right_ns'],
                    actual=np.asarray(actual).reshape(-1,len(start_q)+3),
                    requested_arm7_drive=np.asarray(guard.hold75_commands).reshape(-1,8),
                    sim_hz=guard.env.sim_freq,control_s=dt,reference_open=hold75)
    return report


def calibrate(hold,shelf,target,before,settled,nominal,search,model,out,*,root,planner,sweep_digest=None,open_digest=None,changed=False,close=False):
    import os
    if any(k in os.environ for k in ('SIM_TONIC_CENTER','SIM_TONIC_CENTER_PLAN','SIM_CENTER_OPEN')):
        from tonic_center_review import SCREEN,reference,verify_routes
        if (os.getenv('SIM_TONIC_CENTER')!=SCREEN or changed or close
                or open_digest is not None or sweep_digest is not None or not __debug__):
            raise Rejected('isolated center calibration only')
        prior,view=reference(root/'audits/recovery_v02',os.environ['SIM_TONIC_CENTER_PLAN'])
        tracked=None
        if 'SIM_CENTER_OPEN' in os.environ:
            from audit_center_sweep import tonic_sweep
            proof=tonic_sweep(root/'audits/recovery_v02')
            if (os.environ.get('SIM_STATIONARY_SWEEP')!='81765b963e1a12f43c92bd3f2842923360f523147592853fe4992260e8b5fa4a'
                    or proof['sha256']!=os.environ['SIM_CENTER_OPEN'] or set(proof['clear'])!={-1,1}):
                raise Rejected('unverified centered sweep')
            verify_reference(root,out)
            tracked=[]
        verified=[]
        report=scan(hold,shelf,target,before,settled,nominal,search,model,out,
                    root=root,planner=planner,calibration=verified,tracked=tracked)
        verify_routes(report,view['tonic_center'])
        if len(verified)!=2 or json.loads(json.dumps(report['routes'],allow_nan=False))!=view['routes']:
            raise Rejected('changed center calibration route')
        if 'SIM_STATIONARY_SWEEP' in os.environ:
            from audit_stationary_pair import verified_packet
            packet,summary=verified_packet(root/'audits/recovery_v02','TonicWaterCan',os.environ['SIM_STATIONARY_SWEEP'])
            result=sweep_paths(verified,report,packet,summary,out)
            if tracked is not None:
                if len(tracked)!=2 or result['sweeps']!=proof['sweeps']:
                    raise Rejected('changed centered paths')
                return guarded_approach(hold,shelf,target,before,settled,nominal,search,model,out,
                                        root,result,verified,tracked,proof['sha256'],proof,changed=True,close=False)
            return result
        return stationary_readback(hold,shelf,target,out,verified,report,prior)
    prior=verify_reference(root,out)
    verified=[]
    tracked=[]
    report=scan(hold,shelf,target,before,settled,nominal,search,model,out,
                root=root,planner=planner,calibration=verified,tracked=tracked)
    if candidates(report)!=prior['directions'] or len(verified)!=2:
        (out/'screen_mismatch.json').write_text(json.dumps(dict(
            live=report,expected=prior['directions'],verified=len(verified)),allow_nan=False))
        raise Rejected('changed live screen')
    if sweep_digest is not None:
        sweep(root,verified,report,sweep_digest,out)
        if open_digest:
            return approach(hold,shelf,target,before,settled,nominal,search,model,out,root,report,verified,tracked,open_digest,changed,close)
        return report
    return stationary_readback(hold,shelf,target,out,verified,report,prior)


def slow_aperture(start,width,*,pear=False):
    if not .02<width<min(start)<=max(start)<=.05 or abs(width-(.034 if pear else .0315))>1e-8:
        raise Rejected('invalid slow aperture')
    values=np.pad(np.linspace(min(start),width,81)[1:],(0,8),mode='edge')
    return (values-.02)/.03


def stationary_readback(hold,shelf,target,out,verified,report,prior,*,slow=False):
    checker,pose,width,_=verified[0]
    arm=checker.start[checker.indices].copy()
    route=np.repeat(arm[None,:],48,axis=0)
    drives=verify_sim_preopen(checker,pose,route,width)
    if slow:
        pear=out.name=='PearCiderBottle_tip'
        if pear:
            if (report.get('previous_sweep')!='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2'
                    or report.get('previous_stop')!='0f51e03f7ae08427da20ecbe2e7a1e27b55e51db277a4a4bd73022a600e21a92'):
                raise Rejected('missing deep pear stop evidence')
        elif out.name!='BerryEnergyCan_tip' or not report.get('previous_sweep'):
            raise Rejected('unverified slow aperture')
        drives=slow_aperture(checker.start[checker.jaws],width,pear=pear)
        route=np.repeat(arm[None,:],len(drives),axis=0)
        widths=np.repeat((.02+.03*drives)[:,None],2,axis=1)
        verify_sim_preopen(checker,pose,route,width,extra_widths=widths)
        report['ramp_steps']=80
    rows=[]
    report.update(status='stationary_guarded_stop',reference=prior['sha256'],
                  readback=rows,opening_m=width)
    with LiveGuard(hold,shelf,target) as guard:
        guard.shelf_arm_frames=checker.shelf_arm_frames
        try:
            for drive in drives:
                report['stationary_steps']=len(rows)+1
                guard.step(arm,float(drive))
                q=as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
                drift=float(np.max(abs(q[checker.indices]-arm)))
                if not np.isfinite(q).all() or drift>.004:
                    raise Rejected('stationary arm drift')
                rows.append(dict(drive=float(drive),jaws_m=q[checker.jaws].tolist(),
                                 desired_m=.02+.03*float(drive),drift_rad=drift))
                if slow:
                    gap=float(np.max(abs(q[checker.jaws]-rows[-1]['desired_m'])))
                    rows[-1]['error_m']=gap
                    if gap>(.00042 if len(rows)<=40 else .000287):
                        raise Rejected('slow aperture tracking')
            report.update(status='stationary_readback_only',substeps=guard.guard_substeps)
        except Rejected as exc:
            report['reason']=str(exc)
        finally:
            (out/'calibration.json').write_text(json.dumps(report,allow_nan=False))
    return report
