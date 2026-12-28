"""Guarded stationary jaw readback for the archived pear fixture only."""
import json
from audit_multi_pose import checked
from audit_long_screen import paired_split, settings
from audit_can_planner_result import candidates


def reference(parent):
    result=paired_split(parent)
    row,=[r for r in result['rows'] if r['case']=='PearCiderBottle' and r['index']==0]
    if set(row.get('screened_sides',()))!={1,-1}:
        raise ValueError('both pear paths required')
    path=parent/'longSplitPlan29.tvwEx5OA/fixture_0/vision/full_shelf_visual_readback.json'
    digest='bca6977565b5a2f3c869f581ea132d028c88aacecbfd44eff34ccf98bf563f5c'
    doc=json.loads(checked(path,digest))
    if row['sha256']!=digest or doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9':
        raise ValueError('changed split reference')
    t,=[t for t in doc['trials'] if t['case']==row['case']]
    return row,t['active_view']


def deep_reference(parent):
    from audit_long_group import review_group
    job='pearDeepPlan0Group29.dooKM8cr'
    row=review_group(parent,job)
    digest='ba71320138509c60413104920eb8c4f6f3d5874c51db781e47e1e6e6e3ebf91f'
    doc=json.loads(checked(parent/job/'vision/full_shelf_visual_readback.json',digest))
    if row['sha256']!=digest or any(row['routes'][s][0]!='screen_only' for s in (1,-1)):
        raise ValueError('deep pear paths not verified')
    t,=[t for t in doc['trials'] if t['case']=='PearCiderBottle']
    return row,t['active_view']


def validate(report,expected,widths,*,deep=False):
    if deep:
        if tuple(report[k] for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'))!=(56.25,-6,.023,.060,10):
            raise ValueError('changed deep pear settings')
    else:
        settings(report,False,False,True,'PearCiderBottle')
    if (len(widths)!=2 or any(not abs(w-.034)<1e-8 for w in widths)
            or candidates(report)!=candidates(expected)
            or json.loads(json.dumps(report['routes'],allow_nan=False))!=expected['routes']):
        raise ValueError('different pear path or width')


def calibrate(hold,shelf,target,before,settled,nominal,search,model,out,*,root,planner,long_fixture):
    from can_planner_screen import scan
    from tonic_aperture import stationary_readback
    if not __debug__ or long_fixture!=0 or out.name!='PearCiderBottle_tip':
        raise ValueError('wrong stationary fixture')
    import os
    deep=os.getenv('SIM_LONG_ENTRY')=='pear2300'
    tracked=None
    slow_open=os.getenv('SIM_PEAR_SLOW_OPEN')
    if slow_open:
        from audit_center_sweep import pear_sweep
        if not deep or 'SIM_PEAR_SLOW_SWEEP' not in os.environ or 'SIM_PEAR_OPEN' in os.environ:
            raise ValueError('isolated deep pear slow approach only')
        proof=pear_sweep(root/'audits/recovery_v02',deep=True,slow=True)
        if proof['sha256']!=slow_open or proof['clear']!=[1,-1]:
            raise ValueError('unverified slow sweep')
        tracked=[]
    if os.getenv('SIM_PEAR_OPEN')=='1':
        from audit_center_sweep import pear_sweep
        if not deep or os.getenv('SIM_STATIONARY_SWEEP')!='3a8c92536380cd0fa047e8fb39d5f2adfc26eb05ce8f58d22d59b87357a5baad':
            raise ValueError('missing deep calibration')
        proof=pear_sweep(root/'audits/recovery_v02',deep=True)
        if proof['sha256']!='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2' or proof['clear']!=[1,-1]:
            raise ValueError('changed deep sweep')
        tracked=[]
    row,expected=(deep_reference if deep else reference)(root/'audits/recovery_v02')
    paths=[]
    report=scan(hold,shelf,target,before,settled,nominal,search,model,out,
                root=root,planner=planner,long_fixture=0,calibration=paths,tracked=tracked)
    validate(report,expected,[p[2] for p in paths],deep=deep)
    if 'SIM_PEAR_SLOW_SWEEP' in os.environ:
        from audit_pear_slow import review
        from tonic_aperture import sweep_paths
        if not deep or (tracked is not None and not slow_open) or {'SIM_STATIONARY_SWEEP','SIM_PEAR_SLOW'} & os.environ.keys():
            raise ValueError('isolated slow pear sweep only')
        parent=root/'audits/recovery_v02'
        summary=review(parent)
        if summary['sha256']!=os.environ['SIM_PEAR_SLOW_SWEEP'] or summary['steps']!=88 or summary['first_violation'] is not None:
            raise ValueError('invalid slow pear evidence')
        packet=json.loads((parent/'pearDepthSlowGroup29.DyfDvGKV/vision/PearCiderBottle_tip/calibration.json').read_bytes())
        result=sweep_paths(paths,report,packet,summary,out,slow=True)
        if not slow_open:
            return result
    if os.getenv('SIM_PEAR_SLOW')=='1':
        from audit_pear_open import review
        if not deep or tracked is not None or 'SIM_STATIONARY_SWEEP' in os.environ:
            raise ValueError('isolated deep pear slow calibration only')
        stop=review(root/'audits/recovery_v02')
        if stop['steps']!=7 or stop['reason']!='open path tracking':
            raise ValueError('unexpected pear stop')
        report.update(previous_stop=stop['sha256'],
                      previous_sweep='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2')
        return stationary_readback(hold,shelf,target,out,paths,report,row,slow=True)
    if 'SIM_STATIONARY_SWEEP' in os.environ:
        from audit_stationary_pair import verified_packet
        from tonic_aperture import sweep_paths
        packet,summary=verified_packet(root/'audits/recovery_v02','PearCiderBottle',os.environ['SIM_STATIONARY_SWEEP'],deep=deep)
        result=sweep_paths(paths,report,packet,summary,out)
    if slow_open or 'SIM_STATIONARY_SWEEP' in os.environ:
        if tracked is not None:
            from tonic_aperture import guarded_approach
            from radial_pose import RadialProfile
            from full_shelf_visual_probe import package_asset
            if len(tracked)!=2 or result['sweeps']!=proof['sweeps']:
                raise ValueError('changed live pear paths')
            profile=RadialProfile.from_glb(package_asset(root/'shelf_recovery_assets_v01','PearCiderBottle'))
            return guarded_approach(hold,shelf,target,before,settled,nominal,search,profile,out,
                                    root,result,paths,tracked,proof['sha256'],proof,close=False,slow=bool(slow_open))
        return result
    return stationary_readback(hold,shelf,target,out,paths,report,row)
