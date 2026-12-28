"""Two fixed pear falls. Verify the isolated 24.75 mm planner input."""
import json
from audit_multi_pose import checked, sources
from audit_fine_scores import stages
from long_tilt_screen import bilateral
from long_planner_batch import entry_settings


def verify_deep(parent):
    job=parent/'pearDeepB29.5Dont1EJ'
    sources(job,'b46dde4af1c2db590347f28203bb89086c1a02edb5c6801ded5611f41b124861')
    lines=checked(job/'screen.log','c55284640d2d474ffe3d5a8528b69d03ba47eab70c0cd4cb341c8582f4f5c386').splitlines()
    grid=[[a,s] for a in (56.5,56.25) for s in (.023,.0225,.02325)]
    assert lines[-1]==b'complete' and len(lines)==15
    assert json.loads(lines[1])==dict(case='PearCiderBottle',grid=grid,tilt=-6,fixtures=[1,0])
    pairs=[(i,a,s) for i in (1,0) for a,s in grid]
    for key,r in zip(pairs,map(json.loads,lines[2:-1]),strict=True):
        assert (r['index'],r['angle'],r['setback'])==key
        assert r['case']=='PearCiderBottle' and r['motion_authorized'] is False
        assert r['height']==.060 and r['tilt']==-6
        if key[1:]==(56.25,.023):
            assert bilateral(r['paths']) and stages(r)=={1:{},-1:{}}


def verify_band75(parent):
    if not __debug__ or entry_settings('PearCiderBottle')!=(56.25,-6.,.023):
        raise ValueError('unexpected band planner')
    job=parent/'pearBand29.a45Os5qG'
    lines=checked(job/'screen.log','800162306427c6947df7ee4c310cbbf3d02cb8abdb069925d309f2a17a3ef186').splitlines()
    assert len(lines)==14 and lines[-1]==b'complete'
    meta=json.loads(lines[1])
    assert meta['grid']==[75,84,90,60] and meta['fixtures']==[[i,i<2] for i in range(5)]
    for name in ('pear_band_screen.py','audit_can_arm.py'):
        checked(job/name,meta['sources'][name])
    pairs=[(i,h) for i in (0,1) for h in meta['grid']]
    for key,r in zip(pairs,map(json.loads,lines[2:10]),strict=True):
        assert (r['index'],r['height_mm'])==key and r['motion_authorized'] is False
        if key[1]==75:
            assert r['visual_ok'] and r['hull_ok'] and r['geometry_only']
            assert set(r['sides'])=={'1.0','-1.0'} and all(s['clear'] for s in r['sides'].values())
    for i,r in enumerate(map(json.loads,lines[10:13]),2):
        assert r['index']==i and not r['precheck'] and not r['motion_authorized']
    verify(parent)


def verify_band76(parent):
    from audit_long_bands import sides
    from long_planner_batch import band
    if not __debug__ or band()!=.076 or entry_settings('PearCiderBottle')!=(56.25,-6.,.023):
        raise ValueError('unexpected 76 mm pear screen')
    job=parent/'pearBetween29.c83a1fee6c4a'
    checked(job/'audit.log','8a80cc0ef9c6f8f81ea7c9133dc1d5153aa38da1f013799eda71bd3246dcb37b')
    lines=checked(job/'screen.log','c3337be9099a07049efa1bd54179988d3beecfd996b60679b09a410375760834').splitlines()
    assert len(lines)==26 and lines[-1]==b'complete'
    meta,*rows=map(json.loads,lines[1:-1])
    assert meta['grid']==list(range(75,85)) and meta['fixtures']==[[i,i<2] for i in range(5)]
    for name in ('pear_band_screen.py','audit_can_arm.py','audit_pear_between.py'):
        checked(job/name,meta['sources'][name])
    for i,row in enumerate(rows):
        assert row['motion_authorized'] is False
        if i>=20:
            assert row['index']==i-18 and not row['precheck']
            continue
        assert (row['index'],row['height_mm'])==(i//10,75+i%10)
        if row['height_mm']==76:
            assert row['visual_ok'] and row['hull_ok'] and row['geometry_only']
            assert bilateral(row['visual']) and bilateral(row['hull'])
            check={str(k):v for k,v in sides(row).items()}
            assert check==row['sides'] and set(check)=={'1.0','-1.0'}
            assert all(v['clear'] and v['arm_mm']>1. for v in check.values())
    verify(parent)


def paired76(parent):
    from audit_long_group import BAND76, review_group
    digest='9fc7a75d63f7b7be0a525e0b0db5eeab96782814be32d81f20e3052794f0b61e'
    log=checked(parent/'pear76Verify29.8a0908f9e448/audit.log',digest)
    rows=list(map(json.loads,log.splitlines()))
    for i,(name,prior) in enumerate(zip(BAND76,rows,strict=True)):
        row=review_group(parent,name)
        if (row['index']!=i or json.loads(json.dumps(row,allow_nan=False))!=prior
                or any(row['routes'][s][0]!='screen_only' for s in (1,-1))):
            raise ValueError('changed 76 mm paired routes')
        if i==0:
            doc=json.loads(checked(parent/name/'vision/full_shelf_visual_readback.json',row['sha256']))
            trial,=[r for r in doc['trials'] if r['case']=='PearCiderBottle']
            selected=row,trial['active_view']
    return selected


def calibration76(parent):
    from audit_stationary_pair import review
    from audit_pear_open import review as prior_stop
    summary=review(parent,'PearCiderBottle',band76=True)
    if summary['sha256']!='d7dc3868a787b452798f7bf130030270c250b7ef3d928790c64c518261bfed2b':
        raise ValueError('changed 76 mm calibration')
    stop=prior_stop(parent)
    if stop['steps']!=7 or stop['reason']!='open path tracking':
        raise ValueError('unexpected historical tracking stop')
    return dict(previous_stop=stop['sha256'],calibration76=summary['sha256'],
                previous_sweep='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2')


def slow76(parent):
    import hashlib
    from audit_berry_slow import evaluate,sweep_verdict
    from long_planner_batch import reference as match_frames
    from audit_stationary_pair import BAND76
    job=parent/'pear76SlowGroup29.MaPSMNOm'
    sources(job,'07779d4b76b99be2053df210e2430e8677b072948e1913ea8a96cc643354b7ec')
    if not __debug__ or (job/'batch.log').read_text().splitlines()[-1:]!=['observed 3 errors 0']:
        raise ValueError('unfinished slow 76 mm calibration')
    prior=calibration76(parent)
    prev=parent/BAND76[0]/'vision'
    vision=job/'vision'
    name='full_shelf_visual_readback.json'
    raw=(vision/name).read_bytes()
    doc=json.loads(raw)
    old=json.loads(checked(prev/name,prior['calibration76']))
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!=old['aligned_stations_sha256']):
        raise ValueError('changed full shelf')
    for t,r in zip(doc['trials'],old['trials'],strict=True):
        assert 'error' not in t and t['disturbance_source']=='external_impulse'
        for k in ('case','station','slot','hold','imposed_disturbance','shelf_from_world',
                  'fixture_audit_only','nominal_box_shelf_m','search_box_shelf_m'):
            assert t[k]==r[k]
        folder=vision/(t['case']+'_tip')
        match_frames(parent,folder,0)
        view=t['active_view']
        assert not view['arm_commands'] and not view.get('closure_commands') and not view.get('task_success')
        c=json.loads((folder/'recovery_contacts.json').read_bytes())
        if t['case']!='PearCiderBottle':
            assert c==json.loads((prev/folder.name/'recovery_contacts.json').read_bytes())
            continue
        packet=json.loads((folder/'calibration.json').read_bytes())
        assert all(view[k]==v for k,v in packet.items()) and view['contact_verdict']==sweep_verdict(c)
        assert all(packet[k]==v for k,v in prior.items())
        for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'):
            assert packet[k]==r['active_view'][k]
        result=evaluate(packet,c,r['active_view'],pear=True)
    if result['steps']!=88 or result['first_violation'] is not None:
        raise ValueError('slow 76 mm tracking stop')
    return packet,dict(result,sha256=hashlib.sha256(raw).hexdigest())


def calibrate76(hold,shelf,target,before,settled,nominal,search,model,out,*,root,planner,long_fixture):
    import os
    from can_planner_screen import scan
    from long_planner_batch import CAL76,APPROACH76,HOLD76,LIFT76
    from tonic_aperture import stationary_readback
    mode=os.getenv('SIM_LONG_ENTRY')
    if long_fixture!=0 or out.name!='PearCiderBottle_tip' or mode not in CAL76:
        raise ValueError('wrong 76 mm stationary fixture')
    verify_band76(root/'audits/recovery_v02')
    row,expected=paired76(root/'audits/recovery_v02')
    tracked=None
    if (mode in (HOLD76,LIFT76))!=('SIM_LONG_HOLD76_SHA' in os.environ):
        raise ValueError('mismatched 76 mm hold mode')
    if (mode==LIFT76)!=('SIM_LONG_LIFT76_SHA' in os.environ):
        raise ValueError('mismatched 76 mm lift mode')
    if mode==LIFT76:
        from pear76_hold import checked_hold
        if checked_hold(root/'audits/recovery_v02')['open_sha']!=os.environ['SIM_LONG_LIFT76_SHA']:
            raise ValueError('76 mm hold receipt changed')
    if mode in (HOLD76,LIFT76):
        from pear76_hold import checked_open
        if checked_open(root/'audits/recovery_v02')['sha256']!=os.environ['SIM_LONG_HOLD76_SHA']:
            raise ValueError('76 mm open receipt changed')
    if mode in APPROACH76:
        from audit_pear76_sweep import checked76
        proof=checked76(root/'audits/recovery_v02')
        if proof['sha256']!=os.environ['SIM_LONG_OPEN76_SHA']:
            raise ValueError('76 mm sweep changed after queue check')
        tracked=[]
    paths=[]
    report=scan(hold,shelf,target,before,settled,nominal,search,model,out,
                root=root,planner=planner,long_fixture=0,calibration=paths,tracked=tracked)
    if (tuple(report[k] for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'))!=(56.25,-6,.023,.076,10)
            or len(paths)!=2 or any(not abs(p[2]-.034)<1e-8 for p in paths)
            or json.loads(json.dumps(report['routes'],allow_nan=False))!=expected['routes']):
        raise ValueError('changed 76 mm stationary screen')
    if mode in ('pearBand76Sweep',*APPROACH76):
        from tonic_aperture import sweep_paths
        packet,summary=slow76(root/'audits/recovery_v02')
        if summary['sha256']!=os.environ['SIM_LONG_SWEEP76_SHA']:
            raise ValueError('changed calibration after queue check')
        result=sweep_paths(paths,report,packet,summary,out,slow=True)
        if mode not in APPROACH76:
            return result
        if len(tracked)!=2 or result['sweeps']!=proof['sweeps'] or summary!=proof['calibration']:
            raise ValueError('changed 76 mm approach paths')
        from tonic_aperture import guarded_approach
        from radial_pose import RadialProfile
        from full_shelf_visual_probe import package_asset
        profile=RadialProfile.from_glb(package_asset(root/'shelf_recovery_assets_v01','PearCiderBottle'))
        return guarded_approach(hold,shelf,target,before,settled,nominal,search,profile,out,
                                root,result,paths,tracked,proof['sha256'],proof,slow=True)
    slow=mode=='pearBand76Slow'
    if slow:
        report.update(calibration76(root/'audits/recovery_v02'))
    return stationary_readback(hold,shelf,target,out,paths,report,row,slow=slow)


def verify(parent):
    settings=entry_settings('PearCiderBottle')
    if not __debug__ or settings not in ((56.5,-6.,.02475),(56.25,-6.,.023)):
        raise ValueError('wrong pear diagnostic')
    ref=parent/'longSplitPlan29.tvwEx5OA'
    sources(ref,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
    for i,digest in enumerate(('bca6977565b5a2f3c869f581ea132d028c88aacecbfd44eff34ccf98bf563f5c',
                               'b393f8430e2cc6f78dc6ae0b342e0aaa79fbd9c04b98d8ccff3b6862cff7036f')):
        doc=json.loads(checked(ref/f'fixture_{i}/vision/full_shelf_visual_readback.json',digest))
        trial,=[t for t in doc['trials'] if t['case']=='PearCiderBottle']
        assert trial['disturbance_source']=='external_impulse'
        assert doc['loaded_product_actors']==108 and doc['row_gap3']['counts']==[36]*3
    if settings==(56.25,-6.,.023):
        from audit_long_group import review_group
        prev=review_group(parent,'pearPlan1Group29.cT8GnhB9')
        assert prev['sha256']=='d13e5ea83a345dbc3a874b635b9ab57abc16d66bedff0f82a9003b9e478515c5'
        return verify_deep(parent)
    job=parent/'pearInset29.xkbnOKoe'
    sources(job,'629796737a71ab946fdfaf1195b39ba61f87822f182f257813d45e09eb72ee8f')
    lines=checked(job/'screen.log','a51907de9338709036e278aaa14dd127949c34d947568ca2982229acc17ad217').splitlines()
    assert len(lines)==15 and lines[-1]==b'complete'
    grid=[(i,a,s) for i in (1,0) for a in (56.5,56.25,56.75) for s in (.02475,.0245)]
    for key,row in zip(grid,map(json.loads,lines[2:-1]),strict=True):
        assert (row['index'],row['angle'],row['setback'])==key
        assert row['case']=='PearCiderBottle' and row['motion_authorized'] is False
        assert row['height']==.060 and row['tilt']==-6
        if key[1:]==(56.5,.02475):
            assert bilateral(row['paths']) and stages(row)=={1:{},-1:{}}
