"""Read-only review of the external-impulse pear open approach."""
import hashlib
import json
import numpy as np
from audit_center_sweep import pear_sweep
from audit_multi_pose import sources,checked
from audit_tonic_open import validate


def trace76(folder,report,proof):
    path=folder/'open76_trace.npz'
    checked(path,report['trace_sha256'])
    n=report['arm_commands']
    with np.load(path,allow_pickle=False) as z:
        route,drives=z['route'],z['drives']
        initial,actual,requested=z['initial_q'],z['actual'],z['requested_arm7_drive']
        assert z['sim_hz']==100 and abs(float(z['control_s'])-.05)<1e-7
        assert z['reference_sweep']==proof['sha256']
        assert list(z['actual_fields'][-4:])==['l_gripper_finger_joint','r_gripper_finger_joint','left_ns','right_ns']
    assert route.shape==(1018,7) and drives.shape==(1018,)
    assert hashlib.sha256(route.tobytes()).hexdigest()==proof['sweeps'][0]['route_sha256']
    assert initial.shape==(13,) and actual.shape==(n*5,16) and requested.shape==(n,8)
    assert all(np.isfinite(v).all() for v in (route,drives,initial,actual,requested))
    np.testing.assert_array_equal(actual[:,0],np.repeat(np.arange(1,n+1),5))
    np.testing.assert_array_equal(requested,np.column_stack((route,drives))[np.minimum(np.arange(n),1017)])
    desired=.02+.03*drives
    np.testing.assert_allclose(desired,np.pad(np.linspace(min(initial[11:]),.034,81)[1:],(0,938),mode='edge'),rtol=0,atol=1e-8)
    commands=np.vstack((initial[4:11],route,route[-1]))
    assert abs(np.diff(commands,axis=0)).max()<=.9*.05
    assert abs(np.diff(commands,n=2,axis=0)).max()<=2.5*.05**2
    assert not actual[:,-2:].any()
    end=actual[4::5,1:14]
    arm=abs(end[:,4:11]-requested[:,:7]).max(1)
    jaw=abs(end[:,11:13]-(.02+.03*requested[:,7:])).max(1)
    violation=(arm>.025)|(jaw>np.where(np.arange(n)<40,.00042,.000287))
    if n==1026:
        violation[-1]|=arm[-1]>.004
    first=np.flatnonzero(violation)
    assert not len(first) or (first.tolist()==[n-1] and report.get('reason')=='open path tracking')
    np.testing.assert_allclose([arm[-1],jaw[-1]],[report['tracking_rad'],report['jaw_error_m']],atol=1e-8,rtol=0)
    return dict(trace=report['trace_sha256'],ticks=len(actual),max_arm_rad=float(arm.max()),
                max_jaw_mm=float(jaw.max()*1000),first_tracking_stop=int(first[0]+1) if len(first) else None)


def unresolved_sake76(previous, current, trial, reference):
    """Identify the two immutable, non-reproducing sidecars; neither authorizes motion."""
    assert trial == reference and trial['case'] == 'SakeBottle'
    view = trial['active_view']
    assert not view['arm_commands'] and not view['task_success']
    assert view['after']['status'] == 'upright_identity_or_pose_unresolved'
    for name in ('visual_trial.json','surface_contacts.json','disturbance_contacts.json',
                 'before_motion_contacts.json','pad_mesh.json','recovery_contacts.json'):
        assert (previous/name).read_bytes() == (current/name).read_bytes()
    snapshots = []
    for folder, image_sha, geo_sha in (
        (previous, '8a338495cf74c6828d0b9ccececf04a2a1b686e2c84bd4a9cab76e177d08e2ae',
         'f8c1c8c7a87dd83b7073970e7485b254c2c1f39685cfa96785552a920169da2c'),
        (current, '03c56a0a28f3499cc80c76b668ec4f12eba309546fa8daa23d03cd488bb7c98e',
         '0336eabd594d24f6148b0ca15e6776cb2cb103bbe735b6fe9ad2955d7df2ff39')):
        digest = hashlib.sha256()
        files = sorted(folder.glob('*.npz'))
        assert len(files) == 12
        for f in files:
            digest.update(f.name.encode()+b'\0'+hashlib.sha256(f.read_bytes()).digest())
        assert digest.hexdigest() == image_sha
        snapshots.append(json.loads(checked(folder/'posthoc_geometry.json',geo_sha)))
    a,b = snapshots
    assert a['target'] == b['target'] and a['poses'][a['target']] == b['poses'][b['target']]
    assert len(a['poses']) == len(b['poses']) == 108 and a['poses'].keys() == b['poses'].keys()
    changed = sorted(k for k in a['poses'] if a['poses'][k] != b['poses'][k])
    assert len(changed) == 4
    for f in files:
        with np.load(previous/f.name,allow_pickle=False) as left, np.load(f,allow_pickle=False) as right:
            assert left.files == right.files
            for key in left.files:
                u,v = left[key],right[key]
                assert u.shape == v.shape and u.dtype == v.dtype
                if key == 'right_head_rgb':
                    np.testing.assert_array_equal(np.argwhere(u!=v), [[137,193,i] for i in range(3)])
                    np.testing.assert_array_equal(u[137,193],[116,106,97])
                    np.testing.assert_array_equal(v[137,193],[115,105,96])
                else:
                    np.testing.assert_array_equal(u,v)
    return dict(case=trial['case'],reproduced=False,passed=False,changed_stock=changed,
                changed_view='right_head_rgb',changed_row_col=[137,193],frames=12)


def review(parent,*,slow=False,reverse=False,band75=False,band76=False,pear_only=False):
    detail={}
    if pear_only and not band76:
        raise ValueError('scoped check only for the archived 76 mm pear approach')
    if band76:
        if not __debug__ or not slow or reverse or band75:
            raise ValueError('76 mm requires its isolated slow forward approach')
        job=parent/'pear76OpenGroup29.1OPE68Zj'
        sources(job,'a0b218e63e93ab5e8fb977ae404a9d744d217095ccd5656795dc01bf3cb795ce')
    elif band75:
        if not slow or reverse:
            raise ValueError('75 mm requires the slow forward approach')
        job=parent/'pear75OpenGroup29.Hp3hgDG1'
        sources(job,'ac904ce8f5d0f0edca84f4b25221d95f98ec60e7a495a9d79243a84ffb433c6e')
    elif reverse:
        assert slow and __debug__
        job=parent/'pearReverseGroup29.NG7kcJYb'
        sources(job,'ca04f287613e0826ff2bab67b57050230373a0222d1ea6e7ee92185e410b7afa')
    elif slow:
        job=parent/'pearSlowOpenGroup29.Qq9rpX8O'
        sources(job,'ad19d0fa09f917255f31645e1f40cf20eec3c89017e82930627df9c9277a52d8')
    else:
        job=parent/'pearDepthOpenGroup29.9Hu70KJH'
        sources(job,'8d25ef318f2a5d52acdd548692a3e15c5750fc53639561742e75c7fafcb3554d')
    if not __debug__ or (job/'batch.log').read_text().splitlines()[-1:]!=['observed 3 errors 0']:
        raise ValueError('unfinished pear approach')
    if band76:
        from audit_pear76_sweep import checked76
        proof=checked76(parent)
        old=parent/'pear76SweepGroup29.FmLHap2M/vision'
    elif band75:
        from pear75 import checked_sweep
        proof=checked_sweep(parent)
        assert proof['sha256']=='b126c63d62c8dc72182f24774a0260196503b6b400e2b88cb7ed7b0b2de4cb6e'
        old=parent/'pear75SweepGroup29.DQGYmf4i/vision'
    else:
        proof=pear_sweep(parent,deep=True,slow=slow)
        old=parent/('pearSlowSweepGroup29.cDObMxtk' if slow else 'pearDepthSweepGroup29.HCB0L7sq')/'vision'
    cur=job/'vision'
    name='full_shelf_visual_readback.json'
    prior=json.loads(checked(old/name,proof['sha256']))
    raw=(cur/name).read_bytes()
    doc=json.loads(raw)
    if pear_only:
        assert hashlib.sha256(raw).hexdigest()=='5460bb838174fb92f2101cb840d69bc5cdaf3d29c96c4a5ba1b536c415259a1c'
        assert [t['case'] for t in doc['trials']]==['AmberLagerBottle','PearCiderBottle','SakeBottle']
        detail.update(scope='PearCiderBottle',batch_reproduced=False)
    assert doc['loaded_product_actors']==108 and doc['row_gap3']['counts']==[36]*3
    assert doc['aligned_stations_sha256']==prior['aligned_stations_sha256']
    for t,r in zip(doc['trials'],prior['trials'],strict=True):
        assert 'error' not in t and t['disturbance_source']=='external_impulse'
        for k in ('case','slot','station','hold','imposed_disturbance','shelf_from_world',
                  'nominal_box_shelf_m','search_box_shelf_m'):
            assert t[k]==r[k],k
        folder=cur/(r['case']+'_tip')
        files=list((old/folder.name).glob('*.npz'))
        if pear_only and t['case']=='SakeBottle':
            detail['excluded']=unresolved_sake76(old/folder.name,folder,t,r)
        else:
            assert len(files)==12 and all((folder/f.name).read_bytes()==f.read_bytes() for f in files)
            if pear_only:
                assert (folder/'posthoc_geometry.json').read_bytes()==(old/folder.name/'posthoc_geometry.json').read_bytes()
        c=json.loads((folder/'recovery_contacts.json').read_bytes())
        view=t['active_view']
        assert not view['task_success'] and not view.get('closure_commands')
        if r['case']!='PearCiderBottle':
            assert not view['arm_commands'] and c==json.loads((old/folder.name/'recovery_contacts.json').read_bytes())
            continue
        report=json.loads((folder/'open.json').read_bytes())
        assert all(view[k]==v for k,v in report.items())
        assert report['sweep_digest']==proof['sha256'] and report['sweeps']==proof['sweeps']
        for k in ('routes','stationary','entry_deg','tilt_deg','band_m','setback_m'):
            assert report[k]==r['active_view'][k]
        n=report['arm_commands']
        if band75 or band76:
            schedule=[488,712,1026] if band76 else [488,711,1025]
            assert report['side']==1 and report['scheduled']==schedule and 0<n<=schedule[-1]
            assert report['band_m']==(.076 if band76 else .075) and report['slow_ramp_steps']==80
            if band76:
                assert t['fixture_audit_only']==r['fixture_audit_only'] and c['supported']==108
                detail.update(trace76(folder,report,proof))
            assert report['additional_grid_um']==r['active_view']['additional_grid_um']==10
            assert report['closure_commands']==0 and not c['passed'] and not c['recovery_only_passed']
            assert c['surface']['tests']>0
            steps=[obs['step'] for obs in report['observations']]
            assert steps==report['scheduled'][:len(steps)] and all(s<=n for s in steps)
            assert all(s in steps for s in report['scheduled'] if s<n)
        elif reverse:
            assert report['side']==-1 and report['scheduled']==[514,749,1079] and n==1079
            assert report['status']=='open_approach_only'
            assert proof['sweeps'][1]['route_sha256']=='d6baa10df5c04d257da1c26066a55718e51bbac14ba8651f342416c1fb1b125d'
        else:
            assert report['side']==1 and report['scheduled']==[485,708,1020] and 0<n<=1020
        assert report['motion_authorized'] is False and c['steps']==5*n and c['disturbance_steps']==800
        assert c['surface']['steps']==800+5*n and c['hz']==100
        assert not any(c[k] for k in ('hits','initial_collisions','disturbance_collisions')) and not c['surface']['hits']
        observations=[]
        for obs in report['observations']:
            with np.load(folder/f"open_{obs['step']}.npz",allow_pickle=False) as z:
                assert z.files and all(z[k].size for k in z.files)
                if band75 or band76:
                    for cam,size in [('head',256),('right_head',256),('wrist',128)]:
                        assert z[cam+'_rgb'].shape==(size,size,3)
                        assert z[cam+'_depth_m'].shape==(size,size)
                        assert z[cam+'_intrinsic_cv'].shape==(3,3)
                        assert z[cam+'_world_from_camera_cv'].shape==(4,4)
            observations.append((obs['step'],obs['fixed']['status'],obs['wrist']['status']))
        if report['status']=='open_approach_only':
            validate(report,c,proof['sweeps'][int(reverse)])
        else:
            assert report['status']=='approach_stopped' and report['reason']
    return dict(sha256=hashlib.sha256(raw).hexdigest(),status=report['status'],steps=n,
                reason=report.get('reason'),observations=observations,motion_authorized=False,**detail)
