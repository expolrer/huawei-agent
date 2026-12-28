"""Verify the two no-motion sweeps against the measured stationary opening."""
import hashlib
import json
import re

from audit_berry_slow import sweep_verdict
from audit_multi_pose import sources
from audit_stationary_pair import JOBS, verified_packet


def check_paths(packet,calibration,summary,*,slow=False):
    if (packet['status']!='sweep_only' or packet['motion_authorized'] is not False
            or packet['arm_commands']!=0 or packet['closure_commands']!=0
            or packet['stationary']!=summary or packet['routes']!=calibration['routes']
            or sorted(row['side'] for row in packet['sweeps'])!=[-1,1]):
        raise ValueError('wrong sweep evidence')
    labels=['nominal','measured_tail_held']
    if slow:
        labels.append('slow_nominal')
    clear=[]
    for row,route in zip(packet['sweeps'],packet['routes'],strict=True):
        if (route[0]!=row['side'] or row['steps']*2!=route[3]['probes']
                or not re.fullmatch('[0-9a-f]{64}',row['route_sha256'])):
            raise ValueError('route mismatch')
        if row['status']=='sweep_clear':
            if row['checks']!=labels or 'reason' in row or 'checking' in row:
                raise ValueError('incomplete clear path')
            clear.append(row['side'])
        elif (row['status']!='rejected' or not row.get('reason') or row['checking'] not in labels
              or row['checks']!=labels[:labels.index(row['checking'])]):
            raise ValueError('unexplained rejection')
    return clear


def pear_sweep(parent,*,deep=False,slow=False):
    from audit_long_group import verify_group
    if not __debug__:
        raise ValueError('assertions required')
    if slow:
        if not deep:
            raise ValueError('slow sweep requires deep fixture')
        job=parent/'pearSlowSweepGroup29.cDObMxtk'
        sources(job,'84e3a6bdff607ef8b1f61039dcd4bc680ddae9b0a0751dbe4a6150fc1f9ad94b')
    elif deep:
        job=parent/'pearDepthSweepGroup29.HCB0L7sq'
        sources(job,'f47339d96ec57912c3711f7f64c47850981e5d1c193c3d59864d2501fc6005e9')
        digest='3a8c92536380cd0fa047e8fb39d5f2adfc26eb05ce8f58d22d59b87357a5baad'
    else:
        job=parent/'pearSweepGroup29.j8CbNXgr'
        sources(job,'3cf18e80c265198d29c7208ee3c35f9e1b30a896dafa649ed8fe3f381108a8d4')
        digest='f774f5acf454cd360ca57593081ad22a7609034715845a5f714fa04674e0253b'
    if not (job/'batch.log').exists() or (job/'batch.log').read_text().splitlines()[-1:]!=['observed 3 errors 0']:
        raise ValueError('pear sweep not complete')
    sku='PearCiderBottle'
    if slow:
        from audit_pear_slow import review
        summary=review(parent)
        assert summary['sha256']=='9f701e84de744f5af8d4248820e2b1e28b32ba91039e4feb385a57258b18e857'
        assert summary['steps']==88 and summary['first_violation'] is None
        calibration=json.loads((parent/'pearDepthSlowGroup29.DyfDvGKV/vision/PearCiderBottle_tip/calibration.json').read_bytes())
    else:
        calibration,summary=verified_packet(parent,sku,digest,deep=deep)
    vision=job/'vision'
    raw=(vision/'full_shelf_visual_readback.json').read_bytes()
    active=verify_group(parent,vision,json.loads(raw),0,sku,pear_sweep=True)['active_view']
    packet=json.loads((vision/(sku+'_tip')/'sweep.json').read_bytes())
    if any(active[k]!=v for k,v in packet.items()) or active['task_success']:
        raise ValueError('changed pear sweep')
    if slow:
        prior=pear_sweep(parent,deep=True)
        assert prior['sha256']=='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2'
        for old,new in zip(prior['sweeps'],packet['sweeps'],strict=True):
            assert all(old[key]==new[key] for key in ('route_sha256','steps','side'))
    return dict(clear=check_paths(packet,calibration,summary,slow=slow),sweeps=packet['sweeps'],
                sha256=hashlib.sha256(raw).hexdigest(),motion_authorized=False)


def tonic_sweep(parent):
    sku='TonicWaterCan'
    job=parent/'tonicCenterSweep29.D0BNRSCF'
    sources(job,'8b1c34fd47fb4e3e0bd4aaac8d0509b55fdbd0c4bac5e9053d8fe12914105999')
    if (job/'batch.log').read_text().splitlines()[-1:]!=['observed 1 errors 0']:
        raise ValueError('unfinished batch')
    calibration,summary=verified_packet(parent,sku,'81765b963e1a12f43c92bd3f2842923360f523147592853fe4992260e8b5fa4a')
    previous=parent/JOBS[sku][0]/'vision'
    vision=job/'vision'
    folder=vision/(sku+'_tip')
    files={p.name:p for p in (previous/folder.name).glob('*.npz')}
    pad=files.pop('pad_audit.npz')
    if hashlib.sha256(pad.read_bytes()).hexdigest()!='916a043c1a90ca18f5532d071ca770b6321bb0ec85f222fd7240dc886cb83c61':
        raise ValueError('changed calibration pad audit')
    if (len(files)!=12 or set(files)!={p.name for p in folder.glob('*.npz')}
            or any((folder/name).read_bytes()!=f.read_bytes() for name,f in files.items())):
        raise ValueError('different input frames')
    filename='full_shelf_visual_readback.json'
    raw=(vision/filename).read_bytes()
    doc=json.loads(raw)
    trial,=doc['trials']
    prior,=json.loads((previous/filename).read_bytes())['trials']
    packet=json.loads((folder/'sweep.json').read_bytes())
    contacts=json.loads((folder/'recovery_contacts.json').read_bytes())
    original=parent/JOBS[sku][2]/'vision'/folder.name/'recovery_contacts.json'
    surface=json.loads(original.read_bytes())['surface']
    active=trial['active_view']
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9'
            or any(trial[k]!=prior[k] for k in ('case','slot','station','imposed_disturbance','shelf_from_world'))
            or trial['case']!=sku or trial['disturbance_source']!='external_impulse'
            or active['task_success'] or active['contact_verdict']!=sweep_verdict(contacts)
            or packet['tonic_center']!=calibration['tonic_center']
            or any(active[k]!=v for k,v in packet.items())
            or contacts['steps']!=0 or contacts['disturbance_steps']!=800 or contacts['hz']!=100
            or any(contacts[k] for k in ('hits','initial_collisions','disturbance_collisions'))
            or surface!={'steps':800,'tests':1273,'hits':[]} or contacts['surface']!=surface):
        raise ValueError('inconsistent scene or contact')
    return dict(clear=check_paths(packet,calibration,summary),sweeps=packet['sweeps'],
                sha256=hashlib.sha256(raw).hexdigest(),motion_authorized=False)
