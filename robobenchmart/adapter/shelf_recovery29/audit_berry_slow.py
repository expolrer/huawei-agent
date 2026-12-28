"""Verify stationary calibration only; never authorize arm motion."""
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_berry_open import inputs
from berry_batch import SKU, verify_frames, aperture_reference, stationary_evidence


def evaluate(packet,contacts,old,*,pear=False):
    rows=packet['readback']
    n=len(rows)
    if not (0<n<=88 and packet['stationary_steps']==n and packet['ramp_steps']==80
            and packet['opening_m']==old['opening_m'] and packet['routes']==old['routes']
            and packet['reference']==old['reference'] and packet['motion_authorized'] is False
            and packet['arm_commands']==packet['closure_commands']==0
            and contacts['steps']==5*n and contacts['disturbance_steps']==800
            and contacts['hz']==100 and contacts['supported']==108
            and contacts['surface']['steps']==800+5*n
            and contacts['surface']['tests']==(1288+10*n if pear else 800+5*n)
            and not any(contacts[k] for k in ('hits','initial_collisions','disturbance_collisions'))
            and not contacts['surface']['hits']):
        raise ValueError('invalid stationary evidence or collision')
    width=old['opening_m']
    start=(40*old['readback'][0]['desired_m']-width)/39
    desired=np.pad(np.linspace(start,width,81)[1:],(0,8),mode='edge')[:n]
    values=np.array([[r['drive'],r['desired_m'],r['drift_rad'],r['error_m'],*r['jaws_m']]
                     for r in rows],float)
    if (values.shape!=(n,6) or not np.isfinite(values).all()
            or np.any((values[:,2]<0)|(values[:,2]>.004))
            or np.any((values[:,4:]<=.02)|(values[:,4:]>.05))):
        raise ValueError('invalid jaw or arm state')
    for actual in (values[:,1],.02+.03*values[:,0]):
        np.testing.assert_allclose(actual,desired,rtol=0,atol=1e-12)
    gap=abs(values[:,4:]-values[:,1,None]).max(axis=1)
    np.testing.assert_array_equal(gap,values[:,3])
    violations=np.flatnonzero(gap>np.where(np.arange(n)<40,.00042,.000287))
    if len(violations):
        if (violations.tolist()!=[n-1] or packet['status']!='stationary_guarded_stop'
                or packet.get('reason')!='slow aperture tracking'):
            raise ValueError('unexplained stop or continued after rejection')
    elif n!=88 or packet['status']!='stationary_readback_only' or packet.get('reason'):
        raise ValueError('incomplete calibration')
    return dict(steps=n,first_violation=n if len(violations) else None,
                peak_mm=float(gap.max()*1000),last_mm=float(gap[-1]*1000),
                arm_peak_rad=float(values[:,2].max()),motion_authorized=False)


def check(parent):
    job=parent/'berrySlow29.Kl2XcN3R'
    raw=(job/'source.sha256').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='b49bcf5d683114b6fd0141b40c3c45cda1f8da90aa66294f591b903f6dafebcf':
        raise ValueError('wrong version')
    for line in raw.decode().splitlines():
        key,name=line.split()
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=key:
            raise ValueError(name)
    _,prior,proof=inputs(parent,True)
    receipt,_=aperture_reference(parent)
    old,_=stationary_evidence(parent,receipt,prior)
    folder=job/'vision'/(SKU+'_tip')
    verify_frames(folder,0)
    packet=json.loads((folder/'calibration.json').read_bytes())
    contacts=json.loads((folder/'recovery_contacts.json').read_bytes())
    doc=json.loads((folder.parent/'full_shelf_visual_readback.json').read_bytes())
    t,=[r for r in doc['trials'] if r['case']==SKU]
    if (packet['previous_sweep']!=proof['sha256'] or doc['loaded_product_actors']!=108
            or doc['row_gap3']['counts']!=[36]*3 or t['disturbance_source']!='external_impulse'
            or any(t[k]!=prior[k] for k in ('station','slot','shelf_from_world','imposed_disturbance'))
            or any(t['active_view'][k]!=v for k,v in packet.items())):
        raise ValueError('station or calibration mismatch')
    return evaluate(packet,contacts,old)


def validate_sweep(packet,contacts,prior,proof,summary):
    if (packet['status']!='sweep_only' or packet['motion_authorized'] is not False
            or packet['arm_commands']!=0 or packet['closure_commands']!=0
            or packet['routes']!=prior['active_view']['routes'] or packet['stationary']!=summary
            or contacts['steps']!=0 or contacts['disturbance_steps']!=800 or contacts['hz']!=100
            or any(contacts[k] for k in ('hits','initial_collisions','disturbance_collisions'))
            or contacts['surface']!={'steps':800,'tests':800,'hits':[]}):
        raise ValueError('different slow sweep inputs or contact')
    checks=['nominal','measured_tail_held','slow_nominal']
    for row,old in zip(packet['sweeps'],proof['sweeps'],strict=True):
        if row!=dict(old,checks=checks):
            raise ValueError(('incomplete or changed slow sweep',row))


def sweep_verdict(contacts):
    fields=('passed','steps','initial_deg','final_deg','standing_ticks','hz','initial_collisions',
            'disturbance_collisions','disturbance_steps','recovery_only_passed','surface')
    return dict({k:contacts[k] for k in fields},collisions=[])


def review_slow_sweep(parent):
    from audit_shape_falls import inspect_trial
    job=parent/'berrySlowSweep29.Y8eCupEZ'
    if (job/'batch.log').read_text().splitlines()[-1:]!=['observed 11 errors 0']:
        raise ValueError('incomplete berry sweep batch')
    raw=(job/'source.sha256').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='94ca44d9ab00687a1649494901a402122dffccc0c4002b3690323b0b10890844':
        raise ValueError('wrong slow sweep version')
    for line in raw.decode().splitlines():
        key,name=line.split()
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=key:
            raise ValueError(name)
    _,prior,proof=inputs(parent,True)
    summary=check(parent)
    calibration=parent/'berrySlow29.Kl2XcN3R/vision/BerryEnergyCan_tip/calibration.json'
    digest=hashlib.sha256(calibration.read_bytes()).hexdigest()
    if (digest!='7b713511ce05d1680589716c2f791f8e2211f3d8d90f13274f8e92d5fd4a654e'
            or summary['steps']!=88 or summary['first_violation'] is not None):
        raise ValueError('slow calibration not verified')
    summary.update(sha256=digest,previous_sweep=proof['sha256'])
    folder=job/'vision'/(SKU+'_tip')
    verify_frames(folder,0)
    packet=json.loads((folder/'sweep.json').read_bytes())
    contacts=json.loads((folder/'recovery_contacts.json').read_bytes())
    raw=(folder.parent/'full_shelf_visual_readback.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='a3fafd8f10c6dbb84baa258879577209987b4009004dd561ad8931cff8b88e36':
        raise ValueError('not the finalized berry sweep')
    doc=json.loads(raw)
    t,=[r for r in doc['trials'] if r['case']==SKU]
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or any(t[k]!=prior[k] for k in ('station','slot','shelf_from_world','imposed_disturbance'))
            or any(t['active_view'][k]!=v for k,v in packet.items())
            or t['active_view']['contact_verdict']!=sweep_verdict(contacts)
            or inspect_trial(t,folder.parent)!='clear'):
        raise ValueError('unmatched slow sweep scene')
    validate_sweep(packet,contacts,prior,proof,summary)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),sweeps=packet['sweeps'],motion_authorized=False)


if __name__=='__main__':
    print(check(Path.cwd()))
