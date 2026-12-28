"""Offline stationary aperture readback. Does not authorize approach or closure."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_can_planner_result import audit


def evaluate(packet, contacts):
    if not (packet['status']=='stationary_readback_only' and packet['stationary_steps']==48
            and packet['arm_commands']==packet['closure_commands']==0
            and packet['motion_authorized'] is False
            and contacts['hz']==100 and contacts['disturbance_steps']==800
            # Frozen run: trace_neighbor disabled, so guard_substeps is not the physics clock.
            and packet['substeps']==0 and contacts['steps']==48*(100//20)
            and contacts['surface']['steps']==800+240 and contacts['surface']['tests']>0
            and not contacts['surface']['hits'] and not contacts['initial_collisions']
            and not contacts['disturbance_collisions'] and not contacts['hits']):
        raise ValueError('incomplete or contacted stationary sweep')
    values=np.array([[r['drive'],r['desired_m'],r['drift_rad'],*r['jaws_m']]
                     for r in packet['readback']],float)
    if values.shape!=(48,5) or not np.isfinite(values).all():
        raise ValueError('invalid readback')
    drive,desired,drift,left,right=values.T
    width=packet['opening_m']
    schedule=np.pad(np.linspace(desired[0],width,40),(0,8),mode='edge')
    if not (.02<width<desired[0]<=.05 and np.all((drift>=0)&(drift<=.004))
            and np.allclose(desired,.02+.03*drive,rtol=0,atol=1e-10)
            and np.allclose(desired,schedule,rtol=0,atol=1e-10)
            and np.all((values[:,3:]>.02)&(values[:,3:]<=.05))):
        raise ValueError('aperture or drift outside bounds')
    error=1000*(values[:,3:]-desired[:,None])
    return dict(opening_mm=width*1000,final_mm=(values[-1,3:]*1000).tolist(),
                tracking_peak_mm=np.max(abs(error),axis=0).tolist(),
                last8_peak_mm=np.max(abs(error[-8:]),axis=0).tolist(),
                asymmetry_mm=float(np.max(abs(left-right))*1000),
                arm_drift_rad=float(drift.max()),motion_authorized=False)


def check(root):
    job=root/'tonicAperture29.pw3Zq3l2'
    manifest=(job/'source.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!='329544b97cf8e41023b0847691ae1132870e17c481f2b789c903c46133a58b5c':
        raise ValueError('source manifest')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    prior=root/'canPlanner29.smzPu4O2/vision'
    screen=audit(prior,root,'TonicWaterCan',0)
    if screen['sha256']!='06f6e3f7847bbeaf06267309aaf70cf4bd24d5360d7eb122858f1ce99bfe2868':
        raise ValueError('wrong baseline')
    name='full_shelf_visual_readback.json'
    ref,=json.loads((prior/name).read_bytes())['trials']
    raw=(job/'vision'/name).read_bytes()
    trial,=json.loads(raw)['trials']
    folder=job/'vision/TonicWaterCan_tip'
    record=json.loads((folder/'calibration.json').read_bytes())
    contact_raw=(folder/'recovery_contacts.json').read_bytes()
    if (hashlib.sha256(raw).hexdigest()!='e4563cdfedc133208dd77d9e88f8214a9ab1c1a8a454ac6293a5f80d97b35db1'
            or hashlib.sha256(contact_raw).hexdigest()!='5f16bed2629e0e250417af16b88975d667e497b167dfeb301c61dd9a3b577162'):
        raise ValueError('changed stationary evidence')
    contacts=json.loads(contact_raw)
    if (any(trial[k]!=ref[k] for k in ('case','slot','station','imposed_disturbance','shelf_from_world'))
            or record['reference']!=screen['sha256'] or record['routes']!=ref['active_view']['routes']
            or any(trial['active_view'][k]!=v for k,v in record.items())):
        raise ValueError('station, screen or readback mismatch')
    return dict(evaluate(record,contacts),sha256=hashlib.sha256(raw).hexdigest())


def review_sweep(job):
    from audit_shape_falls import inspect_trial
    parent=job.parent
    receipt=check(parent)
    name='vision/full_shelf_visual_readback.json'
    ref,=json.loads((parent/'tonicAperture29.pw3Zq3l2'/name).read_bytes())['trials']
    raw=(job/name).read_bytes()
    trial,=json.loads(raw)['trials']
    report=json.loads((job/'vision/TonicWaterCan_tip/sweep.json').read_bytes())
    if (any(trial[k]!=ref[k] for k in ('case','slot','station','imposed_disturbance','shelf_from_world'))
            or inspect_trial(trial,job/'vision')!='clear'
            or any(trial['active_view'][k]!=v for k,v in report.items())
            or report['stationary']!=receipt or report['motion_authorized'] is not False
            or report['status']!='sweep_only' or report['closure_commands']!=0
            or report['routes']!=ref['active_view']['routes']
            or sorted(s['side'] for s in report['sweeps'])!=[-1,1]):
        raise ValueError('unmatched sweep')
    for s,r in zip(report['sweeps'],report['routes'],strict=True):
        if s['side']!=r[0] or s['steps']*2!=r[3]['probes']:
            raise ValueError('path mismatch')
        if s['status']=='rejected' and s.get('reason'):
            continue
        if s['status']!='sweep_clear' or s['checks']!=['nominal','measured_tail_held']:
            raise ValueError('incomplete sweep')
    return dict(sha256=hashlib.sha256(raw).hexdigest(),sweeps=report['sweeps'],motion_authorized=False)


if __name__=='__main__':
    print(json.dumps(check(Path.cwd()),allow_nan=False))
