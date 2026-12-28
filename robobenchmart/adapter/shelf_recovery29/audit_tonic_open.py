"""Offline audit only; a clean approach does not authorize closure."""
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_tonic_readback import review_sweep


def validate(report, audit, route):
    n=route['steps']
    schedule=[int(n*.48),int(n*.70),n+8]
    if (report['status']!='open_approach_only' or report.get('reason')
            or report['arm_commands']!=n+8 or report['closure_commands']!=0
            or report['motion_authorized'] is not False or report['side']!=route['side']
            or report['scheduled']!=schedule or not 0<=report['tracking_rad']<=.004
            or not 0<=report['jaw_error_m']<=.000287 or not 0<=report['neighbor_peak_m']<=.0015):
        raise ValueError(('approach incomplete',report.get('reason')))
    for step,obs in zip(schedule,report['observations'],strict=True):
        if (obs['step']!=step or obs['fixed']['status']!='visible_target_pose_confirmed'
                or obs['wrist']['status']!='wrist_pose_confirmed_against_offsets'):
            raise ValueError('vision rejected')
    if (audit['hz']!=100 or audit['steps']!=5*(n+8) or audit['disturbance_steps']!=800
            or audit['surface']['steps']!=800+audit['steps'] or audit['surface']['tests']<=0
            or any(audit[k] for k in ('initial_collisions','disturbance_collisions','hits'))
            or audit['surface']['hits']):
        raise ValueError('contact or incomplete coverage')


def review(root, *, changed=False, center=False, stopped=False, reverse=False):
    if reverse and not (stopped and center):
        raise ValueError('reverse stop audit only')
    if stopped and not center:
        raise ValueError('only centered stop audited')
    job=root/('tonicRays29.irrgw1BI' if changed else 'tonicOpen29.IkwDiSjx')
    expected=('516f6170061675c73fc749b6f42bc1ca077483156d845b5526b3a97ea2cce39b'
              if changed else 'b77a9fe8db70a43fafc1f37038bc468b7002569904ef62a6dbded2fef9d2299c')
    if center:
        if not changed:
            raise ValueError('center requires extended rays')
        job=root/'tonicCenterOpen29.c9owPp91'
        expected='b08fa461a1b749dcba49cca01aff9af3f41b441576bbb832da826c62c1214ef7'
        if reverse:
            job=root/'tonicReverse29.FB8jXRAv'
            expected='a4bf4afbccd5e6b8ccb7543ab51e5326351cd9dce2ca6256ea53a74a845c3d15'
        if (job/'batch.log').read_text().splitlines()[-1:]!=['observed 1 errors 0']:
            raise ValueError('unfinished center batch')
    manifest=(job/'source.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!=expected:
        raise ValueError('open manifest')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    prior=root/'tonicSweep29.4VKXLAW1'
    if center:
        from audit_center_sweep import tonic_sweep
        prior=root/'tonicCenterSweep29.D0BNRSCF'
        proof=tonic_sweep(root)
        if proof['sha256']!='817a83a71db3aa416b8af736974da7f7bf30026b73755b9c811427db51ebc00c':
            raise ValueError('changed center sweep')
    else:
        proof=review_sweep(prior)
    name='vision/full_shelf_visual_readback.json'
    ref,=json.loads((prior/name).read_bytes())['trials']
    raw=(job/name).read_bytes()
    doc=json.loads(raw)
    t,=doc['trials']
    folder=job/'vision/TonicWaterCan_tip'
    report=json.loads((folder/'open.json').read_bytes())
    if center:
        frames=list((prior/'vision'/folder.name).glob('*.npz'))
        if (len(frames)!=12 or any((folder/p.name).read_bytes()!=p.read_bytes() for p in frames)
                or report['tonic_center']!=ref['active_view']['tonic_center']
                or doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9'):
            raise ValueError('different center input')
    if changed:
        original,extended=report['reference_counts']
        if not 0<original<extended:
            raise ValueError('missing additional changed-surface evidence')
    audit=json.loads((folder/'recovery_contacts.json').read_bytes())
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or any(t[k]!=ref[k] for k in ('case','slot','station','imposed_disturbance','shelf_from_world'))
            or t['disturbance_source']!='external_impulse' or report['sweep_digest']!=proof['sha256']
            or report['sweeps']!=proof['sweeps'] or report['routes']!=ref['active_view']['routes']
            or any(t['active_view'][k]!=v for k,v in report.items())):
        raise ValueError('unmatched approach')
    route=next(s for s in proof['sweeps'] if s['status']=='sweep_clear')
    if reverse:
        obs,=report['observations']
        if (hashlib.sha256(raw).hexdigest()!='ee479dc1cc262ae339866dab43be3c9fa011107a8813435901a945129586acff'
                or report['status']!='approach_stopped' or report['reason']!='open approach visual ambiguity'
                or report['side']!=-1 or report['arm_commands']!=547 or report['closure_commands']!=0
                or report['scheduled']!=[547,798,1149] or report['motion_authorized'] is not False
                or obs['step']!=547 or obs['fixed']['status']!='visible_target_pose_confirmed'
                or obs['wrist']['status']!='wrist_pose_ambiguous'
                or audit['steps']!=2735 or audit['disturbance_steps']!=800 or audit['hz']!=100
                or audit['surface']!=dict(steps=3535,tests=9260,hits=[])
                or any(audit[k] for k in ('initial_collisions','disturbance_collisions','hits'))):
            raise ValueError('different reverse stop')
    elif stopped:
        if (hashlib.sha256(raw).hexdigest()!='7d513d0beb9bb3aa17a47b1b0b8604470492dd696855679ddda5f8739efea5b9'
                or report['status']!='approach_stopped' or report['reason']!='open approach visual ambiguity'
                or report['side']!=1 or report['arm_commands']!=1152 or report['closure_commands']!=0
                or report['scheduled']!=[549,800,1152] or report['motion_authorized'] is not False
                or audit['steps']!=5760 or audit['disturbance_steps']!=800 or audit['hz']!=100
                or audit['surface']!=dict(steps=6560,tests=26349,hits=[])
                or any(audit[k] for k in ('initial_collisions','disturbance_collisions','hits'))):
            raise ValueError('different center stop')
        for obs,step in zip(report['observations'],report['scheduled'],strict=True):
            if (obs['step']!=step or obs['wrist']['status']!='wrist_pose_confirmed_against_offsets'
                    or (obs['fixed']['status']=='visible_target_pose_confirmed')!=(step!=1152)):
                raise ValueError('unexpected observation')
        right,=[v for v in obs['fixed']['views'] if v['camera']=='right_head']
        if right['passed'] or (right['matching'],right['observable'])!=(45,53):
            raise ValueError('different rejection')
    else:
        validate(report,audit,route)
    for step in ([547] if reverse else report['scheduled']):
        with np.load(folder/f'open_{step}.npz',allow_pickle=False) as z:
            if not z.files or any(z[k].size==0 for k in z.files):
                raise ValueError('empty observation')
    return dict(sha256=hashlib.sha256(raw).hexdigest(),status=report['status'],
                steps=audit['steps'],motion_authorized=False)
