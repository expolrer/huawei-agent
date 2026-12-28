"""Offline check of the fixed-arm close only, never a recovery result."""
import hashlib
import json
from pathlib import Path
import numpy as np


def check_trace(report):
    ticks=report['closure_pad_counts']
    n=report['closure_commands']
    rows=report['encoder_trace']
    if not (8<=n<=100 and len(rows)==n and len(ticks)==5*n and ticks[-40:]==[2]*40
            and all(k in (0,1,2) for k in ticks) and 0<report['peak_ns']<=.5):
        raise ValueError('missing bilateral contacts or excess force')
    floor=report['floor_m']
    prev=.035
    for i,(cmd,left,right,latched) in enumerate(rows):
        hold=i>=n-8
        target=prev if hold else max(floor,prev-.00005)
        if not (np.isfinite([left,right,cmd]).all() and .025<=floor<=cmd<=.03500001
                and abs(cmd-target)<=1e-8 and latched is hold
                and max(abs(left-cmd),abs(right-cmd),abs(left-right))<=.0015
                and (not hold or min(left,right)-cmd>=.00065)):
            raise ValueError(('jaw tracking',i))
        prev=cmd


def check_contacts(hits,steps):
    fingers={'l_gripper_finger_link','r_gripper_finger_link'}
    seen=set()
    for hit in hits:
        pad=fingers.intersection(hit['pair'])
        if (hit['kind']!='arm_target' or len(pad)!=1 or not 5625<hit['first']<=steps-39
                or hit['last']!=steps or seen & pad):
            raise ValueError('unexpected contact during approach or closure')
        seen.update(pad)
    if seen!=fingers:
        raise ValueError('missing finger contact')


def review(parent,phase_fix=False):
    from audit_tonic_open import review as open_review
    job=parent/('tonicClose29.VENx5ECv' if phase_fix else 'tonicClose29.IXRf6gvf')
    manifest=(job/'source.sha256').read_bytes()
    expected=('4b5c9c0da3b62c243b6afe2383315e3cdfaa4a57def1185bf253a972f0d03c03' if phase_fix else
              'd2ee217d651fdce83d5c32076ec237c30b55f0007bc5855afbc312adf07bdbb2')
    if hashlib.sha256(manifest).hexdigest()!=expected:
        raise ValueError('closure version')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    proof=open_review(parent,changed=True)
    def read(p):
        return json.loads(p.read_bytes())
    folder=job/'vision/TonicWaterCan_tip'
    ref=read(parent/'tonicRays29.irrgw1BI/vision/TonicWaterCan_tip/open.json')
    report=read(folder/'open.json')
    audit=read(folder/'recovery_contacts.json')
    doc=read(folder.parent/'full_shelf_visual_readback.json')
    t,=doc['trials']
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or t['case']!='TonicWaterCan' or t['disturbance_source']!='external_impulse'
            or any(t['active_view'][k]!=v for k,v in report.items())
            or report['status']!='encoder_hold_only' or report.get('reason')
            or report['motion_authorized'] is not False or report['open_sha']!=proof['sha256']
            or any(report[k]!=ref[k] for k in ('routes','side','sweeps','scheduled','reference_counts',
                                                'observations','arm_commands'))
            or not 0<=report['neighbor_peak_m']<=.0015):
        raise ValueError(('incomplete close',report.get('reason')))
    check_trace(report)
    steps=5625+5*report['closure_commands']
    if (report['substeps']!=steps or audit['steps']!=steps or audit['hz']!=100
            or audit['disturbance_steps']!=800 or audit['surface']['steps']!=800+steps
            or audit['surface']['tests']<=0 or audit['surface']['hits']
            or any(audit[k] for k in ('initial_collisions','disturbance_collisions'))):
        raise ValueError('contact or missing coverage')
    check_contacts(audit['hits'],steps)
    with np.load(folder/'closed.npz',allow_pickle=False) as obs:
        if not obs.files or any(not obs[k].size for k in obs.files):
            raise ValueError('missing closure observation')
    return dict(steps=steps,peak_N=report['peak_ns']*100,neighbor_mm=report['neighbor_peak_m']*1000,
                recovery_passed=False)
