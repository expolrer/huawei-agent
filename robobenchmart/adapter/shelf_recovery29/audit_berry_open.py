"""Offline evidence for the first berry open approach, never a recovery pass."""
import hashlib
import json
import numpy as np
from pathlib import Path
from berry_batch import SKU, verify_frames, aperture_reference, stationary_evidence, sweep_proof
from audit_tonic_open import validate


def inputs(parent,bridge=False):
    job=parent/('berryBridge29.F0dKWDkj' if bridge else 'berryOpen29.GLcy8iqn')
    manifest=(job/'source.sha256').read_bytes()
    expected=('da4d91fecafcbffaec8d4c86b59d0fc080c346fcb663bd2dc7c2f3f90774b026' if bridge else
              '1f821bea3caef92a5e25fb27b5d4d2bca0c150d9af5ce48afa6fb2a1ad816032')
    if hashlib.sha256(manifest).hexdigest()!=expected:
        raise ValueError('berry open version')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    receipt,prior=aperture_reference(parent)
    _,summary=stationary_evidence(parent,receipt,prior)
    proof=sweep_proof(parent,prior,summary)
    source=parent/'berrySweep29.iJU2qqmd/vision/BerryEnergyCan_tip'
    verify_frames(source,0)
    folder=job/'vision/BerryEnergyCan_tip'
    for p in source.glob('*.npz'):
        if p.read_bytes()!=(folder/p.name).read_bytes():
            raise ValueError(p.name)
    return folder,prior,proof


def validate_slow(folder,report,contacts,proof,prior,*,reverse=False):
    from audit_tonic_open import validate
    sweep=json.loads((folder/'sweep.json').read_bytes())
    if (report.get('slow_ramp_steps')!=80 or report.get('bridge_pixels')!=272
            or report['sweep_digest']!=proof['sha256'] or report['sweeps']!=proof['sweeps']
            or report['routes']!=prior['active_view']['routes']
            or any(report[k]!=sweep[k] for k in ('stationary','sweeps','routes'))
            or contacts['supported']!=108 or contacts['surface']['tests']<contacts['surface']['steps']):
        raise ValueError('different slow approach evidence')
    validate(report,contacts,proof['sweeps'][int(reverse)])
    expected={f'open_{i}.npz' for i in report['scheduled']}
    if {p.name for p in folder.glob('open_*.npz')}!=expected:
        raise ValueError('incomplete visual checkpoint set')
    with np.load(folder/'upright.npz',allow_pickle=False) as ref:
        for name in sorted(expected):
            with np.load(folder/name,allow_pickle=False) as z:
                if set(z.files)!=set(ref.files):
                    raise ValueError('different camera fields')
                for k in ref.files:
                    x=z[k]
                    if x.shape!=ref[k].shape or x.dtype!=ref[k].dtype or not x.size:
                        raise ValueError('camera layout changed')
                    if k.endswith('intrinsic_cv'):
                        np.testing.assert_array_equal(x,ref[k])
                    if k.endswith('depth_m') and not np.any(np.isfinite(x)&(x>0)):
                        raise ValueError('missing depth')


def review_slow(parent, *, stopped=False, reverse=False):
    from audit_multi_pose import sources
    from audit_berry_slow import review_slow_sweep,sweep_verdict
    if reverse:
        if stopped:
            raise ValueError('positive stop evidence only')
        job=parent/'berryReverse29.LXbiul55'
        sources(job,'6900a5c56ee0849389a360615df491a4b47d56608e8594b6bc7ffe64368706fa')
    else:
        job=parent/'berrySlowOpen29.iw1JW6AV'
        sources(job,'e668e208be565078e626785d93a816adea6cfecd51b9e2b3d35c149524def212')
    if (job/'batch.log').read_text().splitlines()[-1:]!=['observed 11 errors 0']:
        raise ValueError('incomplete slow approach batch')
    source,prior,_=inputs(parent,True)
    proof=review_slow_sweep(parent)
    folder=job/'vision'/(SKU+'_tip')
    for p in (parent/'berrySlowSweep29.Y8eCupEZ/vision'/(SKU+'_tip')).glob('*.npz'):
        if (folder/p.name).read_bytes()!=p.read_bytes() or p.read_bytes()!=(source/p.name).read_bytes():
            raise ValueError('different camera frames')
    raw=(folder.parent/'full_shelf_visual_readback.json').read_bytes()
    doc=json.loads(raw)
    t,=[v for v in doc['trials'] if v['case']==SKU]
    report=json.loads((folder/'open.json').read_bytes())
    contacts=json.loads((folder/'recovery_contacts.json').read_bytes())
    if (len(doc['trials'])!=11 or doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9'
            or any(t[k]!=prior[k] for k in ('slot','station','imposed_disturbance','shelf_from_world'))
            or t['disturbance_source']!='external_impulse' or contacts['hits']
            or t['active_view']['contact_verdict']!=sweep_verdict(contacts)
            or any(t['active_view'][k]!=v for k,v in report.items())):
        raise ValueError('unmatched slow scene')
    if stopped:
        if (hashlib.sha256(raw).hexdigest()!='1d85d220d284cfbdb4f5f73c8ccc1f4d844d5ff534f3ff49cedc69f1a49c4d19'
                or report['status']!='approach_stopped' or report['reason']!='open approach visual ambiguity'
                or report['side']!=1 or report['arm_commands']!=762 or report['closure_commands']!=0
                or report['sweep_digest']!=proof['sha256'] or report['sweeps']!=proof['sweeps']
                or contacts['steps']!=3810 or contacts['surface']['steps']!=4610
                or any(contacts[k] for k in ('hits','initial_collisions','disturbance_collisions'))
                or contacts['surface']['hits'] or report['observations'][-1]['wrist']['status']!='wrist_pose_ambiguous'):
            raise ValueError('unverified positive-side stop')
    else:
        if reverse and (report['previous_stop']!=review_slow(parent,stopped=True)
                        or report['side']!=-1 or report['routes'][1][0]!=-1
                        or proof['sweeps'][1]['steps']!=1155
                        or proof['sweeps'][1]['status']!='sweep_clear'):
            raise ValueError('different reverse evidence')
        validate_slow(folder,report,contacts,proof,prior,reverse=reverse)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),steps=contacts['steps'],
                status=report['status'],motion_authorized=False)


def review(parent,bridge=False):
    folder,prior,proof=inputs(parent,bridge)
    raw=(folder.parent/'full_shelf_visual_readback.json').read_bytes()
    doc=json.loads(raw)
    t,=[v for v in doc['trials'] if v['case']==SKU]
    report=json.loads((folder/'open.json').read_bytes())
    if bridge and report.get('bridge_pixels')!=272:
        raise ValueError('berry surface evidence mismatch')
    audit=json.loads((folder/'recovery_contacts.json').read_bytes())
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or any(t[k]!=prior[k] for k in ('slot','station','imposed_disturbance','shelf_from_world'))
            or t['disturbance_source']!='external_impulse' or report['sweep_digest']!=proof['sha256']
            or report['sweeps']!=proof['sweeps'] or report['routes']!=prior['active_view']['routes']
            or any(t['active_view'][k]!=v for k,v in report.items())):
        raise ValueError('unmatched berry approach')
    validate(report,audit,proof['sweeps'][0])
    for n in report['scheduled']:
        with np.load(folder/f'open_{n}.npz',allow_pickle=False) as z:
            if not z.files or any(not z[k].size for k in z.files):
                raise ValueError('missing observation')
    return dict(sha256=hashlib.sha256(raw).hexdigest(),steps=audit['steps'],
                status=report['status'],motion_authorized=False)
