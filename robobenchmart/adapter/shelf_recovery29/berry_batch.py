"""Five fixed external disturbances. Planner diagnostics only."""
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys

from audit_multi_pose import audit
from audit_can_planner_result import candidates
from audit_shape_falls import inspect_trial
from review_bridge_arm import score

SKU='BerryEnergyCan'
FRAMES=(
    '0b1d0b086603fd2d188ff8a7160e650af58909064e97c8df6a04adca40e6dd0d',
    '60a467a8e9567c249e131ad6cfecd59306c6f6ba308e7df039f408b37855a590',
    '3c263fd696d2a134cacf1805156d6e2321b4807173c89b68f0e7b38ec4742bcc',
    'cfdf2874627d2e69d0935730cce7c4d7d6cc4eb608d70af8bb1f8ed824e6b258',
    '8835bf4214c822f0a30cd23d03be603781d74b2be2575cea85242b9ce4dec825')


def verify_frames(folder,i):
    digest=hashlib.sha256()
    files=sorted(folder.glob('*.npz'))
    for p in files:
        digest.update(p.name.encode()+hashlib.sha256(p.read_bytes()).digest())
    if type(i)!=int or not 0<=i<5 or len(files)!=12 or digest.hexdigest()!=FRAMES[i]:
        raise ValueError('different berry sensor frames')


def reference(parent,i):
    with (parent/'bridgeOut29.Y8ZPOypQ/arm.jsonl').open('rb') as stream:
        raw=[stream.readline() for _ in range(5)]
    if hashlib.sha256(b''.join(raw)).hexdigest()!='88a7d94443bcb25708eb3d6bb43db358f48da1f46cd88f20adaa3eccebeb3848':
        raise ValueError('changed offline paths')
    row=json.loads(raw[i])
    c=row['candidate']
    vision=parent/f'canCouple29.V4nIPzT1/fixture_{i}/vision'
    data=(vision/'full_shelf_visual_readback.json').read_bytes()
    if (row['source']!=hashlib.sha256(data).hexdigest() or row['motion_authorized'] is not False
            or row['path']!='outward_exit' or (c['case'],c['index'],c['angle'],c['mm'],c['sign'],c['tilt'])
            !=(SKU,i,65,22,1,-8) or sorted(v[0] for v in score(row).values())!=['geometry_only']*2):
        raise ValueError('wrong side or incomplete path')
    verify_frames(vision/(SKU+'_tip'),i)
    t,=[r for r in json.loads(data)['trials'] if r['case']==SKU]
    return {k:t[k] for k in ('station','case','shelf_from_world','nominal_box_shelf_m',
                              'search_box_shelf_m','imposed_disturbance')}


def review(parent,vision,i):
    ref=reference(parent,i)
    verify_frames(vision/(SKU+'_tip'),i)
    raw=(vision/'full_shelf_visual_readback.json').read_bytes()
    doc=json.loads(raw)
    archived=parent/f'canCouple29.V4nIPzT1/fixture_{i}/vision/full_shelf_visual_readback.json'
    order=[r['case'] for r in json.loads(archived.read_bytes())['trials']]
    if len(order)!=11 or [r['case'] for r in doc['trials']]!=order:
        raise ValueError('different fixture sequence')
    t,=[r for r in doc['trials'] if r['case']==SKU]
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or t['fixture_audit_only']['index']!=i or any(t[k]!=v for k,v in ref.items())
            or inspect_trial(t,vision)!='clear'):
        raise ValueError('different external fall')
    return dict(index=i,sha256=hashlib.sha256(raw).hexdigest(),routes=candidates(t['active_view']))


def aperture_reference(parent):
    run=parent/'berrySeries29.95gkC9sc'
    manifest=(run/'source.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!='8d3b4ac2c8df71b577ce677addef6cf8e45faf676262312d4909fa6c08502af9':
        raise ValueError('changed berry planner version')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    vision=run/'fixture_0/vision'
    receipt=review(parent,vision,0)
    if (receipt['sha256']!='5e7aa731edba95e95850f837d001c7a09c23f774d7ef741394f7a7efeea31703'
            or any(v[0]!='screen_only' for v in receipt['routes'].values())):
        raise ValueError('missing two-sided berry screen')
    trials=json.loads((vision/'full_shelf_visual_readback.json').read_bytes())['trials']
    prior,=[t for t in trials if t['case']==SKU]
    return receipt,prior


def stationary_evidence(parent,receipt,prior):
    from audit_tonic_readback import evaluate
    run=parent/'berryAperture29.e0wlG8tm'
    def checked(path,expected):
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError('changed berry evidence: '+path.name)
        return raw
    manifest=checked(run/'source.sha256','00086f35f9157721af224974b200531a141ebb364b935e95840426e5c2135afd')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        checked(run/name,digest)
    folder=run/'vision/BerryEnergyCan_tip'
    verify_frames(folder,0)
    digest='82a913f19403bc7a5249169bfd1ca0c4356412991b16cab5c5c110477b2b1843'
    doc=json.loads(checked(folder.parent/'full_shelf_visual_readback.json',digest))
    trial,=[t for t in doc['trials'] if t['case']==SKU]
    packet=json.loads(checked(folder/'calibration.json','dae153f97345b61e4566e2c07f48ce31d04122442b73a167231ac248f29af597'))
    contacts=json.loads(checked(folder/'recovery_contacts.json','de2c5fc78cf61da64b1fe28f347eb222710e3b87d70fec098443a5674b0da4c0'))
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or any(trial[k]!=prior[k] for k in ('slot','station','imposed_disturbance','shelf_from_world'))
            or packet['reference']!=receipt['sha256'] or packet['routes']!=prior['active_view']['routes']
            or any(trial['active_view'][k]!=v for k,v in packet.items())):
        raise ValueError('berry aperture mismatch')
    return packet,dict(evaluate(packet,contacts),sha256=digest)


def sweep_proof(parent,prior,summary):
    job=parent/'berrySweep29.iJU2qqmd'
    manifest=(job/'source.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!='90cb070ebf1fdfc5a6a8cf0a5b1fc959f7cceaf661827cb6341573673fd85734':
        raise ValueError('berry sweep manifest')
    for line in manifest.decode().splitlines():
        digest,name=line.split(maxsplit=1)
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    folder=job/'vision'/(SKU+'_tip')
    verify_frames(folder,0)
    raw=(folder.parent/'full_shelf_visual_readback.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='7a8dd828011ccf5ef7873a8c93a6d04218df7164ed12930dbbd9c6e3ff0bc4be':
        raise ValueError('berry sweep readback')
    trial,=[t for t in json.loads(raw)['trials'] if t['case']==SKU]
    packet=json.loads((folder/'sweep.json').read_bytes())
    if (any(trial[k]!=prior[k] for k in ('slot','station','imposed_disturbance','shelf_from_world'))
            or inspect_trial(trial,folder.parent)!='clear'
            or any(trial['active_view'][k]!=v for k,v in packet.items())
            or packet['routes']!=prior['active_view']['routes'] or packet['stationary']!=summary
            or packet['motion_authorized'] is not False or packet['status']!='sweep_only'
            or packet['arm_commands'] or packet['closure_commands']
            or [s['side'] for s in packet['sweeps']]!=[1,-1]):
        raise ValueError('different berry sweep')
    for s,r in zip(packet['sweeps'],packet['routes'],strict=True):
        if (s['side']!=r[0] or s['steps']*2!=r[3]['probes'] or s['status']!='sweep_clear'
                or s['checks']!=['nominal','measured_tail_held']):
            raise ValueError('incomplete berry sweep')
    return dict(sha256=hashlib.sha256(raw).hexdigest(),sweeps=packet['sweeps'])


def calibrate(hold,shelf,target,before,settled,nominal,search,model,out,*,root,planner,coffee,berry,sweep=False,open_digest=None):
    from can_planner_screen import scan
    from tonic_aperture import stationary_readback
    from recovery import Rejected
    if coffee is not None or berry!=0:
        raise Rejected('berry fixture zero only')
    verified,tracked=[],[]
    report=scan(hold,shelf,target,before,settled,nominal,search,model,out,
                root=root,planner=planner,berry=berry,calibration=verified,tracked=tracked)
    if out.name!=SKU+'_tip':
        return report
    receipt,prior=aperture_reference(root/'audits/recovery_v02')
    if (len(verified)!=2 or candidates(report)!=receipt['routes']
            or json.loads(json.dumps(report['routes']))!=prior['active_view']['routes']
            or verified[0][2]!=verified[1][2]):
        raise Rejected('different berry paths or widths')
    if sweep:
        from tonic_aperture import sweep_paths
        packet,summary=stationary_evidence(root/'audits/recovery_v02',receipt,prior)
        if os.getenv('SIM_BERRY_SLOW')=='1':
            from audit_berry_slow import check
            parent=root/'audits/recovery_v02'
            if open_digest is not None:
                from audit_berry_slow import review_slow_sweep
                slow_proof=review_slow_sweep(parent)
                if open_digest!=slow_proof['sha256'] or len(tracked)!=2:
                    raise Rejected('slow sweep reference mismatch')
            verify_frames(out,0)
            proof=sweep_proof(parent,prior,summary)
            summary=check(parent)
            raw=(parent/'berrySlow29.Kl2XcN3R/vision/BerryEnergyCan_tip/calibration.json').read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            if (digest!='7b713511ce05d1680589716c2f791f8e2211f3d8d90f13274f8e92d5fd4a654e'
                    or summary['steps']!=88 or summary['first_violation'] is not None):
                raise Rejected('invalid slow readback')
            for (_,_,_,route),row,s in zip(verified,report['routes'],proof['sweeps'],strict=True):
                if (s['side']!=row[0] or s['steps']!=len(route)
                        or s['route_sha256']!=hashlib.sha256(route.tobytes()).hexdigest()):
                    raise Rejected('different slow route')
            summary.update(sha256=digest,previous_sweep=proof['sha256'])
            result=sweep_paths(verified,report,json.loads(raw),summary,out,slow=True)
            if open_digest is None:
                return result
            from tonic_aperture import guarded_approach
            return guarded_approach(hold,shelf,target,before,settled,nominal,search,model,out,root,
                                    result,verified,tracked,open_digest,slow_proof,slow=True,
                                    berry_reverse=os.getenv('SIM_BERRY_REVERSE')=='1')
        result=sweep_paths(verified,report,packet,summary,out)
        if open_digest is None:
            return result
        from tonic_aperture import guarded_approach
        proof=sweep_proof(root/'audits/recovery_v02',prior,summary)
        if len(tracked)!=2:
            raise Rejected('missing berry visual fit')
        return guarded_approach(hold,shelf,target,before,settled,nominal,search,model,out,root,result,verified,tracked,open_digest,proof)
    if os.getenv('SIM_BERRY_SLOW')=='1':
        from audit_berry_open import inputs
        folder,_,proof=inputs(root/'audits/recovery_v02',bridge=True)
        for name,digest in [('open.json','ef123ac479d03007d919cca0cfd5bc8ddd82030de0a31b8eab7297e3269f09f7'),
                            ('recovery_contacts.json','44fc60964f599b9693962011f61c01e434db52d38687d3c1be9ef92080ce7095')]:
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
                raise Rejected('berry tracking evidence changed')
        verify_frames(out,0)
        report['previous_sweep']=proof['sha256']
        return stationary_readback(hold,shelf,target,out,verified,report,receipt,slow=True)
    return stationary_readback(hold,shelf,target,out,verified,report,receipt)


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    parent=here.parent
    group,=[g for g in audit(parent/'canCouple29.V4nIPzT1') if g['case']==SKU]
    if [r['contact'] for r in group['trials']]!=['clear']*5:
        raise ValueError('contact in archived fixture')
    for i in range(5):
        reference(parent,i)
    if sys.argv[1:]==['--check']:
        print('verified five berry fixtures')
        sys.exit()
    if (here!=Path.cwd() or len(sys.argv)!=8 or sys.argv[1]!='29'
            or sys.argv[4:7]!=['--cases',SKU,'--can-planner-screen']):
        raise ValueError('unexpected planner invocation')
    for i in range(5):
        folder=here/f'fixture_{i}'
        folder.mkdir()
        with (folder/'trial.log').open('xb') as log:
            subprocess.run([sys.executable,'-Bu',here/'stock_contact_audit.py',*sys.argv[1:],
                            '--berry-screen',str(i)],cwd=folder,stdout=log,
                           stderr=subprocess.STDOUT,check=True,timeout=1200)
        print(json.dumps(review(parent,folder/'vision',i)),flush=True)
