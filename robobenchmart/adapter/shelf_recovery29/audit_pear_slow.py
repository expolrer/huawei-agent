"""Read-only verification of pear jaw tracking after the step 7 stop."""
import hashlib
import json
from audit_multi_pose import sources
from audit_stationary_pair import verified_packet
from audit_berry_slow import evaluate, sweep_verdict
from audit_pear_open import review as stop


def review(parent):
    job=parent/'pearDepthSlowGroup29.DyfDvGKV'
    sources(job,'94228da326792f4887ec21de676c5150c2d4b137d694ae30481e76bed469ccb8')
    if not __debug__ or (job/'batch.log').read_text().splitlines()[-1:]!=['observed 3 errors 0']:
        raise ValueError('unfinished slow calibration')
    prior=parent/'pearDepthCalGroup29.LS6rz7Bb/vision'
    old,_=verified_packet(parent,'PearCiderBottle','3a8c92536380cd0fa047e8fb39d5f2adfc26eb05ce8f58d22d59b87357a5baad',deep=True)
    vision=job/'vision'
    name='full_shelf_visual_readback.json'
    raw=(vision/name).read_bytes()
    doc=json.loads(raw)
    ref=json.loads((prior/name).read_bytes())
    assert doc['loaded_product_actors']==108 and doc['row_gap3']['counts']==[36]*3
    assert doc['aligned_stations_sha256']==ref['aligned_stations_sha256']
    for t,r in zip(doc['trials'],ref['trials'],strict=True):
        assert 'error' not in t and t['disturbance_source']=='external_impulse'
        for k in ('case','station','slot','hold','imposed_disturbance','shelf_from_world'):
            assert t[k]==r[k]
        folder=vision/(t['case']+'_tip')
        frames=[f for f in (prior/folder.name).glob('*.npz') if f.name!='pad_audit.npz']
        assert len(frames)==12 and all((folder/f.name).read_bytes()==f.read_bytes() for f in frames)
        view=t['active_view']
        assert not view['arm_commands'] and not view.get('task_success') and not view.get('closure_commands')
        c=json.loads((folder/'recovery_contacts.json').read_bytes())
        if t['case']!='PearCiderBottle':
            assert c==json.loads((prior/folder.name/'recovery_contacts.json').read_bytes())
            continue
        packet=json.loads((folder/'calibration.json').read_bytes())
        assert all(view[k]==v for k,v in packet.items()) and view['contact_verdict']==sweep_verdict(c)
        assert packet['previous_stop']==stop(parent)['sha256']
        assert packet['previous_sweep']=='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2'
        result=evaluate(packet,c,old,pear=True)
    return dict(result,sha256=hashlib.sha256(raw).hexdigest())
