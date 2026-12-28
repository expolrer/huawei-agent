"""Offline verification of pear and centered tonic stationary readbacks."""
import hashlib
import json

from audit_berry_slow import sweep_verdict
from audit_multi_pose import sources
from audit_tonic_readback import evaluate


JOBS={
    'PearCiderBottle':('pearStationaryGroup29.U3LsiWIa',
        '808c9213f43034d16d26cad795d71afa203e669ef127a88f705b58f8af4e009d',
        'longSplitPlan29.tvwEx5OA/fixture_0',.034),
    'TonicWaterCan':('tonicCenterCal29.7tg7i7u6',
        '777b85f4621ee92612eed661864a41f47146aa03fa97ff791bc34a15ead82e71',
        'tonicCenterPlan29.zYIJYW3r',.035)}


def validate(packet,contacts,view,reference,width):
    if (packet['reference']!=reference or not abs(packet['opening_m']-width)<1e-8
            or contacts['surface']['tests']<contacts['surface']['steps']
            or any(packet[k]!=v for k,v in view.items()
                   if k not in ('task_success','contact_verdict','status'))):
        raise ValueError('changed aperture, route or contact evidence')
    return evaluate(packet,contacts)


DEEP_PEAR=('pearDepthCalGroup29.LS6rz7Bb',
           'c82d9b11798f40e0320df3db86a64d7a9e201f009033ac5b73aaec6163fa0039',
           'pearDeepPlan0Group29.dooKM8cr',.034)


BAND75=('pear75CalGroup29.NHtt8vcQ',
        'cbcb6025e163593da86c7e5a1089dcd4d1dc7317c8d533a5476d238f29d6d45d',
        'pearBandPlan0Group29.MqwIqMnq',.034)


BAND76=('pear76CalGroup29.CfNnNnis',
        '3c33b694dcdbd44160e71d93165708e368279f20f7aeae2ae710e35e52724577',
        'pear76Plan0Group29.kXvIMWkl',.034)


def review(parent,sku,*,deep=False,band75=False,band76=False):
    if not __debug__ or sum((deep,band75,band76))>1 or ((deep or band75 or band76) and sku!='PearCiderBottle'):
        raise ValueError('invalid stationary audit mode')
    name,digest,prior,width=BAND76 if band76 else BAND75 if band75 else DEEP_PEAR if deep else JOBS[sku]
    job=parent/name
    sources(job,digest)
    count=3 if sku=='PearCiderBottle' else 1
    if not (job/'batch.log').is_file() or (job/'batch.log').read_text().splitlines()[-1:]!=[f'observed {count} errors 0']:
        raise ValueError('stationary batch not finished')
    if band76:
        from pear_plan import paired76
        ref,view=paired76(parent)
    elif band75:
        from pear75 import reference as band_reference
        ref,view=band_reference(parent)
    elif sku=='PearCiderBottle':
        from long_stationary import deep_reference,reference
        ref,view=(deep_reference if deep else reference)(parent)
    else:
        from tonic_center_review import reference
        ref,view=reference(parent,'f202a6816154c44dbc9ce858b1cff56dac8273e63ca70f597d9dd44cea1380c4')
    vision=job/'vision'
    source=parent/prior/'vision'
    folder=vision/(sku+'_tip')
    frames=sorted((source/folder.name).glob('*.npz'))
    if len(frames)!=12 or any((folder/p.name).read_bytes()!=p.read_bytes() for p in frames):
        raise ValueError('changed camera sequence')
    filename='full_shelf_visual_readback.json'
    raw=(vision/filename).read_bytes()
    doc=json.loads(raw)
    if sku=='PearCiderBottle':
        from audit_long_group import verify_group
        trial=verify_group(parent,vision,doc,0,sku,stationary=True)
    else:
        trial,=doc['trials']
    old,=[r for r in json.loads((source/filename).read_bytes())['trials'] if r['case']==sku]
    packet=json.loads((folder/'calibration.json').read_bytes())
    contacts=json.loads((folder/'recovery_contacts.json').read_bytes())
    active=trial['active_view']
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9'
            or any(trial[k]!=old[k] for k in ('case','slot','station','imposed_disturbance','shelf_from_world'))
            or trial['disturbance_source']!='external_impulse' or active['task_success']
            or active['contact_verdict']!=sweep_verdict(contacts)
            or any(active[k]!=v for k,v in packet.items())):
        raise ValueError('changed trial or inconsistent evidence')
    return dict(validate(packet,contacts,view,ref['sha256'],width),
                sha256=hashlib.sha256(raw).hexdigest())


def verified_packet(parent,sku,digest,*,deep=False):
    from audit_multi_pose import checked
    summary=review(parent,sku,deep=deep)
    if summary['sha256']!=digest:
        raise ValueError('stationary digest mismatch')
    job=DEEP_PEAR if deep else JOBS[sku]
    raw=checked(parent/job[0]/'vision/full_shelf_visual_readback.json',digest)
    target,=[t for t in json.loads(raw)['trials'] if t['case']==sku]
    return target['active_view'],summary
