"""Audit one focused planner run with two observation-only reset witnesses."""
import hashlib
import json
import re
from audit_long_screen import check_grid
from audit_multi_pose import checked, sources
from audit_shape_falls import inspect_trial
from audit_can_planner_result import candidates
from long_planner_batch import reference, COUPLE_CASES

DEEP={'pearDeepPlan1Group29.5SRvdYRt':(1,'PearCiderBottle'),
      'pearDeepPlan0Group29.dooKM8cr':(0,'PearCiderBottle')}
TRANSITION={'sakeTransitionPlan1Group29.Qp91qf07':(1,'SakeBottle'),
            'sakeTransitionPlan0Group29.JBpdjAUS':(0,'SakeBottle'),
            'sakeTransitionPlan3Group29.7Lj9k3A5':(3,'SakeBottle')}
BAND75={'pearBandPlan0Group29.MqwIqMnq':(0,'PearCiderBottle'),
        'pearBandPlan1Group29.fBhiHoRS':(1,'PearCiderBottle')}
BAND76={'pear76Plan0Group29.kXvIMWkl':(0,'PearCiderBottle'),
        'pear76Plan1Group29.b8b2ygKJ':(1,'PearCiderBottle')}
GROUPS={**DEEP,**TRANSITION,**BAND75,**BAND76,
    'sakePlan0Group29.hqqOXOkk':(0,'SakeBottle'),
    'sakePlan3Group29.s6bf4Y4D':(3,'SakeBottle'),
    'pearPlan1Group29.cT8GnhB9':(1,'PearCiderBottle'),
    'pearPlan0Group29.Q7XVY0Qc':(0,'PearCiderBottle'),
    'sakePlan1Group29.zKjOMeuR':(1,'SakeBottle')}
MANIFEST='8b1c34fd47fb4e3e0bd4aaac8d0509b55fdbd0c4bac5e9053d8fe12914105999'
OLD={0:'bca6977565b5a2f3c869f581ea132d028c88aacecbfd44eff34ccf98bf563f5c',
     1:'b393f8430e2cc6f78dc6ae0b342e0aaa79fbd9c04b98d8ccff3b6862cff7036f',
     3:'1bf60d74584fca1d2b12f7eda6c4e760830c34e9de48bf8bdc99e62a73096998'}


def verify_group(parent,vision,doc,index,focus,*,stationary=False,pear_sweep=False):
    if pear_sweep and (stationary or index!=0 or focus!='PearCiderBottle'):
        raise ValueError('wrong pear sweep group')
    old=parent/'longSplitPlan29.tvwEx5OA'/f'fixture_{index}/vision/full_shelf_visual_readback.json'
    prior=json.loads(checked(old,OLD[index]))
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!=prior['aligned_stations_sha256']
            or tuple(t['case'] for t in doc['trials'])!=COUPLE_CASES or focus not in COUPLE_CASES):
        raise ValueError('wrong group')
    for trial,ref in zip(doc['trials'],prior['trials'],strict=True):
        sku=trial['case']
        if trial['disturbance_source']!='external_impulse' or 'error' in trial:
            raise ValueError('invalid disturbance')
        for key in ('case','slot','station','hold','imposed_disturbance','fixture_audit_only',
                    'shelf_from_world','nominal_box_shelf_m','search_box_shelf_m'):
            if trial[key]!=ref[key]:
                raise ValueError((sku,key))
        reference(parent,vision/(sku+'_tip'),index)
        view=trial['active_view']
        if pear_sweep:
            contacts=json.loads((vision/(sku+'_tip')/'recovery_contacts.json').read_bytes())
            previous=json.loads((old.parent/(sku+'_tip')/'recovery_contacts.json').read_bytes())
            if (contacts!=previous or view['contact_verdict']!=ref['active_view']['contact_verdict']
                    or contacts['steps']!=0 or contacts['disturbance_steps']!=800 or contacts['hz']!=100):
                raise ValueError(('changed disturbance',sku))
        if view['arm_commands']!=0 or view.get('closure_commands') or view.get('motion_authorized') or view.get('task_success'):
            raise ValueError('unexpected motion')
        if sku!=focus:
            if 'routes' in view or 'entry_deg' in view:
                raise ValueError('planner called on witness')
            continue
        if pear_sweep:
            if (view['status']!='sweep_only' or contacts['surface']!=dict(steps=800,tests=1288,hits=[])
                    or any(contacts[k] for k in ('hits','initial_collisions','disturbance_collisions'))):
                raise ValueError('unclear pear fixture')
            result=trial
            continue
        if stationary:
            from audit_tonic_readback import evaluate
            from audit_berry_slow import sweep_verdict
            contacts=json.loads((vision/(sku+'_tip')/'recovery_contacts.json').read_bytes())
            if (index!=0 or sku!='PearCiderBottle' or view['status']!='stationary_readback_only'
                    or view['contact_verdict']!=sweep_verdict(contacts)):
                raise ValueError('wrong stationary target')
            evaluate(view,contacts)
            result=trial
            continue
        if inspect_trial(trial,vision)!='clear':
            raise ValueError('unclear target fall')
        settings=(56.5,-6,.02475) if sku=='PearCiderBottle' else (56.25,-5,.025375)
        height=.060
        if vision.parent.name in DEEP or vision.parent.name in BAND75 or vision.parent.name in BAND76:
            if GROUPS[vision.parent.name]!=(index,sku):
                raise ValueError('wrong deep pear fixture')
            if vision.parent.name in BAND75:
                height=.075
            if vision.parent.name in BAND76:
                height=.076
            settings=(56.25,-6,.023)
        if vision.parent.name in TRANSITION:
            if TRANSITION[vision.parent.name]!=(index,sku):
                raise ValueError('wrong sake transition fixture')
            settings=(56,-5,.025125)
        if tuple(view[k] for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'))!=(*settings,height,10):
            raise ValueError('wrong planner settings')
        result=candidates(view)
        level,column,rank=trial['slot']
        actor=rf'scene-0_\[ENV#0\]_food\.DRINKS_SODA\.{sku}:0:{level-1}:{column-1}:{rank-1}_[0-9]+'
        radius=.032 if sku=='PearCiderBottle' else .030
        for route in view['routes']:
            if result[route[0]][0]!='screen_only':
                continue
            for pad in route[3]['pad_checks']:
                check_grid(pad)
                if not abs(pad['radius_m']-radius)<1e-7:
                    raise ValueError('wrong contact radius')
                for sample in pad['contact_samples']:
                    if len(sample['pair'])!=2 or sum(bool(re.fullmatch(actor,k)) for k in sample['pair'])!=1:
                        raise ValueError('wrong contact actor')
    return result


def review_group(parent,name):
    if not __debug__:
        raise ValueError('assertions required')
    i,sku=GROUPS[name]
    job=parent/name
    manifests={
        **dict.fromkeys(BAND76,'4acb6fc74ad374f98460235845b8d792301c21ec313628c8cc8854583db5e061'),
        **dict.fromkeys(BAND75,'37918c9d2bc3520294ad5b8a0d6bc0bfc51e2dc0f6aed85c35a5f7d5328e44f0'),
        **dict.fromkeys(TRANSITION,'7d3eadecb310e5c3ffe5a72d0c6ba839f0bb2b2780bf381aaa283d44dfa1ab62'),
        **dict.fromkeys(DEEP,'4e4b401689aaf890e879082a81c6aa2881ce6111a8aa6dc253a3c9c125d9b7cf'),
        'pearPlan1Group29.cT8GnhB9':'808c9213f43034d16d26cad795d71afa203e669ef127a88f705b58f8af4e009d',
        'sakePlan0Group29.hqqOXOkk':'11304bf5976d1293093e0c7b5e04d4a3c0439db3c8d0ab686941b1ca97575725',
        'sakePlan3Group29.s6bf4Y4D':'11304bf5976d1293093e0c7b5e04d4a3c0439db3c8d0ab686941b1ca97575725'}
    sources(job,manifests.get(name,MANIFEST))
    if not (job/'batch.log').is_file() or (job/'batch.log').read_text().splitlines()[-1:]!=['observed 3 errors 0']:
        raise ValueError('group not finalized')
    vision=job/'vision'
    raw=(vision/'full_shelf_visual_readback.json').read_bytes()
    routes=verify_group(parent,vision,json.loads(raw),i,sku)
    return dict(case=sku,index=i,routes=routes,sha256=hashlib.sha256(raw).hexdigest(),motion_authorized=False)
