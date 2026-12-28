"""Read-only comparison of the two isolated pear planner probes."""
import hashlib
import json
import re
from pathlib import Path

from audit_can_planner_result import candidates
from audit_long_screen import check_grid
from audit_multi_pose import checked, sources
from audit_shape_falls import inspect_trial
from long_planner_batch import reference
from pear_plan import verify


JOBS=('pearPlan029.uL0YpOew','pearPlan129.9gBVVK7h')
MANIFEST='777b85f4621ee92612eed661864a41f47146aa03fa97ff791bc34a15ead82e71'
SKU='PearCiderBottle'


def routes(view,slot,setback):
    result=candidates(view)
    if tuple(view[k] for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'))!=(
            56.5,-6,setback,.060,10):
        raise ValueError('wrong approach or sampling')
    level,column,rank=slot
    actor=rf'scene-0_\[ENV#0\]_food\.DRINKS_SODA\.PearCiderBottle:0:{level-1}:{column-1}:{rank-1}_[0-9]+'
    for route in view['routes']:
        if result[route[0]][0]!='screen_only':
            continue
        for pad in route[3]['pad_checks']:
            check_grid(pad)
            if not abs(pad['radius_m']-.032)<1e-7:
                raise ValueError('wrong contact radius')
            for sample in pad['contact_samples']:
                if len(sample['pair'])!=2 or sum(bool(re.fullmatch(actor,k)) for k in sample['pair'])!=1:
                    raise ValueError('wrong target')
    return result


def review_pair(parent):
    verify(parent)
    for i,name in enumerate(JOBS):
        job=parent/name
        sources(job,MANIFEST)
        log=job/'batch.log'
        if not log.exists() or not log.read_text().strip().endswith('observed 1 errors 0'):
            yield dict(index=i,status='not finalized')
            continue
        vision=job/'vision'
        raw=(vision/'full_shelf_visual_readback.json').read_bytes()
        doc=json.loads(raw)
        trial,=doc['trials']
        old=parent/'longSplitPlan29.tvwEx5OA'/f'fixture_{i}/vision/full_shelf_visual_readback.json'
        prior,=[t for t in json.loads(old.read_bytes())['trials'] if t['case']==SKU]
        for key in ('case','slot','station','hold','imposed_disturbance','disturbance_source',
                    'fixture_audit_only','shelf_from_world','nominal_box_shelf_m','search_box_shelf_m'):
            if trial[key]!=prior[key]:
                raise ValueError(('changed fixture',i,key))
        reference(parent,vision/(SKU+'_tip'),i)
        if (doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9'
                or doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
                or inspect_trial(trial,vision)!='clear'):
            raise ValueError('scene mismatch')
        yield dict(index=i,sha256=hashlib.sha256(raw).hexdigest(),motion_authorized=False,
                   original=routes(prior['active_view'],prior['slot'],.025),
                   revised=routes(trial['active_view'],trial['slot'],.02475))
