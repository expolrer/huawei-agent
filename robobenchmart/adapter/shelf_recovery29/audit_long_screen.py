"""Read-only diagnostics for the fixed 15-trial long-neck batch."""
import hashlib
import json
from pathlib import Path
from audit_multi_pose import audit, sources
from audit_shape_falls import inspect_trial
from audit_can_planner_result import candidates
from long_planner_batch import validate, review, COUPLE_CASES


def classify(original, contact, view):
    if contact != original['contact'] or contact == 'incomplete':
        raise ValueError(('disturbance mismatch',original['contact'],contact))
    if view.get('arm_commands') != 0 or view.get('closure_commands') != 0 or view.get('motion_authorized'):
        raise ValueError('unexpected movement')
    if contact!='clear':
        return dict(blocked='stock contact: '+contact)
    if original['root_below_deck']:
        return dict(blocked='below deck')
    if view['status']!='screen_only':
        return dict(blocked=view['status'],reason=view.get('reason'))
    routes=candidates(view)
    usable=[side for side,item in routes.items() if item[0]=='screen_only']
    return dict(routes=routes,screened_sides=usable)


def pad_trace(pad):
    """Check the first bilateral inner-pad sample, separately from first touch."""
    import numpy as np
    fingers={'l_gripper_finger_link','r_gripper_finger_link'}
    first={}
    inner={}
    widths=pad['checked_widths_m']
    peak=0.
    last=-1
    for c in pad['contact_samples']:
        i=c['sample']
        links=fingers.intersection(c['pair'])
        if (not c['fingertip'] or len(links)!=1 or type(i)!=int or not 0<=i<len(widths)
                or i<last or c['jaws_m']!=[widths[i]]*2 or not 0<=c['depth_m']<=.003):
            raise ValueError('unmatched contact trace')
        last=i
        peak=max(peak,c['depth_m'])
        finger=links.pop()
        first.setdefault(finger,i)
        palm=c['palm_m']
        if palm is not None and len(palm)==3 and np.isfinite(palm).all() and -.024<=palm[2]<=.026:
            inner.setdefault(i,set()).add(finger)
    if peak!=pad['max_depth_m'] or [i for i,v in inner.items() if v==fingers]!=[len(widths)-1]:
        raise ValueError('missing or late bilateral stop')
    return {k:round(1000*(widths[i]-widths[-1]),5) for k,i in first.items()}


def check_grid(pad):
    import numpy as np
    r=pad['radius_m']
    widths=np.asarray(pad['checked_widths_m'])
    if (not .028<=r<=.034 or widths.ndim!=1 or len(widths)<2
            or len(widths)!=pad['sampled_jaw_positions'] or not np.isfinite(widths).all()
            or abs(widths[0]-(r+.002))>1e-9 or widths[-1]<r-.0025-1e-9
            or not np.array_equal(pad['final_jaws_m'],[widths[-1]]*2)
            or not np.all(np.diff(widths)<0) or (-np.diff(widths)).max()>.000010001):
        raise ValueError('invalid dense width record')
    count=1+int(np.ceil((widths[0]-(r-.0025))/.00015))
    for grid in (np.linspace(widths[0],r-.0025,count),r+np.arange(200,-251,-1)/100000):
        required=grid[grid>=widths[-1]]
        if len(required) and np.max(np.min(abs(required[:,None]-widths),axis=1))>1e-9:
            raise ValueError('missing jaw samples')
    pad_trace(pad)


def settings(view,sixty,tilt,half=False,split_case=None):
    if split_case is not None and (not half or split_case not in COUPLE_CASES):
        raise ValueError('unexpected split probe')
    if view['status']!='screen_only':
        return
    # The pinned 65 mm baseline predates band_m and hardcodes .065 in reach().
    if (view.get('band_m')!=.060 if sixty or tilt or half else 'band_m' in view):
        raise ValueError('wrong contact height')
    keys=('entry_deg','tilt_deg','setback_m')
    if half!=(view.get('additional_grid_um')==10) or (not half and 'additional_grid_um' in view):
        raise ValueError('unexpected jaw grid')
    if tilt or half:
        setback=.02525 if split_case=='SakeBottle' else .025
        if tuple(view.get(k) for k in keys)!=(56.5 if half else 56,-6,setback):
            raise ValueError('wrong tilt setting')
        if half:
            for route in view['routes']:
                if len(route)==4 and route[3]['status']=='approach_and_pads_screened':
                    for pad in route[3]['pad_checks']:
                        check_grid(pad)
    elif any(k in view for k in keys):
        raise ValueError('unexpected baseline override')


def collect(parent,*,sixty=False,tilt=False,half=None,split=False):
    if split:
        import os
        from long_planner_batch import verify_half, verify_floor
        if (sixty or tilt or half is not None or os.getenv('SIM_LONG_ENTRY')!='split565'
                or os.getenv('SIM_LONG_BAND_MM')!='60' or not __debug__):
            raise ValueError('require isolated split565 reader')
        job=parent/'longSplitPlan29.tvwEx5OA'
        sources(job,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
        verify_floor(parent)
        verify_half(parent)
    elif half is not None:
        name,digest=half
        if sixty or tilt or Path(name).name!=name or not name.startswith('longHalfPlan29.'):
            raise ValueError('select one version')
        job=parent/name
        sources(job,digest)
    elif tilt:
        if sixty:
            raise ValueError('select one version')
        job=parent/'longTiltPlan29.ZF0HE2ad'
        sources(job,'1fd428be0bb01ac02d47c7a84fb066ebc1406fadcfa1293ab8f84f0901858c79')
    elif sixty:
        job=parent/'longSixty29.gqoEjehH'
        sources(job,'620bb9dcbf20052671fb372b8aaa8c8789712193a3edd2c45e6af1d4be5899cd')
    else:
        job=parent/'longPlanner29.LUvcYL0Q'
        sources(job,'f8cbd90d2ac2a7f9e2d9c6b689683b7c40a74f9e37a1f2ee3f6537b62f8e8aac')
    validate(parent)
    groups=audit(parent/'trimPulse29.hh5FhcUY')
    orig={(g['case'],t['index']):t for g in groups for t in g['trials']}
    if set(orig)!={(sku,i) for sku in COUPLE_CASES for i in range(5)}:
        raise ValueError('invalid fixed cases')
    results=[]
    complete=(job/'batch.log').read_text().splitlines() if (job/'batch.log').exists() else []
    for i in range(5):
        vision=job/f'fixture_{i}'/'vision'
        path=vision/'full_shelf_visual_readback.json'
        # The simulator publishes partial JSON after each SKU. The batch
        # logs all three decisions only after successful subprocess exit.
        logged=[line.split() for line in complete if line.startswith(f'{i} ')]
        if len(logged)<len(COUPLE_CASES):
            break
        if sorted(line[1] for line in logged)!=sorted(COUPLE_CASES):
            raise ValueError('inconsistent completed cases')
        review(parent,vision,i)
        raw=path.read_bytes()
        reference=parent/'trimPulse29.hh5FhcUY'/f'fixture_{i}'/'vision/full_shelf_visual_readback.json'
        refs={t['case']:t for t in json.loads(reference.read_bytes())['trials']}
        for trial in json.loads(raw)['trials']:
            key=(trial['case'],i)
            view=trial['active_view']
            settings(view,sixty,tilt,half is not None or split,key[0] if split else None)
            if (trial['disturbance_source']!='external_impulse' or
                    trial['fixture_audit_only']!=refs[key[0]]['fixture_audit_only'] or
                    [line[2] for line in logged if line[1]==key[0]]!=[view['status']]):
                raise ValueError('fixture trajectory or log changed')
            height=orig[key]['root_relative_deck_mm']
            item=classify(orig.pop(key),inspect_trial(trial,vision),trial['active_view'])
            results.append(dict(case=key[0],index=i,sha256=hashlib.sha256(raw).hexdigest(),
                                motion_authorized=False,root_relative_deck_mm=height,**item))
    return dict(rows=results,pending=len(orig),screened=sum(bool(t.get('screened_sides')) for t in results),
                both=sum(set(t.get('screened_sides',[]))=={-1,1} for t in results))


def paired_split(parent):
    import os
    if os.getenv('SIM_LONG_ENTRY')!='split565' or os.getenv('SIM_LONG_BAND_MM')!='60':
        raise ValueError('expected split565')
    try:
        os.environ['SIM_LONG_ENTRY']='tilt56'
        old=collect(parent,tilt=True)
    finally:
        os.environ['SIM_LONG_ENTRY']='split565'
    if old['pending'] or old['both']!=3 or sum('blocked' in r for r in old['rows'])!=7:
        raise ValueError('unmatched tilt baseline')
    new=collect(parent,split=True)
    for prior,current in zip(old['rows'],new['rows']):
        for key in ('case','index','blocked','root_relative_deck_mm'):
            if prior.get(key)!=current.get(key):
                raise ValueError(('different scene',key))
        current['prior_sides']=prior.get('screened_sides',[])
    return new


def paired(parent,*,tilt=False,half=None):
    prior=collect(parent,sixty=tilt,tilt=half is not None)
    if prior['pending']:
        raise ValueError('missing baseline')
    current=collect(parent,sixty=not tilt and half is None,tilt=tilt,half=half)
    for a,b in zip(prior['rows'],current['rows']):
        if (a['case'],a['index'],a.get('blocked'))!=(b['case'],b['index'],b.get('blocked')):
            raise ValueError('inconsistent fixture or disturbance')
        yield a['case'],a['index'],a.get('screened_sides'),b.get('screened_sides')
