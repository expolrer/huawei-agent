"""Fixed offline RGB-D candidate grid, before any archived clearance scoring."""
import json
from pathlib import Path
import numpy as np
from audit_multi_pose import audit
from long_visual_probe import observation, screen_visual
from recovery import Rejected


def grid(run, *, fine=False, steeper=False):
    if steeper and not fine:
        raise ValueError('angle extension requires verified fixtures')
    if fine:
        from long_planner_batch import validate
        validate(run.parent)
        assert run.name=='trimPulse29.hh5FhcUY'
    heights=(.060,.065) if fine else (.075,.065,.085)
    angles=(53,53.5,54,54.5) if fine else (54,)
    setbacks=(.024,.025,.026) if fine else (.025,.024)
    if steeper:
        angles=(55,55.5,56,56.5)
        setbacks=(.024,.025)
    for group in audit(run):
        case=group['case']
        for sample in group['trials']:
            i=sample['index']
            result=dict(case=case,index=i,motion_authorized=False,candidates=[])
            if sample['contact']!='clear' or sample['root_below_deck']:
                yield dict(result,contact=sample['contact'],below=sample['root_below_deck'])
                continue
            folder=run/f'fixture_{i}/vision'/f'{case}_tip'
            record=json.loads((folder/'visual_trial.json').read_bytes())
            assert record['case']==case
            frame=np.asarray(record['shelf_from_world'])
            trial=dict(case=case,station=record['station'],shelf_from_world=frame)
            try:
                obs=observation(folder,run.parents[2]/'shelf_recovery_assets_v01',case,trial['station'],
                                frame,np.array(record['nominal_box_shelf_m']),np.array(record['search_box_shelf_m']))
                from itertools import product
                for height in heights:
                    for angle,setback in product(angles,setbacks):
                        item=dict(height=height,setback=setback,angle=angle)
                        result['candidates'].append(item)
                        if not .028<=np.interp(height,obs[2].z,obs[2].radius)<=.034:
                            item['reason']='outside radius range'
                            continue
                        try:
                            paths=screen_visual(folder,trial,*obs,height,angle,setback)
                        except Rejected as exc:
                            if not fine:
                                raise
                            item['reason']=str(exc)
                            continue
                        item['paths']=paths
                        item['both']=sorted(p[0] for p in paths)==[-1,1] and all(tuple(p[1:3])==(24,0) and len(p)==4 and
                            len(p[3])==3 and all(v['status']=='bilateral' for v in p[3]) for p in paths)
            except Rejected as exc:
                result['reason']=str(exc)
            yield result


if __name__=='__main__':
    import sys
    assert sys.argv[1:] in ([],['--fine'],['--steeper'])
    for r in grid(Path(__file__).resolve().parent.parent/'trimPulse29.hh5FhcUY',
                  fine=bool(sys.argv[1:]),steeper=sys.argv[1:]==['--steeper']):
        print(json.dumps(r,allow_nan=False),flush=True)
