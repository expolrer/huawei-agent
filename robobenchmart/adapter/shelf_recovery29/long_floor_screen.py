"""Fixed 60 mm visual grasp band. Offline observations and collision scores only."""
import json
from pathlib import Path
import sys
import numpy as np
from long_planner_batch import validate
from audit_multi_pose import audit
from long_visual_probe import observation,screen_visual
from audit_can_arm import evaluate_arm
from recovery import Rejected


def run(parent,check):
    validate(parent)
    source=parent/'trimPulse29.hh5FhcUY'
    assets=source.parents[2]/'shelf_recovery_assets_v01'
    for group in audit(source):
        case=group['case']
        for row in group['trials']:
            i=row['index']
            result=dict(case=case,index=i,angle=54,height_m=.060,setback_m=.024,motion_authorized=False)
            if row['contact']!='clear' or row['root_below_deck']:
                yield dict(result,contact=row['contact'],below=row['root_below_deck'])
                continue
            folder=source/f'fixture_{i}/vision'/f'{case}_tip'
            t=json.loads((folder/'visual_trial.json').read_bytes())
            assert t['case']==case
            try:
                obs=observation(folder,assets,case,t['station'],np.array(t['shelf_from_world']),
                                np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']))
                profile=obs[2]
                radius=float(np.interp(.060,profile.z,profile.radius))
                if not .028<=radius<=.034:
                    raise Rejected('radius outside calibrated range')
                paths=screen_visual(folder,t,*obs,.060,54,.024)
                result['pad_paths']=paths
                if sorted(p[0] for p in paths)!=[-1,1] or not all(
                        len(p)==4 and tuple(p[1:3])==(24,0) and len(p[3])==3 and
                        all(x['status']=='bilateral' for x in p[3]) for p in paths):
                    raise Rejected('pad or reach rejection')
                if not check:
                    for key,lift in [('entry',False),('exit','outward_exit')]:
                        result[key]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                            long_neck='entry54',setback=.024,lift=lift,band_height=.060)
            except Rejected as exc:
                result['rejection']=str(exc)
            yield result


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--score'])
    for r in run(Path(__file__).resolve().parent.parent,sys.argv[1]=='--check'):
        print(json.dumps(r,allow_nan=False),flush=True)
