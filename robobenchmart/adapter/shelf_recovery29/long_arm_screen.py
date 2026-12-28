"""Offline scoring only. Keep failed disturbances in the denominator."""
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_can_arm import evaluate_arm
from audit_multi_pose import audit
from long_visual_probe import observation, probe
from recovery import Rejected


def screen(root,angle=65,grid24=False,lower=False,upper=False):
    if (lower and upper) or ((lower or upper) and not grid24):
        raise ValueError('select one band on visual grid')
    height=.065 if lower else .085 if upper else .075
    if angle not in (54,55,65):
        raise ValueError('unsupported entry angle')
    previous=root/'longHeight29.byeChzYy'
    run=root/'trimPulse29.hh5FhcUY'
    assets=run.parents[2]/'shelf_recovery_assets_v01'
    data=(previous/'screen.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='10c11d2acd8d2cf1d6ab7a0c9cdb1f8718710d27f89fbee7338bad8eba86d8a8'
    assert hashlib.sha256((previous/'source.sha256').read_bytes()).hexdigest()=='71c39b7dd1332495bb5384aa4bcd1a396b9afe3875184daa69a163cb0a5642ad'
    rows=[json.loads(line) for line in data.splitlines()]
    selected={(r['case'],r['index']):r for r in rows if r.get('height_m')==.075}
    assert len(selected)==8
    if grid24:
        if angle!=54:
            raise ValueError('grid24 requires 54 degrees')
        raw=(root/'longGrid29.hpnBcEGX/screen.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='940d41b39c217fbadf0bc4296b2e5a3fc596002977669afd983950503fe4a5d3'
        slot={.075:1,.065:3,.085:5}[height]
        grid={(r['case'],r['index']):r['candidates'][slot] for r in map(json.loads,raw.splitlines()) if r['candidates']}
        assert grid.keys()==selected.keys()
        assert all(v['both'] and (v['height'],v['setback'],v['angle'])==(height,.024,54) for v in grid.values())
    for group in audit(run):
        case=group['case']
        for row in group['trials']:
            i=row['index']
            setback=.024 if grid24 else .025 if angle==54 else .022
            result=dict(case=case,index=i,angle=angle,height_m=height,setback_m=setback,motion_authorized=False)
            if row['contact']!='clear' or row['root_below_deck']:
                assert (case,i) not in selected
                yield dict(result,contact=row['contact'],below=row['root_below_deck'])
                continue
            paths=selected.pop((case,i))['paths']
            assert len(paths)==2 and all(p[1:3]==[24,0] and len(p[3])==3 and
                all(x['status']=='bilateral' for x in p[3]) for p in paths)
            folder=run/f'fixture_{i}/vision'/f'{case}_tip'
            t=json.loads((folder/'visual_trial.json').read_bytes())
            assert t['case']==case
            try:
                if grid24:
                    result['pad_paths']=grid[case,i]['paths']
                elif angle!=65:
                    pads=probe(folder,assets,case,t['station'],np.array(t['shelf_from_world']),
                               np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']),.075,angle=angle)
                    result['pad_paths']=pads
                    if len(pads)!=2 or not all(len(p)==4 and tuple(p[1:3])==(24,0) and len(p[3])==3
                            and all(x['status']=='bilateral' for x in p[3]) for p in pads):
                        yield dict(result,rejection='pad or reach rejection')
                        continue
                obs=observation(folder,assets,case,t['station'],np.array(t['shelf_from_world']),
                                np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']))
                for key,lift in [('entry',False),('exit','outward_exit')]:
                    result[key]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                                             long_neck=f'entry{angle}' if angle!=65 else True,
                                             setback=setback,lift=lift,band_height=height)
            except Rejected as exc:
                result['rejection']=str(exc)
            yield result
    assert not selected


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--angle',type=int,choices=(54,55,65),default=65)
    parser.add_argument('--grid24',action='store_true')
    band=parser.add_mutually_exclusive_group()
    band.add_argument('--lower',action='store_true')
    band.add_argument('--upper',action='store_true')
    args=parser.parse_args()
    for record in screen(Path(__file__).resolve().parent.parent,args.angle,args.grid24,args.lower,args.upper):
        print(json.dumps(record,allow_nan=False),flush=True)
