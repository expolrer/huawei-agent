"""Score frozen visual candidates against archived geometry, without actuation."""
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np

from audit_long_bands import sides
from audit_multi_pose import audit, sources
from audit_can_arm import evaluate_arm
from long_planner_batch import validate
from long_visual_probe import observation
from recovery import Rejected


def candidates(parent, partial, *, steeper=False):
    validate(parent)
    if steeper:
        job=parent/'longAngle29.MIwYjIsj'
        sources(job,'39e5eb02a77f43589d64d4f4b25673ffd83681f0ba2943819db09631526b56cc')
    else:
        job=parent/'longFine29.PQm6L9qW'
        sources(job,'e5c71ee5b35b059f944f406bd84d024059cdf0d99338ec8aa5271199f796a300')
    ref=[(g['case'],r) for g in audit(parent/'trimPulse29.hh5FhcUY') for r in g['trials']]
    raw=(job/'screen.jsonl').read_bytes()
    lines=raw.splitlines(keepends=True)
    assert len(ref)==15 and len(lines)<=15
    if not partial:
        assert len(lines)==15 and raw.endswith(b'\n')
    print(json.dumps(dict(rows=len(lines),source=hashlib.sha256(raw).hexdigest(),motion_authorized=False)),flush=True)
    grid=list(product((.060,.065),(53,53.5,54,54.5),(.024,.025,.026)))
    if steeper:
        grid=list(product((.060,.065),(55,55.5,56,56.5),(.024,.025)))
    cases={}
    for line,(case,trial) in zip(lines,ref):
        if not line.endswith(b'\n'):
            break
        row=json.loads(line)
        assert row['case']==case and row['index']==trial['index'] and row['motion_authorized'] is False
        if trial['contact']!='clear' or trial['root_below_deck']:
            assert not row['candidates'] and row['contact']==trial['contact'] and row['below']==trial['root_below_deck']
            continue
        key=(case,row['index'])
        assert key not in cases and len(row['candidates'])==len(grid)
        cases[key]=[]
        for c,params in zip(row['candidates'],grid):
            assert (c['height'],c['angle'],c['setback'])==params
            paths=c.get('paths',[])
            both=sorted(p[0] for p in paths)==[-1,1] and all(len(p)==4 and p[1:3]==[24,0]
                and len(p[3])==3 and all(x['status']=='bilateral' for x in p[3]) for p in paths)
            assert c.get('both',False)==both
            if both and params[1:]!=(54,.024):
                cases[key].append(params)
    if not partial:
        assert len(cases)==8
    return cases


def score(parent,cases):
    source=parent/'trimPulse29.hh5FhcUY'
    assets=source.parents[2]/'shelf_recovery_assets_v01'
    order=sorted(cases,key=lambda k:k not in [('AmberLagerBottle',3),('SakeBottle',1)])
    # Same parameter order for every fixture; retain all rejections.
    for case,i in order:
        folder=source/f'fixture_{i}/vision'/f'{case}_tip'
        t=json.loads((folder/'visual_trial.json').read_bytes())
        assert t['case']==case
        obs=observation(folder,assets,case,t['station'],np.array(t['shelf_from_world']),
                        np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']))
        for height,angle,setback in cases[case,i]:
            result=dict(case=case,index=i,height=height,angle=angle,setback=setback,motion_authorized=False)
            try:
                for k,lift in [('entry',False),('exit','outward_exit')]:
                    result[k]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                        long_neck=f'entry{angle}',setback=setback,lift=lift,band_height=height)
            except Rejected as exc:
                result['rejection']=str(exc)
            result['sides']=sides(json.loads(json.dumps(result,allow_nan=False)))
            from audit_fine_scores import stages
            result['failures']=stages(json.loads(json.dumps(result,allow_nan=False)))
            print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--score'],['--check','--steeper'],['--score','--steeper'])
    parent=Path(__file__).resolve().parent.parent
    cases=candidates(parent,sys.argv[1]=='--check',steeper='--steeper' in sys.argv)
    if sys.argv[1]=='--check':
        print([(k,len(v)) for k,v in cases.items()])
    else:
        score(parent,cases)
