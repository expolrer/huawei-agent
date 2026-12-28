"""Compare archived geometry only; never issue a robot command."""
import json
import math
from pathlib import Path
from audit_multi_pose import checked,sources
from long_planner_batch import validate


def sides(row):
    if row.get('contact') or row.get('rejection'):
        return {}
    entry,exit_=row['entry'],row['exit']
    if not isinstance(entry,list) or not isinstance(exit_,list):
        return {}
    result={}
    for a,b in zip(entry[3],exit_[3],strict=True):
        if a[0]!=b[0] or a[0] not in (-1,1) or a[0] in result:
            raise ValueError('direction mismatch')
        if a[1:3]!=[24,0] or b[1:3]!=[24,0]:
            result[a[0]]=dict(clear=False,reason='IK')
            continue
        x=b[3]
        checks=[*a[3],x['arm']]
        closest=min(c[0] for c in checks)
        payload=min(x['payload_min_after_1mm'][0],x['withdraw_min'][0],x['payload_end'][0])
        if not all(math.isfinite(n) for n in [payload,x['exit_mm'],x['arm_exit'][2],
                                               *(c[0][0] for c in checks)]):
            raise ValueError('invalid distance')
        clear=(closest[0]>0 and not any(c[1] for c in checks) and payload>0
               and x['payload_start'][1]=='shelf' and x['exit_mm']>0 and x['arm_exit'][0]
               and x['lane'][0]=='shelf_arm_frames_passed')
        result[a[0]]=dict(clear=clear,arm_mm=closest[0],pair=closest[2:],payload_mm=payload,
                          support_mm=x['payload_start'][0],exit_mm=x['exit_mm'])
    if set(result)!={1,-1}:
        raise ValueError('missing direction')
    return result


def compare(parent):
    validate(parent)
    job=parent/'longFloor29.lMMbIkWD'
    sources(job,'11528042624086482ca4e1eef33f67f6066a51968e72c0c88ef0727a0a46b88b')
    visual=checked(job/'visual.jsonl','b282791fa019933434b66829d0120ab2973ccdc52e2b940d054c00d84143857b')
    old=checked(parent/'longLow29.HGlELS1z/screen.jsonl','4412d8aac008db9e7b61a17c6ea9925d316b56b297704f4aa347bc2565afd38d')
    ref=list(map(json.loads,old.splitlines()))
    images=list(map(json.loads,visual.splitlines()))
    assert len(ref)==len(images)==15
    for i,line in enumerate((job/'screen.jsonl').read_bytes().splitlines(keepends=True)):
        if not line.endswith(b'\n'):
            break
        row=json.loads(line)
        assert all(row[k]==v for k,v in images[i].items())
        assert all(row.get(k)==ref[i].get(k) for k in
                   ('case','index','angle','setback_m','motion_authorized','contact','below'))
        assert row['height_m']==.060 and row['motion_authorized'] is False
        yield row['case'],row['index'],sides(ref[i]),sides(row)
