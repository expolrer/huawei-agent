"""Check partial offline diagnostics; never authorise motion from archived poses."""
import json
import hashlib
from pathlib import Path
from audit_long_bands import sides
from audit_multi_pose import checked, sources
from long_fine_score import candidates


def stages(row):
    if row['motion_authorized'] is not False:
        raise ValueError('unexpected motion')
    actual=sides(row)
    if json.loads(json.dumps(actual))!=row['sides']:
        raise ValueError('clearance summary mismatch')
    if not actual:
        return {'rejection':row.get('rejection','missing trajectory')}
    result={}
    for a,b in zip(row['entry'][3],row['exit'][3],strict=True):
        side=a[0]
        if actual[side].get('reason'):
            result[side]=actual[side]['reason']
            continue
        x=b[3]
        failures={}
        for name,(closest,hits) in zip(('approach','insert','carry'),[*a[3],x['arm']],strict=True):
            if hits or closest[0]<=0:
                failures[name]=(closest,hits)
        for name in ('payload_min_after_1mm','withdraw_min','payload_end'):
            if x[name][0]<=0:
                failures[name]=x[name]
        if x['payload_start'][1]!='shelf':
            failures['support']=x['payload_start']
        if x['exit_mm']<=0 or not x['arm_exit'][0]:
            failures['exit']=(x['exit_mm'],x['arm_exit'])
        if x['lane'][0]!='shelf_arm_frames_passed':
            failures['lane']=x['lane']
        if bool(failures)==actual[side]['clear']:
            raise ValueError('inconsistent stage classification')
        result[side]=failures
    return result


def inspect(parent,*,steeper=False):
    if steeper:
        job=parent/'steepScore29.DJdIS26w'
        sources(job,'4d92b452ca3cb34e5465c7a5f5719ede784dd50628fb023528a01676ab288dc1')
        digest=hashlib.sha256((parent/'longAngle29.MIwYjIsj/screen.jsonl').read_bytes()).hexdigest()
        grid=candidates(parent,False,steeper=True)
    else:
        job=parent/'longScore29.vQpsEUL1'
        sources(job,'8d7bee214f5c718584cb1bb478db82a66bd22ca6853b0504967fae5072ae4c18')
        digest='c3ac9fb6d81efd2f01a26fb25e80b0074da48ce304d5f116a66390908d10ab95'
        checked(parent/'longFine29.PQm6L9qW/screen.jsonl',digest)
        grid=candidates(parent,False)
    expected={(case,i,*config) for (case,i),configs in grid.items() for config in configs}
    if steeper:
        schedule=json.loads((job/'schedule.json').read_bytes())
        keys=list(map(tuple,schedule['rows']))
        if (len(keys)!=len(expected) or set(keys)!=expected or schedule['source']!=digest
                or schedule['motion_authorized'] is not False):
            raise ValueError('changed scoring schedule')
    done=(job/'finished.sha256').read_text().strip() if steeper and (job/'finished.sha256').exists() else None
    raw=(job/'screen.jsonl').read_bytes()
    lines=raw.splitlines(keepends=True)
    if json.loads(lines[0])!=dict(rows=15,source=digest,motion_authorized=False):
        raise ValueError('unexpected grid')
    rows={}
    for line in lines[1:]:
        if not line.endswith(b'\n'):
            break
        row=json.loads(line)
        key=tuple(row[k] for k in ('case','index','height','angle','setback'))
        expected.remove(key)
        rows[key]=stages(row)
        if steeper and row['failures']!=json.loads(json.dumps(rows[key])):
            raise ValueError('incorrect stage report')
    if done is not None and (expected or hashlib.sha256(raw).hexdigest()!=done or not raw.endswith(b'\n')):
        raise ValueError('incomplete scoring receipt')
    return rows,expected


if __name__=='__main__':
    rows,pending=inspect(Path.cwd())
    print('scored',len(rows),'pending',len(pending))
    for key,fail in rows.items():
        print(key,{s:list(v) if isinstance(v,dict) else v for s,v in fail.items()})
