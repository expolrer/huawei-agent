"""Read-only comparison of common visual and collision screens. No actuation."""
from collections import Counter, defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path
from audit_fine_scores import stages, inspect as verify_steep
from audit_long_bands import sides
from audit_multi_pose import sources
from long_tilt_screen import schedule


def complete_lines(raw):
    return [json.loads(s) for s in raw.splitlines(keepends=True) if s.endswith(b'\n')]


def visual(row, ref, grid):
    if row['motion_authorized'] is not False or (row['case'],row['index'])!=(ref['case'],ref['index']):
        raise ValueError('unexpected case or motion')
    if not ref['eligible']:
        if row['candidates'] or (row['contact'],row['below'])!=(ref['contact'],ref['below']):
            raise ValueError('changed exclusion')
        return set()
    valid=set()
    for c,key in zip(row['candidates'],grid,strict=True):
        if (c['height'],c['angle'],c['tilt'])!=key or c['setback']!=.025:
            raise ValueError('wrist grid changed')
        paths=c.get('paths',[])
        ok=sorted(p[0] for p in paths)==[-1,1] and all(
            len(p)==4 and p[1:3]==[24,0] and sorted(x['offset_mm'] for x in p[3])==[-1,0,1]
            and all(x['status']=='bilateral' for x in p[3]) for p in paths)
        if c['both'] is not ok:
            raise ValueError('incorrect bilateral classification')
        if ok:
            valid.add(key)
    return valid


def compare_angles(parent,records):
    # Only pair scores present at the time of the verified baseline snapshot.
    verified,_=verify_steep(parent,steeper=True)
    baseline={}
    for row in complete_lines((parent/'steepScore29.DJdIS26w/screen.jsonl').read_bytes())[1:]:
        key=tuple(row[k] for k in ('case','index','height','angle','setback'))
        if key in verified and stages(row)==verified[key]:
            baseline[key]=sides(row)
    for row in records:
        key=tuple(row[k] for k in ('case','index','height','angle','setback'))
        if key not in baseline:
            continue
        old,new=baseline[key],sides(row)
        if any('arm_mm' not in pair.get(d,{}) for pair in (old,new) for d in (1,-1)):
            continue
        yield key,row['tilt'],[(d,old[d]['arm_mm'],new[d]['arm_mm'],
              new[d]['pair'],new[d]['clear']) for d in (1,-1)]


def inspect(parent,compare=False):
    job=parent/'longTilt29.bbcyjazJ'
    sources(job,'9f2946c3dad71c8eb2f17af98278b7a6eedc6533054442e3c64eaf9622d3fd04')
    refs=schedule(parent)
    grid=list(product((.065,.060),(56,56.5),(-10,-6,-12,-4)))
    expected=[[r['case'],r['index'],r['eligible']] for r in refs]
    if json.loads((job/'plan.json').read_bytes())!=dict(rows=expected,grid=list(map(list,grid)),
                                                        motion_authorized=False,setback=.025):
        raise ValueError('plan mismatch')
    raw=(job/'visual.jsonl').read_bytes()
    views=complete_lines(raw)
    if len(views)>15:
        raise ValueError('extra fixture')
    eligible=Counter(r['case'] for r in refs if r['eligible'])
    pads=defaultdict(set)
    order=[]
    for row,ref in zip(views,refs):
        valid=visual(row,ref,grid)
        for key in grid:
            if key in valid:
                pads[row['case'],key].add(row['index'])
                order.append((row['case'],row['index'],key))
    scores=job/'score.jsonl'
    log=(job/'screen.log').read_text().splitlines()
    if 'Traceback (most recent call last):' in log:
        raise ValueError('scorer failed')
    digest=hashlib.sha256(raw).hexdigest()
    if scores.exists() and (len(views)!=15 or 'visual '+digest not in log):
        raise ValueError('missing visual receipt')
    data=scores.read_bytes() if scores.exists() else b''
    records=complete_lines(data)
    if len(records)>len(order):
        raise ValueError('unplanned scores')
    cleared=defaultdict(set)
    stops=Counter()
    for r,key in zip(records,order):
        case,index,cfg=key
        if (r['case'],r['index'],(r['height'],r['angle'],r['tilt']))!=key or r['setback']!=.025 or r['visual_sha']!=digest:
            raise ValueError('score source or order mismatch')
        failures=stages(r)
        if json.loads(json.dumps(failures))!=r['failures']:
            raise ValueError('incorrect rejection')
        if failures=={1:{},-1:{}}:
            cleared[case,cfg].add(index)
        else:
            stops.update(set(k for v in failures.values() for k in (v if isinstance(v,dict) else ['IK or rejected'])))
    finished=any(s.startswith('finished ') for s in log)
    if finished and (len(records)!=len(order) or len(views)!=15 or
                     log[-1]!='finished '+hashlib.sha256(data).hexdigest()):
        raise ValueError('incomplete scores')
    print('visual rows / scored / eligible so far / finished',len(views),len(records),len(order),finished)
    print('rejection stages',dict(stops))
    if compare:
        for comparison in compare_angles(parent,records):
            print('paired with -8 deg',comparison)
    for name,table in [('pads',pads),('clear',cleared)]:
        for case,n in eligible.items():
            common=[cfg for (sku,cfg),ids in table.items() if sku==case and len(ids)==n]
            print(name,case,n,len(common),common)
    return views,refs,grid


if __name__=='__main__':
    inspect(Path.cwd())
