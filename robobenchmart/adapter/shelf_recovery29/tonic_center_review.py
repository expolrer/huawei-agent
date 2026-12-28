"""Select only a virtual planning probe, never an execution authorization."""
import hashlib
import json
import math
from audit_multi_pose import sources, checked
from long_tilt_screen import bilateral

SCREEN='d171a6038663c8dd33dc847fb13194b927e97b95200b4b6e28bcb83a2a879485'


def clearance(probe):
    nearest,hits=probe
    d=nearest[0]
    if hits or not math.isfinite(d) or d<=0:
        return 0.
    return d


def score(row):
    if 'reason' in row or not bilateral(row['paths']):
        return 0.
    distances=[]
    for key in ('entry','departure'):
        routes=row[key][3]
        if sorted(r[0] for r in routes)!=[-1,1]:
            return 0.
        for _,n,miss,data in routes:
            if (n,miss)!=(24,0):
                return 0.
            if key=='entry':
                approach,insertion=data
                distances.extend([clearance(approach),clearance(insertion)])
            else:
                d,name=data['payload_start']
                if name!='shelf' or not 0<=d<.1:
                    return 0.
                for k in ('payload_min_after_1mm','payload_end'):
                    if not 0<data[k][0]<math.inf:
                        return 0.
                distances.append(clearance(data['arm']))
    return min(distances)


def review(parent,folder,digest):
    job=parent/'tonicCenter29.sSg1pBVI'
    sources(job,'a006eb141a29a358579efbd9ea33f1509758839cf195cf35c50b9385bc660d04')
    lines=checked(job/'screen.log',digest).splitlines()
    if len(lines)!=11 or lines[-1]!=b'complete':
        raise ValueError('incomplete tonic screen')
    files=sorted(folder.glob('*.npz'))
    frames=hashlib.sha256(b''.join(p.name.encode()+hashlib.sha256(p.read_bytes()).digest() for p in files))
    if len(files)!=12 or frames.hexdigest()!='df0624f9c1e5ff30404803cb4769533b7466979787e5c348fed2402c82cdb6a3':
        raise ValueError('changed tonic camera evidence')
    grid=json.loads(lines[0])
    expected=[(s,o) for s in (.020,.018,.016) for o in (-.020,-.012,0.)]
    if len(grid)!=9:
        raise ValueError('changed grid')
    candidates=[]
    for point,(s,o),line in zip(grid,expected,lines[1:-1]):
        r=json.loads(line)
        if (point!=[r['setback'],r['offset']] or math.dist(point,(s,o))>1e-8
                or r['motion_authorized'] is not False):
            raise ValueError('changed hypothesis')
        d=score(r)
        if d>0:
            candidates.append((d,r['setback'],r['offset']))
    d,s,o=max(candidates)
    return dict(min_arm_mm=d,setback_m=s,offset_m=o,eligible=len(candidates),screen_sha256=digest)


def verify_routes(view,center):
    from audit_can_planner_result import candidates
    from audit_long_screen import check_grid
    if view.get('tonic_center')!=center or center['screen_sha256']!=SCREEN:
        raise ValueError('wrong center screen')
    directions=candidates(view)
    if set(directions)!={-1,1} or any(v[0]!='screen_only' for v in directions.values()):
        raise ValueError('incomplete center paths')
    for route in view['routes']:
        for pad in route[3]['pad_checks']:
            check_grid(pad)


def reference(parent,digest):
    from audit_can_planner_result import audit
    job=parent/'tonicCenterPlan29.zYIJYW3r'
    sources(job,'d58691eb173ed6d35f5c765f14f63a9dec9e25b73aa4727db50a6ae57be55829')
    vision=job/'vision'
    if (job/'batch.log').read_text().splitlines()[-1]!='observed 1 errors 0':
        raise ValueError('unfinished center planner')
    doc=json.loads(checked(vision/'full_shelf_visual_readback.json',digest))
    prior=audit(vision,parent,'TonicWaterCan',0)
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!='4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9'
            or prior['contact']!='clear' or prior['sha256']!=digest):
        raise ValueError('different station or contact history')
    view=doc['trials'][0]['active_view']
    verify_routes(view,review(parent,vision/'TonicWaterCan_tip',SCREEN))
    return prior,view
