"""Read-only delivery audit for the three-pick run and its linked shelf."""
from pathlib import Path
from bisect import bisect_left
from hashlib import sha256
from itertools import groupby
import sys,json
import numpy as np
import cv2
from verify_order import read,check,verify
from audit_dispatch import audit

def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):
            h.update(data)
    return h.hexdigest()

def catalogue(run):
    d=run/'episode/sim'
    root=run.parent
    base=read(d/'base_readback.json')
    cal=root.parent/'align.4otWrxVl/work/aligned_stations.json'
    h=digest(cal)
    check(h=='f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878','station source')
    align=read(cal)
    path=Path(align['source_shelf'])/'manifest.json'
    check(digest(path)==align['shelf_sha256'],'shelf source')
    m=read(path)
    db=read(root/'inventory.json')
    check(len(db)==108 and len({v['sku'] for v in db.values()})==36,'SKU count')
    check(len(base['loaded'])==108 and {r['name'] for r in base['loaded']}=={v['actor'] for v in db.values()},'instances')
    check(base['mode']=='recovery','collision geometry')
    stations={(s['level'],s['column']):s['profile'] for s in align['poses']}
    check(len(stations)==36 and not align['rejected'],'alignment')
    seen=set()
    for r in m['placement_records']:
        l,c,i=r['level'],r['column'],r['row']
        key=f'{l}-{c}-{i}'
        check(key not in seen,'duplicate')
        seen.add(key)
        v=db[key]
        check((v['sku'],v['actor'])==(r['sku'],r['actor']),'bad SKU')
        low,high=map(np.array,[r['collision_min_m'],r['collision_max_m']])
        target=(low+high)/2+[0,.003*(i-1),-m['simulation_spawn_lift_m']]
        check(np.allclose(target,v['nominal_center_shelf_m'],atol=1e-8,rtol=0),'position')
        check(np.allclose(high-low,v['size_m'],atol=1e-8,rtol=0),'dimensions')
        for k in ['base_world_xyz','base_world_quaternion_wxyz','lift_m','arm_rad','measured_jaw_m']:
            check(v['station'][k]==stations[l,c][k],'calibration')
    check(seen==set(db),'slot coverage')
    return dict(shelf_sha256=align['shelf_sha256'],stations_sha256=h,slots=len(seen),columns=len(stations),
                lateral_clearance_m=m['uniform_lateral_clearance_m'],row_offsets_mm=[0,3,6])

def report(run):
    out={'scene':catalogue(run),'routing':audit(run)}
    d=run/'episode'
    result=read(d/'sim/full_shelf_visual_readback.json')
    check(result['loaded_product_actors']==108 and len(result['trials'])==1 and not result['trials'][0].get('error'),'trial')
    check(result['aligned_stations_sha256']==out['scene']['stations_sha256'],'station receipt')
    m=Path(result['published_shelf'])/'manifest.json'
    check(digest(m)==out['scene']['shelf_sha256'] and read(m)['source_sha256']==result['source_sha256'],'shelf lineage')
    out.update(verify(run))
    ids=read(d/'demo_frame_ids.json')
    check(ids[0]==0 and ids[-1]==out['frames']-1 and all(b>a for a,b in zip(ids,ids[1:])),'demo frames')
    demo=d/'order_demo.mp4'
    vc=cv2.VideoCapture(str(demo))
    check(vc.isOpened() and vc.get(5)==20 and vc.get(3)==1920 and vc.get(4)==960,'demo format')
    frames=0
    while vc.grab():frames+=1
    vc.release()
    check(frames==len(ids),'demo length')
    out['demo']=dict(frames=frames,seconds=frames/20,sha256=digest(demo))
    ledger=map(json.loads,(d/'frames.jsonl').read_text().splitlines())
    out['timeline']=[]
    for (i,s),g in groupby(ledger,lambda v:tuple(v[1:3])):
        k=next(g)[0]
        j=bisect_left(ids,k)
        check(ids[j]==k,'phase skipped')
        out['timeline'].append(dict(item=i+1,stage=s,original_s=k/20,demo_s=j/20))
    for i,r in enumerate(out['rows']):
        if i==0:
            hand=read(d/'handoff.json')
            r['righted_tilt_deg']=hand['fit']['tilt_deg']
            continue
        sub=d/('second' if i==1 else 'third')
        w=read(sub/'pick.json')
        vis=w['result']['visual']
        check(vis['close_issued'] and not vis['forbidden_contacts'] and max(w['station_max'])<.00025,'pick')
        r['exit_clearance_mm']=min(x['clearance_m'] for x in w['score']['terminal_steps'])*1000
        tail=read(sub/'placement.json')[-30:]
        pos=np.array([s['pose'] for s in tail])[:,:3,3]
        check(np.max(abs(pos[:,2]-.121))<.008 and np.all((pos[:,:2]>[.21,.14])&(pos[:,:2]<[.41,.35])),'basket')
        r['rest_xyz_m']=pos[-1].tolist()
    return out

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1]).resolve()),indent=2,allow_nan=False))
