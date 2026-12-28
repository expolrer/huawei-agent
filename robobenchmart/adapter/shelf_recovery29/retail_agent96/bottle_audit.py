"""Read-only post-run measurement of settling before and after arm return."""
import numpy as np
from verify_order import read,check
from pathlib import Path
import sys,json

def span_mm(poses,height):
    points=poses[:,:3,3]+height*poses[:,:3,2]
    return float(np.linalg.norm(points[:,None]-points[None,:],axis=-1).max()*1000)

def measure(root):
    d=root/'episode'
    h=read(root.parent/'inventory.json')['4-8-1']['size_m'][2]
    samples=read(d/'third/placement.json')
    settle=[x for x in samples if x['stage']=='settle']
    home=[x for x in samples if x['stage']=='home']
    check(90<=len(settle)<=900,'settling duration')
    result=dict(wait_seconds=len(settle)/20,home_steps=len(home))
    for key,rows in [('first_90',settle[:90]),('before_home',settle),('after_home',home)]:
        if not rows:continue
        tail=rows[-30:]
        check(len(tail)==30,'short observation window')
        poses=np.array([s['pose'] for s in tail])
        result[key]=dict(bottom_mm=span_mm(poses,0),center_mm=span_mm(poses,h/2),top_mm=span_mm(poses,h),
            supported=sum(s['support'] for s in tail),clear=sum(s['free'] and not s['held'] for s in tail),
            tilt_deg=float(np.degrees(np.arccos(np.clip(poses[:,2,2].min(),-1,1)))))
    return result

def proof(root):
    result=measure(root)
    for key in ['before_home','after_home']:
        check(key in result,'no arm return')
        w=result[key]
        check(w['center_mm']<=5 and w['supported']>=25 and w['clear']==30,'bottle stability '+key)
    return result

if __name__=='__main__':
    print(json.dumps(measure(Path(sys.argv[1]).resolve()),indent=2))
