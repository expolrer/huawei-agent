"""Two-frame depth-only direction witness. Never authorizes robot motion."""
import numpy as np
from full_shelf_visual_probe import fixed_view_pairs
from recovery import foreground

def early_direction(before, frames, nominal):
    box=np.asarray(nominal,float)
    center=box.mean(axis=0)
    search=box.copy()
    search[:,0]+=[-.085,.085]
    search[0,2]=center[2]
    offsets=[]
    counts=[]
    if len(frames)!=2:
        raise ValueError("two consecutive views required")
    for after in frames:
        ref,current,_=fixed_view_pairs(before,after)
        clouds=[foreground(z,ref[name][0],k,pose,search)
                for name,(z,_,k,pose) in current.items()]
        count=sum(map(len,clouds))
        counts.append(count)
        offsets.append(float(np.median(np.concatenate(clouds)[:,0])-center[0]) if count>=10 else None)
    x,y=offsets
    sign=None
    if x is not None and y is not None and abs(x)>=.010 and x*y>0 and abs(y)>=abs(x)+.002:
        sign=int(np.sign(y))
    return dict(direction=sign,offset_m=offsets,points=counts,motion_authorized=False)

if __name__=="__main__":
    import sys
    from short_bottle_upright_audit import read_views
    from pathlib import Path
    import json
    job=Path(sys.argv[1])
    for root in [job.parent/Path('shapeFallSurvey29.I5ymGFX3/vision'),job.parent/Path('shapeMirror29.PnkxnIbr/vision')]+[job/Path(f'fixture_{i}/vision') for i in range(5)]:
     labels=[]
     for t in json.loads((root/'full_shelf_visual_readback.json').read_bytes())['trials']:
      d=root/(t['case']+'_tip')
      inv=np.asarray(t['shelf_from_world'])
      before=read_views(d/'upright.npz',inv,match_sensor=True)
      frames=[read_views(d/f'early_{i:03}.npz',inv,match_sensor=True) for i in (1,2)]
      r=early_direction(before,frames,t['nominal_box_shelf_m'])
      for invalid in ([before,before],[frames[0],frames[0]],frames[::-1]):
          assert early_direction(before,invalid,t['nominal_box_shelf_m'])['direction'] is None
      expected=np.sign(t['imposed_disturbance'][0]['impulse_shelf_ns'][0])
      labels.append('missing' if r['direction'] is None else 'match' if r['direction']==expected else 'wrong')
      if labels[-1]!='match':print(t['case'],r)
     from collections import Counter
     print(root,Counter(labels))
