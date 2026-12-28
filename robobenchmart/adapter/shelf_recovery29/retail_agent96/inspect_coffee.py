"""Conservative static first-slot routing probe, separate from temporal grasp-pose fitting."""
import numpy as np

def route(task,slot,views,shelf_from_world):
    if task['sku']!='BlackCoffeeCan' or slot['row']!=1:
        raise ValueError('only calibrated for front coffee')
    width,_,height=slot['size_m']
    decisions=[]
    metrics={}
    for cam in ('head','wrist'):
        depth=views[cam+'_depth_m']
        y,x=np.where((depth>0)&np.isfinite(depth))
        ray=np.stack((x,y,np.ones_like(x)),axis=1)@np.linalg.inv(views[cam+'_intrinsic_cv']).T
        tf=shelf_from_world@views[cam+'_world_from_camera_cv']
        X,Y,Z=((ray*depth[y,x,None])@tf[:3,:3].T+tf[:3,3]-slot['nominal_center_shelf_m']).T
        z=Z+height/2
        roi=(abs(X)<height*.9)&(Y<width*.48)&(Y>-width*1.2)&(z>height*.26)&(z<height*1.04)
        high=int((roi&(z>height*.70)&(abs(X)<width*.75)).sum())
        low=int((roi&(z<width*1.25)&(abs(X)>width*.5)).sum())
        status='unknown'
        if high>=10 and low<10:
            status='upright'
        elif high==0 and low>=15 and low>=.75*roi.sum():
            status='fallen'
        decisions.append(status)
        metrics[cam]=dict(high=high,low_offset=low,points=int(roi.sum()),decision=status)
    state=decisions[0] if len(set(decisions))==1 else 'unknown'
    return dict(observed=state,skill=task['routes'][state],views=metrics)

if __name__=='__main__':
    import json
    from pathlib import Path
    here=Path(__file__).resolve().parent
    ref=here.parent/'verticalRelease96.2MrZfROA/recovery/full_shelf_visual_readback.json'
    tf=np.array(json.loads(ref.read_bytes())['trials'][0]['shelf_from_world'])
    job=json.loads((here/'order04/tasks.json').read_bytes())[0]
    db=json.loads((here/'inventory.json').read_bytes())
    for frame in ['upright','disturbed_100']:
        with np.load(next((here/'run02').rglob(frame+'.npz'))) as data:
            print(frame,route(job,db[job['slot']],data,tf))
