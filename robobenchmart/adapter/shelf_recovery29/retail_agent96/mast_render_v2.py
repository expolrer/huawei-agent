"""Replay actual per-step transforms on render-only geometry, leaving physics untouched."""
import cv2,json,sys,sapien,subprocess,itertools,imageio_ffmpeg
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from order_movie import aim
from pose_tracks_v2 import bodies
from mast_complete import pose,TelescopicMast,overlaps
from mast_panel import panel

def smooth(x,sigma):
    return gaussian_filter1d(x,sigma,axis=0,mode='nearest')

def timeline(rows):
    for (index,stage),g in itertools.groupby(rows,lambda r:tuple(r[1:3])):
        block=list(g)
        for i,r in enumerate(block):
            speed={'base':3,'back_out':5,'aisle':6,'lift':3,'inspect':7,'standby':4,'home':5,'lower':3,'carry':4,'recover':5}.get(stage,1)
            if stage=='recover' and 385<=i<=605:speed=1
            if stage=='lower' and len(block)-i<=20:speed=1
            if stage=='settle' and i>40:speed=3
            if stage=='home' and len(block)-i<=35:speed=1
            yield speed

def tracks(p,keys,rows,db):
    b=keys.index('robot/base_link')
    metrics={}
    targets=[db[k]['actor'] for k in ('3-7-1','3-7-2','4-8-1')]
    for j,k in enumerate(keys):
        if k.startswith('robot/'):continue
        if k not in targets:
            center=p[len(p)//2,j]
            motion=np.linalg.norm(p[:,j,:3,3]-center[:3,3],axis=1).max()
            if motion<.008:
                p[:,j]=center.copy()
                metrics[k]=float(motion)
            continue
        idx=targets.index(k)
        start=next(r[0] for r in rows if r[1]==idx and r[2] in ('recover','pick'))
        if np.max(np.linalg.norm(p[:start,j,:3,3]-p[start,j,:3,3],axis=1))<.008:
            p[:start,j]=p[start,j]
        # Average only the small rocking motion relative to the moving basket after release.
        rest=next(r[0] for r in rows if r[1]==idx and r[2]=='settle')
        window=np.linalg.solve(p[rest:,b],p[rest:,j])
        filtered=smooth(window,7)
        u,_,vh=np.linalg.svd(filtered[:,:3,:3])
        filtered[:,:3,:3]=u@vh
        delta=np.linalg.norm(filtered[:,:3,3]-window[:,:3,3],axis=1)
        rot=Rotation.from_matrix(filtered[:,:3,:3]).inv()*Rotation.from_matrix(window[:,:3,:3])
        keep=(delta>.005)|(rot.magnitude()>.15)
        filtered[keep]=window[keep]
        p[rest:,j]=p[rest:,b]@filtered
        metrics[k]=dict(rest=rest,raw_kept=int(keep.sum()),max_mm=float(np.max(delta[~keep])*1000))
    return metrics

def render(env,world,products,folder,db,mode):
    d=Path(__file__).resolve().parent/'lift_tracks02'
    keys=json.loads((d/'entities.json').read_bytes())
    rows=[json.loads(r) for r in (d/'frames.jsonl').read_text().splitlines()]
    p=np.fromfile(d/'poses.f32',dtype='f4').reshape(len(rows),len(keys),4,4)
    assert (d/'completed.json').is_file()
    metrics=tracks(p,keys,rows,db)
    scene=env.unwrapped.scene.sub_scenes[0]
    live=bodies(env.unwrapped,products)
    assert set(keys)==set(live)
    views={}
    for j,k in enumerate(keys):
        obj=live[k]
        rb=obj.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is None:continue
        if k=='robot/bellows_link2':
            rb.disable()
            continue
        clone=rb.clone()
        rb.disable()
        ent=sapien.Entity()
        ent.name='review/'+k
        ent.add_component(clone)
        scene.add_entity(ent)
        views[j]=ent
    fixed=keys.index('robot/torso_fixed_link')
    lift=keys.index('robot/torso_lift_link')
    mast=TelescopicMast(scene)
    poses=p[:,:,:3,3].astype('f8')
    quats=Rotation.from_matrix(p[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(rows),-1,4)
    signs=np.where((quats[1:]*quats[:-1]).sum(axis=-1)<0,-1,1)
    quats[1:]*=np.cumprod(signs,axis=0)[:,:,None]
    quats=np.roll(quats,1,axis=2)
    main=scene.add_camera('side_review',1920,1440,.965,.07,10.)
    detail=scene.add_camera('detail_review',960,720,.71,.05,6.)
    aim(main,world,[-2.22,-1.53,1.37],[.165,-.89,1.015])
    anchors=[]
    for k,i,s,base,palm in rows:
        target=np.array([.19,-.22,1.02]) if i<2 else np.array([.318,-.22,1.50])
        if s in ('lower','open','settle','home'):
            target=np.add(base,[-.245,.31,.25])
        elif s=='carry':target=np.asarray(palm)
        anchors.append(target)
    anchors=smooth(np.array(anchors),4)
    offsets=smooth(np.array([[-.40,-.24,.50] if r[2] in ('lower','open','settle','home') else [-.43,-.40,.18] for r in rows]),5)
    speeds=np.array(list(timeline(rows)))
    print('visuals',len(views),'frames',len(rows),'max travel',np.max(p[:,lift,2,3]-p[:,fixed,2,3]),flush=True)
    def frame(t):
        k=int(t)
        z=min(len(rows)-1,k+1)
        f=t-k
        loc=poses[k]*(1-f)+poses[z]*f
        q=quats[k]*(1-f)+quats[z]*f
        q/=np.linalg.norm(q,axis=1)[:,None]
        for j,ent in views.items():ent.set_pose(sapien.Pose(p=loc[j],q=q[j]))
        h=mast.update(p[k,fixed],p[k,lift])
        target=anchors[k]*(1-f)+anchors[z]*f
        _,idx,stage,_,_=rows[k]
        eye=target+offsets[k]*(1-f)+offsets[z]*f
        aim(detail,world,eye,target)
        scene.update_render()
        def view(cam,w,h):
            cam.take_picture()
            pix=cam.get_picture('Color')[:,:,:3]
            rgb=cv2.resize(pix,(w,h),interpolation=cv2.INTER_AREA)
            if rgb.dtype.kind=='f':rgb=(np.clip(rgb,0,1)*255).astype(np.uint8)
            return rgb[:,:,::-1]
        canvas=np.empty((960,1920,3),np.uint8)
        canvas[:,:1280]=view(main,1280,960)
        canvas[480:,1280:]=view(detail,640,480)
        canvas[:480,1280:]=panel(idx,stage)
        if mode=='demo':
            for c,w in [((0,0,0),5),((255,255,255),2)]:
                cv2.putText(canvas,str(speeds[k])+'x',(25,55),cv2.FONT_HERSHEY_DUPLEX,1.2,c,w,cv2.LINE_AA)
        return canvas
    fps=40 if mode=='demo' else 20
    t=0.
    times=[]
    while t<len(rows)-1:
        times.append(t)
        t+=speeds[int(t)]/2 if mode=='demo' else 1
    times.append(float(len(rows)-1))
    for j in [10,980,3375,7364,7650,8300,8970,len(rows)-1]:
        cv2.imwrite(str(folder/f'check_{j}.jpg'),frame(j),[cv2.IMWRITE_JPEG_QUALITY,96])
    (folder/'stats.json').write_text(json.dumps(dict(metrics=metrics,views=len(views),overlaps=overlaps(.90).tolist(),fps=fps,frames=len(times))))
    if mode=='test':return
    (folder/'source_positions.json').write_text(json.dumps(times))
    enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1920x960','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'mast.mp4')],stdin=subprocess.PIPE)
    try:
        for i,t in enumerate(times):
            enc.stdin.write(frame(t).tobytes())
            if i%500==0:print(i,len(times),t,flush=True)
    finally:
        enc.stdin.close()
        code=enc.wait()
    if code:raise RuntimeError(code)
    print('rendered',len(times),flush=True)
