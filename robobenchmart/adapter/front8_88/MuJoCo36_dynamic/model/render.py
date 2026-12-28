from sim import *
import cv2
from scipy.ndimage import gaussian_filter1d
W,H=504,266
def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)
def load(i):
    z=np.load('replay/%02d.npz'%i)
    goal=z['goal']
    q=z['qpos']
    t=np.arange(len(q))
    tgt=q[:,15+i*21:18+i*21]
    end=smooth((t-208)/67)
    b=smooth((t-12)/135)
    off=np.array([0,-.10,.12])
    focus=np.tile(goal+off,(len(q),1))
    focus[:,1]-=.085*end
    drop=np.clip(goal[2]-tgt[:,2]-.04,0,1.6)
    drop=gaussian_filter1d(drop,2.6)
    focus[:,2]-=drop*.56
    focus[:,1]-=.11*np.minimum(drop*3,1)
    far=goal+[0,-.51,.16]
    far[2]=.5*goal[2]+.34
    look=far[None,:]*(1-b[:,None])+focus*b[:,None]
    distance=(1-b)*(2.49+.74*goal[2])+b*(.62+.065*end+drop*1.70)
    yaw=(1-b)*137+b*147 if i%12!=11 else (1-b)*43+b*33
    return q,look,distance,yaw,b
def scene():
    m,d=setup()
    rnd=mj.Renderer(m,H,W,max_geom=1800)
    cam=mj.MjvCamera();cam.type=0
    op=mj.MjvOption();op.geomgroup[3]=0
    def paint(data,t,az=None):
        q,look,distance,yaw,b=data
        d.qpos[:]=q[t]
        mj.mj_forward(m,d)
        cam.lookat[:]=look[t];cam.distance=distance[t];cam.azimuth=yaw[t] if az is None else az
        cam.elevation=-16+6*b[t]
        rnd.update_scene(d,camera=cam,scene_option=op)
        rnd.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=False
        # Render the telescopic shroud between fixed and moving mast, without adding new collision material.
        if d.qpos[3]>.40:
            mid=m.body('torso_lift_link').id
            mat=d.xmat[mid].reshape(3,3)
            for x,y,dx,dy,c in [(-.095,0,.045,.126,[.24,.31,.39,1]),(-.045,0,.008,.094,[.53,.62,.69,1])]:
                height=d.qpos[3]-.37
                p=d.xpos[mid]+mat@np.array([x,y,-height/2-.01])
                mj.mjv_initGeom(rnd.scene.geoms[rnd.scene.ngeom],mj.mjtGeom.mjGEOM_BOX,np.array([dx,dy,height/2+.02]),p,mat.ravel(),np.array(c,dtype=np.float32))
                rnd.scene.ngeom+=1
        return rnd.render()[:,:,::-1].copy()
    return rnd,paint
def worker(k):
    import subprocess
    rnd,paint=scene()
    for i in range(k,36,6):
        t=time.time()
        data=load(i)
        proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','20','-i','-','-c:v','libx264','-threads','1','-preset','veryfast','-crf','12','-pix_fmt','yuv420p','-movflags','+faststart','clips/%02d.mp4'%i],stdin=subprocess.PIPE)
        for j in range(318):
            proc.stdin.write(paint(data,j).tobytes())
        proc.stdin.close()
        assert proc.wait()==0
        print(i,round(time.time()-t,2),flush=True)
    rnd.close()
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    Path('clips').mkdir()
    with ProcessPoolExecutor(6) as e:list(e.map(worker,range(6)))
