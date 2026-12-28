from sim import *
import cv2
m,d=setup()
from OpenGL import GL
rnd=mj.Renderer(m,256,448)
print(GL.glGetString(GL.GL_RENDERER))
i=0
r=np.load('pilot/00.npz')
cam=mj.MjvCamera();cam.type=0;cam.lookat[:]=r['goal']+[0,-.18,.12];cam.distance=.77;cam.azimuth=130;cam.elevation=-17
opt=mj.MjvOption();opt.geomgroup[3]=0
t=time.time()
for j in range(20):
 d.qpos[:]=r['qpos'][j+181];mj.mj_forward(m,d)
 rnd.update_scene(d,camera=cam,scene_option=opt)
 rnd.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=False
 img=rnd.render()
cv2.imwrite('sample.jpg',img[:,:,::-1])
print(time.time()-t)
rnd.close()
