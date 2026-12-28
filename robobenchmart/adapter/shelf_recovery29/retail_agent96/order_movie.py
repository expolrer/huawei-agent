"""Record real simulation frames only. Both review cameras are outside the observation pipeline."""
import cv2,json,sapien,shutil
import numpy as np
from scipy.spatial.transform import Rotation

def aim(camera,frame,eye,focus):
    forward=np.subtract(focus,eye)
    forward/=np.linalg.norm(forward)
    left=np.cross([0,0,1],forward)
    left/=np.linalg.norm(left)
    R=frame[:3,:3]@np.column_stack((forward,left,np.cross(forward,left)))
    camera.set_pose(sapien.Pose(p=frame[:3,:3]@eye+frame[:3,3],q=np.roll(Rotation.from_matrix(R).as_quat(),1)))

class OrderMovie:
    def __init__(self,env,frame,out):
        self.env=env.unwrapped
        self.out=out
        self.frame=frame
        self.inv=np.linalg.inv(frame)
        scene=self.env.scene.sub_scenes[0]
        self.main=scene.add_camera('order_aisle',1280,960,.94,.09,9.)
        self.detail=scene.add_camera('order_detail',640,480,.68,.06,5.)
        self.palm=next(l for l in self.env.agent.robot.get_links() if l.name=='gripper_link')
        self.basket=next(l for l in self.env.agent.robot.get_links() if l.name=='basket')
        aim(self.main,frame,[-1.98,-1.39,1.29],[.17,-.89,.88])
        self.video=cv2.VideoWriter(str(out/'scene.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),float(self.env.control_freq),(1920,960))
        if not self.video.isOpened():raise OSError('video writer')
        self.count=0
        self.ledger=(out/'frames.jsonl').open('x')
        self.stage='arrival'
        self.index=0
        self.previous=self.env.step
        def step(*args,**kwargs):
            result=self.previous(*args,**kwargs)
            self.capture()
            return result
        self.env.step=step
    def capture(self):
        if self.count%200==0 and shutil.disk_usage(self.out).free<8*1024**3:raise OSError('video reserve')
        palm=(self.inv@self.palm.pose.sp.to_transformation_matrix())[:3,3]
        base=(self.inv@self.env.agent.base_link.pose.sp.to_transformation_matrix())[:3,3]
        target=np.array([.21,-.22,1.022]) if self.index<2 else np.array([.317,-.22,1.45])
        if self.stage in ('carry','lower','open','settle','home'):
            target=palm if self.stage=='carry' else base+[-.24,.31,.21]
            eye=target+[-.48,-.21,.40]
        else:
            eye=target+[-.39,-.38,.14]
        aim(self.detail,self.frame,eye,target)
        self.env.scene.update_render()
        def read(camera):
            camera.take_picture()
            p=np.asarray(camera.get_picture('Color'))[:,:,:3]
            if p.dtype.kind=='f':p=(np.clip(p,0,1)*255).astype(np.uint8)
            return p[:,:,::-1].copy()
        main,detail=read(self.main),read(self.detail)
        canvas=np.zeros((960,1920,3),np.uint8)
        canvas[:,:1280]=main
        canvas[480:,1280:]=detail
        if self.count in (0,130,310,610,1200,1900,2500):
            cv2.imwrite(str(self.out/f'frame_{self.count}.jpg'),cv2.resize(canvas,(960,480)))
        self.video.write(canvas)
        self.ledger.write(json.dumps([self.count,self.index,self.stage,base.tolist(),palm.tolist()])+'\n')
        self.count+=1
    def close(self):
        self.env.step=self.previous
        self.video.release()
        self.ledger.close()
