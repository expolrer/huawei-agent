"""Separate side camera for reviewing a guarded return, never a policy sensor."""
import cv2
import numpy as np
import sapien
import shutil
from scipy.spatial.transform import Rotation


class SideView:
    def __init__(self, guard, out):
        self.out = out / "side_hd"
        self.out.mkdir()
        self.scene = guard.env.scene
        self.frame = np.linalg.inv(guard.shelf_inverse)
        self.cam = self.scene.sub_scenes[0].add_camera("aisle_review",1920,1080,.455,.308,8.)
        self.pose(1.481432,-.215,1.455)
        self(0)

    def pose(self,x,y,z):
        basis = np.diag([-1.,-1.,1.])
        q = Rotation.from_matrix(self.frame[:3,:3] @ basis).as_quat()[[3,0,1,2]]
        self.cam.set_pose(sapien.Pose(p=self.frame[:3,:3] @ [x,y,z]+self.frame[:3,3],q=q))

    def __call__(self,tick):
        if tick < 2850 and tick % 20:
            return
        self.scene.update_render()
        self.cam.take_picture()
        rgb = np.asarray(self.cam.get_picture("Color"))[:,:,:3]
        if rgb.dtype.kind=="f":
            rgb = (np.clip(rgb,0,1)*255).astype(np.uint8)
        if not cv2.imwrite(str(self.out/f"{tick:05d}.jpg"),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise OSError("failed to save side camera frame")


class RecoveryReview:
    """Side view fixed to the shelf frame; no target tracking or policy inputs."""
    def __init__(self, hold, out, shelf_world, nominal):
        self.out = out / "recovery_hd"
        self.out.mkdir()
        self.start = hold.samples
        self.scene = hold.env.scene
        self.cam = self.scene.sub_scenes[0].add_camera("recovery_review",1920,1080,.69,.265,8.)
        center = np.mean(nominal, axis=0)
        origin = center + np.array([.463,-.081,.017])
        basis = np.diag([-1.,-1.,1.])
        q = Rotation.from_matrix(shelf_world[:3,:3] @ basis).as_quat()[[3,0,1,2]]
        self.cam.set_pose(sapien.Pose(p=shelf_world[:3,:3] @ origin+shelf_world[:3,3],q=q))
        np.savez(self.out/"camera.npz", origin_shelf_m=origin, shelf_world=shelf_world,
                 fps=1./hold.env.control_timestep, start=self.start)
        self.frame(hold.env, self.start)

    def frame(self, env, tick):
        i = tick-self.start
        if i%100 == 0 and shutil.disk_usage(self.out).free < 8*1024**3:
            raise OSError("insufficient space for continuous review")
        self.scene.update_render()
        self.cam.take_picture()
        rgb = np.asarray(self.cam.get_picture("Color"))[:,:,:3]
        if rgb.dtype.kind=="f":
            rgb = (np.clip(rgb,0,1)*255).astype(np.uint8)
        if not cv2.imwrite(str(self.out/f"{i:05d}.jpg"),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94]):
            raise OSError("failed to save recovery frame")
