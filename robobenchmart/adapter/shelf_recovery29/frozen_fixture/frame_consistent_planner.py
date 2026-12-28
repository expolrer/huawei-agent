"""Keep all MPlib collision geometry in the fixed robot-torso planning frame."""
import numpy as np
import json
import mplib
import sapien
from mplib.collision_detection.fcl import FCLObject
from mplib.sapien_utils.conversion import convert_object_name
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver


class FrameConsistentPlanner(FetchMotionPlanningSapienSolver):
    def __init__(self,*args,**kwargs):
        self._frame_ready=False
        super().__init__(*args,**kwargs)
        if len(self.planner.planning_world.get_planned_articulations())!=1:
            raise ValueError('Expected one planned robot; other scene articulations remain obstacles')
        self._frame_ready=True
        self.planner.update_from_simulation=self.sync_world
        self.sync_world()

    def sync_world(self):
        pose=self.base_env.agent.torso_lift_link.pose.sp
        self.world_from_plan=mplib.Pose(p=pose.p,q=pose.q)
        world=self.planner.planning_world
        # Native attached-link FK is base-relative, so do not mix it with world obstacles.
        world.update_from_simulation(update_attached_object=False)
        self.planner.set_base_pose(mplib.Pose())
        for physical in self._sim_scene.get_all_articulations():
            name=convert_object_name(physical)
            if name==self.planner.robot.get_name():continue
            model=world.get_articulation(name)
            model.set_base_pose(self.world_from_plan.inv()*model.get_base_pose())
        for name in list(world.get_object_names()):
            if world.is_object_attached(name):continue
            obj=world.get_object(name)
            local=self.world_from_plan.inv()*obj.pose
            world.add_object(FCLObject(name,local,obj.shapes,obj.shape_poses))
        for name in list(world.get_object_names()):
            body=world.get_attached_object(name)
            if body:body.update_pose()
        if hasattr(self,'tracked_actor') and world.is_object_attached(self.tracked_object_name):
            body=world.get_attached_object(self.tracked_object_name)
            physical=self.tracked_actor.pose.sp
            actual=mplib.Pose(p=physical.p,q=physical.q)
            predicted=self.attached_world_pose(self.tracked_object_name)
            position_error=float(np.linalg.norm(predicted.p-actual.p))
            local=self.world_from_plan.inv()*actual
            body.set_pose(body.get_attached_link_global_pose().inv()*local)
            body.update_pose()
            corrected=self.attached_world_pose(self.tracked_object_name)
            correction_error=float(np.linalg.norm(corrected.p-actual.p))
            if correction_error>.001:raise ValueError('Live held collision proxy frame mismatch')
            self.last_attachment_refresh=dict(previous_position_error_m=position_error,
                corrected_position_error_m=correction_error)
            if position_error>.001:
                print('ATTACHMENT_REFRESH '+json.dumps(self.last_attachment_refresh),flush=True)

    def update_torso_pose(self):
        if not self._frame_ready:
            return super().update_torso_pose()
        self.sync_world()

    def _transform_pose_for_planning(self,target):
        local=self.world_from_plan.inv()*mplib.Pose(p=target.p,q=target.q)
        return sapien.Pose(p=np.asarray(local.p),q=np.asarray(local.q))

    def attached_world_pose(self,name):
        body=self.planner.planning_world.get_attached_object(name)
        return self.world_from_plan*body.get_global_pose()
