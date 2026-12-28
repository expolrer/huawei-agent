import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import sapien
import shelf_grasp_geometry as geometry
import shelf_contact_expert as expert


class GraspTests(unittest.TestCase):
    def base(self):
        def pose(approach,closing,center):
            rotation=np.stack([np.cross(closing,approach),closing,approach],axis=1)
            transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=center
            return sapien.Pose(transform)
        return SimpleNamespace(directions_to_shelf=[np.array([0.,1.,0.])],
                               agent=SimpleNamespace(build_grasp_pose=pose))

    def test_center_contact_and_front_approach(self):
        transform=np.eye(4);transform[:3,3]=[1,2,3]
        obb=SimpleNamespace(primitive=SimpleNamespace(transform=transform,extents=np.array([.06,.04,.18])))
        with patch.object(geometry,"get_actor_obb",return_value=obb):
            center,front,poses=geometry.generate_grasps(self.base(),None)
        self.assertEqual(len(poses),15)
        np.testing.assert_allclose(poses[0].p,center,atol=1e-6)
        np.testing.assert_allclose(poses[0].to_transformation_matrix()[:3,2],front,atol=1e-6)
        for pose in poses:
            rotation=pose.to_transformation_matrix()[:3,:3]
            np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-6)
            self.assertAlmostEqual(np.linalg.det(rotation),1.,places=5)

    def test_rejects_object_wider_than_jaw(self):
        obb=SimpleNamespace(primitive=SimpleNamespace(transform=np.eye(4),extents=np.array([.13,.05,.2])))
        with patch.object(geometry,"get_actor_obb",return_value=obb):
            _,_,poses=geometry.generate_grasps(self.base(),None)
        self.assertEqual(poses,[])

    def test_empty_close_never_continues_to_release(self):
        calls=[]
        base=SimpleNamespace(agent=SimpleNamespace(is_grasping=lambda actor:np.array([False])))
        matrix=SimpleNamespace(set_default_entry=lambda *a:None)
        world=SimpleNamespace(get_allowed_collision_matrix=lambda:matrix)
        planner=SimpleNamespace(planner=SimpleNamespace(planning_world=world,update_from_simulation=lambda:None),
            check_IK=lambda pose:True,static_manipulation=lambda *a,**k:0,
            close_gripper=lambda **k:calls.append("close"),open_gripper=lambda **k:calls.append("open"))
        with patch.object(expert,"generate_grasps",return_value=(None,None,[object()])), \
             patch.object(expert.collect,"get_fcl_object_name",return_value="target"), \
             patch.object(expert.collect,"grasp_snapshot"):
            status=expert.execute(base,planner,None,10)
        self.assertEqual(status,"contact_not_established")
        self.assertEqual(calls,["close"])

    def test_unreachable_optional_waypoint_still_checks_basket_goals(self):
        from unittest.mock import Mock
        base=self.base()
        base.agent.is_grasping=lambda actor:np.array([True])
        base.calc_target_pose=lambda:SimpleNamespace(sp=SimpleNamespace(p=np.zeros(3)))
        matrix=SimpleNamespace(set_default_entry=lambda *a:None)
        planner=SimpleNamespace(planner=SimpleNamespace(
            planning_world=SimpleNamespace(get_allowed_collision_matrix=lambda:matrix),
            update_from_simulation=lambda:None),
            check_IK=Mock(side_effect=[True]+[False]*8),
            static_manipulation=Mock(side_effect=[0,0,-1]),close_gripper=lambda **k:None)
        obb=SimpleNamespace(primitive=SimpleNamespace(transform=np.eye(4)))
        with patch.object(expert,"generate_grasps",return_value=(None,np.array([0.,1.,0.]),[sapien.Pose()])), \
             patch.object(expert.collect,"get_fcl_object_name",return_value="target"), \
             patch.object(expert.collect,"get_tcp_pose",return_value=sapien.Pose(p=[1.,1.,1.])), \
             patch.object(expert.collect,"get_base_pose",return_value=sapien.Pose()), \
             patch.object(expert.collect,"grasp_snapshot"), \
             patch.object(expert,"get_actor_obb",return_value=obb):
            result=expert.execute(base,planner,None,10,transfer_waypoint=True)
        self.assertEqual(result,"basket_unreachable")
        self.assertEqual(planner.check_IK.call_count,9)


if __name__=="__main__":unittest.main()
