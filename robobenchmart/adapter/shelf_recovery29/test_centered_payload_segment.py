import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_supported_transfer import (aisle_waypoints, centered_payload_segment, front_clearance,
                                           monotone_retreat, pregrasp_positions, rolled_pad_stances)
from recovery import Rejected


class CenteredPayloadSegmentTest(unittest.TestCase):
    def test_axial_partition_preserves_all_knots_and_centers(self):
        from full_shelf_supported_transfer import partition_axial_turn
        poses=[np.eye(4) for _ in range(75)]
        for i,p in enumerate(poses):
            p[0,3]=i*.001
        trail=list(np.arange(75*7).reshape(75,7))
        corridor=dict(payload_centers_shelf_m=[[0.,0.,.15]])
        legs=partition_axial_turn(trail,poses,.30,corridor)
        self.assertEqual(list(map(len,legs)),[25,25,25])
        np.testing.assert_array_equal(np.vstack(legs),trail)
        np.testing.assert_allclose(corridor["payload_centers_shelf_m"][1:],[[.024,0,.15],[.049,0,.15]])
        with self.assertRaises(Rejected):
            partition_axial_turn(trail,poses[:-1],.30,corridor)

    def test_axial_turn_restarts_at_exit_after_collision(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from full_shelf_supported_transfer import screen_axial_turn
        pose=np.eye(4)
        pose[1,3]=-.2
        fk=NS(compute_forward_kinematics=lambda q:None,
              get_link_pose=lambda i:NS(to_transformation_matrix=lambda:pose))
        checker=NS(indices=np.arange(7),world=object(),
                   pp=NS(pinocchio_model=fk,move_group_link_id=0,joint_limits=[[-2,2]]*7),
                   scene=NS(plan_from_slot=np.eye(4),contacts=lambda p:[]))
        cursor=np.zeros(7)
        history=[]
        def solve(palm,goal,q,*args,**kw):
            return q+.0001,{}
        with patch("screen_supported_roll_arm96.bounded_local_ik",side_effect=solve), \
             patch("full_shelf_supported_transfer.verify_sweep",side_effect=[Rejected("contact"),1]) as sweep, \
             patch("full_shelf_supported_transfer.require_arm_frames") as gate:
            _,trail,_,angle=screen_axial_turn(checker,cursor,pose,pose,np.eye(4),(-.1,.31,.035),history)
        np.testing.assert_array_equal(cursor,np.zeros(7))
        np.testing.assert_allclose(trail[0],np.full(7,.0001))
        self.assertEqual((angle,history[0]["reason"],sweep.call_count,gate.call_count),(-25.,"contact",2,2))

    def test_axial_turn_preserves_center_and_return_heading(self):
        from full_shelf_supported_transfer import axial_turn_samples,yaw_upright,fixed_center_return
        end=np.eye(4)
        end[1,3]=-.2
        center=end[:3,3]+.155*end[:3,2]
        start=end.copy()
        start[:3,:3]=Rotation.from_euler("y",-65,degrees=True).as_matrix()
        start[:3,3]=center-.155*start[:3,2]
        for spin in (-60.,25.,45.):
            poses=list(axial_turn_samples(start,end,.31,.035,-.1,spin))
            for p in poses:
                np.testing.assert_allclose(p[:3,3]+.155*p[:3,2],center,atol=1e-9)
            aligned=yaw_upright(end,spin)
            np.testing.assert_allclose(poses[-1],aligned,atol=1e-9)
            path=list(fixed_center_return(poses[-1],aligned,aligned,18-spin))
            np.testing.assert_allclose(path[-1][1],yaw_upright(end,18.),atol=1e-9)
        for front,angle in ((-.19,25.),(-.1,65.)):
            with self.assertRaises(Rejected):
                list(axial_turn_samples(start,end,.31,.035,front,angle))

    def test_base_must_be_only_contact_on_deck_plane(self):
        from full_shelf_supported_transfer import base_first
        pt=dict(shelf_m=[0.,0.,.98],normal=[0.,0.,1.])
        pair=dict(links=["bottle","mixed_shelf"],points=[pt])
        probe=dict(status="first_contact",pairs=[pair])
        self.assertTrue(base_first(probe,"bottle",.98))
        self.assertFalse(base_first(probe,"bottle",.97))
        probe["pairs"].append(dict(pair,links=["gripper_link","mixed_shelf"]))
        self.assertFalse(base_first(probe,"bottle",.98))
        probe["pairs"]=[dict(pair,links=["bottle","neighbor"])]
        self.assertFalse(base_first(probe,"bottle",.98))

    def test_descent_records_first_pair_without_stepping_through_it(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        import sys
        from full_shelf_supported_transfer import probe_first_touch
        robot=Mock()
        checker=SimpleNamespace(pp=robot,scene=SimpleNamespace(plan_from_slot=np.eye(4)),
                                indices=np.arange(7),world=Mock())
        robot.pinocchio_model.get_link_pose.return_value.to_transformation_matrix.return_value=np.eye(4)
        hit=Mock(link_name1="gripper_link",link_name2="shelf")
        hit.res.get_contacts.return_value=[]
        checker.world.check_collision.side_effect=[[],[hit]]
        with patch.dict(sys.modules,{"mplib.collision_detection.fcl":Mock()}), \
                patch("full_shelf_supported_transfer.require_arm_frames"), \
                patch("screen_supported_roll_arm96.bounded_local_ik",return_value=(np.zeros(9),{})):
            result=probe_first_touch(checker,np.zeros(9),np.eye(4),np.eye(4))
        self.assertEqual(result["status"],"first_contact")
        self.assertEqual(result["pairs"][0]["links"],["gripper_link","shelf"])
        self.assertEqual(len(result["steps"]),2)
        self.assertEqual(result["arm_commands"],0)

    def test_lane_bridge_aligns_outside_and_preserves_target(self):
        from full_shelf_supported_transfer import lane_return
        start,inside,goal=np.eye(4),np.eye(4),np.eye(4)
        start[:3,3]=[.08,-.13,.028]
        inside[2,3]=.028
        goal[2,3]=.004
        for lean in (0.,4.5,-4.5):
            path=list(lane_return(start,inside,goal,24.,lean))
            for phase,p in path:
                if phase=="yaw":
                    self.assertAlmostEqual(p[1,3],-.13)
                else:
                    self.assertAlmostEqual(p[0,3],0.)
            np.testing.assert_allclose(path[-1][1][:3,3],goal[:3,3])
            self.assertAlmostEqual(path[-1][1][2,2],np.cos(np.deg2rad(lean)))
        with self.assertRaises(Rejected):
            list(lane_return(start,inside,goal,24.,6.))

    def test_long_bottle_split_keeps_original_line(self):
        from full_shelf_supported_transfer import long_aisle_path
        start=np.eye(4)
        start[:3,:3]=Rotation.from_euler("y",-90,degrees=True).as_matrix()
        end=np.eye(4)
        end[:3,3]=[-.12,-.20,.02]
        inputs=(start,end,-.1,.31,.035,lambda p:True)
        direct,goal,n=long_aisle_path(*inputs,tall_screen=True)
        split,final,m=long_aisle_path(*inputs,tall_screen=True,split_exit=True)
        np.testing.assert_allclose(split[:-2]+split[-1:],direct)
        np.testing.assert_allclose(split[-2],.5*(direct[-2]+direct[-1]))
        np.testing.assert_allclose(goal,final)
        self.assertGreater(m,n)
        raised,upper,_=long_aisle_path(*inputs,tall_screen=True,split_exit=True,raised_turn=True)
        np.testing.assert_allclose(raised[:-1],split)
        np.testing.assert_allclose(raised[-1][:3,3]-split[-1][:3,3],[0,0,.015])
        np.testing.assert_allclose(upper[:3,3]-final[:3,3],[0,0,.015])
        with self.assertRaises(Rejected):
            long_aisle_path(*inputs[:-1],lambda p:p[1,3]>-.19 or p[2,3]<.032,
                            tall_screen=True,split_exit=True,raised_turn=True)

    def test_long_bottle_exits_inclined_before_righting(self):
        from full_shelf_supported_transfer import long_aisle_path
        for sign in (-1,1):
            start=np.eye(4)
            start[:3,:3]=Rotation.from_euler("y",sign*90,degrees=True).as_matrix()
            end=np.eye(4)
            end[:3,3]=[sign*.09,-.15,.02]
            def clear(p):
                return p[1,3]>-.05 or abs(p[0,3]+.18*p[0,2])<.14
            path,final,n=long_aisle_path(start,end,-.10,.18,.03,clear)
            self.assertGreater(n,len(path))
            self.assertGreater(path[-1][2,2],.6)
            self.assertLess(path[-1][2,2],1.)
            self.assertGreater(front_clearance(path[-1],-.1,.18,.03),.001)
            np.testing.assert_allclose(path[-1][:3,3]+.09*path[-1][:3,2],final[:3,3]+.09*final[:3,2])
            for a,b in zip([start]+path,path+[final]):
                self.assertTrue(all(clear(p) for p in centered_payload_segment(a,b,.18,.03)))
            with self.assertRaises(Rejected):
                long_aisle_path(start,end,-.10,.18,.03,lambda p:False)

    def test_return_yaw_is_mirrored_with_neutral_option(self):
        from full_shelf_supported_transfer import recovery_yaws
        angles=recovery_yaws(-.999)
        self.assertEqual(angles[0],-25.)
        self.assertIn(0.,angles)
        self.assertEqual(angles,tuple(-x for x in recovery_yaws(.8)))
        for value in [0.,np.nan,1.1]:
            with self.assertRaises(Rejected):
                recovery_yaws(value)

    def test_tall_screen_lifts_before_exit_and_rechecks_intermediate_points(self):
        from full_shelf_supported_transfer import long_aisle_path
        for sign in (-1,1):
            start=np.eye(4)
            start[:3,:3]=Rotation.from_euler("y",sign*90,degrees=True).as_matrix()
            end=np.eye(4)
            end[:3,3]=[sign*.09,-.16,.02]
            clear=lambda p: p[1,3]>-.045 or abs(p[0,3]+.275*p[0,2])<.17
            args=(start,end,-.10,.275,.038)
            with self.assertRaises(Rejected):
                long_aisle_path(*args,clear)
            path,final,_=long_aisle_path(*args,clear,tall_screen=True)
            self.assertGreater(path[0][2,3],start[2,3])
            for a,b in zip([start]+path,path+[final]):
                self.assertTrue(all(clear(p) for p in centered_payload_segment(a,b,.275,.038)))
            with self.assertRaises(Rejected):
                long_aisle_path(*args,lambda p:not -.09<p[1,3]<-.06,tall_screen=True)

    def test_tip_geometry_excludes_low_cans_and_nonhorizontal_motion(self):
        from full_shelf_supported_transfer import tip_geometry,tip_clearance_path
        start=np.eye(4)
        start[:3,:3]=Rotation.from_euler("y",90,degrees=True).as_matrix()
        self.assertTrue(tip_geometry(start,start,.145))
        self.assertFalse(tip_geometry(start,np.eye(4),.145))
        self.assertFalse(tip_geometry(np.eye(4),np.eye(4),.145))
        for height in (.11,.18,np.nan):
            self.assertFalse(tip_geometry(start,start,height))
            with self.assertRaises(Rejected):
                tip_clearance_path(start,start,height,.028,lambda p:True)

    def test_tip_clearance_avoids_post_and_restores_pose(self):
        from full_shelf_supported_transfer import tip_clearance_path
        start=np.eye(4)
        start[:3,:3]=Rotation.from_euler("y",90,degrees=True).as_matrix()
        end=start.copy()
        end[1,3]=-.10
        def clear(p):
            return not (-.075<p[1,3]<-.03 and p[0,3]+.145*p[0,2]>.109)
        path,n=tip_clearance_path(start,end,.145,.028,clear)
        self.assertGreater(n,len(path))
        np.testing.assert_allclose(path[-1],end)
        for a,b in zip([start]+path,path):
            self.assertTrue(all(clear(p) for p in centered_payload_segment(a,b,.145,.028)))
        with self.assertRaises(Rejected):
            tip_clearance_path(start,end,.145,.028,lambda p:False)
    def test_side_clearance_even_when_same_column(self):
        start,end=np.eye(4),np.eye(4)
        end[1,3]=-.09
        def clear(pose):
            x,y,_=pose[:3,3]
            return not (-.055<y<-.025 and x>-.018)
        with self.assertRaises(Rejected):
            monotone_retreat(start,end,clear)
        path,_=monotone_retreat(start,end,clear,search_padding_m=((.03,0,0),(0,0,0)),lateral_step_m=.01)
        self.assertTrue(all(-.03<=p[0,3]<=0 and clear(p) for p in path))
        np.testing.assert_allclose(path[-1],end)
        with self.assertRaises(Rejected):
            monotone_retreat(start,end,clear,search_padding_m=((.01,0,0),(0,0,0)),lateral_step_m=.01)

    def test_pad_roll_keeps_approach_axis_and_both_waypoints(self):
        stance = dict(basis=np.eye(3).tolist(), xyz=[.2, .3, .4], grasp_xyz=[.3, .3, .4])
        row = next(rolled_pad_stances([stance], (4.,)))
        np.testing.assert_allclose(np.asarray(row["basis"])[:, 0], [1., 0., 0.])
        np.testing.assert_allclose(row["basis"], Rotation.from_euler("x", 4., degrees=True).as_matrix())
        self.assertEqual(row["grasp_xyz"], stance["grasp_xyz"])
        self.assertEqual(row["xyz"], stance["xyz"])
        with self.assertRaises(ValueError):
            next(rolled_pad_stances([stance], (9.,)))

    def test_retreat_combines_axes_when_either_serial_route_hits_an_obstacle(self):
        start, end = np.eye(4), np.eye(4)
        end[:3, 3] = [.12, -.10, .04]

        def clear(pose):
            x, y, _ = pose[:3, 3]
            return not ((x < .045 and y < -.032) or (x > .08 and y > -.035))

        path, checks = monotone_retreat(start, end, clear)
        self.assertGreater(checks, len(path))
        np.testing.assert_allclose(path[-1], end)
        for a, b in zip([start, *path[:-1]], path):
            self.assertTrue(all(clear(q) for q in centered_payload_segment(a, b, .28, .04)))

    def test_retreat_does_not_skip_a_thin_obstacle_between_clear_nodes(self):
        start, end = np.eye(4), np.eye(4)
        end[0, 3] = .03
        with self.assertRaisesRegex(Rejected, "no collision-free monotone retreat"):
            monotone_retreat(start, end, lambda pose: not .006 < pose[0, 3] < .009)

    def test_bounded_detour_can_overshoot_height_without_changing_endpoint(self):
        start, end = np.eye(4), np.eye(4)
        end[:3, 3] = [.060, 0., .020]
        def clear(pose):
            x, _, z = pose[:3, 3]
            return not (.018 < x < .042 and z < .034)
        with self.assertRaisesRegex(Rejected, "monotone"):
            monotone_retreat(start, end, clear)
        path, _ = monotone_retreat(start, end, clear, search_padding_m=((0., 0., 0.), (0., 0., .040)))
        self.assertGreater(max(q[2, 3] for q in path), .034)
        np.testing.assert_allclose(path[-1], end)

    def test_pregrasp_waypoints_follow_the_rotated_tool_axis(self):
        palm = np.eye(4)
        palm[:3, :3] = Rotation.from_euler("x", 75., degrees=True).as_matrix()
        palm[:3, 3] = [1., -.24, .88]
        points = np.asarray([palm[:3, 3], *pregrasp_positions(palm, .073)])
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)), .005)
        np.testing.assert_allclose(points[-1], palm[:3, 3] - .073 * palm[:3, 2])

    def test_righting_keeps_long_bottle_center_and_aisle_clearance(self):
        height, radius = .28, .04
        center = np.array([.2, -.43, .82])
        start, end = np.eye(4), np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        start[:3, 3] = center - .5 * height * start[:3, 2]
        end[:3, 3] = center - .5 * height * end[:3, 2]
        poses = list(centered_payload_segment(start, end, height, radius))
        np.testing.assert_allclose(poses[-1], end, atol=1e-12)
        for pose in poses:
            np.testing.assert_allclose(pose[:3, 3] + .5 * height * pose[:3, 2], center, atol=1e-12)
            self.assertGreater(front_clearance(pose, -.25, height, radius), .03)

    def test_linear_translation_completes_at_end_without_large_gaps(self):
        start, end = np.eye(4), np.eye(4)
        end[:3, 3] = [0., -.076, .01]
        poses = np.stack([start, *centered_payload_segment(start, end, .28, .04)])
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)), .005)
        np.testing.assert_allclose(poses[-1], end)

    def test_axis_envelope_shortens_withdrawal_but_keeps_rotation_outside_shelf(self):
        height, radius, front = .28, .04, -.25
        start, home = np.eye(4), np.eye(4)
        start[:3, :3] = (Rotation.from_euler("z", 9., degrees=True)
                           * Rotation.from_euler("y", 96., degrees=True)).as_matrix()
        start[:3, 3] = [0., -.21, .62]
        home[:3, 3] = [0., -.21, .58]
        large = dict(aisle_waypoints(start, home, front, height, radius))
        tight = dict(aisle_waypoints(start, home, front, height, radius, axis_depth_extent=True))
        self.assertGreater(tight["withdraw_while_horizontal"][1, 3] - large["withdraw_while_horizontal"][1, 3], .05)
        for pose in centered_payload_segment(tight["raise_in_aisle"], tight["right_in_aisle"], height, radius):
            self.assertGreaterEqual(front_clearance(pose, front, height, radius), .00799)

    def test_lateral_recenter_precedes_withdrawal_and_preserves_lift_height(self):
        start, home = np.eye(4), np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", -90., degrees=True).as_matrix()
        start[:3, 3] = [-1., -.21, .62]
        home[:3, 3] = [-1., -.21, .58]
        path = dict(aisle_waypoints(start, home, -.25, .28, .04,
                                  axis_depth_extent=True, lateral_recenter=True))
        recenter = path["recenter_before_withdraw"]
        np.testing.assert_allclose(recenter[:3, 3] - path["lift"][:3, 3], [.045, 0., 0.])
        self.assertAlmostEqual(path["withdraw_while_horizontal"][0, 3], recenter[0, 3])

    def test_diagonal_withdrawal_keeps_the_same_outside_rotation_pose(self):
        start, home = np.eye(4), np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", -90., degrees=True).as_matrix()
        start[:3, 3] = [-1., -.21, .62]
        home[:3, 3] = [-1., -.21, .58]
        args = (start, home, -.25, .28, .04)
        original = dict(aisle_waypoints(*args, axis_depth_extent=True, lateral_recenter=True))
        diagonal = dict(aisle_waypoints(*args, axis_depth_extent=True, lateral_recenter=True,
                                       raise_during_withdrawal=True))
        self.assertNotIn("raise_in_aisle", diagonal)
        np.testing.assert_allclose(diagonal["withdraw_while_horizontal"], original["raise_in_aisle"])
        np.testing.assert_allclose(diagonal["right_in_aisle"], original["right_in_aisle"])

    def test_post_clearance_uses_the_whole_bottle_not_only_the_palm(self):
        start, home = np.eye(4), np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", -90., degrees=True).as_matrix()
        start[:3, 3] = [-1.03, -.22, .62]
        home[:3, 3] = [-1.03, -.22, .58]
        path = dict(aisle_waypoints(start, home, -.25, .28, .04, axis_depth_extent=True,
                                  lateral_recenter=True, raise_during_withdrawal=True,
                                  left_post_clearance_m=-1.202))
        base_x = path["recenter_before_withdraw"][0, 3]
        self.assertAlmostEqual(base_x - .28, -1.202)
        self.assertGreater(base_x - start[0, 3], .10)

    def test_aisle_offset_skips_current_side_without_moving_return_target(self):
        start, home = np.eye(4), np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        start[:3, 3] = [1.117, -.224, 1.408]
        home[:3, 3] = [1.081, -.224, 1.38]
        def path(offset):
            return dict(aisle_waypoints(start, home, -.248, .145, .029, axis_depth_extent=True,
                                      raise_during_withdrawal=True, aisle_lateral_offset_m=offset))
        a, b = path(0.), path(-.05)
        for stage in ("withdraw_while_horizontal", "right_in_aisle"):
            np.testing.assert_allclose(b[stage][:3, 3] - a[stage][:3, 3], [-.05, 0., 0.])
        for stage in ("lift", "reenter_upright", "return_hover"):
            np.testing.assert_allclose(a[stage], b[stage])
        with self.assertRaises(Rejected):
            path(.061)


if __name__ == "__main__":
    unittest.main()
