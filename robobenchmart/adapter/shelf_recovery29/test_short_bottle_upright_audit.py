import unittest
from unittest.mock import patch

import numpy as np

from recovery import Rejected
from short_bottle_upright_audit import compare_upright, front_water_refit
from short_bottle_upright_push import first_pad_anchor, planar_return_hypotheses


class UprightComparisonTest(unittest.TestCase):
    def test_lateral_return_checks_whole_segment_against_rear(self):
        from short_bottle_upright_audit import slide_clearance
        start=np.array([.044,.003])
        def screen(x,y):
            return slide_clearance(np.zeros(2),start,np.tile([x,y],(3,1)),.03)
        self.assertEqual(screen(.03,.061)["status"],"no_clear_slide")
        trial=screen(0.,.062)
        self.assertEqual(trial["status"],"slide_requires_arm_sweep")
        self.assertGreater(trial["gap_m"],.004)
        self.assertLess(trial["goal_xy_m"][1],0.)
        self.assertFalse(trial["motion_authorized"])
        with self.assertRaises(Rejected):
            screen(0.,np.nan)

    def test_slide_requires_two_consistent_views_and_same_color(self):
        from short_bottle_upright_audit import sliding_profile
        box=np.array([[-.032,-.032,0.],[.032,.032,.15]])
        lane=box.copy()
        lane[:,0]=[-.09,.09]
        views={key:(None,None,np.eye(3),np.eye(4)) for key in ("head","wrist")}
        red=np.tile(np.array([255,0,0],np.uint8),(40,1))
        def pose(x):
            return dict(origin_m=[x,0.,.004],upright=[0.,0.,1.])
        def check(dx,post):
            with patch("short_bottle_upright_audit.local_pose",side_effect=[pose(0),pose(dx)]*2), \
                    patch("short_bottle_upright_audit.points_and_pixels",side_effect=[(None,x,None) for x in (red,red,post,post)]):
                return sliding_profile(views,views,box,lane,None)
        self.assertFalse(check(.038,red)["motion_authorized"])
        with self.assertRaises(Rejected):
            check(0.,red)
        with self.assertRaises(Rejected):
            check(.038,red[:,::-1].copy())
        del views["wrist"]
        with self.assertRaises(Rejected):
            check(.038,red)

    def test_live_water_order_matches_saved_depth_frames(self):
        from types import SimpleNamespace
        views = {key: (None, None, np.eye(3), np.eye(4)) for key in ("head", "wrist", "right_head")}
        with patch("short_bottle_upright_audit.compare_upright", return_value={"status": "reject"}) as compare:
            with self.assertRaises(Rejected):
                front_water_refit(views, views, None, SimpleNamespace(z=[.231]))
        for supplied in compare.call_args.args[:2]:
            self.assertEqual(list(supplied), ["head", "right_head", "wrist"])

    def test_front_water_requires_all_cameras_and_agreement(self):
        from types import SimpleNamespace
        model = SimpleNamespace(z=[.231])
        views = {key: (None, None, np.eye(3), np.eye(4)) for key in ("head", "right_head", "wrist")}
        moved = np.eye(4)
        moved[0, 3] = .002
        with self.assertRaisesRegex(Rejected, "three fixed"):
            front_water_refit(views, dict(views, wrist=(None, None, np.eye(3), moved)), None, model)
        comparison = dict(status="upright_geometry_consistent",
                          views={"head": {"post": {}}, "right_head": {"post": {}}, "wrist": {}})
        with patch("short_bottle_upright_audit.compare_upright", return_value=comparison):
            with self.assertRaisesRegex(Rejected, "consistent depth fits"):
                front_water_refit(views, views, None, model)

    def test_planar_return_routes_use_the_same_full_xy_correction(self):
        pose = np.eye(4)
        pose[:3, 3] = [.3, -.2, 1.2]
        routes = dict(planar_return_hypotheses(pose, [-.0031, .0013]))
        self.assertEqual(set(routes), {"straight", "lateral_then_depth", "depth_then_lateral"})
        for waypoints in routes.values():
            np.testing.assert_allclose(waypoints[0], pose)
            np.testing.assert_allclose(waypoints[-1, :3, 3], [.2969, -.1987, 1.2])
            self.assertLessEqual(np.linalg.norm(np.diff(waypoints[:, :2, 3], axis=0), axis=1).max(), .00025)
            np.testing.assert_allclose(waypoints[:, :3, :3], np.repeat(np.eye(3)[None], len(waypoints), axis=0))
        with self.assertRaises(Rejected):
            list(planar_return_hypotheses(pose, [-.0031, .0016]))

    def test_contact_anchor_centers_the_leading_pad_height_only(self):
        hull = np.array([[.010, 0., .023], [.0099, .004, .027], [.0097, -.040, .039]])
        anchor, span = first_pad_anchor(hull, np.eye(3), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
        np.testing.assert_allclose(anchor, [.00995, .002, .025])
        self.assertAlmostEqual(span, .004)

    def test_contact_anchor_rejects_a_leading_vertex_outside_the_pad(self):
        hull = np.array([[.010, 0., .034], [.009, .004, .027]])
        with self.assertRaisesRegex(Rejected, "not entirely on the permitted pad"):
            first_pad_anchor(hull, np.eye(3), np.array([1., 0., 0.]), np.array([0., 1., 0.]))

    def test_rejects_disagreeing_views(self):
        frames = {"head": object(), "wrist": object()}
        ref = dict(origin_m=[0., 0., 0.], upright=[0., 0., 1.])
        moved = dict(ref, origin_m=[0., .004, 0.])
        crop = np.array([[0., 0., 0.], [.06, .06, .15]])
        with patch("short_bottle_upright_audit.fixed_view_pairs", return_value=(frames, frames, {})), patch(
                "short_bottle_upright_audit.local_pose", side_effect=[ref, moved, ref, ref]):
            result = compare_upright(frames, frames, crop, None)
        self.assertEqual(result["status"], "upright_identity_or_pose_unresolved")
        self.assertAlmostEqual(result["displacement_disagreement_m"], .004)
        self.assertEqual(result["robot_commands"], 0)
