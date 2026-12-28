import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_axial_pusher29 import (check_open_route, check_touch, dense_standoff_route, exact_joint_connector,
                                   open_tip_pose, outer_end, slow_exact_polyline)
from recovery import Rejected


class AxialPusherTests(unittest.TestCase):
    def test_selects_end_away_from_home_for_either_axis_sign(self):
        for sign in (-1., 1.):
            package = np.eye(4)
            package[:3, :3] = Rotation.from_euler("y", 90 * sign, degrees=True).as_matrix()
            package[0, 3] = .60 - .06 * sign
            face, outward = outer_end(package, .12, .50)
            np.testing.assert_allclose(face, [.66, 0., 0.], atol=1e-12)
            np.testing.assert_allclose(outward, [1., 0., 0.], atol=1e-12)

    def test_does_not_propose_end_press_for_upright_can(self):
        with self.assertRaises(Rejected):
            outer_end(np.eye(4), .12, .50)

    def test_pose_places_selected_fingertip_outside_face(self):
        face = np.array([.66, -.22, .62])
        for sign in (-1, 1):
            pose, direction = open_tip_pose(face, np.array([1., 0., 0.]), .05, sign, 22.5, .008)
            actual = pose[:3, :3] @ [0., sign * .05685, .031] + pose[:3, 3]
            np.testing.assert_allclose(actual, face + [0., 0., .008] - .005 * direction)
            self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)
            self.assertLess(direction[0], -.9)

    def test_front_arc_moves_contact_toward_aisle_with_downward_entry(self):
        for outward in ([1., 0., 0.], [-1., 0., 0.]):
            pose, forward = open_tip_pose(np.zeros(3), np.array(outward), .05, 1, 35., .008,
                                          front_m=.020, downward_deg=18.)
            touch = pose[:3, :3] @ [0., .05685, .031] + pose[:3, 3] + .005 * forward
            np.testing.assert_allclose(touch, [0., -.020, .008], atol=1e-12)
            self.assertLess(forward[2], -.30)
            self.assertLess(forward @ outward, -.77)

    def test_wrist_roll_lifts_idle_finger_without_moving_active_tip(self):
        for side in (-1, 1):
            jaw = .05
            args = (np.zeros(3), np.array([1., 0., 0.]), jaw, side, -35., .008)
            unrolled, _ = open_tip_pose(*args, front_m=.012)
            rolled, _ = open_tip_pose(*args, front_m=.012, roll_deg=side * 85.)
            tip = [0., side * (jaw + .00685), .031]
            idle = [0., -tip[1], .031]
            np.testing.assert_allclose(rolled[:3, :3] @ tip + rolled[:3, 3],
                                       unrolled[:3, :3] @ tip + unrolled[:3, 3], atol=1e-12)
            self.assertGreater((rolled[:3, :3] @ idle + rolled[:3, 3])[2], .12)

    def test_exact_connector_rejects_approximation_and_false_success(self):
        checker = SimpleNamespace(start=np.zeros(8), indices=np.arange(7), place=Mock(),
                                  pp=SimpleNamespace(plan_qpos=Mock()))
        target = np.full(8, .1)
        for response, message in (({"status": "Approximate solution"}, "Approximate solution"),
                                  ({"status": "Success", "position": np.zeros((2, 7))}, "missed")):
            checker.pp.plan_qpos.return_value = response
            with self.assertRaisesRegex(Rejected, message):
                exact_joint_connector(checker, np.eye(4), target, .05, {})

    def test_larger_standoff_retracts_pose_without_retargeting_face(self):
        args = (np.zeros(3), np.array([1., 0., 0.]), .05, 1, -35., .008)
        close, direction = open_tip_pose(*args, front_m=.012, roll_deg=55.)
        far, _ = open_tip_pose(*args, front_m=.012, roll_deg=55., standoff_m=.012)
        np.testing.assert_allclose(far[:3, 3] - close[:3, 3], -.007 * direction, atol=1e-12)
        np.testing.assert_allclose(far[:3, :3], close[:3, :3])
        with self.assertRaises(ValueError):
            open_tip_pose(*args, standoff_m=.015)

    def test_dilation_keeps_original_corners_and_joint_dynamics(self):
        start = np.zeros(2)
        raw = np.array([[.02, 0.], [.02, .02], [.04, .02]])
        path, n = slow_exact_polyline(start, raw, .05)
        self.assertGreater(n, 1)
        np.testing.assert_array_equal(path[1:][n - 1::n], raw)
        np.testing.assert_allclose(np.diff(path, axis=0)[:, 0] * np.diff(path, axis=0)[:, 1], 0.)
        self.assertLessEqual(np.max(abs(np.diff(np.vstack((start, path, path[-1])), n=2, axis=0))) / .05**2, 2.5)

    def test_sparse_rrt_path_stops_at_knots_without_moving_the_segments(self):
        start = np.zeros(2)
        raw = np.array([[.8, 0.], [.8, .7], [.1, .7]])
        path, timing = slow_exact_polyline(start, raw, .05)
        self.assertEqual(timing, "stop_at_knots")
        np.testing.assert_array_equal(path[-1], raw[-1])
        for knot in raw:
            self.assertTrue(np.any(np.all(path == knot, axis=1)))
        step = np.diff(path, axis=0)
        np.testing.assert_allclose(step[:, 0] * step[:, 1], 0.)
        self.assertLessEqual(np.max(abs(step)) / .05, .9)
        self.assertLessEqual(np.max(abs(np.diff(np.vstack((start, path, path[-1])), n=2, axis=0))) / .05**2, 2.5)

    @patch("cherry_axial_pusher29.verify_sweep", side_effect=Rejected("interpolated contact"))
    def test_same_solution_topp_failure_does_not_change_raw_waypoints(self, sweep):
        raw = np.zeros((3, 7))
        raw[1:, 0] = .02
        raw[2, 1] = .02
        checker = SimpleNamespace(start=np.zeros(8), indices=np.arange(7), place=Mock(), world=Mock(),
                                  pp=SimpleNamespace(planner=SimpleNamespace(plan=Mock(return_value=("Exact solution", raw))),
                                                     TOPP=Mock(return_value=(None, raw.copy(), None, None, None))))
        entry = {}
        path = exact_joint_connector(checker, np.eye(4), np.r_[raw[-1], 0.], .05, entry, raw=True)
        np.testing.assert_array_equal(path[1:][entry["time_subdivisions"] - 1::entry["time_subdivisions"]], raw)
        self.assertEqual(entry["same_solution_topp"]["reason"], "interpolated contact")
        sweep.assert_called_once()

    def test_standoff_replay_needs_every_hypothesis_before_slowing_same_path(self):
        knots = np.vstack((np.zeros(7), np.full(7, .02), np.full(7, .015)))
        entry = dict(dense_connector=dict(approach_hypotheses=113), approach_arm_rad=knots.tolist())
        screen = dict(dense_connector=True, hypotheses=114, candidates=[entry])
        with self.assertRaises(Rejected):
            dense_standoff_route(screen)
        entry["dense_connector"]["approach_hypotheses"] = 114
        slower = dense_standoff_route(screen)
        np.testing.assert_array_equal(slower[::2], knots)
        np.testing.assert_allclose(slower[1::2], .5 * (knots[1:] + knots[:-1]))

    def test_only_shallow_aligned_selected_fingertip_is_a_witness(self):
        finger = "l_gripper_finger_link"
        point = SimpleNamespace(pos=[0., 0., .031], penetration_depth=.0002, normal=[0., 0., -1.])
        hit = SimpleNamespace(link_name1="can", link_name2=finger,
                              res=SimpleNamespace(get_contacts=lambda: [point]))
        self.assertEqual(check_touch([hit], "can", finger, np.eye(4), [0., 0., 1.]), [.0002])
        for key, value in (("normal", [1., 0., 0.]), ("pos", [0., 0., .018]), ("penetration_depth", .001)):
            previous = getattr(point, key)
            setattr(point, key, value)
            with self.assertRaises(Rejected):
                check_touch([hit], "can", finger, np.eye(4), [0., 0., 1.])
            setattr(point, key, previous)
        hit.link_name1 = "neighbor"
        with self.assertRaises(Rejected):
            check_touch([hit], "can", finger, np.eye(4), [0., 0., 1.])

    @patch("cherry_axial_pusher29.verify_sweep", side_effect=[None, None, Rejected("third pose clips the target")])
    def test_connector_does_not_drop_late_pose(self, sweep):
        checker = SimpleNamespace(start=np.zeros(8), indices=np.arange(7), place=Mock(),
                                  world=SimpleNamespace(check_collision=lambda: False))
        entry = {}
        with self.assertRaisesRegex(Rejected, "third pose"):
            check_open_route(checker, [np.eye(4)] * 3, np.zeros((4, 7)), .05, entry)
        self.assertEqual(entry["approach_hypotheses"], 2)
        self.assertEqual(sweep.call_count, 3)


if __name__ == "__main__":
    unittest.main()
