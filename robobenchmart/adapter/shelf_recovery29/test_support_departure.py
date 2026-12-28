import unittest
from unittest.mock import patch

import numpy as np

from carry_check import retime_carry_edges, verify_sweep
from metric_depth_refit import depth_bin_midpoints
from recovery import Rejected
from support_departure import (
    check_departure, departure_pose, preserve_loaded_hold_command, replay_departure_geometry, scan_departure,
    staged_departure,
    subdivide_joint_commands, verify_carried_arrival,
)


class Fixture:
    def __init__(self, contact):
        self.contacts = contact


class DepartureTests(unittest.TestCase):
    def check(self, contact):
        return check_departure(Fixture(contact), np.eye(4), .12, [0., 0., .002], [0., 0., 0.],
                               supports={"shelf"}, clearances={"stock": lambda p: .001 + p[2, 3]})

    def test_thinning_support_contact_can_disappear(self):
        def contact(pose):
            depth = .0008 - pose[2, 3]
            return [dict(obstacle="shelf", depth_m=depth)] if depth >= 0. else []

        result = self.check(contact)
        self.assertEqual(result["status"], "dry_departure_geometry_passed")
        np.testing.assert_allclose(result["gains_m"], [.002])

    def test_detects_new_contact_between_clear_endpoints(self):
        def contact(pose):
            return [dict(obstacle="stock", depth_m=.00001)] if .0003 < pose[2, 3] < .001 else []

        self.assertEqual(self.check(contact)["status"], "new_or_renewed_contact")

    def test_cannot_recontact_existing_support(self):
        def contact(pose):
            z = pose[2, 3]
            return [dict(obstacle="shelf", depth_m=.00001)] if z < .0002 or .0009 < z < .0012 else []

        self.assertEqual(self.check(contact)["status"], "new_or_renewed_contact")

    def test_does_not_discard_starting_pose_with_stock_collision(self):
        second = np.eye(4)
        second[0, 3] = .0004
        fixture = Fixture(lambda p: [dict(obstacle="stock", depth_m=.0001)] if p[0, 3] > 0. else [])
        result = scan_departure(fixture, (np.eye(4), second), .12,
                                supports={"shelf"}, clearances={"stock": lambda p: .001})
        self.assertEqual(result["status"], "start_set_rejected")
        self.assertEqual(result["candidates"], [])
        self.assertFalse(result["motion_authorized"])

    def test_scan_admits_valid_starting_support_without_requiring_free_space(self):
        def contact(pose):
            depth = .0002 - pose[2, 3]
            return [dict(obstacle="shelf", depth_m=depth)] if depth >= 0. else []

        result = scan_departure(Fixture(contact), (np.eye(4),), .12, supports={"shelf"},
                                clearances={"stock": lambda p: .001 + p[2, 3]}, keep=1)
        self.assertEqual(result["status"], "dry_departure_candidates")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertFalse(result["motion_authorized"])

    def test_pure_pivot_keeps_center_stationary(self):
        p = departure_pose(np.eye(4), .12, np.zeros(3), np.array([.01, 0., 0.]), 1.)
        np.testing.assert_allclose(p[:3, 3] + .12 * p[:3, 2], [0., 0., .12])

    def test_staged_search_routes_around_a_corner(self):
        def contact(pose):
            x, y = pose[:2, 3]
            if x > .00010 and y < .00045:
                return [dict(obstacle="guard", depth_m=.00002)]
            return []

        fixture = Fixture(contact)
        gaps = dict(gate=lambda p: .001 + p[0, 3], stock=lambda p: .001 + p[1, 3])
        diagonal = check_departure(fixture, np.eye(4), .12, [.0007, .0007, 0.], np.zeros(3),
                                   supports=set(), clearances=gaps)
        self.assertEqual(diagonal["status"], "new_or_renewed_contact")
        route = staged_departure(fixture, (np.eye(4),), .12, supports=set(),
                                 clearances=gaps, beam=6, max_edges=6)
        self.assertEqual(route["status"], "staged_departure_geometry_passed")
        self.assertGreaterEqual(len(route["waypoints"]), 2)
        np.testing.assert_array_less(np.array([[.000999, .000999]]), route["minimum_path_clearance_m"])
        self.assertFalse(route["motion_authorized"])
        self.assertEqual(replay_departure_geometry(fixture, np.eye(4), .12, route["waypoints"],
                                                   supports=set(), clearances=gaps)["status"],
                         "staged_replay_geometry_passed")

    def test_nominated_path_checks_all_supplied_starts_separately(self):
        shifted = np.eye(4)
        shifted[0, 3] = .0004
        fixture = Fixture(lambda p: [dict(obstacle="stock", depth_m=.0001)] if p[0, 3] > .0003 else [])
        route = [dict(center_shift_m=[0., 0., .00035], rotation_vector_rad=[0., 0., 0.])]
        args = dict(supports=set(), clearances={"stock": lambda _: .001})
        self.assertEqual(replay_departure_geometry(fixture, np.eye(4), .12, route, **args)["status"],
                         "staged_replay_geometry_passed")
        self.assertEqual(replay_departure_geometry(fixture, shifted, .12, route, **args)["status"],
                         "staged_start_contacts_rejected")

    def test_staged_search_refuses_to_trade_existing_clearance(self):
        route = staged_departure(Fixture(lambda _: []), (np.eye(4),), .12, supports=set(),
                                 clearances={"stock": lambda p: .001 + p[0, 3],
                                             "gate": lambda p: .001 - p[0, 3]},
                                 beam=4, max_edges=2)
        self.assertNotEqual(route["status"], "staged_departure_geometry_passed")
        self.assertGreater(route["rejection_counts"]["below_starting_clearance"], 0)

    def test_registered_truncated_depth_corrects_along_the_optical_ray(self):
        points = np.array([[.052, -.019, .104], [.12, .132, .241]])
        corrected = depth_bin_midpoints(points, np.eye(4), .001)
        np.testing.assert_allclose(corrected[:, 2] - points[:, 2], [.0005, .0005])
        np.testing.assert_allclose(corrected[:, :2] / corrected[:, 2, None], points[:, :2] / points[:, 2, None])
        np.testing.assert_array_equal(depth_bin_midpoints(points, np.eye(4), 0.), points)

    def test_fixed_edge_timing_keeps_the_corner_and_limits(self):
        start = np.zeros(7)
        corner = start.copy()
        corner[0] = .08
        end = corner.copy()
        end[1] = .06
        dt = .05
        path = retime_carry_edges([corner, end], start, dt, 80)
        corner_index = np.flatnonzero(np.all(path == corner, axis=1))[0]
        np.testing.assert_allclose(path[:corner_index + 1, 1], 0.)
        np.testing.assert_allclose(path[corner_index:, 0], corner[0])
        np.testing.assert_array_equal(path[-1], end)
        velocity = np.diff(np.vstack((start, path)), axis=0) / dt
        accel = np.diff(np.vstack((start, velocity, start)), axis=0) / dt
        self.assertLessEqual(np.abs(velocity).max(), .9)
        self.assertLessEqual(np.abs(accel).max(), 2.5)
        with self.assertRaises(Rejected):
            retime_carry_edges([corner, end], start, dt, 2)

    def test_sweep_diagnostic_distinguishes_late_support_from_recontact(self):
        class World:
            def set_qpos_all(self, value):
                self.q = value

        pair = ("payload", "shelf")
        start = np.zeros(7)
        route = np.ones((2, 7)) * .002
        for readings, expected in (
            ([{pair: .00002}, {pair: .00001}, {pair: .000005}], "support_not_clear_by_midpoint"),
            ([{pair: .00002}, {}, {pair: .000005}], "renewed_contact"),
            ([{pair: .000022}], "support_contact_increased"),
        ):
            with self.subTest(expected=expected), patch("carry_check.contact_depths", side_effect=readings):
                evidence = {}
                with self.assertRaises(Rejected):
                    verify_sweep(World(), start, route, {pair: .00002}, strict_departures=(pair,),
                                 evidence=evidence)
                self.assertEqual(evidence["failure"]["reason"], expected)

    def test_named_support_must_be_gone_at_its_terminal_deadline(self):
        class World:
            def set_qpos_all(self, value):
                self.q = value

        pair = ("payload", "shelf")
        start = np.zeros(7)
        route = np.ones((2, 7)) * .002
        observed = [{pair: .00002}, {pair: .00001}, {pair: .000005}]
        kwargs = dict(strict_departures=(pair,), terminal_departures=(pair,))
        with patch("carry_check.contact_depths", side_effect=[*observed, {}]):
            self.assertEqual(verify_sweep(World(), start, route, {pair: .00002}, **kwargs), 4)
        with patch("carry_check.contact_depths", side_effect=[*observed, {pair: .000004}]):
            evidence = {}
            with self.assertRaises(Rejected):
                verify_sweep(World(), start, route, {pair: .00002}, evidence=evidence, **kwargs)
            self.assertEqual(evidence["failure"]["reason"], "support_not_clear_at_end")
        with self.assertRaises(ValueError):
            verify_sweep(World(), start, route, {}, **kwargs)

    def test_wrist_gate_requires_observed_upward_motion(self):
        start = np.eye(4)
        end = start.copy()
        end[2, 3] = .00035
        no_lift = start.copy()
        no_lift[2, 3] = -.0002
        center = [.02, .04, .06]
        failed = verify_carried_arrival(start, end, [no_lift] * 3, center)
        passed = verify_carried_arrival(start, end, [end] * 3, center)
        self.assertEqual(failed["status"], "wrist_arrival_not_verified")
        self.assertEqual(passed["status"], "wrist_arrival_verified")

    def test_wrist_gate_checks_stability_before_advancing(self):
        start = np.eye(4)
        end = start.copy()
        end[2, 3] = .00035
        moving = end.copy()
        moving[0, 3] = .0001
        result = verify_carried_arrival(start, end, [moving, end, end], [.03, .07, .04])
        self.assertEqual(result["status"], "wrist_arrival_not_verified")

    def test_subdivision_scales_each_increment_and_keeps_original_waypoints(self):
        start = np.zeros(7)
        points = np.array([[.003, 0., 0., 0., 0., 0., 0.], [.003, -.006, 0., 0., 0., 0., 0.]])
        slow = subdivide_joint_commands(start, points, 3)
        np.testing.assert_array_equal(slow[2::3], points)
        np.testing.assert_allclose(slow[:, :2], [[.001, 0.], [.002, 0.], [.003, 0.],
                                               [.003, -.002], [.003, -.004], [.003, -.006]])

    def test_loaded_handoff_keeps_existing_command_bias(self):
        measured = np.zeros(7)
        held = np.array([0., 0., 0., -.0004, 0., -.0006, .0005])
        geometry = np.stack([measured, measured + .001])
        commands, bias = preserve_loaded_hold_command(measured, held, geometry)
        np.testing.assert_array_equal(commands[0], held)
        np.testing.assert_allclose(commands - bias, geometry, atol=1e-12)
        with self.assertRaises(ValueError):
            preserve_loaded_hold_command(measured, held + .005, geometry)


if __name__ == "__main__":
    unittest.main()
