from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import FINGERS
from recovery import Rejected
from screen_roll_release96 import (gravity_lever_m, near_upright_settling_samples, opening_commands,
                                   screen_open_roll, screen_upright_release)


class RollReleaseTest(unittest.TestCase):
    def test_tonic_opening_scope(self):
        from wine_landing29 import tonic_split_opening
        key="food.DRINKS_SODA.TonicWaterCan:0:1:6:0_124"
        original=np.array([.04571154,.04571167])
        held=[.03262,.03379]
        np.testing.assert_allclose(tonic_split_opening(key,original,held),[.0445]*2)
        np.testing.assert_allclose(tonic_split_opening(key,original,held,width=.045),[.045]*2)
        with self.assertRaises(Rejected):
            tonic_split_opening(key,original,held,width=.046)
        for args in ((key.replace(":6:0",":6:1"),original,held),
                     (key,[.042]*2,held),(key,original,[.0445]*2)):
            with self.assertRaises(Rejected):
                tonic_split_opening(*args)
    def test_split_endpoint_remains_at_support(self):
        from wine_landing29 import candidate_floor_heights
        mesh=SimpleNamespace(vertices=np.zeros((1,3)))
        pose=np.eye(4)
        pose[2,3]=.0042
        for shallow,depth in ((False,.00015),(True,.00005)):
            nominal,trials=candidate_floor_heights(pose,0.,mesh,seek_support=True,shallow=shallow)
            np.testing.assert_allclose(trials,[nominal+depth,nominal])
        pose[2,3]=.0061
        with self.assertRaises(Rejected):
            candidate_floor_heights(pose,0.,mesh,seek_support=True,shallow=True)

    def test_split_retreat_uses_last_solution_and_requires_clear_arm(self):
        from screen_roll_release96 import full_outward_ik
        checker=SimpleNamespace(indices=[1,3,4,5,6,7,8])
        q=np.zeros(11)
        q[9:]=.044
        def segment(c,pose,start,*,distance_m,lateral_m,linear):
            self.assertEqual((distance_m,lateral_m,linear),(.0125,-.005,True))
            np.testing.assert_allclose(start[9:],.044)
            return start[c.indices][None,:]+.001
        with patch("screen_roll_release96.outward_retreat_ik",side_effect=segment), \
                patch("shelf_arm_frames.measured_exit") as exits:
            exits.side_effect=[dict(clear=False),dict(clear=True)]
            checks=[]
            path=full_outward_ik(checker,np.eye(4),q,-.005,checks,split=True)
            np.testing.assert_allclose(path[:,0],[.001,.002,.003,.004])
            self.assertEqual(len(checks),2)
            np.testing.assert_allclose(q[checker.indices],0.)
            exits.side_effect=None
            exits.return_value=dict(clear=False)
            with self.assertRaises(Rejected):
                full_outward_ik(checker,np.eye(4),q,-.005,[],split=True)
            with self.assertRaises(Rejected):
                full_outward_ik(checker,np.eye(4),q,-.007,[],split=True)

    def test_catalog_lever_accounts_for_axis_tilt_and_bottom_support(self):
        theta = np.linspace(0., 2.*np.pi, 288, endpoint=False)
        rim = np.c_[.0325*np.cos(theta), .0325*np.sin(theta), np.zeros(len(theta))]
        surface = np.r_[rim, rim + [0., 0., .115]]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 18., degrees=True).as_matrix()
        self.assertGreater(gravity_lever_m(pose, surface, .115), .003)
        pose[:3, :3] = Rotation.from_euler("y", 34., degrees=True).as_matrix()
        self.assertLess(gravity_lever_m(pose, surface, .115), 0.)

    def test_opening_interpolates_from_checked_width(self):
        q = np.r_[np.zeros(7), .031, .032]
        path = opening_commands(q, [.035, .035], [7, 8])
        np.testing.assert_allclose(path[0], q)
        np.testing.assert_allclose(path[-1, 7:], [.035, .035])
        self.assertTrue(np.all(np.diff(path[:, 7:], axis=0) <= .0002 + 1e-9))

    def test_early_loss_of_one_finger_triggers_settling_collision_check(self):
        pair = [tuple(sorted(("can", name))) for name in sorted(FINGERS)]
        checker = SimpleNamespace(label="can", jaws=[7, 8], world=SimpleNamespace())

        def place(pose, q):
            checker.world.pose, checker.world.q = pose, q

        def contacts(world):
            if world.pose[2, 3] > .0005:
                return {pair[0]: .0003}
            q = world.q[7]
            return {pair[0]: .0002, pair[1]: .0002} if q < .0311 else {pair[0]: .0001}

        checker.place = place
        path = np.repeat(np.eye(4)[None], 2, axis=0)
        path[1, 2, 3] = .001
        q = np.r_[np.zeros(7), .031, .031]
        with patch("screen_roll_release96.contact_depths", side_effect=contacts):
            report = screen_open_roll(checker, q, {shift: path for shift in (0., -.001, .001)}, [.032, .032])
        self.assertEqual(report["status"], "roll_release_geometry_rejected")
        self.assertEqual(report["hypotheses"][0]["blocked_open_step"], 1)
        self.assertEqual(report["hypotheses"][0]["blocked_settling_pose"], 1)

    def test_upright_withdrawal_checks_observed_settling_variants_at_open_width(self):
        checker = SimpleNamespace(label="can", indices=[0], jaws=[1, 2], world=SimpleNamespace())
        path = np.repeat(np.eye(4)[None, None], 4, axis=0).reshape(2, 2, 4, 4)
        path[1, 1, 0, 3] = .0008
        q = np.array([0., .031, .031])
        pad_contacts = {tuple(sorted(("can", finger))): .0002 for finger in FINGERS}

        def place(pose, joint):
            checker.world.pose, checker.world.q = pose, joint

        def contacts(world):
            return pad_contacts if world.q[1] < .0311 else {}

        def sweep(world, start, route, previous):
            np.testing.assert_allclose(world.q[1:], [.032, .032])
            self.assertEqual(previous, {})
            if world.pose[0, 3] > .0005:
                raise Rejected("withdrawal would contact the second hypothesis")
            return 2 * len(route)

        checker.place = place
        with (patch("screen_roll_release96.contact_depths", side_effect=contacts),
              patch("screen_roll_release96.verify_sweep", side_effect=sweep)):
            report = screen_upright_release(checker, q, path, [.032, .032], [[.025], [.05]])
        self.assertEqual(report["opening"]["status"], "roll_release_geometry_checked")
        self.assertEqual(report["status"], "upright_release_geometry_rejected")
        self.assertEqual(report["retreat_checks"][-1], {"hypothesis": 1, "settling_pose": 1})
        np.testing.assert_array_equal(checker.world.q, q)

    def test_upright_withdrawal_rejects_a_tilt_or_joint_jump_before_geometry(self):
        checker = SimpleNamespace(indices=[0], jaws=[1, 2])
        q = np.array([0., .031, .031])
        path = np.tile(np.eye(4), (2, 2, 1, 1))
        with self.assertRaisesRegex(Rejected, "continuous"):
            screen_upright_release(checker, q, path, [.032, .032], [[.13]])
        path[1, 1, :3, :3] = Rotation.from_euler("x", 1.5, degrees=True).as_matrix()
        with self.assertRaisesRegex(Rejected, "standing envelope"):
            screen_upright_release(checker, q, path, [.032, .032], [[.05]])

    def test_near_upright_preview_keeps_the_lowest_support_height_and_records_leveling(self):
        theta = np.linspace(0., 2 * np.pi, 128, endpoint=False)
        circ = np.c_[.0325 * np.cos(theta), .0325 * np.sin(theta), np.zeros(len(theta))]
        skin = np.r_[circ, circ + [0., 0., .115]]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", .6, degrees=True).as_matrix()
        poses = near_upright_settling_samples(pose, skin)
        self.assertEqual(poses.shape, (5, 4, 4))
        np.testing.assert_array_equal(poses[0], pose)
        np.testing.assert_allclose(poses[-1, :3, 2], [0., 0., 1.], atol=1e-12)
        lowest = [(skin @ p[2, :3] + p[2, 3]).min() for p in poses]
        np.testing.assert_allclose(lowest, lowest[0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
