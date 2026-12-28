from types import SimpleNamespace
import unittest

import numpy as np

from recovery import Rejected
from shelf_arm_frames import ARM_LINKS, ShelfArmFrames, ShelfCell, require_arm_frames


class ShelfArmFramesTest(unittest.TestCase):
    def test_full_exit_needs_both_fingers_and_arm_geometry(self):
        from shelf_arm_frames import EXIT_LINKS,exit_clearance
        vertices={k:np.array([[0.,-.015,.7],[0.,-.003,.7]]) for k in EXIT_LINKS}
        self.assertTrue(exit_clearance(self.cell,vertices)["clear"])
        for link in EXIT_LINKS:
            vertices[link][1,1]=-.001
            check=exit_clearance(self.cell,vertices)
            self.assertFalse(check["clear"])
            self.assertEqual(check["closest"],link)
            vertices[link][1,1]=-.003
        vertices.pop(EXIT_LINKS[-1])
        with self.assertRaises(Rejected):
            exit_clearance(self.cell,vertices)

    def setUp(self):
        self.cell = ShelfCell(-.1, .1, 0., .4, .5, .9)

    def gate(self, frames):
        gate = ShelfArmFrames.__new__(ShelfArmFrames)
        gate.cell = self.cell
        gate.poses = frames
        return gate

    @staticmethod
    def poses(arm):
        matrices = np.repeat(np.eye(4)[None, :, :], len(ARM_LINKS), axis=0)
        matrices[:, :3, 3] = np.column_stack((np.zeros(len(ARM_LINKS)),
            np.linspace(-.2, .2, len(ARM_LINKS)), np.full(len(ARM_LINKS), .65)))
        return matrices

    def test_aisle_motion_only_activates_at_the_front(self):
        gate = self.gate(self.poses)
        result = gate.audit(np.zeros(7), np.zeros((1, 7)))
        self.assertEqual(result["status"], "shelf_arm_frames_passed")
        self.assertNotIn("shoulder_pan_link", result["entered_frames"])
        self.assertIn("gripper_link", result["entered_frames"])
        self.assertEqual(result["samples"], 3)

    def test_elbow_can_violate_lane_while_tool_stays_inside(self):
        def poses(arm):
            mats = self.poses(arm)
            mats[3, :3, 3] = [.12, .04, .65]
            return mats

        evidence = {}
        with self.assertRaisesRegex(Rejected, "right violated"):
            require_arm_frames(SimpleNamespace(shelf_arm_frames=self.gate(poses)), np.zeros(7), np.zeros((1, 7)), evidence)
        self.assertEqual(evidence["shelf_arm_frames"]["worst"]["to_link"], "elbow_flex_link")

    def test_segment_entry_is_checked_even_when_upstream_joint_is_outside(self):
        a = np.array([.24, -.02, .65])
        b = np.array([.03, .02, .65])
        front, _ = self.cell.entered_segment(a, b)
        np.testing.assert_allclose(front, [.135, 0., .65])
        self.assertLess(self.cell.clearance(front)[1], 0.)

    def test_intermediate_fk_sample_not_just_keyframes_can_be_rejected(self):
        def poses(arm):
            mats = self.poses(arm)
            mats[-1, 2, 3] += .3 * np.sin(np.pi * arm[0])
            return mats

        gate = self.gate(poses)
        result = gate.audit(np.zeros(7), np.ones((1, 7)))
        self.assertEqual(result["worst"]["sample"], 1)
        self.assertEqual(result["worst"]["face"], "ceiling")
