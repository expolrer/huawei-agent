import unittest

import numpy as np

from cola_side_unload import FingerClearGate, check_encoder_step, unload_profile
from recovery import Rejected


class SideUnloadTest(unittest.TestCase):
    def test_controller_catches_up_to_measured_jaws_without_step_or_overshoot(self):
        previous = .037721
        start = [.03840, .03855]
        dt = .05
        commands = unload_profile(previous, start, dt)
        steps = np.diff(np.r_[previous, commands])
        self.assertTrue(np.all(steps >= 0.))
        self.assertLessEqual(steps.max() / dt, .00075)
        self.assertAlmostEqual(commands[-1], np.mean(start) + .004)
        self.assertLess(steps[0], 1e-8)

    def test_rejects_mismatched_preload_and_independent_finger_motion(self):
        with self.assertRaises(Rejected):
            unload_profile(.036, [.0384, .03855], .05)
        q0 = np.r_[np.zeros(11), .0384, .03855]
        q = q0.copy()
        q[11:13] += .0001
        check_encoder_step(q, q0[11:13], q0, q0[11:13])
        q[12] += .0004
        with self.assertRaises(Rejected):
            check_encoder_step(q, q0[11:13], q0, q0[11:13])

    def test_rejects_any_arm_motion_outside_the_encoder_window(self):
        q0 = np.r_[np.zeros(11), .0384, .03855]
        q = q0.copy()
        q[10] += .00036
        with self.assertRaises(Rejected):
            check_encoder_step(q, q0[11:13], q0, q0[11:13])

    def test_force_dropout_during_unload_does_not_claim_geometric_separation(self):
        gate = FingerClearGate()
        for _ in range(4):
            gate.observe(set(), [.00028, .00014], lambda: self.fail("too early for a clearance check"))
        gate.observe({"right"}, [.00029, .00015], lambda: False)
        self.assertFalse(gate.detached)
        for _ in range(4):
            gate.observe(set(), [.0021, .002], lambda: True)
        self.assertTrue(gate.detached)
        with self.assertRaises(Rejected):
            gate.observe({"right"}, [.0022, .0021], lambda: True)

    def test_force_dropout_without_geometric_clearance_is_not_admitted(self):
        gate = FingerClearGate()
        for _ in range(3):
            gate.observe(set(), [.0021, .002], lambda: False)
        with self.assertRaises(Rejected):
            gate.observe(set(), [.0021, .002], lambda: False)
