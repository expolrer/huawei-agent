import unittest

import numpy as np

from depth_grasp_early_close import intervention_window


class EarlyClosureWindowTest(unittest.TestCase):
    def example(self):
        candidate = dict(hypothetical_close_frame=17,recorded_close_frame=24,requires_physical_replay=True,
                         tcp_displacement_m=.0002,tcp_turn_deg=.01,target_displacement_m=0.,max_arm_delta_rad=.001)
        phases = np.r_[np.zeros(24),np.ones(14),np.full(9,2)]
        commands = np.zeros((len(phases),8))
        commands[:24,7] = .7
        commands[24:,7] = -1.
        return candidate, phases, commands

    def test_stationary_wait_has_seven_unmodified_source_frames(self):
        candidate, phases, commands = self.example()
        a,b,commands_new=intervention_window(candidate,phases,commands)
        self.assertEqual((a,b),(17,24))
        np.testing.assert_array_equal(commands_new,-1.)
        np.testing.assert_array_equal(commands[17:24,7],np.full(7,.7))

    def test_ramped_closing_keeps_its_original_command_curve(self):
        candidate, phases, commands = self.example()
        commands[24:28,7] = [.7,.25,-.3,-.8]
        a,b,commands_new=intervention_window(candidate,phases,commands)
        self.assertEqual((a,b),(17,28))
        np.testing.assert_array_equal(commands_new[:5],commands[24:29,7])
        np.testing.assert_array_equal(commands_new[5:],-1.)

    def test_reject_changed_timing_pose_or_motion(self):
        candidate, phases, commands = self.example()
        for fields in (dict(recorded_close_frame=23),dict(tcp_displacement_m=.001),dict(requires_physical_replay=False)):
            with self.assertRaises(ValueError):
                intervention_window(dict(candidate,**fields),phases,commands)
        commands[19,2] = .01
        with self.assertRaises(ValueError):
            intervention_window(candidate,phases,commands)
