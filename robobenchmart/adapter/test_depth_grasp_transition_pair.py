import unittest

import numpy as np

from audit_depth_grasp_transition_pair import closure_windows


class ClosureWindowsTest(unittest.TestCase):
    def test_actual_gripper_motion_defines_onset_not_phase_change(self):
        phase=np.repeat([0,1,2,3],[15,23,8,4])
        commands=np.zeros((len(phase),8))
        commands[:,7]=.6
        commands[20:26,7]=[.45,.20,-.10,-.35,-.60,-1.]
        commands[26:,7]=-1.
        self.assertEqual(closure_windows(phase,commands),dict(opening=0,still_open=14,recorded_onset=20,strong_close=24))

    def test_missing_strong_close_does_not_pass_as_expected_closure(self):
        phase=np.repeat([0,1,2,3],[15,23,8,4])
        commands=np.zeros((len(phase),8))
        commands[:,7]=.6
        commands[20:,7]=-.4
        with self.assertRaisesRegex(ValueError,"sustained strong-close"):
            closure_windows(phase,commands)
