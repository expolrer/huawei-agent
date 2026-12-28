import unittest
from unittest.mock import Mock, patch

import numpy as np

from full_shelf_contact_release import bottle_axis_departure
from full_shelf_tipped_shoulder import axis_separation
from recovery import Rejected


class TiltedBottleSeparationTest(unittest.TestCase):
    def test_radial_move_uses_observed_tilt_instead_of_upward_departure(self):
        origin = np.array([-1., -.26, 1.37])
        axis = np.array([0., -.38, np.sqrt(1. - .38**2)])
        radial = bottle_axis_departure(origin + [0., -.13, .22], dict(origin_m=origin, upright=axis))
        self.assertAlmostEqual(radial @ axis, 0.)
        self.assertLess(radial[1], -.9)
        self.assertLess(radial[2], 0.)
        with self.assertRaisesRegex(Rejected, "aisle"):
            bottle_axis_departure(origin + [0., .13, -.22], dict(origin_m=origin, upright=axis))

    def test_no_motion_until_all_three_visual_hypotheses_clear(self):
        ready = dict(status="departure_path_checked", arm_path=np.zeros((25, 7)))
        hold = Mock()
        with (patch("full_shelf_tipped_shoulder.plan_departure", return_value=ready) as planning,
              patch("full_shelf_tipped_shoulder.matrix", return_value=np.eye(4)),
              patch("full_shelf_tipped_shoulder.visual_departure_check",
                    return_value=[{"passed": True}, {"passed": False}]),
              patch("full_shelf_tipped_shoulder.execute_departure") as execute):
            result, observed = axis_separation(hold, None, None, {}, None, None, None)
        self.assertEqual(result["status"], "axis_separation_not_admitted")
        self.assertIsNone(observed)
        self.assertEqual(planning.call_count, 3)
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
