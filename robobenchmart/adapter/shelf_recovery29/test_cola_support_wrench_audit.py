import unittest

import numpy as np

from cola_support_wrench_audit import FRONT_SUFFIX, resolved_impulses, summarize, window


def contact(other, impulse, normal, gap=.0, *, bottle_first=True, point=(0., 0., .10)):
    sign = 1 if bottle_first else -1
    names = [FRONT_SUFFIX, other]
    return dict(body_order=names[::sign], points=[dict(world_m=point,
                impulse_on_first_ns=(sign * np.asarray(impulse)).tolist(),
                normal_world=(sign * np.asarray(normal)).tolist(), separation_m=gap)])


class SupportWrenchAuditTest(unittest.TestCase):
    def test_contact_order_does_not_invert_support_and_lateral_is_not_floor(self):
        records = [
            contact("mixed_shelf", [0., 0., .01], [0., 0., 1.]),
            contact("mixed_shelf", [0., 0., .01], [0., 0., 1.], bottle_first=False),
            contact("mixed_shelf", [0., .03, 0.], [0., 1., 0.], gap=.025),
        ]
        evidence = list(resolved_impulses(records, np.array([0., 0., 1.])))
        self.assertEqual([r[0] for r in evidence], ["near_upward_shelf", "near_upward_shelf", "lateral_shelf"])
        np.testing.assert_array_equal(evidence[0][2], evidence[1][2])

    def test_signed_moment_distinguishes_axial_spin_from_righting(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        row = dict(shelf_world=np.eye(4), actors_shelf=dict(front=pose), contacts=[
            contact("r_gripper_finger_link", [0., 0., .01], [0., 0., 1.], point=[.15, 0., 0.]),
            contact("l_gripper_finger_link", [0., 0., .01], [0., 0., 1.], point=[0., .15, 0.]),
        ])
        result = summarize([row], .01)
        np.testing.assert_allclose(result["right_pad"]["mean_moment_righting_and_axial_nm"], [.15, 0.])
        np.testing.assert_allclose(result["left_pad"]["mean_moment_righting_and_axial_nm"], [0., .15])

    def test_gap_rejects_whole_window(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            window(dict(rows=[dict(substep=5), dict(substep=7)]), 5, 7)
