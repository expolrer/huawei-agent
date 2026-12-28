import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from recovery import Rejected
from wine_neck_handoff29 import (JAW_STEP, archived_single_pad, axial_relocation_audit, common_jaw_path,
                                 contact_lateral_offset, contact_on_bottle, neck_interval, pad_roll_candidates,
                                 raise_along_profile, split_raise_distances, transverse_rotation)


class NeckHandoffTest(unittest.TestCase):
    def test_split_lift_covers_the_full_required_neck_relocation(self):
        stages = split_raise_distances(.010914)
        self.assertEqual(len(stages), 6)
        self.assertLessEqual(max(stages), .002)
        self.assertAlmostEqual(sum(stages), .010914)
        for invalid in (float("nan"), 0., .020):
            with self.assertRaises(Rejected):
                split_raise_distances(invalid)

    def test_lateral_contact_correction_is_bounded_and_does_not_change_endpoint(self):
        p = np.eye(4)
        p[:3, 3] = [.00008, -.0004, .0005]
        axis = np.array([1., 0., 0.])
        origin = np.zeros(3)
        np.testing.assert_allclose(contact_lateral_offset(p, origin, origin, axis, 6.), [-.00008, 0, 0])
        np.testing.assert_allclose(contact_lateral_offset(p, origin, origin, axis, 16.), [-.00004, 0, 0])
        p[0, 3] = -.001
        np.testing.assert_allclose(contact_lateral_offset(p, origin, origin, axis, 6.), [.00012, 0, 0])
        np.testing.assert_array_equal(contact_lateral_offset(p, origin, origin, axis, 24.), origin)

    def test_archived_single_pad_uses_only_a_verified_contact_inside_the_pad(self):
        def row(depth, shallow):
            return dict(palm_verified=shallow, jaw_lateral_m=0., outward_m=depth,
                        first_pad_contact={"r_gripper_finger_link": dict(palm_m=[0., .02, depth], depth_m=.001)})

        terminal = dict(rejected_endpoints=[row(.028, True), row(.002, False), row(.001, True)])
        raised = dict(raise_m=.011, transverse_terminal=dict(candidates=[dict(fraction=.6, terminal=terminal)]))
        active = dict(neck_handoff=dict(raised_band=dict(candidates=[raised])))
        raw = json.dumps(dict(trials=[dict(slot=[4, 1, 1], case="GenericRedWineBottle", impulse="nudge",
                                          active_view=active)])).encode()
        with patch("wine_neck_handoff29.TRANSVERSE_SHA", hashlib.sha256(raw).hexdigest()):
            report = archived_single_pad(SimpleNamespace(read_bytes=lambda: raw))
        self.assertEqual(report["outward_m"], [.001])

    def test_transverse_turn_uses_the_nearest_orientation_across_the_bottle_axis(self):
        optical = np.array([.6, 0., .8])
        bottle = np.array([0., 0., 1.])
        aim = Rotation.from_rotvec(transverse_rotation(optical, bottle)).apply(optical)
        np.testing.assert_allclose(aim, [1., 0., 0.], atol=1e-12)
        with self.assertRaises(Rejected):
            transverse_rotation(bottle, bottle)

    def test_axial_raise_tracks_the_change_in_catalog_radius(self):
        profile = SimpleNamespace(z=np.array([.28, .29, .30, .31]), radius=np.array([.012, .013, .014, .015]))
        h = raise_along_profile(np.eye(4), np.array([0., 0., 1.]), np.array([0., -1., 0.]), .29, profile, .012)
        np.testing.assert_allclose(h[:3, 3], [0., -.0012, .012], atol=1e-12)
        np.testing.assert_array_equal(h[:3, :3], np.eye(3))

    def test_contact_is_classified_in_bottle_coordinates(self):
        profile = SimpleNamespace(z=np.array([0., .22, .25, .28, .30, .31]),
                                  radius=np.array([.036, .036, .026, .013, .014, .012]))
        neck = neck_interval(profile, .29)
        self.assertEqual(neck, (.28, .31))
        bottle_from_palm = np.eye(4)
        bottle_from_palm[2, 3] = .19
        row = contact_on_bottle([.03, 0., .03], bottle_from_palm, profile, neck)
        self.assertEqual(row["region"], "below_narrow_neck")
        self.assertAlmostEqual(row["axial_height_m"], .22)

    def test_raising_into_neck_rejects_loss_of_existing_palm_contact(self):
        direct = dict(anchor_height_m=.291, neck_interval_m=[.27, .31], hypotheses=[
            dict(finger_witnesses={"r_gripper_finger_link": dict(first=dict(axial_height_m=h))})
            for h in (.241, .243, .245)])
        row = axial_relocation_audit(direct)
        self.assertEqual(row["status"], "axial_shift_cannot_preserve_neck_support")
        self.assertAlmostEqual(row["required_raise_m"], .031)
        self.assertAlmostEqual(row["available_neck_raise_m"], .017)

    def test_pad_roll_direction_is_set_by_the_offending_side(self):
        for side in (1., -1.):
            angles = pad_roll_candidates(np.zeros(3), [[0., side * .04, .028]])
            self.assertTrue(angles)
            self.assertTrue(all(side * angle > 0. and depth <= .024 for angle, depth, _ in angles))

    def test_joint_axis_uses_both_components_of_the_first_contact(self):
        anchor = np.array([.0336, .0102, -.0341])
        points = [[-.0111, .0386, .029]]
        self.assertFalse(pad_roll_candidates(anchor, points))
        rows = pad_roll_candidates(anchor, points, coupled_axis=True)
        self.assertTrue(rows)
        angle, depth, axis = rows[0]
        self.assertGreater(angle, 0.)
        self.assertLessEqual(depth, .024)
        np.testing.assert_allclose(np.dot(np.array(points[0]) - anchor, axis), 0., atol=1e-12)

    def test_closure_never_increases_either_opening(self):
        path = common_jaw_path([.0481, .048], .015)
        self.assertTrue(np.all(np.diff(path, axis=0) < 0.))
        self.assertLessEqual(float(np.max(-np.diff(path, axis=0))), JAW_STEP + 1.e-12)
        np.testing.assert_allclose(path[-1], [.015, .015], atol=1.e-12)
        np.testing.assert_array_equal(path[1:, 0], path[1:, 1])

    def test_closure_must_approach_a_valid_common_endpoint(self):
        for end in (-.1, .049, float("nan")):
            with self.assertRaises(Rejected):
                common_jaw_path([.048, .048], end)
