import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from recovery import Rejected
from short_bottle_shoulder_fusion import band_evidence, distinct_points
from short_bottle_upright_push import lateral_recenter, stable_pair
from supported_can_roll96 import supported_poses


class RecoveryObservationTest(unittest.TestCase):
    def test_water_cannot_rock_through_opposite_equal_tilts(self):
        def reading(angle):
            axis = Rotation.from_euler("y", angle, degrees=True).as_matrix()[:, 2]
            return dict(status="upright_geometry_consistent", median_origin_delta_m=[.0035, 0., 0.],
                        absolute_tilt_deg_range=[abs(angle)] * 2,
                        views={k: dict(post=dict(upright=axis)) for k in ("head", "right_head", "wrist")})
        self.assertFalse(stable_pair(reading(3), reading(-3), check_axis=True))
        self.assertTrue(stable_pair(reading(3), reading(3.1), check_axis=True))
        self.assertFalse(stable_pair(reading(3), dict(reading(3), views={}), check_axis=True))

    def test_settling_gate_cannot_pass_single_or_moving_readback(self):
        row = dict(status="upright_geometry_consistent", median_origin_delta_m=[.0035, 0., 0.],
                   absolute_tilt_deg_range=[1., 1.2])
        self.assertTrue(stable_pair(row, row))
        self.assertFalse(stable_pair(row, dict(row, status="upright_identity_or_pose_unresolved")))
        self.assertFalse(stable_pair(row, dict(row, median_origin_delta_m=[.0025, 0., 0.])))

    def test_recenter_uses_measured_displacement_not_scene_truth(self):
        pose = dict(origin_m=[1.0035, -.2, .5], upright=[0., 0., 1.])
        observation = dict(status="upright_geometry_consistent", median_origin_delta_m=[.0035, 0., 0.],
                           absolute_tilt_deg_range=[1., 1.2], views={"head": {"post": pose}})
        initial, delta = lateral_recenter(observation, .145)
        np.testing.assert_allclose(initial[:3, 3] + delta, [1., -.2, .5])
        with self.assertRaisesRegex(Rejected, "tipped-object"):
            lateral_recenter(dict(observation, absolute_tilt_deg_range=[2., 6.]), .145)
        with self.assertRaisesRegex(Rejected, "correction window"):
            lateral_recenter(dict(observation, median_origin_delta_m=[.0002, 0., 0.]), .145)

    def test_water_pilot_preserves_depth_in_lateral_geometry(self):
        pose = dict(origin_m=[-.036, -.223, .58], upright=[0., 0., 1.])
        observation = dict(status="upright_geometry_consistent", median_origin_delta_m=[.00365, -.00247, .00005],
                           absolute_tilt_deg_range=[1.1, 1.3], views={"head": {"post": pose}})
        with self.assertRaises(Rejected):
            lateral_recenter(observation, .231)
        initial, delta = lateral_recenter(observation, .231, water_dry=True)
        np.testing.assert_allclose(delta, [-.00365, 0., 0.])
        np.testing.assert_allclose(initial[:3, 3] + delta, [-.03965, -.223, .58])
        with self.assertRaises(Rejected):
            lateral_recenter(dict(observation, absolute_tilt_deg_range=[1.1, 3.2]), .231, water_dry=True)

    def test_shallow_geometry_roll_keeps_bottom_on_deck_without_reusing_roll_admission(self):
        a = np.linspace(0., 2. * np.pi, 32, endpoint=False)
        ring = np.c_[.028 * np.cos(a), .028 * np.sin(a)]
        surface = np.vstack([np.c_[ring, np.full(len(ring), z)] for z in (0., .12, .231)])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("x", 3., degrees=True).as_matrix()
        pose[2, 3] -= float((surface @ pose[2, :3]).min())
        with self.assertRaises(Rejected):
            list(supported_poses(pose, surface, 0., 1, rolling_contact=True))
        path = list(supported_poses(pose, surface, 0., 1, rolling_contact=True, shallow_geometry=True,
                                    max_step_deg=.2))
        np.testing.assert_allclose(path[-1][0][:3, 2], [0., 0., 1.], atol=1e-9)
        for state, _ in path:
            self.assertAlmostEqual(float((surface @ state[2, :3] + state[2, 3]).min()), 0., places=8)

    def test_duplicate_view_does_not_qualify_axial_contact(self):
        field = dict(origin_m=np.zeros(3), upright=np.array([0., 0., 1.]))
        length = .145
        center = .81 * length
        dz = np.r_[np.linspace(-.011, -.003, 6), [.003, .006, .009], [.014, .016, .018]]
        pts = np.c_[np.zeros(len(dz)), np.zeros(len(dz)), center + dz]
        reference = band_evidence(distinct_points(np.vstack([pts, pts + [0., 0., .0001]])), field, length)
        self.assertFalse(reference["0.81"]["axial_gate"])
        new = np.vstack([pts, [0., 0., center + .011]])
        self.assertTrue(band_evidence(distinct_points(new), field, length)["0.81"]["axial_gate"])
