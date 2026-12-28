import unittest

import numpy as np
import trimesh

from recovery import Rejected
from wine_landing29 import candidate_floor_heights, release_floor_gate, separating_pad_load


class WineLandingTest(unittest.TestCase):
    def test_lip_gate_rejects_motion_or_blind_return(self):
        from full_shelf_recipe_close96 import lip_stages,rear_quiet,lip_decision
        blocked = dict(measurement=dict(checks=[dict(gap_m=-.003)]*3))
        quiet = [[0.]*6]*5
        self.assertEqual(lip_decision(quiet,[blocked]*5),"occupied")
        self.assertEqual(lip_decision(quiet[:-1]+[None],[blocked]*5),"observe")
        uncertain = dict(measurement=dict(checks=[dict(gap_m=-.001)]*3))
        self.assertEqual(lip_decision(quiet,[blocked]*4+[uncertain]),"recheck_path")
        self.assertEqual(lip_decision(quiet,[blocked]*4+[dict(measurement={})]),"recheck_path")
        self.assertTrue(rear_quiet([[0.]*6]*5))
        self.assertFalse(rear_quiet([[0.]*6]*4+[None]))
        self.assertFalse(rear_quiet([[0.]*6]*4+[[0.]*5+[.0006]]))
        route=np.zeros((6,7))
        samples=np.tile(np.eye(4),(6,1,1))
        samples[:,1,3]=np.arange(6)*.003
        samples[3,2,3]=.02
        self.assertEqual(lip_stages(route,samples,2,.009,.05)[0][1],3)
        with self.assertRaises(Rejected):
            lip_stages(route,samples,2,.04,.05)

    def test_observed_rear_envelope_rejects_tilt_and_missing_views(self):
        from types import SimpleNamespace
        from rear_depth_fusion_audit import return_clearance
        model = SimpleNamespace(z=np.array([0.,.1]), radius=np.array([.027,.027]))
        home = [1.,-.225]
        fit = dict(origin_m=[1.,-.168,1.],upright=[0.,0.,1.])
        rows = {k:dict(fit=fit.copy()) for k in ("0.0","-0.0003","0.0003")}
        estimate = dict(deck_sensitivity=rows)
        self.assertEqual(return_clearance(estimate,model,home)["status"],"rear_separated")
        narrow_top = SimpleNamespace(z=np.array([0.,.005,.015,.1]),radius=np.array([.027,.027,.01,.01]))
        for row in rows.values():
            row["fit"]["upright"] = [0.,-.037,np.sqrt(1-.037**2)]
        self.assertEqual(return_clearance(estimate,narrow_top,home)["status"],"rear_separated")
        rows["0.0003"]["fit"]["upright"] = [0.,-.037,np.sqrt(1-.037**2)]
        self.assertEqual(return_clearance(estimate,model,home)["status"],"rear_clearance_unconfirmed")
        del rows["0.0003"]
        self.assertEqual(return_clearance(estimate,model,home)["status"],"rear_unresolved")

    def test_home_rechecks_live_rear_bottle_even_after_static_pass(self):
        from unittest.mock import Mock
        from wine_landing29 import require_home_endpoint
        scene = Mock()
        pose = np.eye(4)
        home = np.array([1.081521, -.225145])
        saved = []
        def check(p):
            saved.append(p.copy())
            return []
        scene.contacts.side_effect = check
        require_home_endpoint(scene, pose, home, 8, {})
        np.testing.assert_allclose([p[2,3] for p in saved], 0.)
        np.testing.assert_allclose(saved[-1][:2,3], home+[0.,.001])
        np.testing.assert_allclose(saved[0][1,0], np.sin(np.deg2rad(8)))
        for index, depth in [(0,.0028747),(4,.00001)]:
            audit = {}
            hit = dict(obstacle="rear",depth_m=depth)
            scene.contacts.side_effect = [[hit] if i == index else [] for i in range(5)]
            with self.assertRaisesRegex(Rejected,"endpoint envelope"):
                require_home_endpoint(scene, pose, home, 8, audit)
            self.assertEqual(audit["endpoint_checks"][index]["hits"],[hit])
        np.testing.assert_array_equal(pose,np.eye(4))

    def test_return_target_requires_original_multi_view_agreement(self):
        from unittest.mock import patch
        from wine_landing29 import home_from_views
        nominal = np.array([[1.,-.256,1.],[1.06,-.192,1.15]])
        def observed(points):
            views = {str(i):dict(pre=dict(origin_m=[x,y,1.])) for i,(x,y) in enumerate(points)}
            with patch("short_bottle_upright_audit.compare_upright", return_value=dict(views=views)):
                return home_from_views({}, nominal, None)
        np.testing.assert_allclose(observed([(1.03,-.2251),(1.0302,-.2249)]),[1.0301,-.2251])
        views = {str(y):dict(pre=dict(origin_m=[1.03,y,1.])) for y in [-.2251,-.2249]}
        with patch("short_bottle_upright_audit.compare_upright", return_value=dict(views=views)):
            np.testing.assert_allclose(home_from_views({}, nominal, None, return_bounds=True),
                                       [[1.028,1.032],[-.2251,-.2249]])
            np.testing.assert_allclose(home_from_views({}, nominal, None, placement=True),
                                       [[1.01,1.05],[-.235,-.215]])
        for invalid in [[(1.03,-.225)], [(1.03,-.225),(1.03,-.223)],
                        [(1.034,-.225),(1.034,-.225)],[(1.03,np.nan),(1.03,-.225)]]:
            with self.assertRaises(Rejected):
                observed(invalid)

    def setUp(self):
        self.mesh = trimesh.creation.box([.06, .06, .31])
        self.mesh.apply_translation([0., 0., .155])

    def test_hover_checks_lowering_range(self):
        pose = np.eye(4)
        pose[2, 3] = .004
        drop, _ = candidate_floor_heights(pose, 0., self.mesh)
        self.assertAlmostEqual(drop, .004)
        with self.assertRaises(Rejected):
            candidate_floor_heights(pose, -.006, self.mesh)

    def test_contact_search_avoids_air_gap_and_respects_six_mm_limit(self):
        pose = np.eye(4)
        pose[2, 3] = .00512
        _, trials = candidate_floor_heights(pose, 0., self.mesh, seek_support=True)
        np.testing.assert_allclose(trials, [.00527, .00512])
        pose[2, 3] = .00599
        _, trials = candidate_floor_heights(pose, 0., self.mesh, seek_support=True)
        np.testing.assert_allclose(trials, [.00599])

    def test_foot_loaded_inside_is_required(self):
        pose = np.eye(4)
        pose[1, 3] = .015
        self.assertGreater(min(release_floor_gate(pose, self.mesh, 0., 0.)["com_margin_m"]), .002)
        pose[1, 3] = -.005
        with self.assertRaises(Rejected):
            release_floor_gate(pose, self.mesh, 0., 0.)

    def test_pad_can_separate_at_a_different_time_but_never_recontact(self):
        left = ("bottle", "l_gripper_finger_link")
        right = ("bottle", "r_gripper_finger_link")
        loads = separating_pad_load(None, {left: .001, right: .002}, "bottle")
        loads = separating_pad_load(loads, {right: .0015}, "bottle")
        with self.assertRaises(Rejected):
            separating_pad_load(loads, {right: .0014, left: .0002}, "bottle")
        self.assertEqual(separating_pad_load(loads, {}, "bottle"), {})
