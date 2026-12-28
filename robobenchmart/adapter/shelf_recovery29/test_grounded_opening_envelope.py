import unittest
from unittest.mock import patch

import numpy as np

from grounded_release_fixture29 import (
    check_live_opening, checked_trigger_prefix, entry_local_clearance, entry_pause_acceleration,
    grounded_loaded_lift, retime_entry_by_joint_motion,
    review_slow_entry, separating_mesh_load,
)
from recovery import Rejected


class PadTranslationTest(unittest.TestCase):
    def test_live_contact_cannot_credit_other_pairs_or_regained_contacts(self):
        from wine_landing29 import separating_pad_load, pad_start
        with self.assertRaises(Rejected):
            separating_pad_load(pad_start("can",False),{},"can")
        start=pad_start("can",True)
        empty=separating_pad_load(start,{},"can")
        self.assertEqual(empty,{})
        finger=next(iter(start))
        for previous,pair,depth in [(empty,finger,.0001),(start,("arm","shelf"),0.),
                                    (start,("finger","neighbor"),0.),(start,finger,.0031)]:
            with self.assertRaises(Rejected):
                separating_pad_load(previous,{pair:depth},"can")

    def test_encoder_credit_is_bilateral_and_bounded(self):
        from full_shelf_recipe_close96 import encoder_reserve,require_pad_floor
        q = np.array([[.027,.028]]*4+[[.028,.029]])
        path,floors,retained = encoder_reserve(q,np.array([1,.5,.2,0,0]),
                                             np.array([1,1,1,1,0]),.0275,.000436)
        self.assertIsNone(floors[1])
        np.testing.assert_allclose(path[2]-q[2],.000060)
        np.testing.assert_allclose(path[3]-q[3],.000090)
        self.assertIsNone(floors[-1])
        self.assertEqual(retained[-1],0)
        require_pad_floor(path[2],floors[2])
        for shift in [[-1e-6,0],[0,-1e-6],[0,np.nan]]:
            with self.assertRaises(Rejected):
                require_pad_floor(path[2]+shift,floors[2])

    def test_free_balance_preserves_normal_and_limits(self):
        from full_shelf_recipe_close96 import unloaded_balance
        normal = np.eye(2,7)
        travel = np.array([-.002,-.0005,0,.0002,.002])
        retained = np.array([1,.8,.6,.6,0])
        lateral = np.array([.0002,0,.0007,0,-.0006,0,.00032])
        old = np.zeros((5,7))
        path = unloaded_balance(normal,lateral,retained,travel,old)
        np.testing.assert_allclose(path@normal.T,0,atol=1e-10)
        self.assertLessEqual(np.max(abs(path[3]+lateral*.6)),.00019)
        self.assertAlmostEqual(path[3,6]+lateral[6]*.6,0,places=12)
        np.testing.assert_allclose(path[[0,-1]],0)
        with self.assertRaises(Rejected):
            unloaded_balance(normal,lateral*3,retained,travel,old)

    def test_delayed_relaxation_preserves_waypoints_and_pad_rates(self):
        from full_shelf_recipe_close96 import compliant_pad_profile,release_envelope
        pads = np.array([.027215445414185524,.028255773708224297])
        args = (-.17258495611173444,pads,[[pads.mean()]*2,[.044151969254016876]*2],.05)
        original = release_envelope(*args)[0]
        drives = release_envelope(*args,delayed=True)[0]
        self.assertTrue(np.isin(original,drives).all())
        upper = np.searchsorted(.02+.03*original,pads.mean()+.00009)
        k = np.searchsorted(drives,original[upper])
        self.assertAlmostEqual(drives[k]-drives[k-1],.84*(original[upper]-original[upper-1]))
        self.assertTrue(np.all(np.diff(drives)>0))
        self.assertLessEqual(np.max(np.diff(drives[k:]))*.03,.00004+1e-12)
        with self.assertRaises(Rejected):
            compliant_pad_profile(original,pads,.05,delayed=True)
        offsets,guard,pred = compliant_pad_profile(drives,pads,.05,delayed=True)
        self.assertEqual(len(offsets),len(drives)+48)
        self.assertLess(np.max(abs(np.diff(offsets[-49:]))),.000022)
        np.testing.assert_allclose(guard[-49:],np.tile(args[2][-1],(49,1)))
        self.assertAlmostEqual(offsets[141],-.00037,delta=.00001)
        for curve in (guard,pred):
            self.assertLessEqual(np.max(abs(np.diff(curve,axis=0))),.00008)
            np.testing.assert_allclose(curve[-1],args[2][-1])
        self.assertEqual(offsets[-1],0)

    def test_contact_return_within_one_command(self):
        from audit_seated_release import pad_transitions
        rows = [dict(tick=i+12,pad_guard_contacts_audit_only=list(active),
                     pad_peak_ns_audit_only={"l":0.,"r":.001},actor_pose_slot=np.eye(4),
                     jaws_m_audit_only=[.02,.02],on_deck_support=True)
                for i,active in enumerate(["lr","r","lr","r","",""])]
        audit = pad_transitions(rows)
        self.assertEqual(audit["events"][1]["gained"],["l"])
        self.assertEqual(audit["events"][1]["substep"],3)
        self.assertEqual(audit["final_free_ticks"],2)
        self.assertIsNone(pad_transitions([{}]))
        with self.assertRaises(ValueError):
            pad_transitions(rows[::2])

    def test_external_impulse_and_static_comparison(self):
        from audit_seated_release import comparison_evidence
        trial = {"imposed_disturbance":[{"impulse_shelf_ns":[.08,0,0]}]}
        report = {"deck_comparison":{"legacy_exceedances":2}}
        rows = [dict(phase="release",raw_deck_max_ns_audit_only=.016,
                     legacy_point_exceeded=True,pad_guard_contacts_audit_only=list(pair))
                for pair in ("lr","l")]
        audit = comparison_evidence(trial,report,rows)
        self.assertEqual(audit["disturbance_source"],"external_impulse")
        self.assertTrue(audit["diagnostic_only"])
        self.assertEqual(audit["exceedances_by_phase_and_pad_count"],{"release:2":1,"release:1":1})
        with self.assertRaises(ValueError):
            comparison_evidence(trial,report,rows[:1])

    def test_deck_sample_sign_and_frame(self):
        from full_shelf_recipe_close96 import deck_point_samples
        from types import SimpleNamespace as NS
        point = NS(position=[2.,1.,3.],normal=[0.,0.,-1.],impulse=[1.,0.,-2.])
        contact = NS(bodies=[NS(name="deck"),NS(name="bottle")],points=[point])
        frame = np.array([[0.,-1.,0.,1.],[1.,0.,0.,-2.],[0.,0.,1.,0.],[0.,0.,0.,1.]])
        row, = deck_point_samples(contact,{"bottle"},frame)
        np.testing.assert_allclose(row["xyz_m"],[0.,0.,3.])
        np.testing.assert_allclose(row["normal"],[0.,0.,1.])
        np.testing.assert_allclose(row["impulse_ns"],[0.,-1.,2.])
        with self.assertRaises(ValueError):
            deck_point_samples(contact,{"missing"},frame)

    def test_reported_support_distribution(self):
        from audit_seated_release import support_distribution
        point = dict(impulse_ns=[.012,0.,.016],normal=[0.,0.,1.])
        row = dict(deck_vectors_audit_only=[point,point],raw_deck_points_audit_only=2,
                   raw_deck_max_ns_audit_only=.02,pad_guard_contacts_audit_only=["l"],tick=12)
        result = support_distribution([row])["1"]
        self.assertAlmostEqual(result["mean_peak_share"],.5)
        self.assertAlmostEqual(result["tangent_ns"],.012)
        self.assertEqual(result["over_limit"],1)
        with self.assertRaises(ValueError):
            support_distribution([dict(row,raw_deck_max_ns_audit_only=.011)])
        self.assertIsNone(support_distribution([{}]))

    def test_shoulder_requires_agreeing_views(self):
        from short_bottle_upright_push import shoulder_reference
        def view(x):
            return dict(post=dict(origin_m=[x,-.2,1.38],upright=[0.,0.,1.]))
        data = dict(status="upright_geometry_consistent",absolute_tilt_deg_range=[0.,0.],
                    views=dict(head=view(1.),right_head=view(1.002)),median_origin_delta_m=[0.,0.,0.])
        self.assertAlmostEqual(shoulder_reference(data)[0,3],1.001)
        data["views"]["right_head"] = view(1.004)
        with self.assertRaises(Rejected):
            shoulder_reference(data)
        del data["views"]["head"]
        with self.assertRaises(Rejected):
            shoulder_reference(data)

    def test_empty_entry_requires_unchanged_preview(self):
        from short_bottle_upright_push import check_shoulder_prefix
        proof = dict(status="shoulder_offset_geometry_only",arm_commands=0,first_touch_index=44,
                     last_touch_index=58,empty_entry_rad=[[0.]*7],route_rad=[[1.]*7],visual_pose=np.eye(4))
        check_shoulder_prefix(proof,proof)
        for change in (dict(first_touch_index=45),dict(route_rad=[[1.]*7]*2),
                       dict(empty_entry_rad=[[float("nan")]*7]),dict(visual_pose=np.eye(4)*1.001)):
            with self.assertRaises(Rejected):
                check_shoulder_prefix(proof,dict(proof,**change))

    def test_probe_can_reverse_at_any_command(self):
        from short_bottle_upright_push import reversible_touch_path
        path = reversible_touch_path(np.array([[0.]*7,[.0006]*7,[.0002]*7]),.05)
        for i in range(1,len(path)):
            full = np.vstack([path[0],path[:i+1],path[:i][::-1],path[0]])
            self.assertLessEqual(np.max(abs(np.diff(full,n=2,axis=0)))/.05**2,.25)
        with self.assertRaises(Rejected):
            reversible_touch_path(np.array([[0.]*7,[.01]*7]),.05)

    def test_pad_relaxation_reserves_common_mode(self):
        from full_shelf_recipe_close96 import compliant_pad_profile
        pads = np.array([.027215,.028255])
        targets = np.linspace(.015,.044,370)
        drives = (targets-.02)/.03
        offsets,guard,forecast = compliant_pad_profile(drives,pads,.05)
        np.testing.assert_allclose(guard[0],pads)
        np.testing.assert_allclose(guard[-1],targets[-1])
        np.testing.assert_allclose(offsets[:370]+(guard[:370,0]-guard[:370,1])/2,
                                   (pads[0]-pads[1])/2)
        self.assertTrue(np.all(forecast>=guard))
        self.assertAlmostEqual(guard[119].mean(),pads.mean())
        self.assertAlmostEqual(forecast[119].mean()-pads.mean(),.00011,delta=.00001)
        self.assertEqual(offsets[-1],0)
        self.assertLessEqual(np.max(abs(np.diff(forecast,axis=0))),.00008)
        with self.assertRaises(Rejected):
            compliant_pad_profile(drives,pads[::-1],.05)

    def test_static_credit_requires_continuous_support(self):
        from full_shelf_recipe_close96 import supported_deck_probe
        prior = [.01500126]*5
        credit = supported_deck_probe(.01500126,.03092,0,prior)
        self.assertLessEqual(credit,.01500126)
        for args in [(.01501,.008,0,[0]+prior[1:]),(.031,.031,0,prior),
                     (.017,.049,0,prior),(.018,.03,-.004,prior),
                     (.018,.03,0,[.001]*5),(.015,.03,np.nan,prior)]:
            with self.assertRaises(Rejected):
                supported_deck_probe(*args)

    def test_tangent_preload_leaves_jaw_axis_and_height_unchanged(self):
        from full_shelf_recipe_close96 import tangent_preload
        jac = np.eye(3,7)
        x,y,z = np.eye(3)
        correction = tangent_preload(jac,x,z,[1,.75,.5,0])
        np.testing.assert_allclose(correction[[0,-1]],0)
        np.testing.assert_allclose(correction[:,[0,2]],0,atol=1e-12)
        self.assertTrue(correction[2,3]>0>correction[2,4])
        self.assertLessEqual(np.max(abs(correction)),.0004)
        for w in ([1,1.1,0],[1,.5],[1,np.nan,0]):
            with self.assertRaises(Rejected):
                tangent_preload(jac,x,z,w)
        with self.assertRaises(Rejected):
            tangent_preload(jac,x,x,[1,0])

    def test_redundant_axis_splits_motion(self):
        from full_shelf_recipe_close96 import pad_axis_translation
        def pose(q):
            return np.array([q[0]+q[3],q[1],q[2]]),np.eye(3)
        delta = pad_axis_translation(np.zeros(7),np.eye(3)[0],pose,{})
        np.testing.assert_allclose(delta,[.0003,0,0,.0003,0,0,0],atol=1e-12)
        audit = {}
        loaded = pad_axis_translation(np.zeros(7),np.eye(3)[0],pose,audit,loaded=True)
        np.testing.assert_allclose(pose(loaded)[0],pose(delta)[0],atol=1e-10)
        self.assertLess(loaded[4],0)
        self.assertLess(audit["pad_tilt_rad"],.001)

    def test_phased_preload_oblique_axis(self):
        from full_shelf_recipe_close96 import tangent_preload
        jac = np.array([[.014,-.152,.142,-.23,.075,-.14,0],
                        [.862,.129,-.195,.495,-.131,.107,0],
                        [0,-.55,.493,.211,.098,.249,-.001]])
        axes = np.array([[.601,-.799,.007],[0,0,1]])
        path = tangent_preload(jac,*axes,np.linspace(1,0,501))
        np.testing.assert_allclose(path @ jac.T @ axes.T,0,atol=1e-12)
        np.testing.assert_array_equal(path[[0,-1]],0)
        self.assertGreater(path[229,3],.0002)
        self.assertLess(path[229,4],-.00025)
        self.assertLessEqual(np.max(abs(path)),.0004)
        w = np.r_[np.linspace(1,0,501),np.zeros(10)]
        keep = np.r_[np.ones(501),np.linspace(1,0,10)]
        late = tangent_preload(jac,*axes,w,clearance=keep)
        np.testing.assert_allclose(late @ jac.T @ axes.T,0,atol=1e-12)
        np.testing.assert_allclose(late[:200],path[:200])
        self.assertGreater(late[500,3],.00033)
        self.assertLess(late[500,4],-.00035)
        np.testing.assert_allclose(late[500],late[320])
        np.testing.assert_array_equal(late[-1],0)
        self.assertLessEqual(np.max(abs(late)),.0004)
        with self.assertRaises(Rejected):
            tangent_preload(jac,*axes,w,clearance=w)

    def test_reject_tilt_and_unreachable_axis(self):
        from full_shelf_recipe_close96 import pad_axis_translation
        from scipy.spatial.transform import Rotation
        def pose(q):
            return np.array([q[0],q[1],0]),Rotation.from_rotvec([0,0,3*q[0]]).as_matrix()
        for axis in np.eye(3)[[0,2]]:
            with self.assertRaises(Rejected):
                pad_axis_translation(np.zeros(7),axis,pose,{})

    def test_brake_tilt_without_losing_translation(self):
        from full_shelf_recipe_close96 import pad_axis_translation
        from scipy.spatial.transform import Rotation
        def pose(q):
            return q[:3],Rotation.from_rotvec([0,0,3*q[0]+q[3]]).as_matrix()
        audit = {}
        delta = pad_axis_translation(np.zeros(7),np.eye(3)[0],pose,audit)
        self.assertAlmostEqual(delta[3],-.0009)
        self.assertLess(audit["pad_error_m"],1e-10)
        self.assertLess(audit["pad_tilt_rad"],.001)


class Check:
    label = "target"
    indices = np.arange(7)
    jaws = [7, 8]

    def __init__(self, contact_mode):
        self.world = self
        self.mode = contact_mode

    def place(self, pose, q):
        self.pose = pose.copy()
        self.q = q.copy()

    def contact_depths(self):
        jaws = self.q[7]
        l = ("l_gripper_finger_link", "target")
        r = ("r_gripper_finger_link", "target")
        if jaws > .040:
            if self.mode == "new":
                return {r: .0002}
            return {}
        if self.mode == "one" or self.pose[0, 3] < 0.:
            return {l: .0003}
        return {l: .0003, r: .0002}


class OpeningEnvelopeTests(unittest.TestCase):
    def run_check(self, case):
        client, example = Check(case), {}
        actual = np.r_[np.zeros(7), [.038, .038]]
        with patch("grounded_release_fixture29.contact_depths", lambda world: world.contact_depths()), patch(
                "grounded_release_fixture29.verify_sweep") as swept:
            check_live_opening(client, np.eye(4), actual, np.zeros(7), np.array([[.038, .038], [.043, .043]]),
                               .043, np.zeros((2, 7)), example)
        return example, swept.call_count

    def test_safety_checks_each_pose_and_arm_sample(self):
        report, swept = self.run_check("safe")
        self.assertEqual(len(report["pose_trials"]), 9)
        self.assertEqual(swept, 27)
        self.assertEqual(report["bilateral_geometry_witnesses"], 18)

    def test_unilateral_everywhere_is_not_a_bilateral_witness(self):
        with self.assertRaisesRegex(Rejected, "no plausible"):
            self.run_check("one")

    def test_opening_cannot_add_a_finger_contact(self):
        with self.assertRaisesRegex(Rejected, "adds, deepens, or regains"):
            self.run_check("new")

    def test_feature_depth_jump_is_allowed_only_with_decreasing_part_overlap(self):
        finger = "r_gripper_finger_link"
        pair = (finger, "target")
        initial = {finger: [dict(metric="area", value=96.), dict(metric="area", value=0.)]}
        unloading = {finger: [dict(metric="area", value=94.), dict(metric="area", value=0.)]}
        hits, retained = separating_mesh_load({pair: .0012}, {pair: .00177}, initial, unloading, {pair})
        self.assertEqual(hits[pair], .00177)
        self.assertEqual(retained[finger][0]["value"], 94.)
        with self.assertRaisesRegex(Rejected, "increases"):
            separating_mesh_load(hits, hits, retained, initial, {pair})
        with self.assertRaisesRegex(Rejected, "ceiling"):
            separating_mesh_load(hits, {pair: .0031}, initial, unloading, {pair})
        with self.assertRaisesRegex(Rejected, "adds or regains"):
            separating_mesh_load({}, hits, retained, unloading, {pair})


class StagingProofTests(unittest.TestCase):
    def test_coupled_clearance_and_restoration(self):
        from wine_landing29 import audit_coupled_opening
        for mode,expected in (("safe","opening_audit_clear"),("new","opening_audit_rejected"),
                              ("one","opening_audit_rejected")):
            checker = Check(mode)
            q = np.r_[np.zeros(7), .038, .0385]
            with patch("wine_landing29.contact_depths",lambda world:world.contact_depths()):
                proof = audit_coupled_opening(checker,np.eye(4),q,.5,.043,.05)
            self.assertEqual(proof["status"],expected)
            self.assertEqual(proof["simulated_commands"],0)
            np.testing.assert_array_equal(checker.q,q)
            if mode == "safe":
                self.assertEqual(len(proof["checks"]),4)

    def hover(self):
        return dict(status="yogurt_held_hover",bridge_sha="bridge",return_sha="turn",
                    return_trace=[{side:dict(passes_grasp_check=True, force_n=12.)
                                   for side in ("left","right")} for _ in range(3)])

    def test_live_hover_cannot_skip_mid_trace_loss(self):
        from full_shelf_recipe_close96 import verify_current_hover
        verify_current_hover(self.hover())
        for side in ("left","right"):
            report = self.hover()
            report["return_trace"][1][side]["passes_grasp_check"] = False
            with self.assertRaises(Rejected):
                verify_current_hover(report)
        with self.assertRaises(Rejected):
            verify_current_hover(dict(self.hover(),return_trace=[]))

    def test_live_hover_contact_force_window(self):
        from full_shelf_recipe_close96 import verify_current_hover
        for force in (.349,50.001,np.nan):
            report = self.hover()
            report["return_trace"][1]["left"]["force_n"] = force
            with self.assertRaises(Rejected):
                verify_current_hover(report)

    def probe(self, reject_fixed=False):
        from wine_landing29 import contact_conditioned_screen
        q = np.r_[np.zeros(7), .027, .028]
        before = q.copy()
        paths = []
        for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]:
            samples = np.repeat(np.eye(4)[None],5,axis=0)
            samples[:,:2,3] = np.array([dx,dy])*.001
            paths.append(samples)
        def check(_, start, poses, *args, fixed_error_sweep):
            if fixed_error_sweep:
                np.testing.assert_array_equal(start,q)
                status = "rejected" if reject_fixed else "fixed_error_clearance_only"
            else:
                self.assertAlmostEqual(start[7]+start[8],.0545)
                status = "grounded_release_geometry_checked"
            return dict(status=status,hypotheses=[dict(settling_poses=len(poses[0]))],
                        opening_jaws_m=[[.05,.05]])
        with patch("wine_landing29.pad_axes",return_value=np.array([[1,0,0],[-1,0,0]])), patch(
                "wine_landing29.screen_deck_release",side_effect=check):
            proof = contact_conditioned_screen(Check("safe"),q,paths,None,None,None,0,0,
                                               audit_pad_envelope=True)
        np.testing.assert_array_equal(q,before)
        return proof

    def test_staging_is_not_opening_authority(self):
        from full_shelf_recipe_close96 import checked_landing_row
        proof = self.probe()
        self.assertNotIn("opening_jaws_m",proof)
        row = dict(release=proof,lowering_arm_rad=[[0.]*7],drop_m=.004)
        plan = dict(status=proof["status"],attempts=[row])
        self.assertIs(checked_landing_row(plan,stage_only=True),row)
        with self.assertRaises(Rejected):
            checked_landing_row(plan)
        for i in range(10):
            item = proof["variants"].pop(i)
            with self.assertRaises(Rejected):
                checked_landing_row(plan,stage_only=True)
            proof["variants"].insert(i,item)

    def test_fixed_clearance_veto(self):
        self.assertEqual(self.probe(True)["status"],"rejected")


class SlowEntryTests(unittest.TestCase):
    def test_exact_trigger_audit_cannot_send_the_grasp_tail(self):
        route = np.zeros((1781, 7))
        route[:, 0] = np.linspace(0., .8, len(route))
        receipt = dict(exact_arm_commands_rad=route, geometry=dict(clearance_refit=dict(first=1064),
                       checked=[dict(failure=None, sampled=3562) for _ in range(10)]))
        mock = Check("safe")
        q = np.r_[np.zeros(7), [.047, .047]]
        log = []
        with patch("grounded_release_fixture29.contact_depths", return_value={}), patch(
                "grounded_release_fixture29.verify_sweep") as verify:
            path = checked_trigger_prefix(mock, np.eye(4), q, route[-1], receipt, .047, .05, {}, log.append)
        np.testing.assert_array_equal(path, route[:845])
        self.assertEqual((verify.call_count, len(log)), (10, 10))

    def test_clearance_refit_keeps_fixed_route_ends_and_restores_checker(self):
        from types import SimpleNamespace

        checker = Check("safe")
        checker.start = np.zeros(9)
        checker.scene = SimpleNamespace(plan_from_slot=np.eye(4))
        route = np.zeros((160, 7))
        route[:, 1] = np.linspace(0., .016, len(route))
        with patch("grounded_release_fixture29.solve_palm_translation",
                   side_effect=lambda c, d, **kw: np.r_[d, np.zeros(4)]):
            revised = entry_local_clearance(checker, np.ones(9) * 0., route, 70, 73, .05)
        np.testing.assert_array_equal(revised[:35], route[:35])
        np.testing.assert_array_equal(revised[109:], route[109:])
        np.testing.assert_allclose(revised[70:74, 0], .00065)
        np.testing.assert_array_equal(revised[:, 1:], route[:, 1:])
        np.testing.assert_array_equal(checker.start, np.zeros(9))

    def test_continuous_clock_respects_joint_increment_and_acceleration(self):
        nodes = np.zeros((7, 7))
        nodes[:, 0] = [0., .001, .015, .026, .025, .004, .002]
        paced = np.vstack((nodes[0], retime_entry_by_joint_motion(nodes, .05)))
        np.testing.assert_array_equal(paced[-1], nodes[-1])
        self.assertLessEqual(np.max(abs(np.diff(paced, axis=0))), .00145 + 1e-10)
        padded = np.vstack((paced[0], paced, paced[-1]))
        self.assertLessEqual(np.max(abs(np.diff(padded, n=2, axis=0))) / .05**2, .50)
        self.assertTrue(np.all(np.any(np.diff(paced, axis=0) != 0., axis=1)))

    def test_pause_accounts_for_both_deceleration_and_restart(self):
        current = np.zeros(7)
        before, after = current.copy(), current.copy()
        before[0], after[2] = -.001, .004
        self.assertAlmostEqual(entry_pause_acceleration(before, current, after, .05), 1.6)

    def test_half_speed_preserves_endpoint_and_rechecks_all_hypotheses(self):
        route = np.zeros((3, 7))
        route[:, 0] = [.0004, .0008, .0012]
        source = dict(exact_arm_commands_rad=route,
                      geometry=dict(local_detours=[dict(status="checked", checked=[
                          dict(failure=None, sampled=6, probes=6) for _ in range(10)])]))
        telemetry = []
        with patch("grounded_release_fixture29.contact_depths", return_value={}), patch(
                "grounded_release_fixture29.verify_sweep") as swept:
            path = review_slow_entry(Check("safe"), np.eye(4), np.r_[np.zeros(7), [.047, .047]],
                                     route[-1], source, .047, .05, 2, {}, progress=telemetry.append)
        self.assertEqual(len(path), 6)
        self.assertEqual(swept.call_count, 10)
        self.assertEqual(len(telemetry), 10)
        self.assertTrue(all(row["stage"] == "retimed_entry" for row in telemetry))
        np.testing.assert_array_equal(path[1::2], route)


class LoadedLiftTests(unittest.TestCase):
    def test_measured_and_prior_start_use_local_relative_path(self):
        from types import SimpleNamespace

        client = Check("safe")
        client.scene = SimpleNamespace(plan_from_slot=np.eye(4))
        client.start = np.r_[np.ones(7), [.039, .039]]
        actual = np.r_[np.full(7, .01), [.038, .038]]
        prior = np.full(7, .012)
        original_place = client.place
        client.place = lambda pose, q, attach=False: original_place(pose, q)
        report = {}
        with patch("grounded_release_fixture29.contact_depths", return_value={}), patch(
                "grounded_release_fixture29.verify_sweep") as sweep, patch(
                "grounded_release_fixture29.require_arm_frames") as frames, patch(
                "grounded_release_fixture29.solve_palm_translation",
                return_value=np.full(7, .0002)):
            route = grounded_loaded_lift(client, np.eye(4), actual, prior, .05, report)
        self.assertEqual(sweep.call_count, 10)
        self.assertEqual(frames.call_count, 2)
        for checked in sweep.call_args_list:
            _, start, path, _ = checked.args
            np.testing.assert_allclose(path - start, route - actual[:7])
        np.testing.assert_allclose(route[-1], actual[:7] + .0024)
        np.testing.assert_array_equal(client.start[:7], np.ones(7))
