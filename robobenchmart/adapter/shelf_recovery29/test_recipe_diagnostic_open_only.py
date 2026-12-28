import hashlib
import json
from types import SimpleNamespace
import unittest

from full_shelf_recipe_close96 import require_recipe, lift_nodes
from recovery import Rejected


class DiagnosticOpenRecipeTest(unittest.TestCase):
    def test_outward_lift_direction_and_limit(self):
        import numpy as np
        from full_shelf_recipe_close96 import outward_lift_offset
        axis = np.array([0.,.92,np.sqrt(1-.92**2)])
        self.assertAlmostEqual(outward_lift_offset(axis,.009),.003)
        self.assertAlmostEqual(outward_lift_offset(-axis,.007),.007*axis[2]/axis[1])
        for bad in (axis*[1,1,-1],axis*2,axis*np.nan):
            with self.assertRaises(Rejected):
                outward_lift_offset(bad,.009)

    def test_vertical_trim_only_unwinds_after_opening(self):
        import numpy as np
        from full_shelf_recipe_close96 import unload_vertical_profile
        drives = (np.linspace(.0225,.044,1076)-.02)/.03
        dz = unload_vertical_profile(drives,[.0269,.0271])
        self.assertEqual(len(dz),len(drives)+12)
        self.assertTrue(np.all(dz[:125]==0))
        self.assertTrue(np.all(np.diff(dz[:-12])<=1e-15))
        self.assertAlmostEqual(dz[180],-.00009)
        self.assertTrue(np.all(np.diff(dz[-13:])>=0))
        self.assertEqual(dz[-1],0.)
        with self.assertRaises(Rejected):
            unload_vertical_profile(drives[:200],[.0269,.0271])

    def test_drive_sweep_cannot_substitute_for_actual_grasp(self):
        from full_shelf_recipe_close96 import opening_origin_hits
        from wine_landing29 import FINGERS, separating_pad_load
        both = {tuple(sorted((f,"target"))): .00025 for f in FINGERS}
        first = next(iter(both))
        single = {first: .0004}
        with self.assertRaises(Rejected):
            opening_origin_hits(single,"target")
        for hits in ({}, {first:.0031}, {("other","target"):.0001}):
            with self.assertRaises(Rejected):
                opening_origin_hits(hits,"target",both)
        prev = opening_origin_hits(single,"target",both)
        for hits in (both,{first:.0006}):
            with self.assertRaises(Rejected):
                separating_pad_load(prev,hits,"target")

    def test_airborne_never_drives_to_separation(self):
        import numpy as np
        from full_shelf_recipe_close96 import airborne_prefix, release_envelope
        jaws = np.array([.02639,.02749])
        drives,_,_ = release_envelope(-.2,jaws,[[.02694]*2,[.042]*2],.05,slow_unload=True)
        n = airborne_prefix(drives,jaws)
        self.assertTrue(.0223<.02+.03*drives[n-1]<=jaws.min()-.0038)
        for invalid in (drives[:10],drives[::-1],drives[-10:]):
            with self.assertRaises(Rejected):
                airborne_prefix(invalid,jaws)

    def test_slow_release_same_geometry(self):
        import numpy as np
        from full_shelf_recipe_close96 import release_envelope, unload_center_profile
        jaws = [.02639,.02749]
        args = (-.2,jaws,[[.02694]*2,[.042]*2],.05)
        old = release_envelope(*args)
        new = release_envelope(*args,slow_unload=True)
        index = np.searchsorted(new[0],old[0])
        for a,b in zip(old,new):
            np.testing.assert_array_equal(a,b[index])
        pos = .02+.03*new[0]
        self.assertTrue(np.all(np.diff(pos)>0))
        self.assertLessEqual(np.max(np.diff(pos[(pos>=.0192)&(pos<=.02849)])),.000020001)
        orig = unload_center_profile(old[0],jaws,.05)[0]
        slow = unload_center_profile(new[0],jaws,.05)[0]
        np.testing.assert_allclose(orig[:-12],slow[index])
        np.testing.assert_allclose(orig[-12:],slow[-12:])

    def test_unload_center_profile(self):
        import numpy as np
        from full_shelf_recipe_close96 import release_envelope, unload_center_profile
        drives,_,_ = release_envelope(-.2,[.02639,.02749],[[.02694]*2,[.042]*2],.05)
        for d in (-.00055,0,.00055):
            offset,pred = unload_center_profile(drives,[.02694+d,.02694-d],.05)
            np.testing.assert_allclose(offset[:len(drives)]+(pred[:len(drives),0]-pred[:len(drives),1])/2,
                                       d,atol=1e-10)
            np.testing.assert_allclose(offset[[0,-1]],0,atol=1e-10)
            np.testing.assert_allclose(pred[-12:],.042)
        for bad in ([.026,.028],[.026,np.nan],[.013,.013]):
            with self.assertRaises(Rejected):
                unload_center_profile(drives,bad,.05)

    def test_unloading_keeps_support_and_forbids_recontact(self):
        import numpy as np
        from full_shelf_recipe_close96 import check_unloading
        g = SimpleNamespace(remaining_pads={"L","R"}, free_ticks=0, unload_start=np.eye(4),
                            unload_limits={"L":.12,"R":.12})
        check_unloading(g,{"L"},True,{"L":.09},np.eye(4))
        for contacts,support,loads in [({"L","R"},True,{}),({"L"},True,{"L":.10}),(set(),False,{})]:
            with self.assertRaises(Rejected):
                check_unloading(g,contacts,support,loads,np.eye(4))
        check_unloading(g,set(),True,{},np.eye(4))
        self.assertEqual(g.free_ticks,1)
        with self.assertRaises(Rejected):
            check_unloading(g,{"L"},True,{},np.eye(4))

    def test_seating_never_extrapolates_or_leaves_screened_final_segment(self):
        import numpy as np
        from full_shelf_recipe_close96 import seated_step_budget
        path = np.arange(138)[:,None]*np.full((1,7),.00005)
        def ok(i,drop=.00518):
            return seated_step_budget(range(21),drop,np.zeros(7),path,i)
        self.assertTrue(ok(123))
        self.assertFalse(ok(119))
        self.assertFalse(ok(125))
        self.assertFalse(ok(126))
        self.assertFalse(ok(123,.007))
        path[124,1] += .001
        self.assertFalse(ok(123))

    def test_yogurt_trim_anchors_encoders_and_rejects_missing_support(self):
        import numpy as np
        from full_shelf_recipe_close96 import yogurt_trim_profile
        trace = [dict(grip=-.45+.005*i, measured_m=[.027+.000006*i,.0284-.000003*i],
                      left=dict(force_n=20-.14*i,passes_grasp_check=True),
                      right=dict(force_n=20-.14*i,passes_grasp_check=True)) for i in range(70)][::-1]
        jaws = np.array([.02705,.02841])
        drives,offsets,pred = yogurt_trim_profile(trace,-.45,jaws,.05)
        np.testing.assert_allclose(pred[0],jaws)
        np.testing.assert_allclose(offsets+(pred-jaws)@np.array([.5,-.5]),0,atol=1e-12)
        self.assertLessEqual(np.max(np.diff(drives))*.03,.0016*.05)
        for rows, enc in (([],jaws),(trace,jaws+.0005),(trace[:-10],jaws)):
            with self.assertRaises(Rejected):
                yogurt_trim_profile(rows,-.45,enc,.05)
        trace[-4]["left"]["passes_grasp_check"] = False
        with self.assertRaises(Rejected):
            yogurt_trim_profile(trace,-.45,jaws,.05)

    def test_solver_diagnostic_not_baseline_or_downgrade(self):
        from full_shelf_recipe_close96 import release_precision_probe
        body = SimpleNamespace(solver_position_iterations=40,solver_velocity_iterations=1)
        record = {}
        release_precision_probe(body,record)
        self.assertFalse(record["baseline_eligible"])
        self.assertEqual(record["before"],[40,1])
        self.assertEqual(record["readback"],[40,8])
        with self.assertRaises(Rejected):
            release_precision_probe(body,{})

    def test_last_seating_point_requires_unbroken_low_impact_contact(self):
        from full_shelf_recipe_close96 import finish_seating_segment
        row = dict(first_contact_step=123,seating_step=124,nominal_increment_m=.00004113)
        self.assertTrue(finish_seating_segment(row,124,21,6,.0017))
        for i,ticks,peak in [(124,5,.0017),(124,6,.0021),(125,11,.0017),(124,6,float("nan"))]:
            self.assertFalse(finish_seating_segment(row,i,21,ticks,peak))
        self.assertFalse(finish_seating_segment({},124,21,6,.0017))

    def test_contact_hold_never_adds_runs_or_advances_drive(self):
        import numpy as np
        from full_shelf_recipe_close96 import wait_for_deck_support
        arm = np.arange(7.)
        guard = SimpleNamespace(held=lambda:True, hold=SimpleNamespace(joints_now=lambda:np.r_[np.zeros(4),arm]))
        def step(cmd, grip):
            np.testing.assert_array_equal(cmd,arm)
            self.assertEqual(grip,-.17)
            guard.support_ticks = next(ticks)
        guard.step = step
        ticks = iter([9,14,19,24,29,34,39,4,9,14,19,24,29,34,39,44])
        audit = {}
        wait_for_deck_support(guard,arm,-.17,np.zeros(7),audit)
        self.assertEqual(len(audit["hold_support_ticks"]),16)
        ticks = iter([6,11,16,21,2,7,12,17,22,27,32,37,42,47,52,57])
        wait_for_deck_support(guard,arm,-.17,np.zeros(7),audit,continuous=True)
        self.assertEqual(audit["hold_support_ticks"][-12:],list(range(2,58,5)))
        ticks = iter([39,4]*20)
        with self.assertRaises(Rejected):
            wait_for_deck_support(guard,arm,-.17,np.zeros(7),{})

    def test_contact_is_not_independent_standing(self):
        import numpy as np
        from full_shelf_recipe_close96 import release_tick
        guard = SimpleNamespace(phase="lower", release_ticks=[], robot={"pad","palm"}, fingers={"pad"},
                                obstacles={"bottle","deck","stock"}, target_names={"bottle"},
                                other_stock={"stock"}, deck={"deck"}, starting_contacts={})
        hits = {("pad","bottle"):.12, ("bottle","deck"):.002}
        r = release_tick(guard,hits,np.eye(4),True,0.)
        self.assertTrue(r["arm_supporting"] and r["on_deck_support"])
        self.assertFalse(r["hand_withdrawn"])
        self.assertEqual(r["phase"],"right")
        guard.phase = "standing"
        hits = {("palm","deck"):.001, ("bottle","stock"):.001}
        r = release_tick(guard,hits,np.eye(4),False,.002)
        self.assertTrue(r["non_target_arm_contacts"] and r["new_product_contacts"])
        self.assertTrue(r["neighbor_disturbed"])
        self.assertFalse(r["hand_withdrawn"] or r["on_deck_support"])

    def test_conditional_screen_requires_all_contact_and_clearance_checks(self):
        from full_shelf_recipe_close96 import checked_landing_row
        variants = [dict(index=i, fixed_error=f, checks=[dict(settling_poses=5)],
                         status="fixed_error_clearance_only" if f else "grounded_release_geometry_checked")
                    for i in range(5) for f in ([False,True] if i else [False])]
        row = dict(release=dict(variants=variants),drop_m=.005,retreat_arm_rad=[[0.]*7])
        plan = dict(status="wine_landing_and_open_retreat_geometry_checked",attempts=[row])
        self.assertIs(checked_landing_row(plan),row)
        variants[0]["status"] = "fixed_error_clearance_only"
        with self.assertRaises(Rejected):
            checked_landing_row(plan)
        variants[0]["status"] = "grounded_release_geometry_checked"
        variants.pop()
        with self.assertRaises(Rejected):
            checked_landing_row(plan)

    def test_pad_motion_separates_opposing_jaws_from_width_change(self):
        from full_shelf_recipe_close96 import pad_follow_summary
        rows = [[1,.027,.028,0,12,11,True], [2,.028,.027,.001,13,11,True],
                [3,.027,.026,.0011,13,12,True]]
        r = pad_follow_summary(rows)
        self.assertAlmostEqual(r["pad_center_span_mm"], 1.)
        self.assertAlmostEqual(r["peak_relative_drift_mm"], .1)
        self.assertAlmostEqual(r["jaw_width_span_mm"], 2.)
        self.assertEqual(r["bilateral_samples"], 3)
        with self.assertRaises(Rejected):
            pad_follow_summary(rows[::2])

    def test_sim_landing_preserves_bottle_base_and_rejects_partial_rings(self):
        import numpy as np
        from full_shelf_temporal_track import ring_profile, refine_sim_landing
        vertices = np.array([[r*np.cos(t), r*np.sin(t), z]
                             for z,r in [(0.,.00028),(.00087,.0252),(.00406,.028),(.145,.00028)]
                             for t in np.arange(48)*np.pi/24])
        profile = ring_profile(vertices)
        np.testing.assert_allclose(profile.z, [0.,.00087,.00406,.145])
        for bad in (vertices[5:], vertices+[0,0,.001], vertices*[1,.9,1]):
            with self.assertRaises(Rejected):
                ring_profile(bad)
        with self.assertRaises(Rejected):
            refine_sim_landing((np.array([[.1305]]),None,None,None),None,None,None)

    def test_can_base_track_does_not_accept_flips_or_missing_views(self):
        import numpy as np
        from can_axis_sequence import associate, track
        previous = (np.zeros(3), np.array([0.,0.,1.]))
        row = dict(origin_m=[0.,0.,0.], upright=[0.,0.,1.], error_m=.001,
                   coverage=1., views=[dict(conflict_rate=0.)]*2)
        inverse = dict(row, upright=[0.,0.,-1.])
        self.assertEqual(associate(previous,[inverse,row],.105)[2],row)
        for candidates in ([inverse], [dict(row,views=[])], [row,dict(row,origin_m=[.02,0.,0.])]):
            with self.assertRaises(Rejected):
                associate(previous,candidates,.105)
        with self.assertRaises(Rejected):
            track({}, {}, np.zeros((2,3)), None, SimpleNamespace(z=[.105]), None)

    def test_front_loss_and_rear_veto(self):
        import numpy as np
        from full_shelf_visual_probe import front_track_veto
        box = np.array([[-.05,-.28,0.], [.05,-.18,.30]])
        first, rear = [0.,-.23,0.], [0.,-.14,0.]
        reasons = lambda seq: front_track_veto(seq, box)["reasons"]
        self.assertEqual(reasons([first, first]), [])
        self.assertIn("track_interrupted", reasons([first, None, None, first]))
        self.assertIn("origin_behind_front_row", reasons([first, rear]))
        self.assertIn("missing_final_observation", reasons([first, [0.,np.nan,0.]]))

    def test_release_reuses_only_the_approved_retreat(self):
        from full_shelf_recipe_close96 import screened_retreat_options,Rejected
        options=dict(lateral_m=-.004,lift_m=.004,yaw_deg=0.)
        row=dict(retreat_candidates=[dict(reason="IK"),dict(options,release_status="grounded_release_geometry_checked")])
        self.assertEqual(screened_retreat_options(row),options)
        for change in (dict(lift_m=float("nan")),dict(release_status="blocked")):
            with self.assertRaises(Rejected):
                screened_retreat_options(dict(retreat_candidates=[dict(row["retreat_candidates"][-1],**change)]))

    def test_paired_hover_requires_same_pose_load_and_encoders(self):
        from full_shelf_recipe_close96 import paired_hover_bias,Rejected
        def sample(q=0.,bias=.012,force=12.):
            return dict(commanded_rad=[q]*7,measured_rad=[q-bias]*7,
                        left=dict(force_n=force),right=dict(force_n=12.))
        prior=[sample()]*8
        self.assertEqual(paired_hover_bias(prior,[sample()]*8),[.012]*7)
        for trial in (prior[:7],[sample(q=.001)]*8,[sample(bias=.013)]*8,
                      [sample(force=14.)]*8,[sample(force=float("nan"))]*8,
                      prior[:7]+[sample(bias=.0116)]):
            with self.assertRaises(Rejected):
                paired_hover_bias(prior,trial)

    def test_turn_reentry_requires_reproduced_trim_and_bilateral_plateau(self):
        from full_shelf_recipe_close96 import matched_turn_bias,Rejected
        row=dict(commanded_rad=[0.]*7,measured_rad=[-.0054]*7,
                 left=dict(force_n=11.),right=dict(force_n=13.))
        dry=dict(leg=12,turn_trim_rad=[.003]*7,trace=[row]*8)
        live=dict(dry,dwell_ticks=20,center_error_m=.004,
                  final_wrist=dict(status="wrist_pose_confirmed_against_offsets"))
        self.assertEqual(matched_turn_bias(dry,live),[.0054]*7)
        for change in (dict(leg=11),dict(turn_trim_rad=[.002]*7),dict(dwell_ticks=12),
                       dict(trace=[row]*7),dict(trace=[dict(row,right=dict(force_n=15.))]*8),
                       dict(center_error_m=.006),dict(final_wrist=dict(status="wrist_pose_ambiguous"))):
            with self.assertRaises(Rejected):
                matched_turn_bias(dry,dict(live,**change))

    def test_aisle_follows_measured_return_not_zero_load(self):
        from full_shelf_recipe_close96 import check_loaded_return_plateau,Rejected
        row=dict(commanded_rad=[0.]*7,measured_rad=[-.00534]*7,
                 left=dict(force_n=12.),right=dict(force_n=12.))
        self.assertEqual(check_loaded_return_plateau([row]*8,[.00543]*7),[.00534]*7)
        for bias,ref in ((.00534,0),(.0091,.00543),(.00534,.012),(-.001,.00543)):
            with self.assertRaises(Rejected):
                check_loaded_return_plateau([dict(row,measured_rad=[-bias]*7)]*8,[ref]*7)

    def test_upright_load_prediction(self):
        import numpy as np
        from full_shelf_recipe_close96 import loaded_turn_prediction,Rejected
        path=np.zeros((760,7))
        start=np.zeros(7)
        bias=np.full(7,.0056)
        adjusted=loaded_turn_prediction(path+.004,path,start,start,bias,.05)
        np.testing.assert_allclose(adjusted[-1],-.0016)
        np.testing.assert_allclose(path,0)
        for bad in [bias*2,bias+np.nan,-bias]:
            with self.assertRaises(Rejected):
                loaded_turn_prediction(path+.004,path,start,start,bad,.05)

    def test_turn_reference_needs_matching_loaded_endpoint(self):
        import numpy as np
        from full_shelf_recipe_close96 import turn_plateau_correction,Rejected
        goal=np.zeros(7)
        row=dict(commanded_rad=goal,measured_rad=goal-.0055,
                 left={"force_n":18},right={"force_n":19})
        trace=[row]*8
        trim,bias=turn_plateau_correction(trace,goal,goal)
        np.testing.assert_allclose(trim,.003575)
        np.testing.assert_allclose(bias,.0055)
        for change in (dict(left={"force_n":0}),dict(right={"force_n":51}),
                       dict(measured_rad=goal-.005),dict(commanded_rad=goal+np.nan)):
            with self.assertRaises(Rejected):
                turn_plateau_correction(trace[:-1]+[dict(row,**change)],goal,goal)
        for samples,end in ((trace[:-1],goal),(trace,goal+.0003)):
            with self.assertRaises(Rejected):
                turn_plateau_correction(samples,goal,end)

    def test_stationary_load_bias_needs_a_plateau(self):
        import numpy as np
        from full_shelf_recipe_close96 import stationary_load_bias,loaded_tracking_ok,Rejected
        trace=[dict(commanded_rad=np.zeros(7),measured_rad=np.full(7,.0064)) for _ in range(8)]
        ref=np.full(7,-.004)
        bias=stationary_load_bias(trace,ref)
        self.assertFalse(loaded_tracking_ok(np.full(7,-.0064)))
        self.assertTrue(loaded_tracking_ok(np.full(7,-.0064),bias))
        self.assertFalse(loaded_tracking_ok(np.full(7,-.012),bias))
        with self.assertRaises(Rejected):
            stationary_load_bias(trace,np.zeros(7))
        trace[-1]["measured_rad"][2]+=.0004
        with self.assertRaises(Rejected):
            stationary_load_bias(trace,ref)

    def test_hover_truncates_only_vertical_tail(self):
        import numpy as np
        from full_shelf_recipe_close96 import hover_prefix_length, Rejected
        xyz=np.array([[0,0,.01],[0,0,.0068],[0,0,.0034],[0,0,-.0001]])
        hover=np.array([0.,0.,.004])
        self.assertEqual(hover_prefix_length(xyz,hover,1),3)
        self.assertEqual(hover_prefix_length(xyz[:3],hover,1),3)
        with self.assertRaises(Rejected):
            hover_prefix_length(xyz,hover,3)
        xyz[-1,1]=.002
        with self.assertRaises(Rejected):
            hover_prefix_length(xyz,hover,1)

    def test_three_view_sidewall_requires_both_axial_views_and_wrist_lateral(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import numpy as np
        from full_shelf_temporal_track import contact_triangulation, Rejected
        views = {}
        for i,name in enumerate(("wrist","head","right_head")):
            camera = np.eye(4)
            camera[0,3] = i*.05
            views[name] = (np.full((16,16),.30),None,np.eye(3),camera)
        fit = dict(pose=np.eye(4).tolist(),position_spread_mm=.15,angle_spread_deg=.1,tilt_deg=.5,
                   wrist=dict(nominal=dict(passed=True,score=250),
                              alternatives=[dict(axis=i,score=40) for i in (0,0,1,1)]))
        def draw(profile, pose, shape, k, camera):
            return np.full(shape,.3005 + (0 if camera[0,3] in ambiguous else pose[2,3]))
        def check():
            return contact_triangulation(views,np.eye(4),SimpleNamespace(vertices=[]),[],{})
        ambiguous = {0.}
        with patch("full_shelf_temporal_track.refine_sim_landing",return_value=fit), \
             patch("full_shelf_temporal_track.ring_profile"), \
             patch("full_shelf_temporal_track.radial_depth",side_effect=draw):
            self.assertEqual(check()["status"],"three_view_contact_pose")
            for x in (.05,.10):
                ambiguous.add(x)
                with self.assertRaises(Rejected):
                    check()
                ambiguous.remove(x)
            fit["wrist"]["alternatives"][0]["score"]=255
            with self.assertRaises(Rejected):
                check()

    def test_height_witness_requires_independent_consistent_depth(self):
        from unittest.mock import patch
        import numpy as np
        from full_shelf_temporal_track import height_witness
        views = {}
        for i, name in enumerate(("wrist", "head", "right_head")):
            camera = np.eye(4)
            camera[0,3] = i*.05
            views[name] = (np.full((16,16), .3), None, np.eye(3), camera)

        def draw(model, pose, shape, k, camera):
            # Keep both shifted planes visible, outside the 3 mm matching band.
            return np.full(shape, .3005 + pose[2,3]*.55)

        def status(data, dz=0.):
            pose = np.eye(4)
            pose[2,3] = dz
            return height_witness(data, pose, None)["status"]

        with patch("full_shelf_temporal_track.radial_depth", side_effect=draw):
            self.assertEqual(status(views), "three_view_height_supported")
            self.assertEqual(status(dict(views, head=views["right_head"])), "unresolved")
            for dz in (-.006, .006):
                self.assertEqual(status(views, dz), "unresolved")
            for name in views:
                partial = views.copy()
                z, *info = partial.pop(name)
                self.assertEqual(status(partial), "unresolved")
                for wrong in (z+.005, z-.005, z+.0005, np.zeros_like(z)):
                    partial[name] = (wrong, *info)
                    self.assertEqual(status(partial), "unresolved")

    def test_payload_spring_limits_bias_change(self):
        import numpy as np
        from full_shelf_recipe_close96 import spring_release_indices, Rejected
        drives = np.linspace(-.17258,.74,348)
        pads = [.027215,.028256]
        path = np.zeros((359,7))
        offsets = path.copy()
        offsets[:,2] = np.maximum(.00254-np.arange(359)*.00002,0.)
        path = offsets.copy()
        idx = spring_release_indices(drives,pads,path,.05,payload_offsets=offsets,loaded_start=path[0])
        self.assertEqual(idx[:3].tolist(),[2,5,9])
        self.assertLessEqual(np.diff(idx).max(),4)
        with self.assertRaises(Rejected):
            spring_release_indices(drives,pads,path,.05,payload_offsets=offsets*2,loaded_start=path[0])
        with self.assertRaises(Rejected):
            spring_release_indices(drives,pads,path,.05,payload_offsets=offsets,loaded_start=path[-1])

    def test_payload_axis_preserved_until_both_fingers_clear(self):
        import numpy as np
        from full_shelf_recipe_close96 import retained_axis_profile, Rejected
        drives = np.linspace(-.17258,.74,348)
        pads = [.027215,.028256]
        w = retained_axis_profile(drives,pads,-.00042)
        self.assertEqual(len(w),len(drives)+12)
        self.assertTrue(np.all(w[:np.searchsorted(.02+.03*drives,max(pads)+.001)]==1))
        self.assertTrue(np.all(w[-13:]==0))
        self.assertTrue(np.all(np.diff(w)<=0))
        with self.assertRaises(Rejected):
            retained_axis_profile(drives,pads,.0007)

    def test_payload_ramp_bounded_and_empty_before_retraction(self):
        import numpy as np
        from full_shelf_recipe_close96 import payload_fraction, Rejected
        drives = np.linspace(-.17258,.74,348)
        pads = [.027215,.028256]
        bias = np.array([0,-.001923,.00254,.000912,.000293,.000796,0])
        w = payload_fraction(drives,pads,bias,.05)
        self.assertEqual(w[0],1.)
        self.assertTrue(np.all(np.diff(w)<=0))
        self.assertEqual(len(w),len(drives)+12)
        self.assertTrue(np.all(w[np.searchsorted(.02+.03*drives,min(pads)):] == 0))
        for d,b in [(drives,bias*3),(drives[::8],bias),(drives[::-1],bias),
                    (drives,bias*np.nan),(drives[:150],bias)]:
            with self.assertRaises(Rejected):
                payload_fraction(d,pads,b,.05)

    def test_deflection_limit_keeps_initial_seat_and_returns(self):
        import numpy as np
        from full_shelf_recipe_close96 import grounded_transfer_profile
        d = np.linspace(-.17258,.74,348)
        jaws = [.027215,.028256]
        before = grounded_transfer_profile(d,jaws,.05)
        after = grounded_transfer_profile(d,jaws,.05,limit_deflection=True)
        np.testing.assert_array_equal(after[:67],before[:67])
        self.assertAlmostEqual(after.min(),-.00016)
        self.assertTrue(np.all(np.diff(after[:len(d)])<=0))
        self.assertTrue(np.all(np.diff(after[len(d)-1:])>=0))
        self.assertEqual(after[-1],0.)

    def test_release_feedback_only_subdivides_screened_interval(self):
        from full_shelf_recipe_close96 import next_release_index, Rejected
        self.assertEqual(next_release_index(30,42,.000136),42)
        self.assertEqual(next_release_index(42,54,.000154),46)
        self.assertEqual(next_release_index(46,54,.000182),47)
        self.assertEqual(next_release_index(53,54,.000154),54)
        for bad in [.000210,float("nan"),-.001]:
            with self.assertRaises(Rejected):
                next_release_index(54,66,bad)

    def test_spring_prefix_retains_clearance_and_return(self):
        import numpy as np
        from full_shelf_recipe_close96 import spring_release_indices, Rejected
        drives = np.linspace(-.17258,.74,348)
        pads = [.0272,.02825]
        path = np.zeros((359,7))
        idx = spring_release_indices(drives,pads,path,.05)
        self.assertLess(len(idx),len(path)-100)
        self.assertTrue(np.all(np.diff(idx)>0))
        end = np.searchsorted(.02+.03*drives,min(pads)-.0008)
        np.testing.assert_array_equal(idx[idx>=end-1],np.arange(end-1,len(path)))
        path[idx[0],0] = .002
        with self.assertRaises(Rejected):
            spring_release_indices(drives,pads,path,.05)

    def test_at_home_preload_only_uses_continuous_contact(self):
        import numpy as np
        from full_shelf_recipe_close96 import home_trim_profile, Rejected
        side = dict(passes_grasp_check=True,force_n=10.)
        trace = [dict(grip=-.17+.005*i,measured_m=[.0272+i*.000005,.02825-i*.000002],
                      left=side,right=side) for i in reversed(range(20))]
        pads = [.0272,.02825]
        d,x,p = home_trim_profile(trace,-.17,pads,.05)
        np.testing.assert_allclose(p[0],pads)
        self.assertAlmostEqual(d[-1],trace[0]["grip"])
        self.assertTrue(np.all(np.diff(x)<=0))
        for bad in [dict(passes_grasp_check=False),dict(force_n=9.49)]:
            altered = trace.copy()
            altered[10] = dict(trace[10],left=dict(side,**bad))
            with self.assertRaises(Rejected):
                home_trim_profile(altered,-.17,pads,.05)

    def test_grounded_transfer_returns_only_after_clearance(self):
        import numpy as np
        from full_shelf_recipe_close96 import grounded_transfer_profile, Rejected
        drives = np.linspace(-.17258,.74,348)
        pads = [.0272,.02825]
        z = grounded_transfer_profile(drives,pads,.05)
        self.assertEqual(len(z),len(drives)+12)
        self.assertEqual(z[0],0.)
        self.assertEqual(z[-1],0.)
        self.assertAlmostEqual(z.min(),-.00025)
        self.assertTrue(np.all(np.diff(z[:len(drives)])<=0))
        self.assertTrue(np.all(np.diff(z[len(drives)-1:])>=0))
        for bad in (drives[:100],drives[::-1],drives[::10],drives+1):
            with self.assertRaises(Rejected):
                grounded_transfer_profile(bad,pads,.05)

    def test_signed_weight_transfer(self):
        from audit_seated_release import vertical_load
        air = dict(tick=1,target_z_ns_audit_only=dict(left=.003,right=.002,deck=0.,other=0.),
                   pad_on_target_z_n_audit_only=dict(left=.3,right=.2))
        seated = dict(air,tick=2,target_z_ns_audit_only=dict(left=-.001,right=0.,deck=.006,other=0.))
        result = vertical_load([air,seated],100)
        self.assertAlmostEqual(result["mean_total_n"],.5)
        self.assertAlmostEqual(result["mean_pads_n"],.2)
        self.assertEqual(result["zero_deck_count"],1)
        with self.assertRaises(ValueError):
            vertical_load([air,dict(seated,tick=3)],100)

    def test_contact_impulse_sign_follows_target_body(self):
        from types import SimpleNamespace as NS
        from full_shelf_recipe_close96 import target_z_impulses
        def pair(a,b,*z):
            return NS(bodies=[NS(name=a), NS(name=b)],points=[NS(impulse=[0,0,v]) for v in z])
        contacts = [pair("bottle","rack",.001,.002),pair("left","bottle",.005),
                    pair("right","rack",.007),pair("stock","bottle",-.001)]
        self.assertEqual(target_z_impulses(contacts,{"bottle"},{"left","right"},{"rack"}),
                         dict(deck=.003,left=-.005,right=0.,other=.001))

    def test_single_original_increment_after_split_contact(self):
        from full_shelf_recipe_close96 import complete_split_seat
        row = dict(first_contact_step=126,seating_step=127,final_interval_subdivision=2,
                   nominal_increment_m=.00002056)
        self.assertTrue(complete_split_seat(row,127,22,7,.001945))
        for i,n,peak in [(128,12,.001),(127,5,.001),(127,7,.00201),(127,7,0.)]:
            self.assertFalse(complete_split_seat(row,i,22,n,peak))
        for change in [dict(nominal_increment_m=.000026),dict(final_interval_subdivision=1),
                       dict(first_contact_step=125),dict(seating_step=128)]:
            self.assertFalse(complete_split_seat(dict(row,**change),127,22,7,.001945))

    def test_split_descent_only_retimes_last_interval(self):
        import numpy as np
        from full_shelf_recipe_close96 import split_final_descent, return_commands
        nodes = np.arange(147).reshape(21,7)*1e-5
        origin = np.zeros(7)
        a = return_commands(origin,nodes,.05)
        b = return_commands(origin,split_final_descent(nodes),.05)
        np.testing.assert_allclose(b[:120],a[:120])
        np.testing.assert_allclose(b[121:132:2],a[120:126])
        np.testing.assert_allclose(b[-13:],a[-13:])
        np.testing.assert_allclose(np.diff(b[119:132],axis=0), np.repeat(np.diff(a[119:126],axis=0)/2,2,axis=0))

    def test_trim_fixed_rays_require_wrist_fine_separation(self):
        from unittest.mock import patch
        import numpy as np
        from full_shelf_temporal_track import height_witness
        views = {}
        for i, key in enumerate(("wrist","head","right_head")):
            camera = np.eye(4)
            camera[0,3] = .05*i
            views[key] = (np.full((16,16), .3), None, np.eye(3), camera)
        def draw(model, pose, shape, k, camera):
            scale = .55 if camera[0,3] else wrist_scale
            return np.full(shape, .3005 + scale*pose[2,3])
        with patch("full_shelf_temporal_track.radial_depth", side_effect=draw):
            wrist_scale = .3
            self.assertEqual(height_witness(views, np.eye(4), None)["status"], "unresolved")
            def check(data):
                return height_witness(data, np.eye(4), None, fixed_rays=True)["status"]
            self.assertEqual(check(views), "three_view_height_supported")
            self.assertEqual(check(dict(views, head=views["right_head"])), "unresolved")
            for wrist_scale in (0., .14):
                self.assertEqual(check(views), "unresolved")

    def test_coffee_level_rejects_large_bias_before_ik(self):
        import numpy as np
        from types import SimpleNamespace
        from full_shelf_recipe_close96 import coffee_level_plan
        checker = SimpleNamespace(start=np.zeros(7),indices=np.arange(7))
        for shift,bias in ((.0021,0.),(-.0021,0.),(0.,.0051),(float("nan"),0.)):
            with self.assertRaises(Rejected):
                coffee_level_plan(checker,np.eye(4),np.full(7,bias),[0.,shift],0.,None,.05,{})

    def test_level_targets_are_vertical_and_bounded(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from full_shelf_recipe_close96 import level_targets
        mesh = SimpleNamespace(vertices=np.array([[-.03,0,0],[.03,0,0],[0,0,.15]]))
        p = np.eye(4)
        p[:3,3] = [1.081,-.235,1.383]
        p[:3,:3] = Rotation.from_euler("y",1.56,degrees=True).as_matrix()
        path = np.stack([p,*level_targets(p,1.38,mesh)])
        np.testing.assert_allclose(path[:,:2,3],np.tile(p[:2,3],(len(path),1)))
        np.testing.assert_allclose(path[-1,:3,2],[0,0,1],atol=1e-9)
        self.assertAlmostEqual(path[-1,2,3],1.384)
        self.assertLessEqual(np.max(abs(np.diff(path[:,2,3]))), .000201)
        angles = np.degrees(np.arccos(np.clip(path[:,2,2],-1,1)))
        self.assertLessEqual(np.max(abs(np.diff(angles))), .150001)
        for angle,z in [(3.2,1.383),(0.,1.390),(0.,np.nan)]:
            p[:3,:3] = Rotation.from_euler("x",angle,degrees=True).as_matrix()
            p[2,3] = z
            with self.assertRaises(Rejected):
                list(level_targets(p,1.38,mesh))

    def test_held_fit_requires_depth_and_checks_independent_pixels(self):
        import numpy as np
        from radial_pose import RadialProfile
        from full_shelf_temporal_track import radial_depth, refine_held_profile
        profile = RadialProfile(np.array([0.,.07,.105,.14]), np.array([.03,.03,.014,.014]))
        k = np.array([[160.,0.,59.5],[0.,160.,59.5],[0.,0.,1.]])
        pose = np.eye(4)
        pose[:3,:3] = [[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]
        pose[:3,3] = [0.,-.07,.30]
        color = np.full((120,120,3), 100, dtype=np.uint8)
        blank = np.zeros((120,120))
        camera = np.eye(4)
        def estimate(depth):
            return refine_held_profile((depth,color,k,camera),pose,profile,color[0])
        self.assertEqual(estimate(blank)["status"], "unresolved")
        target = pose.copy()
        target[2,3] += .0005
        depth = radial_depth(profile,target,blank.shape,k,camera)
        depth[~np.isfinite(depth)] = 0.
        result = estimate(depth)
        self.assertEqual(len(result["fits"]), 2)
        self.assertLess(result["position_spread_mm"], .75)
        self.assertAlmostEqual(result["pose"][2][3], .3005, delta=.0002)

        fixed = {}
        for name,dx in (("head",-.04),("right_head",.04)):
            cam = camera.copy()
            cam[0,3] = dx
            z = radial_depth(profile,target,blank.shape,k,cam)
            z[~np.isfinite(z)] = 0.
            fixed[name] = (np.floor(z*1000)/1000,color,k,cam)
        def joint(views):
            return refine_held_profile((depth,color,k,camera),pose,profile,color[0],fixed=views)
        combined = joint(fixed)
        self.assertEqual(len(combined["view_counts"]),3)
        self.assertEqual(len(combined["fits"]),2)
        self.assertAlmostEqual(combined["pose"][2][3],.3005,delta=.00025)
        for bad in (dict(head=fixed["head"]),dict(fixed,right_head=fixed["head"]),
                    dict(fixed,head=(blank,color,k,fixed["head"][3]))):
            with self.assertRaises(Rejected):
                joint(bad)

    def test_center_change_in_wrist_frame(self):
        import numpy as np
        from can_axis_sequence import apply_center_change
        pose,cam = np.eye(4),np.eye(4)
        cam[:2,:2] = [[0,-1],[1,0]]
        apply_center_change(pose,cam,[.00035,0,0])
        np.testing.assert_allclose(pose[:3,3],[0,.00035,0])
        for bad in ([0,0,.0007],[0,np.nan,0],[.0001]):
            with self.assertRaises(Rejected):
                apply_center_change(pose,cam,bad)

    def test_radial_depth_caps_sides_and_misses(self):
        import numpy as np
        from radial_pose import RadialProfile
        from full_shelf_temporal_track import radial_depth
        profile = RadialProfile(np.array([0.,.15]), np.array([.03,.03]))
        k = np.array([[100.,0.,1.],[0.,100.,1.],[0.,0.,1.]])
        pose = np.eye(4)
        pose[2,3] = .2
        cap = radial_depth(profile, pose, (3,25), k, np.eye(4))
        self.assertAlmostEqual(cap[1,1],.2)
        self.assertTrue(np.isinf(cap[1,-1]))
        pose[:3,:3] = [[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]
        pose[1,3] = -.075
        side = radial_depth(profile, pose, (3,25), k, np.eye(4))
        self.assertAlmostEqual(side[1,1],.17)
        cone = RadialProfile(np.array([0.,.15]), np.array([.03,.02]))
        self.assertAlmostEqual(radial_depth(cone, pose, (3,25), k, np.eye(4))[1,1],.175)

    def test_bridge_keeps_ends_and_limits_transient_tilt(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from full_shelf_recipe_close96 import upright_bridge
        limits = np.tile([-2.,2.], (7,1))
        start = np.full(7,.1)
        bridge = np.tile(start,(140,1))
        bridge[:,0] += np.arange(1,141)/140
        original = bridge.copy()
        def payload(q):
            mat = np.eye(4)
            mat[:3,:3] = Rotation.from_rotvec([0., .4*np.sin(np.pi*(q[0]-.1))+q[1]-.1, 0.]).as_matrix()
            mat[1,3] = -.34
            return mat
        audit = {}
        result = upright_bridge(start, bridge, payload, limits, .15, .03, audit,
                                finger_centers=lambda q: np.array([-.34+q[2], -.36]))
        self.assertLess(audit["finger_mesh_max_y_m"][249][0], -.26)
        np.testing.assert_allclose(result[-1], bridge[-1])
        np.testing.assert_allclose(bridge, original)
        self.assertLess(audit["peak_deg"], 8.)
        self.assertGreater(audit["minimum_clearance_m"], .001)
        longer = np.tile(start,(194,1))
        longer[:,0] += np.arange(1,195)/194
        extended = upright_bridge(start, longer, payload, limits, .15, .03, {})
        self.assertEqual(extended.shape,(194,7))
        np.testing.assert_allclose(extended[-1],longer[-1])

    def test_bridge_rejects_shelf_front_overlap_even_when_vertical(self):
        import numpy as np
        from full_shelf_recipe_close96 import upright_bridge
        audit = {}
        with self.assertRaisesRegex(Rejected, "clearance outside"):
            upright_bridge(np.zeros(7), np.zeros((140,7)), lambda q: np.eye(4),
                           np.tile([-2.,2.], (7,1)), .15, .03, audit)
        self.assertLess(audit["minimum_clearance_m"], 0.)

    def test_offset_keeps_aisle_and_moves_only_along_shelf_normal(self):
        import numpy as np
        from full_shelf_recipe_close96 import shift_return_tail
        def fk(q):
            matrix = np.eye(4)
            matrix[:3,3] = q[:3]
            return matrix
        route = np.zeros((32,7))
        shifted = shift_return_tail(route, 3, fk)
        np.testing.assert_allclose(shifted[:3], route[:3])
        self.assertAlmostEqual(shifted[-1,1], -.008, places=6)
        self.assertLess(np.max(abs(np.diff(shifted[:,1]))), .001)
        self.assertFalse(route.any())
        with self.assertRaises(Rejected):
            shift_return_tail(route, 3, lambda q: np.eye(4))

    def test_release_envelope_unloads_before_opening(self):
        import numpy as np
        from full_shelf_recipe_close96 import release_envelope
        measured = np.array([.027285786, .028085265])
        archived = np.linspace([.02732244]*2, [.04415197]*2, 86)
        grip = -.1725849975
        commands, coupled, shifted = release_envelope(grip, measured, archived, .05)
        self.assertAlmostEqual(commands[0], grip)
        self.assertTrue(np.all(np.diff(commands) > 0))
        for path in (coupled, shifted):
            np.testing.assert_allclose(path[0], measured)
            np.testing.assert_allclose(path[-1], archived[-1])
            self.assertTrue(np.all(np.diff(path, axis=0) >= 0))
            self.assertLessEqual(np.max(np.diff(path, axis=0)), .00008)
        for wrong in (archived[::-1], archived+.003, archived*np.nan):
            with self.assertRaises(Rejected):
                release_envelope(grip, measured, wrong, .05)

    def test_return_commands_hold_endpoint_and_bound_acceleration(self):
        import numpy as np
        from full_shelf_recipe_close96 import return_commands
        start = np.zeros(7)
        nodes = np.array([[.015]*7, [0.]*7])
        path = return_commands(start, nodes, .05)
        np.testing.assert_allclose(path[5], nodes[0])
        np.testing.assert_allclose(path[-12:], np.zeros((12, 7)))
        for bad in (nodes * 2, nodes * np.nan, nodes[:0]):
            with self.assertRaises(Rejected):
                return_commands(start, bad, .05)

    def test_return_requires_current_verified_turn_and_source(self):
        from full_shelf_recipe_close96 import return_to_slot
        for report in [dict(status="yogurt_held_upright"), dict(return_sha="sha", status="yogurt_retreat_verified")]:
            with self.assertRaisesRegex(Rejected, "confirmed held upright"):
                return_to_slot(*([None] * 11), report)

    def test_centered_can_route(self):
        from full_shelf_recipe_close96 import reviewed_leg_count
        stages = ["lift","withdraw_while_horizontal","raise_in_aisle","right_in_aisle"]
        paths = [[[0.]*7]*n for n in (6,15,5,30)]
        lane = dict(waypoints=2,payload_centers_shelf_m=[[0.]*3]*2)
        plan = dict(gap_center=True,completed_prefix=stages,prefix_arm_paths_rad=paths,retreat_corridor=lane)
        self.assertEqual(reviewed_leg_count(plan,coffee=True),2)
        with self.assertRaises(Rejected):
            reviewed_leg_count(plan)
        for invalid in [dict(completed_prefix=stages[::-1]),dict(prefix_arm_paths_rad=paths[:-1]),
                        dict(prefix_arm_paths_rad=[[[float('nan')]*7]*6]+paths[1:])]:
            with self.assertRaises(Rejected):
                reviewed_leg_count(dict(plan,**invalid),coffee=True)

    def test_checked_lane_length(self):
        from full_shelf_recipe_close96 import reviewed_leg_count
        for n in [5, 7, 8]:
            lane = dict(waypoints=n, payload_centers_shelf_m=[[0.]*3]*n)
            stages = ["lift"] + [f"retreat_corridor_{i:02}" for i in range(1,n+1)] + ["right_in_aisle"]
            paths = [[[0.]*7]]*(n+1) + [[[0.]*7]*31]
            row = dict(retreat_corridor=lane, completed_prefix=stages, prefix_arm_paths_rad=paths)
            self.assertEqual(reviewed_leg_count(row, coffee=n == 5), n)
            with self.assertRaises(Rejected):
                reviewed_leg_count(row, coffee=n != 5)
            for bad in [dict(completed_prefix=stages[:-1]), dict(prefix_arm_paths_rad=paths[1:]),
                        dict(retreat_corridor=dict(lane,waypoints=n-1))]:
                with self.assertRaises(Rejected):
                    reviewed_leg_count(dict(row, **bad), coffee=n == 5)

    def test_cannot_turn_without_prior_retreat(self):
        from full_shelf_recipe_close96 import water_withdraw
        with self.assertRaisesRegex(Rejected, "righting requires"):
            water_withdraw(SimpleNamespace(hold=None), *([None] * 10), {}, corridor=9)

    def test_reject_return_before_fk_on_wrong_arm_branch(self):
        import numpy as np
        from full_shelf_recipe_close96 import return_preview
        audit = {}
        preview = dict(prefix_arm_paths_rad=[np.zeros((31, 7))], arm_path_rad=np.zeros((3,7)),
                       bridge_samples=2, reverse_samples=2)
        with self.assertRaisesRegex(Rejected, "return branch"):
            return_preview(None, None, None, np.zeros(7), np.full(7, .006), preview, audit)
        self.assertEqual(audit["status"], "blocked")

    def test_retreat_preserves_drive_bias_and_rejects_discontinuities(self):
        import numpy as np
        from full_shelf_recipe_close96 import loaded_segment
        zero = np.zeros(7)
        nodes = np.full((3, 7), .012)
        drive, measured = loaded_segment(zero, nodes, zero, zero + .002, .05)
        np.testing.assert_allclose(drive - measured, .002)
        np.testing.assert_allclose(measured[-1], nodes[-1])
        for route, start in [(nodes, zero + .006), (nodes * 15, zero), (nodes * np.nan, zero)]:
            with self.assertRaises(Rejected):
                loaded_segment(zero, route, start, start, .05)

    def test_retreat_cannot_skip_a_leg_or_start_after_short_lift(self):
        from full_shelf_recipe_close96 import water_withdraw
        stages = ["lift"] + [f"retreat_corridor_{i:02}" for i in range(1, 9)]
        for leg, height, order in [(2, .026, stages), (1, .008, stages), (1, .026, stages[:-1])]:
            report = dict(yogurt_retreat_sha="proof", observed_lift_m=height)
            with self.assertRaisesRegex(Rejected, "unverified yogurt retreat"):
                water_withdraw(SimpleNamespace(hold=None), None, None, None,
                               dict(carry_preview=dict(completed_prefix=order)), *([None] * 6),
                               report, corridor=leg)
            self.assertEqual(report["retreat"], [])

    def test_side_bottle_full_lift_stays_on_screened_stage(self):
        path = [[x] * 7 for x in range(6)]
        preview = dict(status="dry_transfer_to_hover_verified", completed_prefix=["lift", "retreat_corridor_01"],
                       prefix_arm_paths_rad=[path, [[0.] * 7]])
        self.assertEqual(lift_nodes(preview, yogurt_full=True).tolist(), path)
        self.assertEqual(lift_nodes(preview).tolist(), path[:2])
        for bad in (dict(status="carry_blocked"), dict(completed_prefix=["right_in_aisle"])):
            with self.assertRaises(Rejected):
                lift_nodes(dict(preview, **bad), yogurt_full=True)

    def test_water_retreat_needs_continuous_airborne_hold(self):
        from full_shelf_recipe_close96 import water_withdraw
        for grasp, lifted, ticks in [(False, True, 100), (True, False, 100), (True, True, 39)]:
            guard = SimpleNamespace(hold=None, held=lambda: grasp, deck_clear_substeps=ticks)
            result = dict(lifted=lifted)
            with self.assertRaises(Rejected):
                water_withdraw(guard, *([None] * 10), result)
            self.assertEqual(result["withdraw"]["commands"], 0)

    def test_water_lift_uses_only_checked_vertical_segment(self):
        path = [[x] * 7 for x in (.001, .002, .003)]
        preview = dict(stages=["lift", "withdraw_for_righting"], lift_height_m=.009,
                       dry_arm_paths_rad=[path, [[.5] * 7]])
        self.assertEqual(lift_nodes(preview, water=True).tolist(), path)
        for change in (dict(stages=["withdraw_for_righting"]), dict(lift_height_m=.01),
                       dict(dry_arm_paths_rad=[path[:-1]]),
                       dict(dry_arm_paths_rad=[path[:2] + [[float("nan")] * 7]])):
            with self.assertRaises(Rejected):
                lift_nodes(dict(preview, **change), water=True)
        self.assertEqual(lift_nodes(dict(prefix_arm_paths_rad=[path * 2])).tolist(), path[:2])

    def test_an_incomplete_carry_is_only_admitted_for_the_open_diagnostic(self):
        candidate = dict(matched_pads=True, approach=dict(status="open_approach_checked"),
                         carry_preview=dict(completed_prefix=["lift"], status="carry_blocked"))
        screen = dict(candidates=[candidate], arm_commands=0, closure_commands=0,
                      arm_seed_measured_rad=[0.] * 7, jaw_seed_measured_m=[.048, .048])
        view = dict(grasp_screen=screen, observation=dict(catalog_pose=dict(origin_m=[1., 0., .5],
                                                                            upright=[0., 0., 1.])))
        trial = dict(case="cola", impulse="cola_outer_edge", active_view=view)
        raw = json.dumps(dict(trials=[trial])).encode()
        path = SimpleNamespace(read_bytes=lambda: raw)
        digest = hashlib.sha256(raw).hexdigest()
        with self.assertRaises((KeyError, ValueError)):
            require_recipe(path, digest, "cola", "cola_outer_edge")
        with self.assertRaisesRegex(ValueError, "digest"):
            require_recipe(path, "0" * 64, "cola", "cola_outer_edge", diagnostic_open_only=True)
        _, recipe, admitted = require_recipe(path, digest, "cola", "cola_outer_edge", diagnostic_open_only=True)
        self.assertEqual(recipe["measured_start_jaws_m"], [.048, .048])
        self.assertEqual(admitted, candidate)


if __name__ == "__main__":
    unittest.main()
