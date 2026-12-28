import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pregrasp_check import round_approaches
from full_shelf_active_view import quiet_stock_before_observation
from short_bottle_trial96 import (STATION96, load_cap_contacts, load_followup_receipt, load_lateral_entry_receipt,
                                  load_relocation_receipt, load_righting_receipt, outward_refit)


class OutwardCropTest(unittest.TestCase):
    def test_truncated_wall_observations_enclose_center_and_reject_mismatch(self):
        from depth_bin_audit29 import wall_box, Rejected
        center = np.array([1.08,-.224])
        a = np.linspace(-2.7,-.5,100)
        normals = np.column_stack((np.cos(a),np.sin(a)))
        surface = center+.028*normals
        near = surface+normals*np.linspace(.00001,.00099,len(a))[:,None]
        far = near-.001*normals
        box = np.array(wall_box(near,far,center,.028,48)["outer_xy_m"])
        self.assertTrue(np.all((box[:,0]<=center)&(center<=box[:,1])))
        with self.assertRaises(Rejected):
            wall_box(near,near,center,.028,48)
        near[50]+=.004*normals[50]
        far[50]+=.004*normals[50]
        with self.assertRaises(Rejected):
            wall_box(near,far,center,.028,48)

    def test_wall_compensation_needs_consistent_bounded_upright_evidence(self):
        from short_bottle_upright_push import wall_return_input, Rejected
        bounds = np.array([[1.0794,1.0834],[-.22433,-.22414]])
        obs = dict(status="upright_geometry_consistent",absolute_tilt_deg_range=[0.,.2],
                   median_origin_delta_m=[.0097,.00122,.00015])
        wall = dict(pre=dict(outer_xy_m=[[1.08138,1.08146],[-.22403,-.22396]]),
                    post=dict(outer_xy_m=[[1.091,1.09109],[-.22275,-.22265]]))
        observed,bias = wall_return_input(obs,bounds,wall,{})
        self.assertAlmostEqual(observed["median_origin_delta_m"][1],.001295)
        self.assertLess(np.linalg.norm(bias),.0006)
        self.assertEqual(obs["median_origin_delta_m"][1],.00122)
        with self.assertRaises(Rejected):
            wall_return_input(dict(obs,absolute_tilt_deg_range=[0.,2.]),bounds,wall,{})
        with self.assertRaises(Rejected):
            wall_return_input(obs,bounds-[0.0001,0.0001],wall,{})
        wall["post"]["outer_xy_m"][1][1]+=.0002
        with self.assertRaises(Rejected):
            wall_return_input(obs,bounds,wall,{})

    def test_visual_residual_is_local_to_the_calibrated_observation(self):
        from short_bottle_upright_push import pivot_visual_bias, Rejected
        views = {k:dict(pre=dict(origin_m=[1.0814,y,1.38])) for k,y in
                 zip(("head","right_head","wrist"),(-.22433,-.22414,-.22425))}
        obs = dict(status="upright_geometry_consistent",views=views,
                   median_origin_delta_m=[.0097,.00122,.00015])
        bounds = np.array([[1.0794,1.0834],[-.22433,-.22414]])
        result = {}
        np.testing.assert_allclose(pivot_visual_bias(obs,bounds,result,catalog_y=-.224),
                                   [.000282136,.000484003,0.],atol=1e-9)
        with self.assertRaises(Rejected):
            pivot_visual_bias(obs,bounds,{},catalog_y=-.222)
        with self.assertRaises(Rejected):
            pivot_visual_bias(dict(obs,median_origin_delta_m=[.0097,-.00122,0]),bounds,{},catalog_y=-.224)
        with self.assertRaises(Rejected):
            pivot_visual_bias(dict(obs,views={"head":views["head"]}),bounds,{},catalog_y=-.224)
        with self.assertRaises(Rejected):
            pivot_visual_bias(dict(obs,status="unresolved"),bounds,{},catalog_y=-.224)

    def test_eased_pivot_bounds_full_cycle_and_preserves_endpoints(self):
        from short_bottle_upright_push import pivot_eased_commands, Rejected
        arm = np.linspace(np.zeros(7),np.arange(7)*.02,180)
        path = np.vstack((arm[0],pivot_eased_commands(arm,.05)))
        cycle = np.vstack((path[0],path,path[::-1],path[0]))
        self.assertLessEqual(abs(np.diff(cycle,axis=0)).max(),.045*.05)
        self.assertLessEqual(abs(np.diff(cycle,n=2,axis=0)).max(),.0625*.05**2)
        np.testing.assert_array_equal(path[-1],arm[-1])
        self.assertTrue((np.diff(path,axis=0)>=0.).all())
        with self.assertRaises(Rejected):
            pivot_eased_commands(arm[[0,-1]],.001)

    def test_pad_yaw_matches_visual_depth_error_in_both_directions(self):
        import short_bottle_upright_push as p
        checker = SimpleNamespace(scene=SimpleNamespace(plan_from_slot=np.eye(4)), indices=np.arange(7))
        seed = np.zeros(9)
        for y in (-.001,.001):
            delta = np.array([.01,y,0.])
            origin = delta + [.7,-.2,.9]
            views = {key:dict(post=dict(origin_m=origin,upright=[0.,0.,1.]))
                     for key in ("head","right_head","wrist")}
            measured = dict(status="upright_geometry_consistent",absolute_tilt_deg_range=[0.,.2],
                            views=views,median_origin_delta_m=delta)
            direction = -delta/np.linalg.norm(delta)
            witness = dict(radial_xy_m=-.028*direction[:2],normal_xyz=direction,depth_m=.0001)
            touch = dict(status="lateral_pad_touch",index=1,witnesses=[witness])
            clear = dict(status="no_touch")
            def advance(*args):
                return [seed+.00005,seed+.0001]
            with patch.object(p,"palm_matrix",return_value=np.eye(4)), \
                    patch.object(p,"side_touch",side_effect=[clear,touch,clear,touch]), \
                    patch.object(p,"translated_prefix",side_effect=advance), \
                    patch.object(p,"tip_pose_segment",side_effect=advance) as tip:
                path = p.visual_return_route(checker,seed,measured,None,.05,None,.098,{})
            np.testing.assert_allclose(tip.call_args.args[3] @ [-1.,0.,0.],direction,atol=1e-10)
            self.assertLessEqual(abs(np.diff(path[:,:7],axis=0)).max(),.045*.05)
            np.testing.assert_array_equal(path[:,7:],0.)

    def test_reverse_probe_rejects_incomplete_or_disagreeing_views(self):
        from short_bottle_upright_push import visual_return_route, Rejected
        views = {key:dict(post=dict(origin_m=[.01,0.,0.])) for key in ("head","wrist")}
        measured = dict(status="upright_geometry_consistent",absolute_tilt_deg_range=[0.,.2],
                        views=views,median_origin_delta_m=[.01,0.,0.])
        with self.assertRaisesRegex(Rejected,"missing independent"):
            visual_return_route(None,None,measured,None,.05,None,.098,{})
        views["right_head"] = dict(post=dict(origin_m=[.014,0.,0.]))
        with self.assertRaisesRegex(Rejected,"outside the isolated"):
            visual_return_route(None,None,measured,None,.05,None,.098,{})

    def test_front_lane_expands_only_post_contact_lateral_crop(self):
        from short_bottle_upright_audit import compare_upright, Rejected
        box = np.array([[-.035,0.,0.],[.035,.08,.16]])
        lane = np.array([[-.041,-.05,0.],[.10,.15,.18]])
        views = {"head": (None,None,np.eye(3),np.eye(4))}
        with patch("short_bottle_upright_audit.local_pose",
                   return_value=dict(origin_m=[0.,0.,0.],upright=[0.,0.,1.])) as fit:
            result = compare_upright(views,views,box,None,lane=lane)
            self.assertEqual(result["status"],"upright_identity_or_pose_unresolved")
            pre,post = (call.args[1] for call in fit.call_args_list)
            np.testing.assert_allclose(pre,[[-.035,0.,.015],[.035,.04,.16]])
            np.testing.assert_allclose(post,[[-.041,0.,.015],[.05,.04,.16]])
            with self.assertRaises(Rejected):
                compare_upright(views,views,box,None,lane=lane[::-1])
            with self.assertRaises(Rejected):
                compare_upright(views,views,box,None,lane=lane,front_depth_margin=.006)
            compare_upright(views,views,box,None,lane=lane,front_depth_margin=.005)
            self.assertAlmostEqual(fit.call_args.args[1][1,1],.045)

    def test_visual_facet_average_preserves_outer_radius_and_rejects_irregular_mesh(self):
        from full_shelf_temporal_track import ring_profile, Rejected
        theta = np.linspace(0,2*np.pi,49)
        xyz = np.vstack([np.c_[.028*np.cos(theta),.028*np.sin(theta),np.full(49,h)]
                         for h in (0.,.08,.145)])
        a = np.pi/48
        mean = .028*np.cos(a)*np.mean(1/np.cos(np.linspace(-a,a,10001)))
        np.testing.assert_allclose(ring_profile(xyz,mean_facets=True).radius,mean,atol=1e-8)
        np.testing.assert_allclose(ring_profile(xyz).radius,.028)
        xyz[2,:2] = .028*np.array([np.cos(theta[2]+.01),np.sin(theta[2]+.01)])
        with self.assertRaises(Rejected):
            ring_profile(xyz,mean_facets=True)

    def test_depth_lag_is_bounded_and_not_a_change_to_acceptance(self):
        from full_shelf_recipe_close96 import centered_gap_goal, GAP_DEPTH_REFERENCE, Rejected
        calibration = dict(reference_sha256=GAP_DEPTH_REFERENCE, lag_m=.00036)
        home = [1.,-.2243]
        bounds = [[.998,1.002],[-.2243,-.2241]]
        goal = centered_gap_goal(home,bounds,calibration)
        self.assertAlmostEqual(goal[1]-.00036, -.2242)
        self.assertEqual(bounds[1],[-.2243,-.2241])
        self.assertEqual(home,[1.,-.2243])
        for lag in (.00045,-.0001,float("nan")):
            with self.assertRaises(Rejected):
                centered_gap_goal(home,bounds,dict(calibration,lag_m=lag))

    def test_paired_hover_needs_both_fixed_views_and_current_strict_evidence(self):
        from full_shelf_recipe_close96 import paired_height_evidence
        cams = {k:dict(margins=[[9.,13.],[9.,13.]]) for k in ("head","right_head")}
        a = dict(status="three_view_height_supported", cameras=cams)
        b = dict(cameras=cams, combined_margins=[[28.,46.],[62.,94.]])
        self.assertTrue(paired_height_evidence(a,b))
        self.assertFalse(paired_height_evidence(a,{}))
        self.assertFalse(paired_height_evidence(dict(a,status="unresolved"),b))
        self.assertFalse(paired_height_evidence(a,dict(b,combined_margins=[[30,44],[60,90]])))
        cams["head"]["margins"][0][0] = 1.
        self.assertFalse(paired_height_evidence(a,b))

    def test_gap_landing_rejects_incomplete_hover_before_planning(self):
        from full_shelf_recipe_close96 import gap_landing_preview
        from recovery import Rejected
        pad = dict(passes_grasp_check=True,force_n=20.)
        step = dict(left=pad,right=pad)
        fit = dict(status="held_profile_consistent",tilt_deg=.2)
        lost = dict(step,right=dict(pad,passes_grasp_check=False))
        for angle, trace in ((3.01,[step]*1086),(.2,[step]*1085),(.2,[step]*1085+[lost])):
            prior = dict(status="yogurt_held_hover", return_trace=trace,
                         return_preview=dict(hover=dict(refinement=dict(fit,tilt_deg=angle))))
            with self.assertRaisesRegex(Rejected,"missing compensated hover retention"):
                gap_landing_preview(None,prior,None,None,None,None,None,.02,{})

    def test_gap_attachment_correction_rejoins_nominal_payload(self):
        from full_shelf_recipe_close96 import compensate_attachment
        from scipy.spatial.transform import Rotation
        from recovery import Rejected
        def fk(q):
            m = np.eye(4)
            m[:3,:3] = Rotation.from_rotvec(q[3:6]).as_matrix()
            m[:3,3] = q[:3]
            return m
        nominal = np.eye(4)
        nominal[2,3] = .09
        observed = nominal.copy()
        observed[0,3] = .002
        observed[:3,:3] = Rotation.from_euler("x",2.95,degrees=True).as_matrix()
        path = np.zeros((12,7))
        adjusted = compensate_attachment(path,10,fk,nominal,observed,{})
        np.testing.assert_array_equal(path[0],adjusted[0])
        np.testing.assert_allclose(fk(adjusted[-1])@observed,nominal,atol=.00002)
        for angle,shift in ((3.01,.002),(2.,.0031)):
            observed[0,3] = shift
            observed[:3,:3] = Rotation.from_euler("x",angle,degrees=True).as_matrix()
            with self.assertRaises(Rejected):
                compensate_attachment(path,10,fk,nominal,observed,{})

    def test_wrist_refit_enforces_total_motion(self):
        from scipy.spatial.transform import Rotation
        from full_shelf_temporal_track import bounded_wrist_refit
        def observed(angle,shift,saturated=False):
            m = np.eye(4)
            m[0,3] = shift
            m[:3,:3] = Rotation.from_euler("x", angle, degrees=True).as_matrix()
            fit = dict(rotation_rad=[.03 if saturated else .01,0],held_out_median_mm=.3)
            return dict(status="held_profile_consistent",pose=m.tolist(),fits=[fit,fit],pixels=530)
        for angle,shift,valid in ((2.96,.0026,True),(3.01,.0026,False),(2.95,.0031,False)):
            with patch("full_shelf_temporal_track.refine_held_profile",
                       side_effect=[observed(2,.002,True),observed(angle,shift)]):
                result = bounded_wrist_refit(None,np.eye(4),None,None)
                self.assertEqual(result["status"]=="held_profile_consistent",valid)
                self.assertEqual("pose" in result,valid)

    def test_gap_continuity(self):
        from short_bottle_trial96 import gap_retreat_continuous
        legs = []
        evidence = dict(retreat=legs, lift_last_substep=dict(substep=725, continuous_clear_substeps=606))
        tick = 725
        for i,count in enumerate((112,112,72,112,72,72,72),1):
            trace = []
            legs.append(dict(leg=i,commands=count,trace=trace))
            for _ in range(count):
                tick += 5
                pad = dict(force_n=20.,passes_grasp_check=True)
                trace.append(dict(left=pad,right=pad.copy(),motion=dict(substep=tick, touching_deck=False,
                    continuous_clear_substeps=tick-119, slip_m=.002, tilt_change_deg=2.95)))
        self.assertTrue(gap_retreat_continuous(evidence))
        step = legs[2]["trace"][44]
        for section,key,value in (("left","force_n",50.1),("right","passes_grasp_check",False),
                                  ("motion","touching_deck",True),("motion","slip_m",.0031),
                                  ("motion","tilt_change_deg",3.01),("motion","substep",0)):
            old = step[section][key]
            step[section][key] = value
            self.assertFalse(gap_retreat_continuous(evidence))
            step[section][key] = old
        legs.pop()
        self.assertFalse(gap_retreat_continuous(evidence))

    def test_lateral_first_preserves_route_endpoint(self):
        from full_shelf_recipe_close96 import lateral_first_gap_route
        from recovery import Rejected
        centers = np.zeros((7,3))
        centers[2:] = [-.0125,-.014,.015]
        centers[3:,0] -= .0125
        paths = [None,None,np.zeros((5,7)),np.ones((5,7)),np.full((3,7),1.02)]
        preview = dict(prefix_arm_paths_rad=paths,retreat_corridor=dict(payload_centers_shelf_m=centers))
        updated, goals = lateral_first_gap_route(preview)
        np.testing.assert_allclose(updated[4][-1],paths[4][-1])
        np.testing.assert_allclose(updated[3][-1],.02)
        np.testing.assert_allclose(goals[2],[-.0125,0,0])
        self.assertEqual(centers[2,1],-.014)
        centers[3,1] += .01
        with self.assertRaises(Rejected):
            lateral_first_gap_route(preview)

    def test_loaded_rejoin_preserves_bias_and_rejects_fast_shift(self):
        from full_shelf_recipe_close96 import blend_loaded_residual
        from recovery import Rejected
        start = np.zeros(7)
        command = start + .002
        path = np.zeros((100,7))
        drive, measured = blend_loaded_residual(path+command,path,command,start,start+.003,.02)
        np.testing.assert_allclose(drive-measured,.002)
        np.testing.assert_allclose(measured[-1],.003)
        for shift, count in ((.006,100),(.003,1),(np.nan,100)):
            with self.assertRaises(Rejected):
                blend_loaded_residual(path[:count]+command,path[:count],command,start,start+shift,.02)

    def test_water_entry_requires_matching_host_and_full_open_approach(self):
        from short_bottle_trial96 import verified_water_entry
        replay = dict(status="open_approach_and_pad_geometry_verified", approach_commands=532,
                      closure_commands=0, continuous_water=True, open_speed_divisor=4,
                      preclose_pad_geometry=[{}] * 3,
                      reviewed_open_pad_sweep=[dict(offset_mm=i, status="bilateral_pads") for i in (0, 1, -1)],
                      visual_checkpoints=[dict(command=i, status="visible_target_pose_confirmed") for i in (251, 366)],
                      fixed_height_witness=dict(status="water_height_confirmed"))
        active = dict(source_sha256="geometry", screen=dict(status="dry_water_exit_checked"), open_replay=replay)
        doc = dict(aligned_stations_sha256=STATION96, loaded_product_actors=108,
                   trials=[dict(case="MineralWater", slot=[2, 6, 1], active_view=active)])
        self.assertIs(verified_water_entry(doc, STATION96, "geometry"), replay)
        with self.assertRaises(ValueError):
            verified_water_entry(doc, "other", "geometry")
        for bad in (dict(closure_commands=1), dict(visual_checkpoints=[]), dict(shelf_arm_stop=True),
                    dict(fixed_height_witness=dict(status="water_height_unresolved"))):
            active["open_replay"] = dict(replay, **bad)
            with self.assertRaises(ValueError):
                verified_water_entry(doc, STATION96, "geometry")

    def test_water_pad_comparison_is_per_finger_and_offset(self):
        from recovery import Rejected
        from short_bottle_trial96 import compare_water_pads
        pads = [dict(jaws_m=[.032 + d, .032 - d]) for d in (0, .001, -.001)]
        self.assertEqual(compare_water_pads(pads, pads), 0.)
        for live in (pads[:2], pads[::-1], pads[:2] + [dict(jaws_m=[np.nan, .033])]):
            with self.assertRaises(Rejected):
                compare_water_pads(pads, live)

    def test_lateral_receipt_pins_station_disturbance_branch_and_first_stroke(self):
        branch = dict(branch=1, shelf_arm_frames={"status": "shelf_arm_frames_passed"},
                      nodes_rad=np.zeros((3, 7)).tolist())
        recipe = dict(contact_height_fraction=.22, yaw_deg=12., finger="r_gripper_finger_link",
                      contact_from_aisle_deg=12., finger_roll_deg=4., branches=[branch])
        touch = dict(hypotheses=9, finger=recipe["finger"], yaw_deg=12., roll_deg=4.,
                     direction_shelf=[-.9781476007338056, .20791169081775931, 0.])
        stroke = dict(status="dry_sample_and_midpoint_geometry_checked", motion_authorized=False,
                      distance_m=.00025, tested=189, peak_pad_depth_m=.00036)
        pair = dict(status="paired_collision_geometry_audited",
                    swept={k: {"independent": {"unsafe": 0}} for k in ("at_rest", "lateral_025")},
                    shelf_pose_rgbd={k: np.eye(4).tolist() for k in ("front", "second")})
        active = dict(status="upright_lateral_first_stroke_geometry_checked", selected_phase="lateral_prefix_only",
                      commands=0, motion_authorized=False, candidates=[recipe],
                      lateral_stroke_candidates=[dict(contact=touch, branch=1, follow_checks=[stroke])],
                      weak_front_scan={"paired_rgbd_gap": pair})
        raw = dict(impact_height_fraction=.22, calibrated_speed_scale=.75, impulse_shelf_ns=[.06, -.024, 0.])
        trial = dict(case="YogurtDrinkBottle", slot=[4, 12, 1], impulse="yogurt_side_impulse_1.00",
                     imposed_disturbance=[raw], active_view=active)
        document = dict(aligned_stations_sha256=STATION96, loaded_product_actors=108, trials=[trial])
        self.assertEqual(load_lateral_entry_receipt(document, "sha")["endpoint_rad"], [0.] * 7)
        pair["swept"]["lateral_025"]["independent"]["unsafe"] = 1
        with self.assertRaises(ValueError):
            load_lateral_entry_receipt(document, "sha")
        pair["swept"]["lateral_025"]["independent"]["unsafe"] = 0
        stroke["tested"] -= 1
        with self.assertRaises(ValueError):
            load_lateral_entry_receipt(document, "sha")
        stroke["tested"] += 1
        raw["impulse_shelf_ns"][1] = -.017
        with self.assertRaises(ValueError):
            load_lateral_entry_receipt(document, "sha")

    def test_relocation_rejects_unmatched_or_unexecuted_pulse_receipts(self):
        deck = {"touching_deck": True}
        advance = dict(arm_commands=116, status="inboard_measured_advance_confirmed", release_commands=0,
                       last_support_substep=deck, visual_target_translation_m=[-.0019, 0., 0.],
                       reached_pose_shelf=np.eye(4).tolist())
        pulse = dict(status="first_righting_visual_follow_not_confirmed", arm_commands=16, release_commands=0,
                     last_support_substep=deck, measured_wrist_rotation_deg=.986, visual_righting_deg=.072)
        pivot = dict(mode="inboard-2mm-feedback", status="three_inboard_advances_confirmed", inboard_sign=-1.,
                     reviewed_third_stage=dict(geometry_checked=True, physical=advance), first_righting_pulse=pulse,
                     replanned_followup=dict(prior_stage_sha256="second"))
        physical = dict(closure_admission={"dry_recovery_geometry_sha256": "lift"}, cola_supported_pivot=pivot)
        trial = dict(case="YogurtDrinkBottle", slot=[4, 12, 1], impulse="yogurt_side_impulse_1.00",
                     active_view={"physical": physical})
        archive = dict(aligned_stations_sha256="station", trials=[trial])
        info = dict(sha256="receipt", station="station", lift_receipt="lift", replay_sha256="second")
        self.assertEqual(load_relocation_receipt(archive, **info)["advance_m"], [-.0019, 0., 0.])
        with self.assertRaises(ValueError):
            load_relocation_receipt(archive, **dict(info, replay_sha256="other"))
        pulse["arm_commands"] = 0
        with self.assertRaises(ValueError):
            load_relocation_receipt(archive, **info)

    def test_cap_screen_admits_only_direct_normal_force_candidates_from_matching_audit(self):
        best = [dict(fraction=.97, radial_deg=0, normal_slack_nm=.008),
                dict(fraction=.98, radial_deg=25, normal_slack_nm=-.05),
                dict(fraction=.93, radial_deg=0, normal_slack_nm=.001)]
        moment = dict(status="offline_one_pad_torque_envelope", arm_commands=0, force_cap_n=1.5,
                      geometry_bound_only=True, best_normal=best)
        trial = dict(case="YogurtDrinkBottle", slot=[4, 12, 1], impulse="yogurt_side_impulse_1.00",
                     active_view=dict(one_pad_moment=moment))
        doc = dict(aligned_stations_sha256="station", trials=[trial])
        self.assertEqual(load_cap_contacts(doc, "station"), [dict(fraction=.97, radial_deg=0)])
        with self.assertRaises(ValueError):
            load_cap_contacts(doc, "elsewhere")
        best[0]["normal_slack_nm"] = -.008
        with self.assertRaises(ValueError):
            load_cap_contacts(doc, "station")

    def test_live_righting_requires_pure_pitch_with_exact_contacts_and_matching_completed_stages(self):
        arm = dict(status="roll_arm_geometry_checked", proxy_samples=0, checked_waypoints=4,
                   arm_path_rad=np.zeros((4, 7)).tolist())
        candidate = dict(yaw_deg=0., geometry_checked=True, arm=arm, pitch_change_deg=2.99)
        dry = dict(status="dry_local_righting_paths_checked", arm_commands=0, candidates=[candidate])
        phase = dict(arm_commands=116, status="inboard_measured_advance_confirmed", release_commands=0,
                     last_support_substep={"touching_deck": True}, visual_target_translation_m=[-.0019, 0., 0.],
                     reached_pose_shelf=np.eye(4).tolist())
        pivot = dict(mode="inboard-2mm-feedback", status="three_inboard_advances_confirmed", inboard_sign=-1.,
                     reviewed_third_stage=dict(geometry_checked=True, physical=phase), dry_from_third=dry,
                     replanned_followup=dict(prior_stage_sha256="second"))
        physical = dict(closure_admission={"dry_recovery_geometry_sha256": "lift"}, cola_supported_pivot=pivot)
        trial = dict(case="YogurtDrinkBottle", slot=[4, 12, 1], impulse="yogurt_side_impulse_1.00",
                     active_view={"physical": physical})
        archive = dict(aligned_stations_sha256="station", trials=[trial])
        info = dict(sha256="receipt", station="station", lift_receipt="lift", replay_sha256="second")
        self.assertEqual(load_righting_receipt(archive, **info)["advance_m"], [-.0019, 0., 0.])
        with self.assertRaises(ValueError):
            load_righting_receipt(archive, **dict(info, replay_sha256="other"))
        arm["proxy_samples"] = 1
        with self.assertRaises(ValueError):
            load_righting_receipt(archive, **info)
        arm["proxy_samples"] = 0
        phase["release_commands"] = 1
        with self.assertRaises(ValueError):
            load_righting_receipt(archive, **info)

    def test_live_followup_requires_matching_held_first_segment_and_dry_second_segment(self):
        pivot = dict(mode="inboard-2mm-feedback", status="inboard_measured_advance_confirmed", inboard_sign=-1.,
                     last_support_substep={"touching_deck": True}, release_commands=0,
                     visual_target_translation_m=[-.00081, 0., 0.],
                     replanned_followup={"commands": 0, "geometry_checked": True})
        physical = dict(closure_admission={"dry_recovery_geometry_sha256": "lift"}, cola_supported_pivot=pivot)
        trial = dict(case="YogurtDrinkBottle", slot=[4, 12, 1], impulse="yogurt_side_impulse_1.00",
                     active_view={"physical": physical})
        archive = dict(aligned_stations_sha256="station", trials=[trial])
        info = dict(sha256="archive", station="station", lift_receipt="lift")
        self.assertEqual(load_followup_receipt(archive, **info)["translation_m"][0], -.00081)
        with self.assertRaises(ValueError):
            load_followup_receipt(archive, **dict(info, for_third=True))
        with self.assertRaises(ValueError):
            load_followup_receipt(archive, **dict(info, station="other"))
        pivot["status"] = "two_inboard_advances_confirmed"
        second = dict(status="inboard_measured_advance_confirmed", arm_commands=84, release_commands=0,
                      last_support_substep={"touching_deck": True}, visual_target_translation_m=[-.00069, 0., 0.])
        pivot["replanned_followup"]["physical"] = second
        self.assertEqual(load_followup_receipt(archive, **dict(info, for_third=True))["second_translation_m"][0], -.00069)
        second["release_commands"] = 1
        with self.assertRaises(ValueError):
            load_followup_receipt(archive, **dict(info, for_third=True))
        second["release_commands"] = 0
        pivot["replanned_followup"]["geometry_checked"] = False
        with self.assertRaises(ValueError):
            load_followup_receipt(archive, **dict(info, for_third=True))

    def test_expansion_preserves_boundary_towards_neighbour(self):
        box = np.array([[0., 0., 0.], [1., 1., 1.]])
        edge_seeds = np.array([[.999, .5, .2]] * 9 + [[.001, .5, .2]] * 9)
        pose = {"origin_m": [1., .5, .2]}
        model = type("Profile", (), {"z": np.array([0., .145])})()
        with patch("short_bottle_trial96.detect", return_value=(
                {"status": "candidate_observed"}, [], edge_seeds)), patch(
                    "short_bottle_trial96.fixed_view_pairs", return_value=({}, {}, {})), patch(
                    "short_bottle_trial96.refit", return_value=({"catalog_pose": pose}, [42], None)):
            result, pixels, expanded = outward_refit({}, {}, box, box, model)
        np.testing.assert_array_equal(expanded[0], box[0])
        np.testing.assert_array_equal(expanded[:, 1:], box[:, 1:])
        self.assertAlmostEqual(expanded[1, 0], 1.145)
        self.assertEqual(result["catalog_pose"], pose)
        self.assertEqual(pixels, [42])

    def test_short_bottle_tip_band_needs_observed_depth_both_sides(self):
        height = .145
        offset = (.81 - .5) * height
        x = (.5 * height + offset) + np.r_[np.linspace(-.009, -.003, 6), np.linspace(.003, .009, 6)]
        points = np.c_[x, np.zeros(len(x)), np.full(len(x), .02)]
        args = ([0., 0., 0.], [1., 0., 0.], .027, height)
        options = dict(offsets=(offset,), angles=(0.,))
        self.assertEqual(list(round_approaches(*args, points, **options)), [])
        self.assertEqual(len(list(round_approaches(*args, points, **options, axial_end_margin_m=.018))), 2)
        self.assertEqual(list(round_approaches(*args, np.repeat(points[:6], 2, axis=0), **options,
                                              axial_end_margin_m=.018)), [])
        with self.assertRaisesRegex(ValueError, "axial margin"):
            list(round_approaches(*args, points, **options, axial_end_margin_m=0.))

    def test_quiet_stock_waits_and_vetoes_a_changed_target(self):
        target, stock = np.eye(4), np.eye(4)
        ticks = []

        def step():
            ticks.append(1)
            if len(ticks) == 13:
                stock[0, 3] = .0016

        hold = SimpleNamespace(env=SimpleNamespace(actors={"products": {"target": target, "stock": stock}}), step=step)
        with patch("full_shelf_active_view.matrix", side_effect=np.copy):
            quiet = quiet_stock_before_observation(hold, target)
            self.assertEqual(quiet["status"], "passive_scene_quiet_for_observation")
            self.assertEqual(len(ticks), 60)
            hold.step = lambda: target.__setitem__((0, 3), .0011)
            self.assertEqual(quiet_stock_before_observation(hold, target)["status"],
                             "passive_scene_changed_before_observation")
