import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from fallen_transfer import direction_sign, estimate, Rejected


class FallEvidence(unittest.TestCase):
    def test_registered_contact_pair(self):
        import json,hashlib
        from copy import deepcopy
        from fallen_transfer import registered_closure_review
        contact=dict(steps=5,disturbance_steps=800,surface=dict(steps=805,tests=805,hits=[]),
                     initial_collisions=[],disturbance_collisions=[],collisions=[])
        v=dict(status="open_approach_and_pad_geometry_verified",closure_commands=0,approach_commands=1,
               trajectory_sha256="a",sweep_sha256="b",contact_verdict=contact)
        t=dict(case="sample",slot=[2,6,1],nominal_box_shelf_m=[[0]*3]*2,
               disturbance_source="centered_rest_fixture",active_view=v)
        doc=dict(aligned_stations_sha256="station",loaded_product_actors=108,row_gap3=True,trials=[t])
        first=json.dumps(doc).encode()
        side=dict(force_n=1.,passes_grasp_check=True)
        v.update(status="grasp_confirmed_without_lift",closure_commands=8,held_tail=[True]*8,
                 closure_admission=dict(entry_sha256=hashlib.sha256(first).hexdigest()),
                 encoder_closure=dict(latched=True),shelf_arm_frames=dict(status="shelf_arm_frames_passed"),
                 held_confirmed=True,station_recheck=dict(consistent=True),
                 closure_contact_trace=[dict(command=i+1,held=True,left=side.copy(),right=side.copy()) for i in range(8)])
        def review(data):
            return registered_closure_review(("a","b"),first,json.dumps(data).encode(),"station")
        self.assertEqual(review(doc)["commands"],8)
        for key in ("slot","force","lost","surface","command"):
            bad=deepcopy(doc)
            trial=bad["trials"][0]
            row=trial["active_view"]["closure_contact_trace"][2]
            if key=="slot": trial["slot"][0]+=1
            if key=="force": row["left"]["force_n"]=50.01
            if key=="lost": row["right"]["force_n"]=0.
            if key=="surface": trial["active_view"]["contact_verdict"]["surface"]["hits"]=[1]
            if key=="command": row["command"]=2
            with self.subTest(key=key),self.assertRaises(Rejected):
                review(bad)

    def test_rest_preview_requires_all_guards(self):
        from wine_landing29 import dry_landing,Rejected
        base=dict(rest_fine_preview=True,contact_conditioned=True,seek_support=True,
                  full_exit=True,precheck_drop=lambda row:None)
        for field in ("seek_support","contact_conditioned","full_exit","precheck_drop",
                      "live_bilateral","split_exit","fine_seat","audit_pad_envelope"):
            with self.subTest(field=field),self.assertRaisesRegex(Rejected,"strict pad"):
                dry_landing(*([None]*9),**dict(base,**{field:not base.get(field)}))

    def test_rest_seat_pair_requires_same_path_load_and_free_exit(self):
        from copy import deepcopy
        from full_shelf_recipe_close96 import rest_seat_pair,Rejected
        sample=dict(commanded_rad=[0.]*7,measured_rad=[0.]*7,left=dict(force_n=20.),right=dict(force_n=20.))
        stage=dict(trace=[deepcopy(sample) for _ in range(8)])
        row=dict(lowering_arm_rad=[[0.]*7],retreat_arm_rad=[[.1]*7],release=dict(opening_jaws_m=[[.046,.046]]),
                 retreat_candidates=[dict(checks=[dict(clear=True)])])
        ref=dict(rest_scene=dict(slot=[3,2,1]),rest_open_reference_m=[.046,.046],
                 contact_plan_sha="source",rest_carry_sha="carry",return_sha="home",
                 status="rest_level_held",rest_in_air=dict(half_level=stage,level=deepcopy(stage),load_bias_rad=[0.]*7),
                 rest_seat_preview=dict(status="seat_screened_only",motion_authorized=False,
                                        descent=dict(commands=10),plan=row))
        with patch("full_shelf_recipe_close96.checked_landing_row",side_effect=lambda plan:plan):
            rest_seat_pair(ref,deepcopy(ref))
            for mismatch in ("exit","force","path","slot","sweep","opening","bias"):
                live=deepcopy(ref)
                audit=live["rest_seat_preview"]
                if mismatch=="exit":
                    audit["plan"]["retreat_candidates"][0]["checks"][0]["clear"]=False
                elif mismatch=="force":
                    live["rest_in_air"]["level"]["trace"][0]["right"]["force_n"]+=.2
                elif mismatch=="path":
                    audit["plan"]["lowering_arm_rad"][0][3]+=.001
                elif mismatch=="slot":
                    live["rest_scene"]["slot"][1]+=1
                elif mismatch=="opening":
                    audit["plan"]["release"]["opening_jaws_m"][0][0]-=.001
                elif mismatch=="bias":
                    live["rest_in_air"]["load_bias_rad"][2]=.006
                else:
                    audit["descent"]["blocked"]=True
                with self.subTest(mismatch=mismatch),self.assertRaises(Rejected):
                    rest_seat_pair(ref,live)

    def test_rest_screen_requires_active_hold(self):
        from full_shelf_recipe_close96 import screen_rest_seat,Rejected
        guard=SimpleNamespace(phase="lift",held=lambda:False,deck_clear_substeps=50)
        report=dict(status="rest_level_held",rest_in_air=dict(status="level_verified"))
        with self.assertRaisesRegex(Rejected,"loaded seat"):
            screen_rest_seat(guard,None,None,None,None,None,report,None)
        self.assertFalse(report["rest_seat_preview"]["motion_authorized"])

    def test_rest_screen_is_planning_only(self):
        import hashlib
        import full_shelf_recipe_close96 as sim
        from unittest.mock import Mock
        from contextlib import ExitStack
        raw=b'{"trials":[{"nominal_box_shelf_m":[[0,0,1],[1,1,2]]}]}'
        run=dict(status="level_verified",digest=hashlib.sha256(raw).hexdigest(),
                 final_visual_pose=np.eye(4),level=dict(trace=[dict(commanded_rad=[.001]*7)]))
        report=dict(status="rest_level_held",rest_in_air=run,rest_open_reference_m=[.046,.046])
        guard=Mock(phase="lift",deck_clear_substeps=40)
        guard.hold.env.control_timestep=.05
        guard.shelf_arm_frames.cell.front=-.25
        checker=SimpleNamespace(start=np.zeros(9),indices=np.arange(7))
        with ExitStack() as stack:
            def stub(name,value):
                return stack.enter_context(patch(name,return_value=value))
            stub("pathlib.Path.read_bytes",raw)
            stub("short_bottle_upright_audit.read_views",{})
            stack.enter_context(patch.dict("sys.modules",shelf_base_repair=SimpleNamespace(
                support_mesh=lambda target:None)))
            stub("rest_landing_review.project_seat",{})
            stub("full_shelf_recipe_close96.SharedExitCheck",checker)
            dry=stub("wine_landing29.dry_landing",{})
            stub("full_shelf_recipe_close96.checked_landing_row",dict(drop_m=.004,lowering_arm_rad=[[0]*7]))
            stub("full_shelf_recipe_close96.return_commands",np.zeros((2,7)))
            verify=stub("full_shelf_recipe_close96.verify_descent_paths",None)
            sim.screen_rest_seat(guard,np.eye(4),None,None,None,Path("."),report,"reference")
        verify.assert_called_once()
        self.assertEqual(dry.call_args.kwargs["open_reference"],[.046,.046])
        self.assertTrue(dry.call_args.kwargs["full_exit"])
        self.assertEqual(report["rest_seat_preview"]["status"],"seat_screened_only")
        self.assertFalse(report["rest_seat_preview"]["motion_authorized"])
        guard.step.assert_not_called()

    def test_slot_rejects_position_error_and_unsupported_rotation(self):
        from rest_landing_review import placement_error
        bounds = [[-.02,.02],[-.01,.01]]
        self.assertEqual(placement_error(bounds,np.eye(4)),[0.,0.])
        for i,j,value in ((0,3,.021),(1,3,.011),(2,2,-1),(2,3,np.nan)):
            pose = np.eye(4)
            pose[i,j] = value
            with self.assertRaises(Rejected):
                placement_error(bounds,pose)

    def test_half_level_rejects_grip_loss_and_tracking_error(self):
        from full_shelf_recipe_close96 import checked_level_endpoint,Rejected
        guard = SimpleNamespace(phase="lift",deck_clear_substeps=50,held=lambda:True)
        row = dict(left=dict(force_n=20),right=dict(force_n=21),commanded_rad=[0.]*7)
        stage = dict(trace=[row],command_count=1,goal=np.eye(4),right_hw=[512,512],wrist_hw=[256,256])
        self.assertEqual(len(checked_level_endpoint(guard,stage,np.eye(4),halfway=True)),7)
        for changed in (dict(held=lambda:False),dict(deck_clear_substeps=39),dict(phase="release")):
            with self.assertRaises(Rejected):
                checked_level_endpoint(SimpleNamespace(**{**vars(guard),**changed}),stage,np.eye(4),halfway=True)
        shifted = np.eye(4)
        shifted[1,3] = .0011
        for half in (True,False):
            with self.assertRaises(Rejected):
                checked_level_endpoint(guard,stage,shifted,halfway=half)
        for force in (0.,50.01,float("nan")):
            row["left"]["force_n"] = force
            with self.assertRaises(Rejected):
                checked_level_endpoint(guard,stage,np.eye(4),halfway=True)

    def test_unreviewed_level_cannot_initiate_motion(self):
        from full_shelf_recipe_close96 import simulate_rest_level,Rejected
        with self.assertRaisesRegex(Rejected,"unreviewed"):
            simulate_rest_level(None,None,None,None,None,None,None,None,None,Path("."),{},__file__)

    def test_comparison_requires_independent_full_check(self):
        from copy import deepcopy
        from inspect_rest_hover import compare_screened_segment
        fit = dict(status="three_view_contact_pose",pose=np.eye(4))
        sweep = dict(command_count=1,goal=np.eye(4),predicted_arm_rad=[0.]*7)
        for key in ("drive","measured"):
            sweep[key+"_lane"] = dict(samples=3,status="shelf_arm_frames_passed",worst=None,entered_frames={})
            sweep[key] = [dict(lateral_mm=x,samples=2,support_contacts=[]) for x in (0,1,-1)]
        record = dict(reference="ref",status="first_segment_screened_only",motion_authorized=False,
                      base=fit,detail=fit,load_bias_rad=[0.]*7,sweep=sweep)
        row = dict(commanded_rad=[0.]*7,measured_rad=[0.]*7,left=dict(force_n=12),right=dict(force_n=12))
        prior = dict(contact_plan_sha="plan",rest_carry_sha="carry",rest_encoder_pilot_sha="pilot",
                     return_sha="return",paired_turn_required=True,compound_transfer=True,
                     lift_commands=145,retained_during_lift=[True]*145,return_trace=[row]*8,
                     rest_level_preview=record,return_preview=dict(hover=dict(refinement=fit)))
        live = deepcopy(prior)
        self.assertEqual(compare_screened_segment(prior,live),[0.]*7)
        for key,value in (("rest_carry_sha","other"),("retained_during_lift",[])):
            with self.assertRaises(ValueError):
                compare_screened_segment(prior,dict(live,**{key:value}))
        live["rest_level_preview"]["sweep"]["goal"][0,3]=.001
        with self.assertRaises(ValueError):
            compare_screened_segment(prior,live)

    def test_clipped_lane_checks_intersections_not_only_endpoints(self):
        from inspect_hover_lane import clipped_margin
        from shelf_arm_frames import ShelfCell
        cell = ShelfCell(-.1,.1,0.,.4,0.,.4)
        vertices = np.array([[.25,-.1,.2],[0.,.1,.2]])
        edges = np.array([[0,1]])
        row = clipped_margin(vertices,edges,cell)
        self.assertAlmostEqual(row["margin_mm"],-27.)
        self.assertEqual(row["face"],"right")
        self.assertNotIn("margin_mm",clipped_margin(vertices-[0,.2,0],edges,cell))

    def test_air_trace_requires_complete_bilateral_feedback(self):
        from inspect_rest_hover import review_air_trace
        row=dict(commanded_rad=[0]*7,measured_rad=[.002]*7,left=dict(force_n=1.),right=dict(force_n=50.))
        stage=dict(command_count=1,trace=[row])
        self.assertEqual(review_air_trace(stage)["force_range_n"],[1.,50.])
        for change in (dict(right=dict(force_n=50.01)),dict(left=dict(force_n=.34)),
                       dict(measured_rad=[float("nan")]*7),dict(commanded_rad=[1.]*7)):
            with self.assertRaises(ValueError):
                review_air_trace(dict(stage,trace=[dict(row,**change)]))
        with self.assertRaises(ValueError):
            review_air_trace(dict(stage,command_count=2))

    def test_level_uses_both_paths_and_all_perturbations(self):
        from inspect_rest_hover import verify_level_sweep
        from copy import deepcopy
        sweep = dict(command_count=2)
        for tag in ("drive","measured"):
            sweep[tag+"_lane"] = dict(status="shelf_arm_frames_passed",samples=5,
                                      worst=dict(margin_m=.002),entered_frames={})
            sweep[tag] = [dict(lateral_mm=x,samples=4,support_contacts=[]) for x in (0,1,-1)]
        self.assertEqual(verify_level_sweep(sweep)["collision_probes"],24)
        for tag in ("drive","measured"):
            for change in (dict(samples=3),dict(lateral_mm=0),dict(support_contacts=["shelf"])):
                bad = deepcopy(sweep)
                bad[tag][-1].update(change)
                with self.assertRaises(ValueError):
                    verify_level_sweep(bad)
            bad = deepcopy(sweep)
            bad[tag+"_lane"]["worst"]["margin_m"] = float("nan")
            with self.assertRaises(ValueError):
                verify_level_sweep(bad)

    def test_visibility_uses_unblocked_rays_only(self):
        from inspect_level_visibility import height_signature
        depth = np.array([[.501,.52,.54,.55]])
        def render(pose):
            return np.array([[np.inf,.52,.54,.55 if pose[2,3]>0 else .57]])
        counts = height_signature(render,np.eye(4),np.arange(4),np.zeros(4,dtype=int),
                                  np.array([True,False,True,True]),depth)
        self.assertEqual(counts,[3,1,2])

    def test_rest_axis_requires_two_witnesses(self):
        from full_shelf_recipe_close96 import matched_rest_axis,Rejected
        from scipy.spatial.transform import Rotation
        fit = dict(status="three_view_contact_pose",pose=np.eye(4))
        evidence = dict(base=fit,detail=dict(fit,pose=np.eye(4)))
        hover = dict(refinement=fit)
        current = evidence["detail"]["pose"]
        current[:3,:3] = Rotation.from_euler("z",7,degrees=True).as_matrix()
        np.testing.assert_array_equal(matched_rest_axis(evidence,hover),current)
        current[0,3] = .0008
        with self.assertRaises(Rejected):
            matched_rest_axis(evidence,hover)
        current[0,3] = 0
        current[:3,:3] = Rotation.from_euler("x",.6,degrees=True).as_matrix()
        with self.assertRaises(Rejected):
            matched_rest_axis(evidence,hover)
        evidence["detail"] = dict(status="rejected")
        with self.assertRaises(Rejected):
            matched_rest_axis(evidence,hover)

    def test_rest_preview_rejects_unverified_source(self):
        from full_shelf_recipe_close96 import rest_preview_reference,Rejected
        with self.assertRaisesRegex(Rejected,"unknown held hover"):
            rest_preview_reference(__file__,{})

    def test_front_faces_depend_on_camera_not_world_origin(self):
        from full_shelf_temporal_track import SingleSidedVisual, mesh_depth
        near = np.array([[-1.,-1.,1.],[1.,-1.,1.],[0.,1.,1.]])
        mesh = SimpleNamespace(vertices=np.vstack([near,near*2]),faces=np.array([[0,1,2],[3,5,4]]),
                               native_visual_profile=object(),triangles_center=np.array([[0,0,1],[0,0,2]]),
                               face_normals=np.array([[0,0,1],[0,0,-1]]))
        view = SingleSidedVisual(mesh)
        frame = np.eye(4)
        frame[2,3] = 3.
        self.assertAlmostEqual(mesh_depth(view,frame,(1,1),np.eye(3),frame)[0,0],2.)
        self.assertAlmostEqual(mesh_depth(mesh,frame,(1,1),np.eye(3),frame)[0,0],1.)
        np.testing.assert_array_equal(view.facing(np.eye(4),frame),mesh.faces[:1])

    def test_trace_delta_checks_before_plateau(self):
        from inspect_rest_hover import trace_delta
        row = dict(commanded_rad=[0]*7,measured_rad=[0]*7,left=dict(force_n=1),right=dict(force_n=2))
        prior = [row]*9
        live = [dict(row,measured_rad=[.001]*7,left=dict(force_n=3))]+[row]*8
        self.assertEqual(trace_delta(prior,live),dict(samples=9,max_encoder_rad=.001,
                                                      max_command_rad=0.,max_force_n=2.))
        with self.assertRaises(ValueError):
            trace_delta(prior,live[1:])
        live[0]["measured_rad"][0] = float("nan")
        with self.assertRaises(ValueError):
            trace_delta(prior,live)

    def test_axial_bound_covers_both_rotations_and_tip(self):
        from inspect_level_clearance import axial_clearance
        from scipy.spatial.transform import Rotation
        box = np.array([[x,y,z] for x in (-.003,.003) for y in (-.004,.004) for z in (0,.1)])
        rear = np.eye(4)
        rear[0,3] = .012
        start = np.eye(4)
        self.assertAlmostEqual(axial_clearance([start,start],box,rear)["interpolated_bound_mm"],2.)
        end = start.copy()
        end[:3,:3] = Rotation.from_euler("y",.03).as_matrix()
        bounds = axial_clearance([start,end],box,rear)
        self.assertLess(bounds["sample_bound_mm"],0.)
        self.assertLess(bounds["interpolated_bound_mm"],bounds["sample_bound_mm"])

    def test_jaw_sweep_catches_intermediate_rear_overlap(self):
        from inspect_level_clearance import opening_envelope
        def fk(q,pair):
            m = np.eye(4)
            m[0,3] = pair[0]
            return dict(gripper_link=m,l_gripper_finger_link=m,r_gripper_finger_link=m)
        body = np.array([[x,y,.004] for x in (-.001,.001) for y in (-.001,.001)])
        hand = {name:[body+[0,0,.01]] for name in fk(None,[0,0])}
        result = opening_envelope(fk,None,[.031,.032],np.eye(4),np.eye(4),
                                  body,body+[.037,0,0],hand,0.)
        for part in result["parts"].values():
            self.assertEqual(part["rear_mm"],0)
            self.assertAlmostEqual(part["deck_mm"],10)

    def test_hover_detail_is_same_camera(self):
        from inspect_rest_stereo import verify_detail
        def camera(n):
            return np.zeros((n,n)),np.zeros((n,n,3)),np.array(
                [[n,0,(n-1)/2],[0,n,(n-1)/2],[0,0,1]]),np.eye(4)
        base = dict(head=camera(256),right_head=camera(256),wrist=camera(128))
        high = dict(head=camera(256),right_head=camera(512),wrist=camera(256))
        verify_detail(base,high)
        for field in (2,3):
            high["wrist"][field][0,0] += .01
            with self.assertRaisesRegex(ValueError,"wrist"):
                verify_detail(base,high)
            high["wrist"] = camera(256)
        high["head"][0][0,0] += .01
        with self.assertRaisesRegex(ValueError,"head depth"):
            verify_detail(base,high)

    def test_axial_shared_rays(self):
        from inspect_rest_stereo import axial_score
        z = np.ones((20,20))
        renders = np.full((31,20,20),1.0015)
        with self.assertRaisesRegex(ValueError,"indistinguishable"):
            axial_score(z,renders)
        renders[22] = 1.0005
        self.assertEqual([v["angle"] for v in axial_score(z,renders)],[7,7])
        renders[0,:10] = np.inf
        with self.assertRaisesRegex(ValueError,"insufficient"):
            axial_score(z,renders)

    def test_axial_disagreement(self):
        from inspect_rest_stereo import axial_score
        z = np.ones((20,20))
        renders = np.full((31,20,20),1.0015)
        parity = np.indices(z.shape).sum(0)%2
        for group in (0,1):
            renders[10+group,parity==group] = 1.0005
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            axial_score(z,renders)

    def test_pad_detail_requires_native_pair(self):
        from short_bottle_upright_push import pad_rear_snapshot
        hold=SimpleNamespace(env=SimpleNamespace(get_obs=lambda: {}))
        views={"head":(np.zeros((256,256)),),"right_head":(np.zeros((256,256)),)}
        with patch("probe_simulation.level_observation",return_value={}), patch(
                "short_bottle_upright_push.sensor_views",return_value=views):
            with self.assertRaisesRegex(Rejected,"native rear"):
                pad_rear_snapshot(hold,np.eye(4))
            views["right_head"]=(np.zeros((512,512)),)
            self.assertIs(pad_rear_snapshot(hold,np.eye(4)),views)

    def test_side_rims_preserved_only_for_matching_geometry(self):
        from fallen_transfer import side_depth_profile
        from radial_pose import RadialProfile
        z=np.array([0.,.0001,.005,.104,.114,.115])
        r=np.array([.0003,.028,.032,.032,.029,.0003])
        angles=np.arange(48)*np.pi/24
        mesh=np.array([[s*np.cos(a),s*np.sin(a),h] for h,s in zip(z,r) for a in angles])
        model=RadialProfile(z,r)
        exact=side_depth_profile(mesh,model)
        np.testing.assert_allclose(exact.z,z)
        self.assertLess(exact.radius.max(),r.max())
        self.assertIs(side_depth_profile(mesh[::2],model),model)
        with self.assertRaises(Rejected):
            side_depth_profile(mesh,RadialProfile(z*1.1,r))

    def test_centered_fit_needs_independent_wrist_and_two_heads(self):
        from fallen_transfer import centered_side_estimate
        views={k:(None,None,None,np.eye(4)) for k in ("head","right_head","wrist")}
        with self.assertRaisesRegex(Rejected,"missing independent"):
            centered_side_estimate({},views,None,None)
        with self.assertRaisesRegex(Rejected,"duplicate head"):
            centered_side_estimate(views,views,None,None)
        views["head"][3][0,3]=.08
        with self.assertRaisesRegex(Rejected,"duplicate wrist"):
            centered_side_estimate(views,views,None,None)

    def test_independent_rear_wall_views_do_not_override_live_check(self):
        from short_bottle_upright_audit import rear_sidewall_review
        from radial_pose import RadialProfile
        model=RadialProfile(np.linspace(0,.105,65),np.full(65,.027))
        nominal=np.array([[-.031,-.031,-.004],[.031,.031,.109]])
        data=dict(status="upright_outside_slot",motion_authorized=False,
                  home_xy_m=[0.,0.],base_xy_m=[.038,.003])
        def view(x):
            pose=np.eye(4)
            pose[0,3]=x
            return np.ones((2,2)),None,np.eye(3),pose
        views=dict(head=view(-.3),right_head=view(.3),wrist=view(0.))
        def arc(center,n=42):
            a=np.linspace(-1.15,1.15,n)
            return (np.column_stack((.027*np.sin(a),center-.027*np.cos(a),np.full(n,.05))),)
        def check(right):
            with patch("full_shelf_visual_probe.points_and_pixels",
                       side_effect=[arc(.057),right,arc(.057)]):
                return rear_sidewall_review(views,nominal,model,data)
        result=check(arc(.057,6))
        self.assertEqual(result["status"],"fitted")
        self.assertFalse(result["motion_authorized"])
        self.assertAlmostEqual(result["minimum_gap_m"],np.hypot(.018,.054)-.054,places=6)
        self.assertEqual(check(arc(.061))["status"],"conflicting_right_view")
        views["wrist"]=views["head"]
        self.assertEqual(check(arc(.057,6))["status"],"unresolved")
        self.assertNotIn("rear_views",data)

    def test_rear_projection_checks_segment_not_just_endpoints(self):
        from short_bottle_upright_audit import rear_path_review
        def check(left,right):
            return rear_path_review([-.04,0],[.04,0],
                dict(head=dict(xy_m=left),right_head=dict(xy_m=right)),.027)
        self.assertEqual(check([0,.055],None)["status"],"rear_unresolved")
        self.assertEqual(check([0,.055],[0,.06])["status"],"rear_unresolved")
        self.assertEqual(check([0,.055],[0,.055])["status"],"rear_margin_blocked")
        good=check([0,.06],[0,.06])
        self.assertAlmostEqual(good["gap_m"],.006)
        self.assertFalse(good["motion_authorized"])

    def test_offset_is_not_a_fall_or_a_motion_permit(self):
        from stock_contact_audit import post_touch_preview
        from short_bottle_upright_audit import recenter_precheck
        vision=dict(status="upright_outside_slot",motion_authorized=False,
                    home_xy_m=[0.,0.],base_xy_m=[.03763,.00295])
        record=dict(post_contact_vision=vision)
        self.assertEqual(post_touch_preview(None,(),record,None)["status"],"incomplete_retreat")
        record["empty_trial"]=dict(status="shoulder_touch_and_return_verified",stage="retreat",
                                   touch=dict(loaded=True))
        result=post_touch_preview(None,(),record,None)
        self.assertFalse(result["motion_authorized"])
        np.testing.assert_allclose(result["translation_m"],[-.01963,0])
        self.assertEqual(post_touch_preview(None,(),record,"collision")["status"],"shape_scene_rejected")
        for xy in ([.021,.003],[np.nan,0.],[0.,0.]):
            with self.assertRaises(Rejected):
                recenter_precheck(dict(vision,base_xy_m=xy))

    def test_arm_incident_always_sweeps_checked_recipe(self):
        from fallen_transfer import screen_fit
        import json
        hold=SimpleNamespace(env=SimpleNamespace(control_timestep=.05))
        fit=dict(axis=[0.,0.,1.],origin_m=[0.,0.,0.])
        screen=dict(status="geometry_only",candidates=[{}],checked_recipe={"candidate_index":0})
        with patch.dict("os.environ",{"CONTACT_TIP_AUDIT":"0"}), \
                patch("full_shelf_visual_probe.matrix",return_value=np.eye(4)), \
                patch("full_shelf_supported_transfer.screen_grasps",return_value=screen), \
                patch("shelf_arm_frames.cell_from_verified_shelf",return_value=SimpleNamespace(front=0.)), \
                patch("shelf_arm_frames.ShelfArmFrames"),patch("shared_exit.SharedExitCheck"), \
                patch("fallen_transfer.audit_tip_sweep",side_effect=Rejected("neighbor collision")) as audit, \
                patch.object(Path,"write_text") as save:
            report=screen_fit(hold,None,None,None,SimpleNamespace(z=[0.,.15]),Path("."),
                              fit,[],None,None,require_sweep=True)
        audit.assert_called_once()
        self.assertEqual(report["sweep_status"],"rejected")
        self.assertEqual(report["arm_commands"],0)
        self.assertEqual(json.loads(save.call_args.args[0])["reason"],"neighbor collision")

    def test_turn_comparison_handles_changed_knot_counts(self):
        from compare_turn_screens import compare
        def plan(count,end):
            q=[[0.]*7]
            carry=dict(completed_prefix=["lift"],prefix_arm_paths_rad=[q*count+[[end]*7]],arm_path_rad=q)
            return dict(checked_recipe=dict(candidate_index=0),
                        candidates=[dict(approach=dict(arm_path_rad=q),carry_preview=carry)])
        row=compare(plan(2,0.),plan(3,.001))["lift"]
        self.assertEqual(row,dict(knots=[3,4],end_mrad=1.,max_mrad=None))
        with self.assertRaises(ValueError):
            compare(plan(2,0.),plan(2,float("nan")))

    def test_registered_scene_rejects_partial_or_conflicting_records(self):
        import json
        from fallen_transfer import registered_scene
        from stock_contact_audit import ARM_LINKS
        view=dict(arm_commands=0,motion_authorized=False,fixture='synthetic_rest',
                  sweep_status='interpolated_hover_geometry_verified')
        trial=dict(case='MineralWater',slot=[2,6,1],disturbance_source='centered_rest_fixture',
                   active_view=view)
        data={'full_shelf_visual_readback.json':dict(trials=[trial],loaded_product_actors=108,
              aligned_stations_sha256='a',row_gap3=dict(counts=[36]*3)),
              'disturbance_contacts.json':dict(steps=800,hits=[]),
              'surface_contacts.json':dict(steps=800,tests=800,hits=[]),
              'before_motion_contacts.json':dict(steps=1,hits=[]),
              'recovery_contacts.json':dict(steps=0,hits=[],hz=100,disturbance_steps=800,
                                            arm_shapes=dict.fromkeys(ARM_LINKS,1))}
        args=(Path('MineralWater_tip'),'MineralWater','a')
        with patch.object(Path,'read_bytes',lambda p:json.dumps(data[p.name]).encode()):
            self.assertEqual(registered_scene(*args),(2,6,1))
            with self.assertRaises(Rejected):
                registered_scene(*args[:2],'b')
            for name,bad in [('surface',dict(steps=799)),('surface',dict(hits=[{}])),
                             ('surface',dict(tests=0)),('disturbance',dict(steps=799)),
                             ('disturbance',dict(hits=[dict(kind='target_stock')])),
                             ('before_motion',dict(hits=[dict(kind='arm_stock')])),
                             ('recovery',dict(arm_shapes={}))]:
                with patch.dict(data[name+'_contacts.json'],bad),self.assertRaises(Rejected):
                    registered_scene(*args)

    def test_passive_band_uses_observed_direction(self):
        from fallen_transfer import passive_band
        with patch("bottle_registration.mesh_band",return_value=dict(mesh_band_passed=True)):
            a,b=[passive_band('MineralWater',None,dict(axis=[x,0,0])) for x in (-1.,1.)]
        self.assertFalse(a['motion_authorized'])
        self.assertEqual(a['site'][1],-b['site'][1])
        self.assertEqual(a['registration']['donor'],'GenericRedWineBottle')

    def test_bottle_requires_whole_return_and_correct_sku(self):
        from fallen_transfer import registered_entry_check
        preview=dict(arm_path_rad=[[0]*7]*5,completed_prefix=['lift','right_in_aisle'])
        plan=dict(shape_screen=dict(registration=dict(registration=dict(sku='MineralWater'),
                  mesh_check=dict(mesh_band_passed=True))),checked_recipe=dict(candidate_index=0,
                  simulation_commands=0,release_not_checked=True),candidates=[dict(carry_preview=preview)])
        check=dict(phase='return_hover',status='interpolated_hover_geometry_verified',
                   legs=[dict(name='lift'),dict(name='right_in_aisle',tilt_deg=.03)],
                   return_hover=dict(endpoint_error_m=.001,sample_count=100))
        samples=[dict(lateral_mm=x,samples=200,support_contacts=[]) for x in (0,1,-1)]
        check['return_hover'].update(status='dry_sweep_checked',projected_bases_m=[[0]*3]*100,
                                     measured=samples,drive=samples)
        registered_entry_check(plan,check,'MineralWater')
        with self.assertRaises(Rejected):
            registered_entry_check(plan,dict(check,return_hover=dict(check['return_hover'],
                                   drive=samples[:2])),'MineralWater')
        with self.assertRaises(Rejected):
            registered_entry_check(plan,check,'SakeBottle')
        for bad in (dict(legs=check['legs'][1:]),dict(status='rejected'),
                    dict(return_hover=dict(endpoint_error_m=.001,sample_count=99))):
            with self.assertRaises(Rejected):
                registered_entry_check(plan,dict(check,**bad),'MineralWater')

    def test_split_turn_keeps_all_knots_and_bias(self):
        from full_shelf_recipe_close96 import loaded_turn,slow_interpolation,loaded_segment
        q=np.zeros(7)
        for n in (32,37,38,62):
            path=np.linspace(q+.01,q+.01*n,n)
            with self.assertRaises(Rejected):
                loaded_segment(q,path,q,q,.05)
            drive,pred=loaded_turn(q,path,q+.001,q+.002,.05)
            np.testing.assert_allclose(pred,slow_interpolation(q,path,20)+.001,atol=1e-12)
            np.testing.assert_allclose(drive[19::20],path+.002,atol=1e-12)
            path[n//2]+=1.
            with self.assertRaises(Rejected):
                loaded_turn(q,path,q,q,.05)
        with self.assertRaises(Rejected):
            loaded_turn(q,np.zeros((63,7)),q,q,.05)

    def test_entry_alignment_rejects_changed_station_and_bad_readback(self):
        from full_shelf_recipe_close96 import entry_alignment
        recipe=dict(visual_pose_shelf=np.eye(4),measured_start_arm_rad=[0.]*7,
                    measured_start_jaws_m=[.04,.04])
        q=np.r_[np.zeros(11),.04,.04]
        q[4]=.0007
        q[12]=.0396
        check=entry_alignment(recipe,np.eye(4),q)
        self.assertTrue(check["consistent"])
        self.assertEqual(check["measured_arm_rad"],q[4:11].tolist())
        self.assertEqual(check["measured_jaws_m"],q[11:13].tolist())
        self.assertEqual(check["visual_pose_shelf"],np.eye(4).tolist())
        q[4],q[12]=0.,.04
        for index,error in ((4,.00151),(10,-.00151),(11,.00101),(12,-.00101)):
            moved=q.copy()
            moved[index]+=error
            self.assertFalse(entry_alignment(recipe,np.eye(4),moved)["consistent"])
        for invalid in (q[:-1],q[:,None],q*np.nan):
            with self.assertRaises(Rejected):
                entry_alignment(recipe,np.eye(4),invalid)
        for angle,ok in [(1.49,True),(1.51,False)]:
            from scipy.spatial.transform import Rotation
            pose=np.eye(4)
            pose[:3,:3]=Rotation.from_euler("x",angle,degrees=True).as_matrix()
            self.assertEqual(entry_alignment(recipe,pose,q)["consistent"],ok)
        for invalid in (np.zeros((4,4)),np.diag([1,1,-1,1]),np.eye(4)*np.nan):
            with self.assertRaises(Rejected):
                entry_alignment(recipe,invalid,q)

    def test_reobserve_after_dry_planning(self):
        from fallen_transfer import screen_after_touch
        from payload_geometry import visual_matrix
        fitted=dict(axis=[1.,0.,0.],origin_m=[0.,0.,0.])
        trial=dict(status="shoulder_touch_and_return_verified",stage="retreat",touch={"loaded":True})
        hold=SimpleNamespace(env=SimpleNamespace(get_obs=lambda: "live"),joints_now=lambda:np.zeros(13))
        swept=dict(visual_pose_shelf=visual_matrix(dict(origin_m=[0.,0.,0.],upright=[1.,0.,0.])),
                   measured_start_arm_rad=[0.]*7,measured_start_jaws_m=[0.,0.])
        for shift,angle,warning,success in [
                (.0002,0.,"no_lateral_warning",True),
                (.0012,0.,"no_lateral_warning",False),
                (.002,0.,"no_lateral_warning",False),
                (0.,.04,"no_lateral_warning",False),
                (0.,0.,"neighbor_profile_unresolved",False)]:
            fresh=dict(catalog_pose=dict(origin_m=[shift,0.,0.],upright=[np.cos(angle),np.sin(angle),0.]))
            with patch("full_shelf_visual_probe.matrix",return_value=np.eye(4)), \
                    patch("full_shelf_visual_probe.sensor_views",return_value="after_plan"), \
                    patch("fallen_transfer.read_views"), \
                    patch("fallen_transfer.after_touch_entry",return_value=(fitted,[])), \
                    patch("review_fallen_neighbors.verified_layout",return_value=((4,12,1),{})), \
                    patch("review_fallen_neighbors.inspect_column",side_effect=[
                        dict(warning="no_lateral_warning"),dict(warning=warning)]), \
                    patch("fallen_transfer.screen_fit",return_value=dict(status="geometry_only",swept_start=swept,
                        sweep_status="interpolated_hover_geometry_verified",arm_commands=0)) as screen, \
                    patch("fallen_transfer.fresh_entry",return_value=(fresh,[0]*70)) as refit:
                response=screen_after_touch(hold,*([None]*7),Path("."),trial=trial,planner=None,
                                            published=Path("."),assets=Path("."))
            self.assertIs(screen.call_args.kwargs["require_sweep"],True)
            self.assertEqual(refit.call_args.args[1],"after_plan")
            self.assertIs(refit.call_args.kwargs["arm_trial"],trial)
            self.assertEqual(response["status"],"geometry_only" if success else "require_new_view")
            self.assertEqual("entry_recheck" in response,success)
            self.assertFalse(response["motion_authorized"])
            self.assertEqual(response["arm_commands"],0)

    def test_touch_open_only_uses_same_episode_and_fresh_obs(self):
        from fallen_transfer import post_touch_open
        env=SimpleNamespace(get_obs=lambda:"new")
        args=(SimpleNamespace(env=env),None,None,None,"stale",None,None,None,Path("."))
        trial=dict(touch=dict(observation_window=10,loaded=True))
        kwargs=dict(trial=trial,planner=None,published=Path("."),assets=None)
        def preview(*args,entry_sink,**kw):
            recipe=dict(candidate_index=0,simulation_commands=0,release_not_checked=True)
            row=dict(carry_preview=dict(start_closed_jaws_m=[.03,.03]))
            entry_sink.update(plan=dict(checked_recipe=recipe,candidates=[row],arm_commands=0,closure_commands=0),
                              check=dict(phase="return_hover",arm_commands=0,status="interpolated_hover_geometry_verified"))
            return dict(station_recheck=dict(consistent=True),entry_recheck=dict(source="arm_touch_probe",
                column_review=dict(warning="no_lateral_warning"),pixels=89))
        with patch("fallen_transfer.screen_after_touch",side_effect=preview), patch(
                "full_shelf_recipe_close96.run_close",return_value=dict(approach_commands=12,status="open")) as run:
            self.assertEqual(post_touch_open(*args,**kwargs)["arm_commands"],12)
            self.assertEqual(run.call_args.args[4],"new")
            self.assertTrue(run.call_args.kwargs["approach_only"])
            self.assertIs(run.call_args.kwargs["arm_trial"],trial)
            trial["touch"]["loaded"]=False
            with self.assertRaises(Rejected):
                post_touch_open(*args,**kwargs)
            run.assert_called_once()

    def test_touch_never_reads_precontact_frames(self):
        from fallen_transfer import fresh_entry
        trial=dict(status="shoulder_touch_and_return_verified",stage="retreat",touch=dict(loaded=True))
        args=(None,None,None,None,Path("."),np.eye(4))
        with patch("fallen_transfer.after_touch_entry",return_value=({},[])) as refit, patch("fallen_transfer.read_views") as read:
            fresh_entry(*args,arm_trial=trial)
            refit.assert_called_once_with(*args,trial["touch"])
            with self.assertRaises(Rejected):
                fresh_entry(*args,arm_trial=dict(trial,stage="approach"))
            with patch.object(Path,"exists",return_value=True),self.assertRaises(Rejected):
                fresh_entry(*args)
            read.assert_not_called()

    def test_unresolved_neighbor_stops_before_screen(self):
        from fallen_transfer import screen_after_touch
        with patch("full_shelf_visual_probe.matrix",return_value=np.eye(4)), \
                patch("fallen_transfer.read_views"), \
                patch("fallen_transfer.after_touch_entry",return_value=({},[])), \
                patch("review_fallen_neighbors.verified_layout",return_value=((4,12,1),{})), \
                patch("review_fallen_neighbors.inspect_column",return_value=dict(warning="neighbor_profile_unresolved")), \
                patch("fallen_transfer.screen_fit") as screen:
            r=screen_after_touch(*([None]*8),Path("."),trial=dict(
                status="shoulder_touch_and_return_verified",stage="retreat",touch={}),
                planner=None,published=Path("."),assets=Path("."))
        screen.assert_not_called()
        self.assertEqual((r["status"],r["arm_commands"],r["motion_authorized"]),("require_new_view",0,False))

    def test_warning_alignment_counts_only_after_warmup(self):
        from audit_warning_time import compare_ticks
        physics=dict(steps=800,hits=[dict(kind="target_stock",first=332)])
        mesh=dict(steps=800,hits=[dict(phase="disturbance",first=325)])
        self.assertEqual(compare_ticks(2,160,physics,mesh),(25,15))
        self.assertEqual(compare_ticks(5,160,physics,mesh),(25,0))
        self.assertEqual(compare_ticks(None,160,physics,mesh),(25,None))
        with self.assertRaises(ValueError):
            compare_ticks(2,160,physics,dict(mesh,steps=799))

    def test_live_warning_can_only_veto_a_conflicting_fit(self):
        from fallen_transfer import check_touch_warning
        w=dict(status="lateral_fall_warning",frame=2,command=15,sign=-1,motion_authorized=False)
        check_touch_warning(w,13,[-1,0,0])
        check_touch_warning(dict(status="unconfirmed",frame=5,command=18,motion_authorized=False),13,[1,0,0])
        for bad in (dict(sign=1),dict(status="observation_rejected"),dict(frame=1,command=14),
                    dict(command=14),dict(motion_authorized=True),dict(status="unconfirmed")):
            with self.assertRaises(Rejected):
                check_touch_warning(dict(w,**bad),13,[-1,0,0])
        with self.assertRaises(Rejected):
            check_touch_warning(w,13,[np.nan,0,0])

    def test_online_warning_latches_first_pair_and_rejects_timing_gaps(self):
        from fallen_transfer import touch_watcher
        views={k:(np.ones((10,10)),None,np.eye(3),np.eye(4)) for k in ("head","right_head")}
        nominal=np.array([[0,0,0],[.08,.08,.15]])
        log=dict(first_command=40)
        watch=touch_watcher(views,nominal)
        with patch("fallen_transfer.direction_sign",return_value=-1), patch(
                "fallen_transfer.vacated_front_evidence",return_value={}):
            watch(log,41,views)
            self.assertEqual(log["warning"]["status"],"unconfirmed")
            watch(log,42,views)
            watch(log,43,views)
            self.assertEqual(log["warning"]["command"],42)
            self.assertEqual(log["warning"]["sign"],-1)
            self.assertFalse(log["warning"]["motion_authorized"])
        for command,current in ((42,views),(41,{})):
            log=dict(first_command=40)
            touch_watcher(views,nominal)(log,command,current)
            self.assertEqual(log["warning"]["status"],"observation_rejected")
            self.assertFalse(log["warning"]["motion_authorized"])

    def test_vacated_front_needs_visible_change_in_both_heads(self):
        from fallen_transfer import vacated_front_evidence
        depth=np.ones((10,10))
        def view(d):
            return (d,None,np.diag([100.,100.,1.]),np.eye(4))
        before={k:view(depth) for k in ("head","right_head")}
        after={k:view(depth+.1) for k in before}
        nominal=np.array([[-.01,-.01,.8],[.1,.1,1.02]])
        self.assertEqual(vacated_front_evidence(before,after,nominal)["head"]["revealed"],100)
        for d in (depth,depth*0,depth*np.nan,depth*np.inf,depth+.004):
            with self.assertRaises(Rejected):
                vacated_front_evidence(before,dict(after,right_head=view(d)),nominal)
        after["head"][3][0,3]=.001
        with self.assertRaises(Rejected):
            vacated_front_evidence(before,after,nominal)

    def test_touch_screen_requires_clean_history(self):
        from stock_contact_audit import shape_scene_rejection,post_touch_preview
        from fallen_transfer import screen_after_touch
        from unittest.mock import Mock
        scan=Mock()
        trial={"status":"shoulder_touch_and_return_verified","stage":"approach"}
        row={"empty_trial":trial,"post_contact_vision":{"status":"upright_no_visible_displacement"}}
        self.assertEqual(post_touch_preview(scan,(),row,None)["status"],"already_upright")
        self.assertEqual(screen_after_touch(*([None]*9),trial=trial,planner=None,published=None)["status"],"incomplete_retreat")
        trace=dict(steps=5,hits=[dict(kind="arm_target")])
        def check(n):
            return shape_scene_rejection(dict(steps=800,hits=[]),dict(steps=1,hits=[]),
                                         dict(steps=n,hits=[]),retreat=trace)
        self.assertIsNone(check(805))
        self.assertEqual(check(804),"incomplete_preplanning_audit")
        trial["stage"]="retreat"
        row["post_contact_vision"]={"side_fall":{"fit":{"valid":True}}}
        trace["hits"].append(dict(kind="target_stock"))
        self.assertEqual(post_touch_preview(scan,(),row,check(805))["status"],"shape_scene_rejected")
        scan.assert_not_called()
        post_touch_preview(scan,(),row,None)
        scan.assert_called_once_with(trial=trial)

    def test_slot_audit_includes_new_and_lost_pixels(self):
        from short_bottle_upright_audit import slot_depth_delta
        def views(z):
            return {k:(np.array([z]),None,np.eye(3),np.eye(4))
                    for k in ("head","right_head","wrist")}
        box=[[-1,-1,.9],[4,1,1.1]]
        a,b=views([1.,2.,1.]),views([2.,1.,0.])
        result=slot_depth_delta(a,b,box)
        self.assertFalse(result["motion_authorized"])
        self.assertEqual(result["views"]["head"],dict(before=2,after=1,union=3,
                          changed=2,invalid=1,max_delta_m=1.))
        b["wrist"][3][0,3]=.001
        with self.assertRaises(Rejected):
            slot_depth_delta(a,b,box)

    def test_quiet_can_needs_two_independent_heads_and_joint_fit(self):
        from types import SimpleNamespace
        from short_bottle_upright_audit import assess_after_contact
        head=dict(absolute_tilt_deg=.4,origin_delta_m=[0.,0.,0.],
                  post=dict(origin_m=[0.,0.,0.],upright=[0.,0.,1.]))
        views=dict(head=head,right_head=head.copy(),wrist=dict(reason="insufficient trusted depth"))
        measured=dict(status="upright_geometry_consistent",views=views,
                      median_origin_delta_m=[0.,0.,0.],post_axis_disagreement_deg=.7,
                      absolute_tilt_deg_range=[.3,.4])
        args=(None,None,None,None,SimpleNamespace(radius=np.ones(65)*.03))
        with patch("short_bottle_upright_audit.compare_upright",return_value=measured), \
             patch("short_bottle_upright_push.stationary_can_reference") as stereo, \
             patch("short_bottle_trial96.outward_refit",side_effect=Rejected("uncertain")):
            self.assertEqual(assess_after_contact(*args)["status"],"require_new_view")
            r=assess_after_contact(*args,quiet_retreat=True)
            self.assertEqual(r["status"],"upright_no_visible_displacement")
            self.assertFalse(r["motion_authorized"])
            stereo.side_effect=Rejected("not supported")
            self.assertEqual(assess_after_contact(*args,quiet_retreat=True)["status"],"require_new_view")
            stereo.reset_mock()
            views["right_head"]["origin_delta_m"]=[.003,0.,0.]
            self.assertEqual(assess_after_contact(*args,quiet_retreat=True)["status"],"require_new_view")
            stereo.assert_not_called()

    def test_sparse_touch_stereo_is_observation_only(self):
        from short_bottle_upright_audit import assess_after_contact
        sparse=dict(status="upright_identity_or_pose_unresolved",views={"head":{}})
        with patch("short_bottle_upright_audit.compare_upright",return_value=sparse), \
             patch("short_bottle_upright_push.stationary_can_reference") as stereo, \
             patch("short_bottle_trial96.outward_refit",side_effect=Rejected("uncertain")):
            args=(None,)*5
            self.assertEqual(assess_after_contact(*args)["status"],"require_new_view")
            stereo.assert_not_called()
            view=assess_after_contact(*args,stereo_reference=True)
            self.assertEqual(view["status"],"upright_no_visible_displacement")
            self.assertFalse(view["motion_authorized"])
            stereo.side_effect=Rejected("no supported depth")
            self.assertEqual(assess_after_contact(*args,stereo_reference=True)["status"],"require_new_view")
            sparse["views"]["head"]["post"]={}
            stereo.reset_mock()
            self.assertEqual(assess_after_contact(*args,stereo_reference=True)["status"],"require_new_view")
            stereo.assert_not_called()

    def test_long_container_heel_band(self):
        from full_shelf_supported_transfer import heel_band,side_fall_portfolio
        sites=side_fall_portfolio(np.array([1.,0.,0.]),centered="heel",refine=True)
        self.assertEqual(heel_band(sites,.112),sites)
        for height in (.16,.205,.235):
            actual=heel_band(sites,height)
            self.assertEqual({round(x+.5*height,4) for x,*_ in actual},{.038,.048})
            deep=heel_band(sites,height,mode="deeper")
            flat=heel_band(sites,height,mode="flat")
            self.assertEqual(len(set(flat)),24)
            self.assertTrue(all(x+.5*height>.035 and a<0 and abs(t)<8 for x,a,_,t in flat))
            self.assertEqual(len(set(deep)),24)
            self.assertTrue(all(abs(x+.5*height-.038)<1e-8 and .76<=f<=.86 for x,_,f,_ in deep))
            fine=heel_band(sites,height,mode="fine")
            self.assertEqual(len(set(fine)),24)
            self.assertTrue(all(abs(x+.5*height-.038)<1e-8 and .88<f<.95 for x,_,f,_ in fine))
        with self.assertRaises(Rejected):
            heel_band(sites,np.nan)

    def test_heel_lean_is_independent_of_jaw_side_and_fall_direction(self):
        from full_shelf_supported_transfer import side_fall_portfolio,round_approaches,closure_axis_pad_stances
        for direction in (-1.,1.):
            axis=np.array([direction,0.,0.])
            sites=side_fall_portfolio(axis,centered="heel",refine=True)
            self.assertEqual(len(set(sites)),24)
            for offset,angle,_,tilt in sites:
                center=(.08+offset)*axis
                poses=round_approaches(np.zeros(3),axis,.03,.16,np.tile(center,(20,1)),
                                       offsets=[offset],angles=[angle])
                pair=list(closure_axis_pad_stances(poses,lambda _:center,[tilt],toward_base=True))
                self.assertEqual(len(pair),2)
                np.testing.assert_allclose(pair[0]["grasp_xyz"],pair[1]["grasp_xyz"])
                self.assertLess((pair[0]["grasp_xyz"]-center)@axis,0.)

    def test_offline_sweep_checks_phase_order_and_support(self):
        from fallen_transfer import audit_tip_sweep
        from unittest.mock import Mock
        fk=Mock()
        fk.get_link_pose.return_value.to_transformation_matrix.return_value=np.eye(4)
        checker=SimpleNamespace(indices=np.arange(7),jaws=[7,8],start=np.zeros(9),
            pp=SimpleNamespace(pinocchio_model=fk,move_group_link_id=1),
            scene=SimpleNamespace(plan_from_slot=np.eye(4)))
        preview=dict(prefix_arm_paths_rad=[np.zeros((3,7))]*3,
                     retreat_corridor=dict(payload_centers_shelf_m=[[0,0,.07]]),
                     completed_prefix=["lift","right_in_aisle","retreat_corridor_01"],
                     start_closed_jaws_m=[.028,.028])
        screen=dict(checked_recipe=dict(candidate_index=0,visual_pose_shelf=np.eye(4)),
                    candidates=[dict(approach=dict(arm_path_rad=np.zeros((2,7))),carry_preview=preview)])
        with patch("shelf_arm_frames.require_arm_frames"),patch("full_shelf_recipe_close96.verify_open_replay"),\
                patch("full_shelf_recipe_close96.check_lift_prefix") as sweep:
            with self.assertRaisesRegex(Rejected,"sequence"):
                audit_tip_sweep(checker,screen,.14,.05,{})
            sweep.assert_not_called()
            preview["completed_prefix"]=["lift","retreat_corridor_01","right_in_aisle"]
            sweep.return_value=[dict(support_contacts=[1])]
            with self.assertRaisesRegex(Rejected,"airborne"):
                audit_tip_sweep(checker,screen,.14,.05,{})
            sweep.return_value=[dict(support_contacts=[])]
            report={}
            audit_tip_sweep(checker,screen,.14,.05,report)
            self.assertEqual(report["status"],"interpolated_prefix_geometry_verified")
            self.assertEqual(len(report["legs"]),3)
            preview.update(stage="fixed_center",bridge_samples=1,reverse_samples=2,
                           arm_path_rad=np.zeros((3,7)),hover_pose_shelf=np.eye(4))
            with patch("full_shelf_recipe_close96.return_preview") as back:
                back.return_value=np.eye(4)[None]
                events=[]
                audit_tip_sweep(checker,screen,.14,.05,report,progress=lambda s,n:events.append((s,n)))
                self.assertEqual([s for s,n in events],["open",*preview["completed_prefix"],"return_hover"])
                self.assertEqual(events[-1][1],60)
                self.assertEqual(report["return_hover"]["sample_count"],60)
                self.assertEqual(report["status"],"interpolated_hover_geometry_verified")
                back.return_value[0,0,3]=.006
                with self.assertRaisesRegex(Rejected,"endpoint"):
                    audit_tip_sweep(checker,screen,.14,.05,report)
                self.assertEqual(report["status"],"rejected")
                preview["arm_path_rad"][1,0]=.02
                with self.assertRaisesRegex(Rejected,"knots"):
                    audit_tip_sweep(checker,screen,.14,.05,{})

    def test_lane_fit_mirrors_and_preserves_the_sweep(self):
        from full_shelf_supported_transfer import lane_wall_sites
        cell=SimpleNamespace(x_min=-.1,x_max=.1,margin=.002)
        sites=[(-.012,-68.,.81,-8.),(-.018,-68.,.81,-8.)]
        for sign in (-1,1):
            fit=lane_wall_sites(sites,.03*sign,sign,.2,cell)
            self.assertAlmostEqual(fit[0][0],-.050)
            self.assertAlmostEqual(fit[1][0],-.056)
            self.assertEqual([s[1:] for s in sites],[s[1:] for s in fit])
            clipped=lane_wall_sites(sites,.09*sign,sign,.2,cell)
            self.assertAlmostEqual(.1+clipped[-1][0],.21*.2)
        self.assertEqual(lane_wall_sites(sites,0,1.,.14,cell),sites)
        with self.assertRaises(Rejected):
            lane_wall_sites(sites,0,.01,.14,cell)

    box = np.array([[.96, .2, 1.], [1.04, .3, 1.2]])

    def test_profile_selection_by_geometry(self):
        from radial_pose import RadialProfile, cylindrical_body
        z=np.linspace(0.,.15,65)
        radius=np.full_like(z,.0335)
        radius[-5:]=.025
        model=RadialProfile(z,radius)
        self.assertTrue(cylindrical_body(model))
        radius[29]-=.000165
        self.assertFalse(cylindrical_body(model))
        radius[29]=np.nan
        with self.assertRaises(Rejected):
            cylindrical_body(model)

    def test_center_step_uses_body_not_base(self):
        from supported_center import center_step
        for side in (-1.,1.):
            pose=np.eye(4)
            pose[:3,2]=[side,0.,0.]
            pose[:3,0]=[0.,0.,-side]
            pose[0,3]=1.-side*.01
            self.assertEqual(center_step(pose,.14,self.box),-side*.002)
            pose[0,3]=1.-side*.07
            with self.assertRaises(Rejected):
                center_step(pose,.14,self.box)
        with self.assertRaises(Rejected):
            center_step(np.eye(4),.14,self.box)

    def vote(self, signs):
        points = [np.tile([1. + s * .06, .25, 1.15], (20, 1)) for s in signs]
        with patch("fallen_transfer.changed", side_effect=points):
            return direction_sign({}, signs, self.box, .2, .03)

    def test_both_sides_relative_to_column(self):
        for sign in (-1, 1):
            self.assertEqual(self.vote([0, sign, sign]), sign)

    def test_mirrored_top_entry(self):
        from full_shelf_supported_transfer import side_fall_portfolio, round_approaches
        for side in (-1., 1.):
            axis = np.array([side, .08, 0.])
            axis /= np.linalg.norm(axis)
            cloud = np.linspace(0., .2, 200)[:, None] * axis
            for offset, angle, _, _ in side_fall_portfolio(axis):
                poses = list(round_approaches(np.zeros(3), axis, .03, .2, cloud,
                                              offsets=[offset], angles=[angle]))
                self.assertEqual(len(poses), 2)
                for pose in poses:
                    self.assertLess(pose["basis"][2][0], -.85)
        with self.assertRaises(Rejected):
            side_fall_portfolio(np.array([0., 1., 0.]))

    def test_fixed_center_yaw_and_reentry(self):
        from full_shelf_supported_transfer import fixed_center_return, yaw_upright
        a, b, c = (np.eye(4) for _ in range(3))
        a[:3,3] = [.3, -.35, .78]
        b[:3,3] = [.28, -.22, .78]
        c[:3,3] = [.28, -.22, .756]
        for yaw in (-90., 30., 180.):
            previous = a
            for stage, pose in fixed_center_return(a,b,c,yaw):
                if stage == "yaw":
                    np.testing.assert_array_equal(pose[:3,3], a[:3,3])
                    self.assertGreaterEqual(pose[:3,0] @ previous[:3,0], np.cos(np.deg2rad(2)) - 1e-9)
                else:
                    self.assertLessEqual(np.linalg.norm(pose[:3,3]-previous[:3,3]), .004001)
                previous = pose
            np.testing.assert_allclose(previous, yaw_upright(c, yaw))
        a[0,2] = .1
        with self.assertRaises(Rejected):
            list(fixed_center_return(a,b,c,30.))

    def test_reject_disagreement_or_single_frame(self):
        for votes in ([1, -1, 1], [0, -1, 0], [0, 0]):
            with self.assertRaisesRegex(Rejected, "ambiguous fall"):
                self.vote(votes)

    def test_extended_height_is_diameter_plus_fit_tolerance(self):
        model=SimpleNamespace(z=np.array([0.,.2]),radius=np.array([.03]))
        with patch("fallen_transfer.direction_sign",return_value=1), patch(
                "fallen_transfer.changed",return_value=np.empty((0,3))) as seen:
            with self.assertRaises(Rejected):
                estimate({},[],{},self.box,model,extend=True)
            self.assertAlmostEqual(seen.call_args.args[2][1,2], self.box[0,2]+.004+.060+.003)

    def test_fresh_and_planned_fit_use_identical_fallback(self):
        from fallen_transfer import supported_estimate
        with patch("fallen_transfer.estimate",side_effect=[Rejected("no consistent supported fit"),42]) as fit:
            self.assertEqual(supported_estimate(1,with_points=True),42)
            fit.assert_called_with(1,extend=True,with_points=True)
        with patch("fallen_transfer.estimate",side_effect=Rejected("depth reprojection conflict")) as fit:
            with self.assertRaises(Rejected):
                supported_estimate(1)
            self.assertEqual(fit.call_count,1)

    def test_revealed_surfaces_alone_cannot_replace_target(self):
        model = SimpleNamespace(z=np.array([0., .2]), radius=np.array([.03]))
        with patch("fallen_transfer.direction_sign", return_value=1), patch(
                "fallen_transfer.changed", return_value=np.empty((0, 3))):
            with self.assertRaisesRegex(Rejected, "no continuous shelf"):
                estimate({}, [], {}, self.box, model, extend=True)


if __name__ == "__main__":
    unittest.main()
