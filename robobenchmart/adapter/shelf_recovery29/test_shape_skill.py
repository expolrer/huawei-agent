import unittest
import numpy as np
from shape_skill import proposals,library


class ShapeTransfer(unittest.TestCase):
    def test_tonic_sweep_queue(self):
        from unittest.mock import patch
        import shape_batch_sim
        import shared_wall_batch
        with patch.object(shape_batch_sim.subprocess,'run') as spawn:
            for host,digest in [('96','a'*64),('29',''),('29','g'*64)]:
                with self.assertRaises(ValueError):
                    shape_batch_sim.start(host,stationary='tonic-sweep:'+digest)
            spawn.assert_not_called()
            shape_batch_sim.start('29',stationary='tonic-sweep:'+'a'*64)
            script=spawn.call_args.args[0][-1]
            for part in ['tonicSweep29.', '--tonic-sweep-digest '+'a'*64, 'flock -w 7200',
                         'CONTACT_PAD_AUDIT=1','--cases TonicWaterCan','--tonic-aperture']:
                self.assertIn(part,script)

    def test_passive_fixture_queue(self):
        from unittest.mock import patch
        import shape_batch_sim
        import shared_wall_batch  # Import SciPy before mocking subprocess on Windows.
        from multi_pose_survey import FIXTURES, CASES
        self.assertTrue(set(CASES).issubset(shared_wall_batch.EXPLICIT_CASES))
        self.assertEqual(len({dx for dx,_,_ in FIXTURES}),5)
        self.assertEqual(len({(s,y) for _,s,y in FIXTURES}),5)
        with patch.object(shape_batch_sim.subprocess,"run") as spawn:
            with self.assertRaises(ValueError):
                shape_batch_sim.start("96",stationary="multi-pose")
            spawn.assert_not_called()
            shape_batch_sim.start("29",stationary="multi-pose")
            script=spawn.call_args.args[0][-1]
            self.assertIn("multi_pose_survey.py 29",script)
            self.assertIn("--cases "+" ".join(CASES),script)
            self.assertIn("flock -w 7200",script)
            self.assertNotIn("--rest-entry",script)
            self.assertNotIn("--rest-screen",script)
            from multi_pose_survey import CAN_CASES
            with self.assertRaises(ValueError):
                shape_batch_sim.start("96",stationary="can-poses")
            shape_batch_sim.start("29",stationary="can-poses")
            script=spawn.call_args.args[0][-1]
            self.assertIn("multi_pose_survey.py 29",script)
            self.assertIn("--cases "+" ".join(CAN_CASES),script)
            self.assertNotIn("--rest-entry",script)
            from multi_pose_survey import MORE_CANS
            self.assertTrue(set(MORE_CANS).issubset(shared_wall_batch.EXPLICIT_CASES))
            self.assertEqual(len(set(MORE_CANS)-set(CASES+CAN_CASES)),7)
            with self.assertRaises(ValueError):
                shape_batch_sim.start("96",stationary="more-cans")
            shape_batch_sim.start("29",stationary="more-cans")
            script=spawn.call_args.args[0][-1]
            self.assertIn("multi_pose_survey.py 29",script)
            self.assertIn("--cases "+" ".join(MORE_CANS),script)
            self.assertIn("flock -w 7200",script)
            self.assertNotIn("--rest-entry",script)
            from multi_pose_survey import CAN_COUPLE, COUPLE_GROUPS
            self.assertEqual(len(set(CAN_COUPLE)),11)
            self.assertIn(CAN_COUPLE,COUPLE_GROUPS)
            self.assertNotIn(MORE_CANS,COUPLE_GROUPS)
            with self.assertRaises(ValueError):
                shape_batch_sim.start("96",stationary="can-couple")
            shape_batch_sim.start("29",stationary="can-couple")
            script=spawn.call_args.args[0][-1]
            self.assertIn("multi_pose_survey.py 29",script)
            self.assertIn("--cases "+" ".join(CAN_COUPLE),script)
            self.assertIn("flock -w 7200",script)

    def test_finished_groups(self):
        from audit_multi_pose import finished_groups
        self.assertEqual(finished_groups("0 0\n1 "),1)
        for log in ("0 1\n","1 0\n","0 0\n0 0\n"):
            with self.assertRaises(ValueError):
                finished_groups(log)

    def test_hover_screen_requires_both_visual_fits(self):
        from types import SimpleNamespace
        from full_shelf_recipe_close96 import screen_bottle_hover,Rejected
        guard=SimpleNamespace(phase="lift",held=lambda:True,deck_clear_substeps=40)
        for bad in (0,1):
            fits=[dict(status="held_profile_consistent") for _ in range(2)]
            fits[bad]["status"]="unresolved"
            report=dict(return_preview=dict(stage="hover",axial_diagnostic=dict(confirmed=True),
                        hover_joint_refit=fits[0],hover=dict(refinement=fits[1])))
            with self.assertRaises(Rejected):
                screen_bottle_hover(guard,None,None,None,None,None,None,report,None)
            self.assertFalse(report["bottle_hover_screen"]["motion_authorized"])

    def test_rim_score_compares_identical_rays_and_flags_depth_bias(self):
        from inspect_rim_direction import paired_ray_score, Rejected
        depth = np.ones(32)
        minus, plus = depth+.0001, depth+.0006
        minus[0], plus[1] = np.inf, np.inf
        result = paired_ray_score(depth,minus,plus)
        self.assertEqual(result["shared"],30)
        self.assertGreater(result["margin_mm"],0)
        self.assertLess(result["edge_margins_mm"][0],0)
        depth[2] = np.nan
        with self.assertRaises(Rejected):
            paired_ray_score(depth,minus,plus)

    def test_level_checks_measured_and_drive_limits(self):
        from inspect_level_clearance import arm_review
        def fk(q,jaws):
            m=np.eye(4)
            m[:3,3]=q[:3]
            return {"gripper_link":m}
        q=np.zeros(7)
        limits=np.tile([-.001,.001],(7,1)).T
        nodes=[np.eye(4) for _ in range(3)]
        nodes[1][0,3]=.0002
        nodes[2][0,3]=.0004
        report=arm_review(fk,limits,q,q,[.03,.03],nodes,1)
        self.assertEqual(len(report["stages"]),2)
        self.assertAlmostEqual(report["stages"][-1]["joint_margin_rad"],.0006)
        drive=q.copy()
        drive[0]=.0007
        with self.assertRaisesRegex(ValueError,"joint limit"):
            arm_review(fk,limits,q,drive,[.03,.03],nodes,1)

    def test_rear_projection_accounts_for_intermediate_crossing(self):
        from inspect_level_clearance import convex_xy, projected_distance, separation
        box=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)*.01
        obstacle=convex_xy(box)
        self.assertEqual(projected_distance(box,obstacle),0.)
        self.assertAlmostEqual(projected_distance(box+[.023,.024,0],obstacle),.005)
        a,b=np.eye(4),np.eye(4)
        a[0,3],b[0,3]=-.03,.03
        gap=separation([a,b],box,box,0.)
        self.assertAlmostEqual(gap["sample_min_mm"],10.)
        self.assertEqual(gap["interpolated_lower_mm"],0.)

    def test_clearance_uses_loaded_compound_bottom(self):
        from inspect_rest_hover import deck_clearance_review
        preview = dict(projected_bases_m=[[0,0,.006],[0,0,.003]],tilts_deg=[0.,5.])
        trial = dict(case="can", nominal_box_shelf_m=[[-.04,-.04,-.004],[.04,.04,.16]],
                     active_view=dict(return_preview=preview))
        base = [[.02,0,0],[-.02,0,0],[0,.02,0],[0,0,.01]]
        top = [[.035,0,.15],[-.035,0,.15],[0,.035,.15],[0,0,.10]]
        mesh = dict(parts=[base,top])
        review = deck_clearance_review(trial, mesh)
        np.testing.assert_allclose(review["last_two_lower_bounds_mm"],[6,3-20*np.sin(np.deg2rad(5))])
        self.assertFalse(review["motion_authorized"])
        preview["tilts_deg"][0] = np.nan
        with self.assertRaises(ValueError):
            deck_clearance_review(trial,mesh)

    def test_fixed_tool_elbow_excursion(self):
        from full_shelf_recipe_close96 import aisle_sight_loop, aisle_sight_entry, Rejected
        def fk(q):
            m = np.eye(4)
            m[:3,3] = [q[0]+q[2],q[1],q[3]]
            return m
        limits = np.tile([-1.,1.],(7,1))
        path = aisle_sight_loop(np.zeros(7), fk, limits)
        self.assertEqual(path.shape,(72,7))
        self.assertAlmostEqual(path[35,2],.24,places=6)
        np.testing.assert_allclose(path[:,0]+path[:,2],0,atol=1e-6)
        np.testing.assert_array_equal(path[-1],np.zeros(7))
        route = np.zeros((5,7))
        route[:,1] = np.arange(1,6)*.01
        entry = aisle_sight_entry(path[-1],path[35],route,fk,limits)
        np.testing.assert_allclose(entry[:,2],.24,atol=1e-6)
        np.testing.assert_allclose([fk(q) for q in entry],[fk(q) for q in route],atol=1e-6)
        with self.assertRaises(Rejected):
            aisle_sight_entry(path[-1],path[-1],route,fk,limits)
        with self.assertRaises(Rejected):
            aisle_sight_entry(path[-1],path[35],route[-1:],fk,limits)
        limits[2,1] = .10
        with self.assertRaises(Rejected):
            aisle_sight_loop(np.zeros(7), fk, limits)

    def test_visibility_distinguishes_front_and_back(self):
        from inspect_aisle_visibility import blocked
        from types import SimpleNamespace
        mesh = SimpleNamespace(vertices=np.array([[0.,0.,1.],[4.,0.,1.],[0.,4.,1.]]),
                               faces=np.array([[0,1,2]]))
        hits = blocked(mesh,np.eye(4),np.eye(4),np.eye(3),np.array([1,1,3]),
                       np.array([1,1,3]),np.array([2.,.9,2.]))
        self.assertEqual(hits.tolist(), [True,False,False])

    def test_visibility_perspective_and_winding(self):
        from inspect_aisle_visibility import blocked
        from types import SimpleNamespace
        # Projected barycentric weights 1/2, 1/4, 1/4 put the surface at 1.6 m.
        for face in ([0,1,2],[2,1,0]):
            mesh = SimpleNamespace(vertices=np.array([[0.,0.,1.],[16.,0.,4.],[0.,16.,4.]]),
                                   faces=np.array([face]))
            hits = blocked(mesh,np.eye(4),np.eye(4),np.eye(3),np.ones(2),np.ones(2),
                           np.array([1.59,1.61]))
            self.assertEqual(hits.tolist(),[False,True])

    def test_midpoint_audit_keeps_tangential_displacement(self):
        from shape_skill import jaw_motion_audit
        row=dict(command=1,measured_jaws_m=[.029,.033],
                 motion=dict(translation_in_palm_m=[0.,.001,.002]))
        view=dict(preload_trace=[dict(measured_m=[.030,.032])],lift_force_trace=[row])
        audit=jaw_motion_audit(view)
        self.assertAlmostEqual(audit["peak_y_residual_mm"],0.)
        self.assertAlmostEqual(audit["peak_center_relative_mm"],2.)
        self.assertFalse(audit["motion_authorized"])
        row["command"]=2
        with self.assertRaises(ValueError):
            jaw_motion_audit(view)

    def test_level_jaws_preserve_pad_depth_and_mirror(self):
        from full_shelf_supported_transfer import level_jaw_sites,Rejected
        from types import SimpleNamespace
        model=SimpleNamespace(z=np.linspace(0,.154,65),radius=np.full(65,.030))
        for sign in (-1,1):
            sites=level_jaw_sites([(.04,62*sign,.81,-8.)],model)
            self.assertTrue(sites)
            for z,a,d,t in sites:
                self.assertTrue(69<=sign*a<=80 and abs(z)+.035<.077)
                self.assertAlmostEqual(d*.030,.024)
        with self.assertRaises(Rejected):
            level_jaw_sites([],model)

    def test_short_can_reuses_clearance_and_retains_tall_paths(self):
        from full_shelf_supported_transfer import level_jaw_sites,Rejected
        from types import SimpleNamespace
        donor=[(.04,-62.,.81,-8.)]
        for h in (.105,.115,.118,.120,.149,.154,.175):
            model=SimpleNamespace(z=np.linspace(0,h,65),radius=np.full(65,.032))
            options=level_jaw_sites(donor,model,fit_short=True)
            if h>=.154:
                self.assertEqual(options,level_jaw_sites(donor,model))
                continue
            with self.assertRaises(Rejected):
                level_jaw_sites(donor,model)
            self.assertTrue(options)
            for z,a,d,t in options:
                self.assertGreater(h/2-abs(z),.035)
                self.assertLess(a,0.)
                self.assertAlmostEqual(d*.032,.024)
        model.z=np.linspace(0,.070,65)
        with self.assertRaises(Rejected):
            level_jaw_sites(donor,model,fit_short=True)

    def test_passive_short_can_preserves_valid_donor_only(self):
        from full_shelf_supported_transfer import level_jaw_sites
        from types import SimpleNamespace
        model=SimpleNamespace(z=np.linspace(0,.115,65),radius=np.full(65,.0325))
        ref=(-.006,65.,.81,0.)
        sites=[ref,(.023,65.,.81,0.),(.01,65.,1.,0.)]
        old=level_jaw_sites(sites,model,fit_short=True)
        self.assertEqual(level_jaw_sites(sites,model,fit_short=True,donor_first=True),[ref]+old)

    def test_rest_balance_scales_around_volume_center(self):
        from full_shelf_supported_transfer import balanced_rest_sites,Rejected
        from types import SimpleNamespace
        model=SimpleNamespace(z=np.linspace(0,.15,65),radius=np.full(65,.03))
        donor=(.042,65.,.81,0.)
        options=balanced_rest_sites([donor],model)
        self.assertAlmostEqual(options[0][0],0.)
        self.assertTrue(all(x[1:]==donor[1:] and abs(x[0])<.04 for x in options))
        model.radius[:25]=.025
        self.assertGreater(balanced_rest_sites([donor],model)[0][0],0.)
        with self.assertRaises(Rejected):
            balanced_rest_sites([(0.,65.,.95,0.)],model)

    def test_rest_lift_checks_matched_collision_free_grip(self):
        import hashlib,json
        from unittest.mock import patch
        from fallen_transfer import Rejected,rest_grip_proof
        entry=b"approach"
        audit=dict(initial_collisions=[],disturbance_collisions=[],collisions=[],steps=2000,
                   disturbance_steps=800,surface=dict(steps=2800,tests=1,hits=[]))
        view=dict(closure_admission=dict(entry_sha256=hashlib.sha256(entry).hexdigest()),
                  trajectory_sha256="route",sweep_sha256="check",closure_commands=80,
                  status="grasp_confirmed_without_lift",held_tail=[True]*8,encoder_closure=dict(latched=True),
                  shelf_arm_frames=dict(status="shelf_arm_frames_passed"),contact_verdict=audit)
        def check(**overrides):
            trial=dict(disturbance_source="centered_rest_fixture",active_view=dict(view,**overrides))
            packet=json.dumps(dict(aligned_stations_sha256="station",trials=[trial])).encode()
            digest=hashlib.sha256(packet).hexdigest()
            with patch("fallen_transfer.REST_GRIPS",{"route":(digest,80)}):
                self.assertEqual(rest_grip_proof(("route","check"),entry,packet,"station"),digest)
        check()
        for invalid in (dict(trajectory_sha256="other"),dict(held_tail=[True]*7+[False]),
                        dict(contact_verdict=dict(audit,collisions=["rear"])),
                        dict(contact_verdict=dict(audit,surface=dict(steps=2800,tests=1,hits=["shelf"])))):
            with self.assertRaises(Rejected):
                check(**invalid)

    def test_rest_entry_requires_paired_receipts_and_matching_station(self):
        import hashlib
        from unittest.mock import patch
        from fallen_transfer import rest_entry_recipe, Rejected
        dry=b'{"arm_commands":0,"closure_commands":0,"checked_recipe":{"candidate_index":0},"candidates":[{"carry_preview":{"start_closed_jaws_m":[0.032,0.033]}}]}'
        sweep=b'{"arm_commands":0,"status":"interpolated_hover_geometry_verified"}'
        hashes=tuple(hashlib.sha256(x).hexdigest() for x in (dry,sweep))
        with patch("fallen_transfer.REST_ENTRIES",{("29","lit"):hashes}):
            recipe,_,_=rest_entry_recipe("29","lit",dry,sweep)
            self.assertTrue(recipe["shape_wrist_check"])
            for args in [("96","lit",dry,sweep),("29","other",dry,sweep),
                         ("29","lit",dry+b" ",sweep),("29","lit",dry,sweep+b" ")]:
                with self.assertRaises(Rejected):
                    rest_entry_recipe(*args)

    def test_encoder_pilot_requires_unbroken_grip_and_clearance(self):
        from full_shelf_recipe_close96 import confirm_encoder_pilot,Rejected
        result=dict(lift_commands=53,retained_during_lift=[True]*53)
        motion=dict(touching_deck=False,continuous_clear_substeps=178,
                    rise_m=.00767,slip_m=.00117,tilt_change_deg=.092)
        confirm_encoder_pilot(result,motion)
        for change in (dict(touching_deck=True),dict(continuous_clear_substeps=39),
                       dict(rise_m=.00599),dict(slip_m=.00201),dict(tilt_change_deg=-.501)):
            with self.assertRaises(Rejected):
                confirm_encoder_pilot(result,dict(motion,**change))
        result["retained_during_lift"][24]=False
        with self.assertRaises(Rejected):
            confirm_encoder_pilot(result,motion)

    def test_alternative_grasp_cannot_reuse_original_sweep(self):
        import hashlib
        from unittest.mock import patch
        from fallen_transfer import rest_entry_recipe,Rejected
        sha=lambda packet: hashlib.sha256(packet).hexdigest()
        key=("96","BerryEnergyCan")
        with patch("fallen_transfer.REST_ENTRIES",{key:(sha(b"a"),sha(b"b"))}), \
             patch("fallen_transfer.LEVEL_ENTRIES",{key:(sha(b"c"),sha(b"d"))}):
            for pair in ((b"a",b"d"),(b"c",b"b")):
                with self.assertRaises(Rejected):
                    rest_entry_recipe(*key,*pair)

    def test_centered_can_scales_candidates_from_midpoint(self):
        from full_shelf_supported_transfer import centered_can_sites, Rejected
        original=(-.026,62.,.95,-8.)
        for height in (.106,.176):
            sites=centered_can_sites([original],height)
            self.assertEqual(sites[0],original)
            np.testing.assert_allclose([s[0]/height for s in sites[1:]],[.27,.20,0.,-.20,-.27])
            self.assertTrue(all(s[1:]==original[1:] for s in sites))
        with self.assertRaises(Rejected):
            centered_can_sites([original],np.nan)

    def test_side_support_is_physical_and_never_moves_the_slot(self):
        from shared_wall_batch import supported_rest_pose,Rejected
        a=np.arange(32)*np.pi/16
        v=np.array([[.035*np.cos(t),.035*np.sin(t),z] for t in a for z in (0,.176)])
        nominal=np.array([[-.039,-.039,.996],[.039,.039,1.180]])
        pose,info=supported_rest_pose(nominal,v,np.array([0,0,.088]))
        x=v@pose[:3,:3].T+pose[:3,3]
        self.assertAlmostEqual(x[:,2].min(),1.0005)
        np.testing.assert_allclose((x.max(0)+x.min(0))[:2],0,atol=1e-8)
        self.assertAlmostEqual(info["angle_deg"],5.625)
        self.assertGreater(info["support_margin_m"],.003)
        with self.assertRaises(Rejected):
            supported_rest_pose(nominal,v,[0,0,.19])

    def test_centered_rest_fixture_is_initialization_only(self):
        from shared_wall_batch import centered_rest_pose,centered_rest_fixture
        pose=centered_rest_pose([[-.039,-.039,.996],[.039,.039,1.180]])
        np.testing.assert_allclose(pose@np.array([0,0,.088,1]),[0,0,1.0355,1],atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(pose[:3,:3]),1.)
        with self.assertRaises(ValueError):
            centered_rest_pose(np.zeros((2,3)))
        from recovery import Rejected
        with self.assertRaisesRegex(Rejected,"exceeds 300"):
            centered_rest_pose([[0,0,0],[.077,.077,.318]])
        self.assertIsNone(centered_rest_fixture(None,None,None,2))

    def test_placement_uses_real_sidewall_not_name(self):
        from shape_skill import placement_profile
        from radial_pose import RadialProfile
        from recovery import Rejected
        profiles={}
        for item in library():
            model=RadialProfile(np.linspace(0,item["height"]/1000,65),np.array(item["rad"])/1000)
            profiles[item["sku"]]=placement_profile(model)
        self.assertEqual(len(profiles),36)
        self.assertEqual(sum(r["barrel"] for r in profiles.values()),14)
        self.assertTrue(profiles["MonsterEnergyDrink"]["barrel"])
        self.assertFalse(profiles["LitEnergyDrinkClassic"]["barrel"])
        self.assertEqual(profiles["GenericRedWineBottle"]["family"],"long_neck")
        model=RadialProfile(np.linspace(0,.175,65),np.full(65,.032))
        self.assertTrue(placement_profile(model)["barrel"])
        model.radius[31]+=.0002
        self.assertFalse(placement_profile(model)["barrel"])
        model.radius[31]=np.nan
        with self.assertRaises(Rejected):
            placement_profile(model)

    def test_held_pair_rejects_slipping_base_or_rotating_top(self):
        import full_shelf_temporal_track as track
        from types import SimpleNamespace
        from unittest.mock import patch
        mesh=SimpleNamespace(vertices=np.array([[0,0,0],[0,0,.15]]))
        def view(x):
            m=np.eye(4)
            m[0,3]=x
            return None,None,None,m
        a=dict(head=view(-.1),right_head=view(.1),wrist=view(0))
        b=dict(a,wrist=view(.05))
        def run(shift=0,angle=0):
            pose=view(.05+shift)[3]
            pose[:2,:2]=[[np.cos(angle),0],[0,1]]
            pose[0,2]=np.sin(angle)
            pose[2,0]=-np.sin(angle)
            pose[2,2]=np.cos(angle)
            with patch.object(track,"audit_temporal_height",side_effect=[dict(pose=pose),dict(pose=np.eye(4))]):
                return track.audit_held_axis_pair(b,a,np.eye(4),mesh,None,{})
        self.assertFalse(run()["motion_authorized"])
        for shift,angle in ((.001,0),(0,.01)):
            with self.assertRaises(track.Rejected):
                run(shift,angle)
        b["head"]=view(-.09)
        with self.assertRaises(track.Rejected):
            run()

    def test_long_neck_recovery_and_legacy_grip_only(self):
        from shape_skill import SHAPE_TRIALS, balanced_bands
        from types import SimpleNamespace
        stock=library()
        wine=next(x for x in stock if x["sku"]=="GenericRedWineBottle")
        recovered=proposals(wine["height"],wine["rad"],stock,-1.,transfer_only=True)[1][0]
        self.assertEqual(recovered["source_recovery_sha256"],"561980dbd50ba9a902c4593ef0cc660bb307dba720be82ea7e17afcb68ca46b3")
        self.assertAlmostEqual(recovered["site"][0],-.05477299969)
        stock=[dict(wine,recipe=[-60,65,.6323326027973549,-8,"grip_only"],
                    trajectory_sha256="d39d8c3e9400c0b356a96b2e35805ff23631b21e02e29a3854ca75acafc31028",
                    grip_sha256="1acef373419467d1ddea520adcbe1fd886af19f1b4c32ef1872a3db7b3705099",recovery_sha256=None,hover_sha256=None)]
        args=(wine["height"],wine["rad"],stock,-1.)
        self.assertEqual(proposals(*args,transfer_only=True)[1],[])
        option=proposals(*args)[1][0]
        self.assertEqual(option["evidence"],"grip_only")
        trial=SHAPE_TRIALS[option["source_trajectory_sha256"]]
        self.assertEqual(option["source_grip_sha256"],trial.grip)
        profile=SimpleNamespace(z=np.linspace(0,.31,65),radius=np.asarray(wine["rad"])*.001)
        sites=balanced_bands([option["site"]],profile)
        self.assertEqual(len(sites),4)
        self.assertTrue(all(-.060<s[0]<0 and s[1]==65 for s in sites))

    def test_axial_witness_needs_three_independent_agreeing_views(self):
        from unittest.mock import patch
        from full_shelf_temporal_track import axial_witness
        views={}
        for x,name in enumerate(("head","right_head","wrist")):
            camera=np.eye(4)
            camera[0,3]=x*.05
            views[name]=(None,None,None,camera)
        def witness(gap,other=50):
            return dict(nominal=dict(score=200,matching=180,observable=200,passed=True,
                                     contradictions=1,appearance=.96),
                        alternatives=[dict(axis=i,offset_m=d,score=200-(other if i else gap))
                                      for i in range(3) for d in (-.006,.006)])
        def check(wrist=22,left=5,right=14,other=50):
            with patch("full_shelf_temporal_track.confirm_wrist_against_offsets",
                       side_effect=[witness(left),witness(right)]):
                r=axial_witness(views,dict(upright=[-1.,0.,0.]),None,None,witness(wrist,other))
            self.assertFalse(r["motion_authorized"])
            return r["confirmed"]
        self.assertTrue(check())
        self.assertFalse(check(left=-1))
        self.assertFalse(check(right=2))
        self.assertFalse(check(wrist=0))
        self.assertFalse(check(other=29))
        for up, lateral, vertical, right, expected in (
                (1,50,27.5,8,True), (-1,50,27.5,8,False),
                (1,29,50,8,False), (1,50,27.5,-1,False), (1,50,1,8,False)):
            with patch("full_shelf_temporal_track.confirm_wrist_against_offsets",
                       side_effect=[witness(5,5),witness(right,right)]):
                sample=witness(lateral,lateral)
                for alt in sample["alternatives"]:
                    if alt["axis"]==2:
                        alt["score"]=200-vertical
                result=axial_witness(views,dict(upright=[0,0,up]),None,None,sample,standing=True)
                self.assertEqual(result["confirmed"],expected)
                self.assertFalse(result["motion_authorized"])
        views["right_head"]=views["head"]
        self.assertFalse(check())

    def test_batch_geometry_binds_one_station_slot_and_candidate(self):
        import hashlib,json
        from unittest.mock import patch
        from shared_wall_batch import shoulder_source,STATION29,STATION96,Rejected
        trial=dict(case="lit",slot=[3,2,1],disturbance_source="stationary_preview",imposed_disturbance=[],
                   active_view=dict(status="shoulder_offset_geometry_only",arm_commands=0,motion_authorized=False))
        sha=hashlib.sha256((json.dumps(trial,indent=2)+"\n").encode()).hexdigest()
        def check(rows,station=STATION29,actors=108):
            doc=dict(aligned_stations_sha256=station,loaded_product_actors=actors,trials=rows)
            return shoulder_source("29","lit",json.dumps(doc).encode())
        with patch("shared_wall_batch.ARM_GRID_TRIALS",{("29","lit"):([3,2,1],sha)}), \
             patch("short_bottle_upright_push.shoulder_contact_window") as window:
            self.assertEqual(check([dict(case="other"),trial]),(trial,sha))
            window.assert_called_once_with(trial["active_view"])
            for changed in [dict(trial,slot=[3,3,1]),dict(trial,imposed_disturbance=[1])]:
                with self.assertRaises(Rejected):
                    check([changed])
            with self.assertRaises(Rejected):
                check([trial],STATION96)
            with self.assertRaises(Rejected):
                check([trial],actors=107)
            with self.assertRaises(ValueError):
                check([trial,trial])

    def test_empty_touch_receipts_do_not_transfer_across_stations(self):
        from shared_wall_batch import EMPTY_TOUCH_RECEIPTS
        self.assertNotIn(("29","TonicWaterCan"),EMPTY_TOUCH_RECEIPTS)
        self.assertNotIn(("96","BlackCoffeeCan"),EMPTY_TOUCH_RECEIPTS)
        self.assertNotEqual(EMPTY_TOUCH_RECEIPTS["29","BlackCoffeeCan"],
                            EMPTY_TOUCH_RECEIPTS["96","TonicWaterCan"])

    def test_two_history_aisle_confirmation(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import full_shelf_temporal_track as track
        def camera(x):
            transform=np.eye(4)
            transform[0,3]=x
            return None,None,None,transform
        now=dict(wrist=camera(.2),head=camera(.5),right_head=camera(.7))
        prior=dict(now,wrist=camera(0.))
        model=SimpleNamespace(z=[0.,.175])
        good=dict(status="held_profile_consistent",view_counts=[899,85,102],
                  tilt_deg=0.,pose=np.eye(4))
        def run(other,history=prior):
            with patch.object(track,"occluded_right_rays",return_value=136), \
                    patch.object(track,"refine_held_profile",side_effect=[good,other]):
                return track.compare_aisle_views(now,history,np.eye(4),model,None)
        self.assertEqual(run(good)["status"],"temporal_aisle_agreement")
        with self.assertRaises(track.Rejected):
            run(good,dict(prior,head=camera(.51)))
        for counts in ([899,49,102],[239,85,102],[899,85,4]):
            with self.assertRaises(track.Rejected):
                run(dict(good,view_counts=counts))
        for index in (2,3):
            shifted=np.eye(4)
            shifted[0,index]=.006 if index==2 else .001
            with self.assertRaises(track.Rejected):
                run(dict(good,pose=shifted))

    def test_upper_wall_uses_full_band_not_just_center(self):
        from shape_skill import upper_wall_bands
        z=np.linspace(0,.18,101)
        r=np.full_like(z,.03)
        self.assertEqual(upper_wall_bands(z,r),(.84,.74,.68))
        r[81]=.024
        self.assertEqual(upper_wall_bands(z*1.2,r*1.1),(.74,.68))
        r[70:]=.02
        self.assertEqual(upper_wall_bands(z,r),())
        with self.assertRaises(ValueError):
            upper_wall_bands(z[::-1],r)

    def test_loaded_return_checks_interpolated_middle_and_encoder_shift(self):
        from unittest.mock import Mock,patch
        from full_shelf_recipe_close96 import check_loaded_commands,Rejected
        checker=Mock(indices=np.arange(7))
        checker.pp.joint_limits=[[-1,1]]*7
        frames=Mock()
        frames.audit.return_value=dict(status="shelf_arm_frames_passed",samples=7)
        drive=np.zeros(7)
        measured=drive+.002
        commands=np.zeros((3,7))
        commands[1,2]=.1
        rows=[dict(lateral_mm=x,support_contacts=[],samples=6) for x in (0,1,-1)]
        def run():
            check_loaded_commands(checker,frames,np.eye(4),drive,measured,commands,{})
        with patch("full_shelf_recipe_close96.check_lift_prefix",return_value=rows) as sweep:
            run()
            self.assertEqual(sweep.call_count,2)
            np.testing.assert_array_equal(sweep.call_args_list[0].args[2],commands)
            np.testing.assert_allclose(sweep.call_args_list[1].args[2],commands+.002)
            with patch.dict(rows[-1],support_contacts=["rear"]),self.assertRaises(Rejected):
                run()
            commands[1,2]=.999
            with self.assertRaises(Rejected):
                run()

    def test_rest_turn_requires_each_loaded_segment(self):
        from unittest.mock import patch
        from shared_wall_batch import rest_turn_reference,Rejected
        def leg(i,dwell):
            trace=[dict(left=dict(force_n=20.),right=dict(force_n=21.)) for _ in range(20+dwell)]
            def offsets():
                return [dict(lateral_mm=mm,samples=40,support_contacts=[]) for mm in (0,1,-1)]
            lane=dict(status="shelf_arm_frames_passed",samples=41)
            return dict(leg=i,dwell_ticks=dwell,interpolation=20,commands=len(trace),trace=trace,
                        drive=offsets(),measured=offsets(),drive_lane=lane,measured_lane=lane.copy(),
                        center_error_m=.004,visual_tilt_deg=.5,turn_trim_rad=[.001]*7,
                        final_wrist=dict(status="wrist_pose_confirmed_against_offsets"))
        view=dict(status="yogurt_held_upright",contact_plan_sha="plan",rest_carry_sha="lift",
                  encoder_pilot_verified=True,retreat=[leg(1,12),leg(2,20)],
                  contact_verdict=dict(steps=20,disturbance_steps=10,disturbance_collisions=[],
                                       collisions=[],initial_collisions=[],surface=dict(steps=30,hits=[])),
                  return_preview=dict(status="dry_sweep_checked",diagnostic_only=True,end_deg=.5,
                                      hover_error_m=[.002,0,0]))
        def check(**changes):
            return rest_turn_reference(dict(view,**changes),"plan","lift",(6,1,1))
        self.assertEqual(len(check()["trace"]),8)
        for changes in (dict(contact_plan_sha="other"),dict(rest_carry_sha="other"),
                        dict(retreat=view["retreat"][::-1]),dict(return_preview=dict(status="blocked")),
                        dict(contact_verdict=dict(view["contact_verdict"],collisions=["rear"]))):
            with self.assertRaises(Rejected):
                check(**changes)
        for field in ("drive","measured"):
            for bad in (dict(samples=39),dict(lateral_mm=1),dict(support_contacts=["rear"])):
                with patch.dict(view["retreat"][0][field][-1],bad),self.assertRaises(Rejected):
                    check()
            with patch.dict(view["retreat"][1][field+"_lane"],samples=40),self.assertRaises(Rejected):
                check()
        view["retreat"][0]["trace"][3]["right"]["force_n"]=50.1
        with self.assertRaises(Rejected):
            check()

    def test_contact_needs_paired_geometry_and_empty_sweep(self):
        from unittest.mock import patch
        from shared_wall_batch import (reviewed_touch_window, ARM_PACKETS, ARM_GRID_TRIALS,
                                       EMPTY_TOUCH_RECEIPTS)
        old=("29","BlackCoffeeCan")
        key=("29","lit")
        slot,geometry=ARM_GRID_TRIALS[key]
        source=dict(case="lit",slot=slot)
        self.assertTrue(reviewed_touch_window(dict(case=old[1]),ARM_PACKETS[old],EMPTY_TOUCH_RECEIPTS[old]))
        with patch.dict(EMPTY_TOUCH_RECEIPTS,{key:"a"*64}):
            self.assertTrue(reviewed_touch_window(source,geometry,"a"*64))
            self.assertFalse(reviewed_touch_window(source,geometry,EMPTY_TOUCH_RECEIPTS[old]))
            self.assertFalse(reviewed_touch_window(source,ARM_PACKETS[old],"a"*64))
            self.assertFalse(reviewed_touch_window(dict(source,slot=[3,3,1]),geometry,"a"*64))
            self.assertFalse(reviewed_touch_window(dict(source,case="BerryEnergyCan"),geometry,"a"*64))

    def test_shoulder_window_checks_all_nine_offsets(self):
        from itertools import product
        from short_bottle_upright_push import shoulder_contact_window,Rejected
        for first in (40,41):
            rows=[dict(x_m=x,y_m=y,index=i,status="lateral_pad_touch",witnesses=[{}])
                  for (x,y),i in zip(product((-.001,0.,.001),repeat=2),[first,42,43,47,48,50,54,55,56])]
            branch=dict(offset_checks=rows,contact=rows[4].copy())
            proof=dict(first_touch_index=first,last_touch_index=56,
                       candidates=[dict(finger="l_gripper_finger_link",branches=[branch])])
            self.assertEqual(shoulder_contact_window(proof),(first,48,56))
            for i,change in ((0,dict(index=first-1)),(4,dict(index=49)),(8,dict(x_m=0.)),(5,dict(witnesses=[]))):
                old=rows[i]
                rows[i]=dict(old,**change)
                with self.assertRaises(Rejected):
                    shoulder_contact_window(proof)
                rows[i]=old

    def test_centroid_bands_preserve_grasp_and_reapply_lane_limit(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from shape_skill import balanced_bands
        from full_shelf_supported_transfer import transferred_lane_sites
        model=SimpleNamespace(z=np.array([0.,.176]),radius=np.array([.035,.035]))
        site=(-.032,62.,.95,-8.)
        options=balanced_bands([site,site],model)
        np.testing.assert_allclose([s[0] for s in options],[0.,-.008,-.016,-.024])
        self.assertTrue(all(s[1:]==site[1:] for s in options))
        self.assertEqual(balanced_bands([(0.,*site[1:])],model),[])
        with patch("full_shelf_supported_transfer.lane_wall_sites",return_value=[(-.012,0,0,0)]):
            adjusted=transferred_lane_sites(options,0,-1,.176,None)
            self.assertTrue(all(s[0]<=-.012 for s in adjusted))

    def test_balance_screen_ranks_only_existing_bands(self):
        from types import SimpleNamespace
        from shape_skill import balance_sites
        model=SimpleNamespace(z=[0,.1,.2,.3],radius=[.035,.035,.015,.015])
        sites=[(-.095,65,.69,8),(-.04,65,.69,8),(-.04,65,.62,8)]
        ranked,center=balance_sites(sites,model)
        self.assertTrue(.09<center<.14)
        self.assertEqual(ranked,sites[1:]+sites[:1])
        model.z=[0,.1,.1,.3]
        with self.assertRaises(ValueError):
            balance_sites(sites,model)

    def test_warning_consecutive_frames_and_camera_identity(self):
        import fallen_transfer as ft
        from unittest.mock import patch
        box=np.array([[-.04,-.04,0],[.04,.04,.24]])
        ray=(None,None,np.eye(3),np.eye(4))
        pair=dict(head=ray,right_head=ray)
        with patch.object(ft,"direction_sign",side_effect=[ft.Rejected("mixed"),-1]), patch.object(
                ft,"vacated_front_evidence",return_value={}):
            self.assertEqual(ft.early_fall_warning(pair,[pair],box)["status"],"unconfirmed")
            note=ft.early_fall_warning(pair,[pair,pair,pair,{}],box)
            self.assertEqual((note["frame"],note["sign"],note["motion_authorized"]),(3,-1,False))
        with self.assertRaises(ft.Rejected):
            ft.early_fall_warning(pair,[pair,dict(head=ray)],box)

    def test_heel_sweep_keeps_deck_and_pivot(self):
        from audit_shape_falls import heel_sweep
        points=np.array([[x,0.,z] for x in (-.03,.03) for z in (-.1,.1)])
        for sign in (-1,1):
            for deg in (0,20,45,90):
                r,d=heel_sweep(points,sign,deg)
                moved=points@r.T+d
                self.assertAlmostEqual(moved[:,2].min(),-.1)
                i=0 if sign<0 else 2
                np.testing.assert_allclose(moved[i],points[i])
                self.assertAlmostEqual(np.linalg.det(r),1.)

    def test_slanted_bottle_extends_depth_only_at_far_end(self):
        from fallen_transfer import axial_crop
        crop=np.array([[-.04,-.09,0],[.38,.044,.073]])
        for sign in (-1,1):
            extra=axial_crop(crop,np.zeros(3),.31,.035,.55*sign,0.)
            np.testing.assert_array_equal(extra[:,[0,2]],crop[:,[0,2]])
            self.assertGreater(sign*extra[int(sign>0),1],.18)
            self.assertEqual(extra[int(sign<0),1],crop[int(sign<0),1])

    def test_temporal_diagnostic_cannot_override_current_camera(self):
        from unittest.mock import patch
        import full_shelf_temporal_track as track
        z=np.full((8,8),.3)
        view=(z,None,None,None)
        with patch.object(track,"radial_depth",return_value=np.full_like(z,.65)):
            self.assertEqual(track.occluded_right_rays(view,None,None),64)
            for depth in (0.,np.nan,.65,.9):
                z[1,1]=depth
                with self.assertRaises(track.Rejected):
                    track.occluded_right_rays(view,None,None)
        with self.assertRaises(track.Rejected):
            track.contact_triangulation(dict(aisle_head=view,head=view,wrist=view),None,None,None,{})

    def test_landing_detail_is_coincident_and_does_not_replace_approach(self):
        from unittest.mock import patch
        from probe_simulation import landing_observation,paired_wrist
        from types import SimpleNamespace
        class Agent:
            @property
            def _sensor_configs(self):
                return [SimpleNamespace(uid="fetch_hand",width=128,height=128)]
        with paired_wrist(Agent):
            sensors=Agent()._sensor_configs
        self.assertEqual(len(Agent()._sensor_configs),1)
        self.assertEqual([s.width for s in sensors],[128,256])
        obs=dict(sensor_param={},sensor_data={})
        for s in sensors:
            n=s.width
            k=np.diag([n/128,n/128,1])@np.array([[41.093925,0,64],[0,41.093925,64],[0,0,1]])
            obs["sensor_param"][s.uid]=dict(intrinsic_cv=k[None],cam2world_gl=np.eye(4)[None])
            obs["sensor_data"][s.uid]=dict(rgb=np.zeros((1,n,n,3)),depth=np.zeros((1,n,n,1)))
        with patch.dict("os.environ",SIM_LANDING_DETAIL="1"):
            self.assertEqual(landing_observation(obs)["sensor_data"]["fetch_hand"]["depth"].shape[1],256)
            self.assertEqual(obs["sensor_data"]["fetch_hand"]["depth"].shape[1],128)
            obs["sensor_param"]["fetch_hand_detail"]["cam2world_gl"][0,0,3]=.001
            with self.assertRaises(ValueError):
                landing_observation(obs)

    def test_pad_wrist_camera_is_separate_and_calibrated(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from probe_simulation import paired_wrist,level_observation,pad_wrist_observation
        class Agent:
            @property
            def _sensor_configs(self):
                return [SimpleNamespace(uid="fetch_hand",width=128,height=128),
                        SimpleNamespace(uid="right_base_camera_link",width=256,height=256)]
        with patch.dict("os.environ",SIM_LANDING_DETAIL="1",SIM_LEVEL_STEREO_DETAIL="1",
                        SIM_PAD_WRIST_DETAIL="1",SIM_PAD_REAR_DETAIL="1",
                        CONTACT_PAD_CYCLE="1",CONTACT_PAD_RECENTER="0"),paired_wrist(Agent):
            obs=dict(sensor_param={},sensor_data={})
            for s in Agent()._sensor_configs:
                n=s.width
                k=np.array([[41.093925*n/128,0,n/2],[0,41.093925*n/128,n/2],[0,0,1]])
                obs["sensor_param"][s.uid]=dict(intrinsic_cv=k[None],cam2world_gl=np.eye(4)[None])
                obs["sensor_data"][s.uid]=dict(rgb=np.zeros((1,n,n,3)),depth=np.zeros((1,n,n,1)))
            self.assertEqual(pad_wrist_observation(obs)["sensor_data"]["fetch_hand"]["depth"].shape[1],512)
            self.assertEqual(level_observation(obs)["sensor_data"]["fetch_hand"]["depth"].shape[1],256)
            self.assertEqual(obs["sensor_data"]["fetch_hand"]["depth"].shape[1],128)
            obs["sensor_param"]["pad_wrist_detail"]["cam2world_gl"][0,1,3]=.001
            with self.assertRaises(ValueError):
                pad_wrist_observation(obs)
            with patch.dict("os.environ",CONTACT_PAD_RECENTER="1"),self.assertRaises(ValueError):
                Agent()._sensor_configs

    def test_level_camera_is_colocated_and_only_used_at_level(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from probe_simulation import paired_wrist,level_observation,landing_observation
        class Agent:
            @property
            def _sensor_configs(self):
                return [SimpleNamespace(uid="fetch_hand",width=128,height=128),
                        SimpleNamespace(uid="right_base_camera_link",width=256,height=256)]
        with patch.dict("os.environ",SIM_LANDING_DETAIL="1",SIM_LEVEL_STEREO_DETAIL="1"),paired_wrist(Agent):
            obs=dict(sensor_param={},sensor_data={})
            for s in Agent()._sensor_configs:
                n=s.width
                k=np.array([[41.093925*n/128,0,n/2],[0,41.093925*n/128,n/2],[0,0,1]])
                obs["sensor_param"][s.uid]=dict(intrinsic_cv=k[None],cam2world_gl=np.eye(4)[None])
                obs["sensor_data"][s.uid]=dict(rgb=np.zeros((1,n,n,3)),depth=np.zeros((1,n,n,1)))
            right="right_base_camera_link"
            self.assertEqual(level_observation(obs)["sensor_data"][right]["depth"].shape[1],512)
            self.assertEqual(landing_observation(obs)["sensor_data"][right]["depth"].shape[1],256)
            from probe_simulation import native_wrist_observation
            with patch.dict("os.environ",SIM_HOVER_RASTER="1",SIM_HOVER_WITNESS="1"):
                key="hover_wrist_detail"
                self.assertEqual(Agent()._sensor_configs[-1].uid,key)
                for field in obs:
                    obs[field][key]=obs[field]["right_level_detail"]
                fine=native_wrist_observation(obs,key)
                self.assertEqual(fine["sensor_data"]["fetch_hand"]["depth"].shape[1],512)
                self.assertEqual(obs["sensor_data"]["fetch_hand"]["depth"].shape[1],128)
                obs["sensor_param"][key]["intrinsic_cv"][0,0,0]+=1
                with self.assertRaises(ValueError):
                    native_wrist_observation(obs,key)
                obs["sensor_param"][key]["intrinsic_cv"][0,0,0]-=1
            obs["sensor_param"]["right_level_detail"]["cam2world_gl"][0,0,3]=.001
            with self.assertRaises(ValueError):
                level_observation(obs)

    def test_detail_preserves_rays_and_requires_every_grid(self):
        from unittest.mock import patch
        from full_shelf_temporal_track import wrist_ray_groups,audit_upright_detail
        k=np.array([[82.187851,0,127.5],[0,82.187851,127.5],[0,0,1.]])
        depth=np.arange(256**2).reshape(256,256)
        view=(depth,np.zeros((256,256,3)),k,np.eye(4))
        groups=list(wrist_ray_groups(view))
        self.assertEqual(len(groups),4)
        np.testing.assert_array_equal(np.sort(np.concatenate([g[0].ravel() for g in groups])),depth.ravel())
        for z,_,sub,_ in groups:
            y,x=divmod(z[18,27],256)
            np.testing.assert_allclose(np.linalg.solve(sub,[27,18,1]),np.linalg.solve(k,[x,y,1]))
        valid={"status":"wrist_pose_confirmed_against_offsets"}
        with patch("full_shelf_temporal_track.confirm_wrist_against_offsets",
                   side_effect=[valid]*3+[{"status":"wrist_pose_ambiguous"}]):
            result=audit_upright_detail(view,None,None,None)
            self.assertFalse(result["confirmed"])
            self.assertFalse(result["motion_authorized"])

    def test_stereo_turn_proof_requires_both_heads_and_all_grids(self):
        from full_shelf_temporal_track import verified_turn_views
        head=dict(matching=88,margin=2.)
        group=dict(confirmed=True,joint_margin=39.,head_checks=dict(head=head,right_head=head))
        proof=dict(confirmed=True,base=group,grids=[group]*4)
        self.assertTrue(verified_turn_views(proof))
        from shared_wall_batch import reviewed_turn_endpoints
        normal=dict(final_wrist=dict(status="wrist_pose_confirmed_against_offsets"))
        fused=dict(final_wrist=dict(status="wrist_pose_ambiguous"),fused_turn=proof)
        self.assertTrue(reviewed_turn_endpoints([normal,fused],2,stereo=True))
        self.assertFalse(reviewed_turn_endpoints([normal,fused],2))
        self.assertFalse(reviewed_turn_endpoints([fused,fused],2,stereo=True))
        self.assertFalse(reviewed_turn_endpoints([normal,fused],3,stereo=True))
        self.assertFalse(reviewed_turn_endpoints([normal,normal],2,stereo=True))
        self.assertFalse(verified_turn_views(dict(proof,grids=[group]*3)))
        self.assertFalse(verified_turn_views(dict(proof,base=dict(group,head_checks=dict(head=head)))))
        for x in (29.,np.nan,np.inf):
            self.assertFalse(verified_turn_views(dict(proof,grids=[group]*3+[dict(group,joint_margin=x)])))

    def test_fused_turn_rejects_one_disagreeing_grid_or_moved_camera(self):
        from unittest.mock import patch
        from full_shelf_temporal_track import fused_turn_observation
        k=np.array([[82.187851,0,127.5],[0,82.187851,127.5],[0,0,1.]])
        native=(np.zeros((256,256)),np.zeros((256,256,3)),k,np.eye(4))
        views=dict(head=None,right_head=None,wrist=native)
        def run():
            return fused_turn_observation(views,native,dict(origin_m=[0,0,0]),None,None,{})["confirmed"]
        for failed in range(6):
            with patch("full_shelf_temporal_track.confirm_wrist_against_offsets",return_value={}),patch(
                    "full_shelf_temporal_track.axial_witness",side_effect=[dict(confirmed=i!=failed) for i in range(5)]):
                self.assertEqual(run(),failed==5)
        views["wrist"]=(*native[:3],np.zeros((4,4)))
        self.assertFalse(run())

    def test_native_wrist_calibration(self):
        from probe_simulation import verify_wrist_sampling
        k=np.array([[[82.18785,0.,128.],[0.,82.18785,128.],[0.,0.,1.]]])
        images=dict(rgb=np.zeros((1,256,256,3)),depth=np.zeros((1,256,256,1)))
        obs=dict(sensor_data=dict(fetch_hand=images),sensor_param=dict(fetch_hand=dict(intrinsic_cv=k)))
        verify_wrist_sampling(obs)
        k[0,1,1]/=2
        with self.assertRaises(ValueError):
            verify_wrist_sampling(obs)
        k[0,1,1]*=2
        images["depth"]=images["depth"][:,::2,::2]
        with self.assertRaises(ValueError):
            verify_wrist_sampling(obs)

    def test_reverse_entry_requires_direction_and_exact_sweep(self):
        import hashlib
        from shape_skill import ShapeTrial,mirror_entry_direction
        raw=b'{"status":"interpolated_hover_geometry_verified","arm_commands":0,"return_hover":{"endpoint_error_m":0.001}}'
        trial=ShapeTrial("96","fixture",mirror_sweep=hashlib.sha256(raw).hexdigest())
        recipe=dict(visual_pose_shelf=[[0,0,-1,0],[0,1,0,0],[1,0,0,0],[0,0,0,1]])
        self.assertEqual(mirror_entry_direction(trial,recipe,raw),(-1.,.08))
        lateral=trial._replace(disturbance_xy=(-1.,0.))
        self.assertEqual(mirror_entry_direction(lateral,recipe,raw),(-1.,0.))
        with self.assertRaises(ValueError):
            mirror_entry_direction(trial._replace(disturbance_xy=(1.,0.)),recipe,raw)
        with self.assertRaises(ValueError):
            mirror_entry_direction(trial,recipe,raw+b" ")
        recipe["visual_pose_shelf"][0][2]=1
        with self.assertRaises(ValueError):
            mirror_entry_direction(trial,recipe,raw)

    def test_missing_mesh_only_proves_far_below_deck(self):
        from pathlib import Path
        from audit_shape_falls import below_deck
        trial=dict(nominal_box_shelf_m=[[0.,0.,1.],[.1,.1,1.3]])
        for tick,z,expected in [(100,.025,True),(20,.025,None),(100,.8,None),(100,np.nan,None)]:
            trial["samples"]=[dict(tick=tick,target_root_shelf_m=[0.,0.,z])]
            self.assertIs(below_deck(trial,Path("missing_capture_for_test")),expected)

    def test_inner_pad_geometry_scales_and_preserves_approach(self):
        from shape_skill import inner_pad_sites
        from types import SimpleNamespace
        for radius in (.0325,.038):
            model=SimpleNamespace(z=np.array([0.,.2]),radius=np.array([radius,radius]))
            sites=inner_pad_sites([(-.01,65,.81,-8),(-.01,65,.95,-8),(-.08,65,.81,-8)],model)
            np.testing.assert_allclose([s[2]*radius for s in sites],[.024,.022])
            self.assertTrue(all((x,a,t)==(-.01,65,-8) for x,a,_,t in sites))

    def test_loaded_sweep_checks_drive_and_measured_offsets(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from full_shelf_recipe_close96 import verify_descent_paths, Rejected
        checker=SimpleNamespace(pp=SimpleNamespace(joint_limits=[[-1,1]]*7),
            indices=np.arange(7),start=np.zeros(7),label="target",world=Mock(),place=Mock(),
            scene=SimpleNamespace(obstacles=[("mixed_shelf",None)]))
        guard=Mock()
        guard.shelf_arm_frames.audit.return_value={"status":"shelf_arm_frames_passed"}
        audit={}
        z=np.zeros(7)
        with patch("carry_check.contact_depths",side_effect=[{}]*9+[{("mixed_shelf","target"):.00041}]):
            with self.assertRaises(Rejected):
                verify_descent_paths(guard,checker,np.eye(4),z,z,z[None],z,audit)
        self.assertEqual(audit["blocked"]["route"],"measured")
        self.assertEqual(audit["blocked"]["offset_mm"],[0,1])
        guard.step.assert_not_called()

    def test_instance_screen_rejection_never_reaches_planner(self):
        import fallen_transfer as ft
        from pathlib import Path
        from unittest.mock import patch
        with (patch("full_shelf_visual_probe.matrix",return_value=np.eye(4)),
              patch("full_shelf_visual_probe.sensor_views",return_value={}),
              patch.object(ft,"read_views",return_value={}),
              patch.object(ft,"fit_entry",side_effect=ft.Rejected("insufficient fixed-camera target evidence")),
              patch.object(ft,"screen_fit") as plan):
            view=ft.screen_pose(*([None]*8),Path("."),planner=None,published=None,
                                check_instance_pixels=True)
            self.assertEqual((view["status"],view["arm_commands"]),("no_pose",0))
            self.assertIn("insufficient fixed-camera",view["reason"])
            plan.assert_not_called()

    def test_lateral_survey_blocks_planning_or_mixed_directions(self):
        import shared_wall_batch as batch
        from unittest.mock import patch
        import contextlib,io
        args=["batch","96","root","stations","--lateral-survey","right","--cases","CherrySodaCan"]
        with patch.dict("os.environ",CONTACT_SURFACE="1",CONTACT_RECOVERY="1"):
            for extra in (["--mirror-survey"],["--screen-planner","plan"],["--open-proof","dry"]):
                err=io.StringIO()
                with patch("sys.argv",args+extra),contextlib.redirect_stderr(err),self.assertRaises(SystemExit):
                    batch.main()
                self.assertIn("lateral survey requires",err.getvalue())

    def test_mirror_screen_rejects_motion_and_unknown_cases(self):
        import shared_wall_batch as batch
        from unittest.mock import patch
        import contextlib,io
        env=dict(SIM_SHAPE_PROPOSALS="1",CONTACT_TIP_AUDIT="1",CONTACT_RECOVERY="1",CONTACT_SURFACE="1")
        base=["batch","29","root","stations","--screen-planner","planner","--mirror-screen","--cases"]
        with patch.dict("os.environ",env):
            for extra in (["AppleJuicePET"],["cola","--open-proof","dry"],["cola","--mirror-survey"],
                          ["GenericRedWineBottle","--lateral-screen"]):
                err=io.StringIO()
                with patch("sys.argv",base+extra),contextlib.redirect_stderr(err),self.assertRaises(SystemExit):
                    batch.main()
                self.assertIn("mirror screen needs",err.getvalue())

    def test_leaning_shape_both_directions(self):
        from replay_fall_vision import lean_candidate,RadialProfile,Rejected
        z=np.linspace(0,.23,65)
        model=RadialProfile(z,np.interp(z,[0,.16,.20,.23],[.03,.03,.014,.014]))
        box=np.array([[-.034,-.034,-.004],[.034,.034,.234]])
        for sign in (1,-1):
            tilt=np.deg2rad(55)*sign
            s,c=np.sin(tilt),np.cos(tilt)
            origin=np.array([sign*.015,0,.03*abs(s)])
            points=model.support_points()[::5]@np.array([[c,0,-s],[0,1,0],[s,0,c]])+origin
            fit,_=lean_candidate(points,box,model,sign)
            np.testing.assert_allclose(fit["origin_m"],origin,atol=.001)
            np.testing.assert_allclose(fit["upright"],[s,0,c],atol=.01)
            with self.assertRaises(Rejected):
                lean_candidate(points[:20],box,model,sign)

    def test_outward_clearance_both_paths(self):
        from full_shelf_recipe_close96 import outward_clearance_trim, Rejected
        def tip(q):
            pose=np.eye(4)
            pose[:3,3]=q[:3]
            return pose
        z=np.zeros(7)
        trim=outward_clearance_trim(tip,z,z+.001,z)
        np.testing.assert_allclose(trim[:3],[0,-.0018,0],atol=.00001)
        with self.assertRaises(Rejected):
            outward_clearance_trim(lambda q: np.eye(4),z,z,z)
        with self.assertRaises(Rejected):
            outward_clearance_trim(tip,z,z+.006,z)

    def test_mirror_checks_contact_point_and_station(self):
        from audit_shape_falls import mirrored_pair
        from copy import deepcopy
        a=dict(case="sample",slot=[2,1,1],nominal_box_shelf_m=[[1,0,0],[1.1,1,1]],
               station=dict(trace_sha256="fixed"),imposed_disturbance=[dict(
                   tick=1,calibrated_speed_scale=1.,impact_height_fraction=.84,
                   impulse_shelf_ns=[1,.08,0],contact_position_shelf_m=[1.01,.4,.8])])
        b=deepcopy(a)
        ev=b["imposed_disturbance"][0]
        ev["impulse_shelf_ns"][0]=-1
        self.assertFalse(mirrored_pair(a,b))
        ev["contact_position_shelf_m"][0]=1.09
        self.assertTrue(mirrored_pair(a,b))
        b["station"]["trace_sha256"]="different"
        self.assertFalse(mirrored_pair(a,b))

    def test_below_deck_requires_entire_mesh(self):
        from audit_shape_falls import below_deck
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            trial={"nominal_box_shelf_m":[[0,0,1.]]}
            self.assertIsNone(below_deck(trial,root))
            pose=np.eye(4)
            pose[2]=[1,0,0,.9]
            for length,expected in ((.15,False),(.05,True)):
                (root/"posthoc_geometry.json").write_text(json.dumps(dict(
                    target="can",poses={"can":pose.tolist()},parts=[[[0,0,0]],[[length,0,0]]])))
                self.assertEqual(below_deck(trial,root),expected)

    def test_fine_seat_retains_short_descent_limit(self):
        from wine_landing29 import candidate_floor_heights,Rejected
        from types import SimpleNamespace
        mesh=SimpleNamespace(vertices=np.zeros((1,3)))
        pose=np.eye(4)
        pose[2,3]=.00403616
        travel,choices=candidate_floor_heights(pose,0.,mesh,seek_support=True,fine_seat=True)
        np.testing.assert_allclose(choices-travel,[.00005,.0000375,.00003125,.000025])
        with self.assertRaises(Rejected):
            candidate_floor_heights(pose,0.,mesh,fine_seat=True)
        pose[2,3]=.00599
        self.assertEqual(len(candidate_floor_heights(pose,0.,mesh,seek_support=True,fine_seat=True)[1]),0)

    def test_fall_audit_keeps_contact_when_identity_is_unresolved(self):
        from audit_shape_falls import inspect_trial,relation
        from unittest.mock import patch
        from pathlib import Path
        a="target:0:1:2:0"
        self.assertEqual(relation([a,"rear:0:1:2:2"]),"rear")
        self.assertEqual(relation([a,"other:0:2:2:0"]),"other")
        trial=dict(case="example",disturbance_source="external_impulse",
                   active_view=dict(status="front_identity_unresolved",approach_commands=0,closure_commands=0))
        physical=b'{"steps":800,"hits":[{"kind":"target_stock","pair":["target:0:1:2:0","other:0:1:3:0"]}]}'
        with patch.object(Path,"read_bytes",side_effect=[physical,b'{"steps":800,"tests":12}']):
            self.assertEqual(inspect_trial(trial,Path(".")),"adjacent")
        with patch.object(Path,"read_bytes",side_effect=[physical,b'{"steps":799,"tests":12}']):
            self.assertEqual(inspect_trial(trial,Path(".")),"incomplete")

    def test_extended_pilot_needs_continuous_clearance(self):
        from full_shelf_recipe_close96 import third_lift_segment,Rejected
        result=dict(stationary_proof="383d419d77828625dd33c073ac5d409bcfde1f5a6e053a3dc698d693df3290dd",preload_target_n=20,
                    lift_commands=53,retained_during_lift=[True]*53)
        motion=dict(touching_deck=False,continuous_clear_substeps=141,slip_m=.00078,tilt_change_deg=.14)
        third_lift_segment(result,motion)
        for update in (dict(touching_deck=True),dict(continuous_clear_substeps=39),
                       dict(slip_m=.0015),dict(tilt_change_deg=1)):
            with self.assertRaises(Rejected):
                third_lift_segment(result,dict(motion,**update))
        with self.assertRaises(Rejected):
            third_lift_segment(dict(result,preload_target_n=12),motion)
        cherry=dict(result,stationary_proof="e547837273e561b9fcb89b3fa4dbdf1b9b433f43edc0644cbafbe2a4c382b99e",preload_target_n=12)
        third_lift_segment(cherry,dict(motion,slip_m=.000994))
        with self.assertRaises(Rejected):
            third_lift_segment(cherry,dict(motion,slip_m=.001001))
        with self.assertRaises(Rejected):
            third_lift_segment(dict(cherry,preload_target_n=20),motion)

    def test_visual_trim_preserves_orientation_and_limits(self):
        from full_shelf_recipe_close96 import visual_level_trim,Rejected
        pose=np.eye(4)
        goal=pose.copy()
        goal[:3,3]=[.000924,-.000602,-.000289]
        path=np.array([pose,*visual_level_trim(pose,goal)])
        self.assertLessEqual(np.linalg.norm(np.diff(path[:,:3,3],axis=0),axis=1).max(),.00015)
        np.testing.assert_allclose(path[-1],goal)
        for d in (0,.001,.0021,np.nan):
            goal[:3,3]=[d,0,0]
            with self.assertRaises(Rejected):
                list(visual_level_trim(pose,goal))

    def test_seat_trim_removes_visual_tilt_without_changing_spin_or_position(self):
        from scipy.spatial.transform import Rotation
        from full_shelf_recipe_close96 import visual_level_trim,Rejected
        pose=np.eye(4)
        yaw=Rotation.from_euler("z",26,degrees=True).as_matrix()
        pose[:3,:3]=Rotation.from_euler("x",.044,degrees=True).as_matrix()@yaw
        goal=np.eye(4)
        goal[0,3]=.00114
        nodes=list(visual_level_trim(pose,goal,align_axis=True))
        np.testing.assert_allclose(nodes[-1][:3,:3],yaw,atol=1e-10)
        np.testing.assert_allclose(nodes[-1][:3,3],goal[:3,3])
        np.testing.assert_allclose(list(visual_level_trim(pose,goal))[-1][:3,:3],pose[:3,:3])
        pose[:3,:3]=Rotation.from_euler("x",.26,degrees=True).as_matrix()
        with self.assertRaises(Rejected):
            list(visual_level_trim(pose,goal,align_axis=True))

    def test_recovered_template_requires_receipt_and_preserves_exit_audit(self):
        ref=next(p for p in library() if p["sku"]=="BlackCoffeeCan")
        args=(ref["height"],ref["rad"])
        _,rows=proposals(*args,[ref],transfer_only=True)
        for name in ("exit_recheck_sha256","trajectory_sha256","recovery_sha256"):
            self.assertEqual(rows[0]["source_"+name],ref[name])
        with self.assertRaises(ValueError):
            proposals(*args,[dict(ref,recovery_sha256="")],transfer_only=True)

    def test_bridge_uses_local_angles_and_verified_donor_not_success_labels(self):
        from shape_skill import bridge_sites
        stock=library()
        a=next(x for x in stock if x["sku"]=="AppleJuicePET")
        a["recipe"]=[*a["recipe"][:4],"geometry_only"]
        for sign in (1,-1):
            args=(a["height"],a["rad"])
            rows=bridge_sites(*args,stock,sign)
            self.assertEqual(len(rows),4)
            for r in rows:
                self.assertEqual(r["template"],"YogurtDrinkBottle")
                self.assertEqual(r["site"][1:],[-62*sign,.78,-8])
                self.assertTrue(-.0535<r["site"][0]<0)
                self.assertEqual(r["evidence"],"unverified")
            self.assertEqual(bridge_sites(*args,[a],sign),[])
            self.assertEqual(bridge_sites(*args,[x for x in stock if x!=a],sign),[])

    def test_transfer_only_excludes_unproven_same_shape_and_fallback(self):
        stock=library()
        item=next(x for x in stock if x["sku"]=="AppleJuicePET")
        item["recipe"]=[*item["recipe"][:4],"geometry_only"]
        args=(item["height"],item["rad"])
        _,sites=proposals(*args,stock,transfer_only=True)
        self.assertEqual(sites[0]["template"],"YogurtDrinkBottle")
        self.assertTrue(all(s["evidence"]=="full_recovery" for s in sites))
        self.assertEqual(proposals(*args,[],transfer_only=True)[1],[])

    def test_offline_shape_plan_separates_prospective_donors(self):
        from shape_skill import coverage_plan
        plan = coverage_plan()
        names = plan["verified"] + list(plan["transfer_candidates"]) + plan["no_grasp_band"]
        self.assertTrue(set(plan["transfer_candidates"].values()) <= set(plan["verified"]))
        for group in plan["untested_groups"]:
            names.extend([group["representative"], *group["potential_peers"]])
        self.assertCountEqual(names, [p["sku"] for p in library()])
        self.assertEqual(len(set(names)), 36)
        self.assertEqual(plan, coverage_plan())

    def test_inclined_solver_only_receives_supported_heights(self):
        from full_shelf_supported_transfer import shape_grid,Rejected
        for h in (.114,.125,.165,.241,.31):
            self.assertEqual(shape_grid("inclined",h),"auto")
        for h in (.165001,.183,.240):
            self.assertEqual(shape_grid("inclined",h),"inclined")
        self.assertEqual(shape_grid("auto",.183),"auto")
        with self.assertRaises(Rejected):
            shape_grid("inclined",np.nan)

    def test_preplanning_collision_blocks_even_after_separation(self):
        from stock_contact_audit import shape_scene_rejection
        fall=dict(steps=800,hits=[])
        start=dict(steps=1,hits=[])
        self.assertIsNone(shape_scene_rejection(fall,start,fall))
        self.assertEqual(shape_scene_rejection(fall,start,dict(steps=799,hits=[])),"incomplete_preplanning_audit")
        self.assertEqual(shape_scene_rejection(fall,start,dict(fall,hits=[{}])),"surface_collision_before_planning")
        fall["hits"].append(dict(kind="target_stock",first=330,last=332))
        self.assertEqual(shape_scene_rejection(fall,start,fall),"physical_collision_before_planning")

    def test_live_replay_checks_this_disturbance_before_first_command(self):
        from types import SimpleNamespace
        from stock_contact_audit import pre_motion_rejection
        scan=SimpleNamespace(require_clear_fall=True)
        fall=dict(steps=800,hits=[])
        start=dict(steps=1,hits=[])
        mesh=dict(fall,tests=42)
        self.assertIsNone(pre_motion_rejection(scan,fall,start,mesh))
        for kind in ("arm_target","arm_stock","arm_shelf","target_stock"):
            hit=[dict(kind=kind)]
            self.assertTrue(pre_motion_rejection(scan,dict(fall,hits=hit),start,mesh))
            self.assertTrue(pre_motion_rejection(scan,fall,dict(start,hits=hit),mesh))
        for incomplete in (None,dict(mesh,tests=0),dict(mesh,steps=799),dict(mesh,hits=[{}])):
            self.assertTrue(pre_motion_rejection(scan,fall,start,incomplete))
        self.assertTrue(pre_motion_rejection(scan,dict(fall,steps=799),start,dict(mesh,steps=799)))

    def test_lane_correction_is_idempotent_for_measured_templates(self):
        from types import SimpleNamespace
        from full_shelf_supported_transfer import transferred_lane_sites
        cell=SimpleNamespace(x_min=-.06,x_max=.06,margin=.004)
        sites=[(-.007,-68,.83,-8),(-.015,-62,.95,-8),(0.,-65,.81,0)]
        for sign in (-1,1):
            args=(0.,sign,.114,cell)
            fixed=transferred_lane_sites(sites,*args)
            np.testing.assert_allclose([x[0] for x in fixed],[-.007,-.015,-.007])
            self.assertEqual(fixed,transferred_lane_sites(fixed,*args))

    def test_continuous_braking_at_every_node(self):
        from short_bottle_upright_push import continuous_touch_path
        from recovery import Rejected
        nodes=np.repeat((np.arange(21)*.000287)[:,None],7,axis=1)
        for scale in (1,2,3):
            path=continuous_touch_path(scale*nodes,.05)
            np.testing.assert_allclose(path[::scale],scale*nodes)
            for i in range(1,len(path)):
                q=np.vstack((path[0],path[:i+1],path[:i][::-1],path[0]))
                self.assertLessEqual(abs(np.diff(q,n=2,axis=0)).max()/.05**2,.25)
        for bad in (4*nodes,nodes*np.nan,np.zeros_like(nodes)):
            with self.assertRaises(Rejected):
                continuous_touch_path(bad,.05)

    def test_terminal_pad_arc(self):
        from recovery import Rejected
        from short_bottle_upright_push import rounded_pad_offsets
        a=np.array([.045,0.,0.])
        b=np.array([0.,-.100,0.])
        path=rounded_pad_offsets(a,b)
        np.testing.assert_allclose(path[[0,-1]],[np.zeros(3),a+b])
        self.assertTrue(np.all(path[path[:,0]<.017,1]==0))
        self.assertLess(path[np.searchsorted(path[:,0],.040),1],-.008)
        late=rounded_pad_offsets(a,b,late=True)
        np.testing.assert_allclose(late[[0,-1]],path[[0,-1]])
        self.assertTrue(np.all(late[late[:,0]<.035,1]==0))
        self.assertGreater(late[np.searchsorted(late[:,0],.040),1],-.005)
        self.assertLessEqual(np.linalg.norm(np.diff(late,axis=0),axis=1).max(),.000401)
        step=np.diff(path,axis=0)
        self.assertTrue(np.all(step[:,0]>=0) and np.all(step[:,1]<=0))
        self.assertLessEqual(np.linalg.norm(step,axis=1).max(),.000401)
        with self.assertRaises(Rejected):
            rounded_pad_offsets(a,2.25*a)

    def test_stopped_contact_review_never_releases_guard(self):
        from short_bottle_upright_push import stopped_probe_review
        hit=dict(contacts=["l_gripper_finger_link"],left_n=1.,right_n=0.)
        free=dict(contacts=[],left_n=0.,right_n=0.)
        for rows,ok in [([],False),([free]*6,False),([hit]+[free]*4,False),
                        ([hit]+[free]*5,True),([hit]+[free]*5+[hit],False),
                        ([hit]+[free]*5+[dict(free,right_n=np.nan)],False)]:
            review=stopped_probe_review(dict(samples=rows))
            self.assertEqual(review["last_five_unloaded_after_contact"],ok)
            self.assertFalse(review["motion_authorized"] or review["retreat_completed"])

    def test_touch_frames_do_not_add_motion_or_advance_past_contact(self):
        from types import SimpleNamespace
        from pathlib import Path
        from unittest.mock import patch
        from short_bottle_upright_push import shoulder_probe
        path=np.repeat(np.arange(4)[:,None],7,axis=1)*.0001
        for hit in (True,False):
            arm=np.zeros(11)
            seq=[]
            env=SimpleNamespace(control_timestep=.05,get_obs=lambda:None)
            guard=SimpleNamespace(hold=SimpleNamespace(env=env,joints_now=lambda:arm),env=env,
                phase="open_approach",guard_commands=0,target_names={"target"},fingers={"l_gripper_finger_link"},
                shelf_arm_frames=SimpleNamespace(audit=lambda *_:dict(status="shelf_arm_frames_passed")))
            def step(cmd):
                guard.guard_commands+=1
                seq.append(cmd[0])
                arm[4:]=cmd
                loaded=hit and guard.guard_commands==2
                guard.finger_readback=lambda:dict(left=dict(force_n=.1 if loaded else 0),right=dict(force_n=0))
                for _ in range(5):
                    guard.row_observer(guard,[("target","l_gripper_finger_link")] if loaded else [])
            guard.step=step
            report=dict(arm_commands=0)
            with patch("short_bottle_upright_push.reversible_touch_path",return_value=path), \
                 patch("dataset_station.capture") as capture:
                shoulder_probe(guard,path,report,Path("."))
            self.assertEqual(seq,([.0001,.0002,.0001,0] if hit else list(path[[1,2,3,2,1,0],0]))+[0]*12)
            self.assertEqual(capture.call_count,6 if hit else 0)
            self.assertEqual([x["command"] for x in report["touch"]["backoff_frames"]],list(range(3,8)) if hit else [])
            self.assertEqual(guard.phase,"open_approach")
            self.assertFalse(hasattr(guard,"row_observer"))

    def test_delayed_motion_needs_two_consistent_votes(self):
        from unittest.mock import patch
        from fallen_transfer import direction_sign,check_touch_warning,Rejected
        box=np.array([[-.04,0,0],[.04,.08,.16]])
        quiet=np.zeros((16,3))
        right=quiet.copy()
        right[:,0]=.06
        with patch("fallen_transfer.changed") as changed:
            changed.side_effect=[quiet]*8+[right,right]
            self.assertEqual(direction_sign({},[{}]*10,box,.15,.03),1)
            for seq in ([quiet]*9+[right],[right]+[quiet]*7+[-right,-right]):
                changed.side_effect=seq
                with self.assertRaises(Rejected):
                    direction_sign({},[{}]*10,box,.15,.03)
        warning=dict(status="unconfirmed",command=15,frame=5,motion_authorized=False)
        with self.assertRaises(Rejected):
            check_touch_warning(warning,10,[1,0,0],10)
        check_touch_warning(dict(warning,frame=10,command=20),10,[1,0,0],10)

    def test_only_absent_motion_can_use_late_fall_fit(self):
        from unittest.mock import patch
        from pathlib import Path
        from fallen_transfer import after_touch_entry,direction_sign,NoEarlyDirection,Rejected
        box=np.array([[-.04,-.04,0.],[.04,.04,.16]])
        pos=np.tile([.06,0,.12],(16,1))
        with patch("fallen_transfer.changed",return_value=np.empty((0,3))) as changed:
            with self.assertRaises(NoEarlyDirection):
                direction_sign({},[{}]*5,box,.15,.03)
            for clouds in [[pos,-pos],[np.vstack((pos,-pos))],[pos]]:
                changed.side_effect=clouds
                with self.assertRaises(Rejected) as exc:
                    direction_sign({},[{}]*len(clouds),box,.15,.03)
                self.assertNotIsInstance(exc.exception,NoEarlyDirection)
        touch=dict(first_command=10,loaded=True,backoff_frames=[
            dict(file=f"after_touch_{i:03}.npz",command=10+i) for i in range(1,6)])
        warning=dict(status="unconfirmed",command=15,frame=5,motion_authorized=False)
        args=({}, {},box,None,Path("."),None)
        with patch("fallen_transfer.read_views",return_value=dict(head=1,right_head=2)), \
             patch("fallen_transfer.vacated_front_evidence",return_value={}), \
             patch("fallen_transfer.fit_entry",side_effect=NoEarlyDirection("absent")) as fit, \
             patch("fallen_transfer.centered_side_estimate",return_value=(dict(axis=[-1,0,0],current_depth={}),pos)) as late, \
             patch("fallen_transfer.entry_pixels",return_value=(dict(axis=[-1,0,0]),pos)):
            for veto in (None,dict(warning,status="observation_rejected"),dict(warning,status="lateral_fall_warning",sign=1)):
                with self.assertRaises(Rejected):
                    after_touch_entry(*args,dict(touch,warning=veto),with_points=True)
            fit.side_effect=Rejected("ambiguous fall direction")
            with self.assertRaises(Rejected):
                after_touch_entry(*args,dict(touch,warning=warning),with_points=True)
            late.assert_not_called()
            fit.side_effect=NoEarlyDirection("absent")
            touch["warning"]=warning
            after_touch_entry(*args,touch,with_points=True)
            self.assertFalse(touch["delayed_fit"]["motion_authorized"])

    def test_after_touch_requires_five_ordered_fixed_views(self):
        from pathlib import Path
        from unittest.mock import patch
        from fallen_transfer import after_touch_entry,Rejected
        touch=dict(first_command=41,loaded=True,backoff_frames=[
            dict(file=f"after_touch_{i:03}.npz",command=41+i) for i in range(1,6)])
        args=(None,None,None,None,Path("."),None)
        with patch("fallen_transfer.vacated_front_evidence",return_value={}) as vacancy, \
             patch("fallen_transfer.read_views",return_value=dict(head=1,right_head=2,wrist=3)), \
             patch("fallen_transfer.fit_entry") as fit:
            after_touch_entry(*args,touch)
            vacancy.side_effect=Rejected("still visible")
            with self.assertRaises(Rejected):
                after_touch_entry(*args,touch)
            self.assertEqual(fit.call_args.args[1],[dict(head=1,right_head=2)]*5)
            with self.assertRaises(Rejected):
                after_touch_entry(*args,dict(touch,loaded=False))
            with self.assertRaises(Rejected):
                after_touch_entry(*args,dict(touch,backoff_frames=touch["backoff_frames"][:-1]))
            touch["backoff_frames"][1]["command"]=41
            with self.assertRaises(Rejected):
                after_touch_entry(*args,touch)
            fit.assert_called_once()

    def test_prelevel_turn_preserves_height_then_levels(self):
        from full_shelf_recipe_close96 import clearance_level_targets,Rejected
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation
        from unittest.mock import patch
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler("x",2.4,degrees=True).as_matrix()
        pose[2,3]=.006
        mesh=SimpleNamespace(vertices=np.zeros((1,3)))
        with patch("wine_landing29.release_floor_gate") as gate:
            path=clearance_level_targets(pose,0,mesh,[0,0],pivot="before_level")
            np.testing.assert_allclose(np.array(path[:200])[:,2,3],.006)
            np.testing.assert_allclose(path[199][:3,:3],Rotation.from_euler("z",20,degrees=True).as_matrix()@pose[:3,:3])
            np.testing.assert_allclose(path[-1][:3,2],[0,0,1],atol=1e-10)
            np.testing.assert_allclose(path[-1][:3,3],[0,-.006,.004])
            gate.assert_called_once()
            for home in (None,[0,.004]):
                with self.assertRaises(Rejected):
                    clearance_level_targets(pose,0,mesh,home,pivot="before_level")

    def test_clearance_is_bounded_and_checks_support(self):
        from full_shelf_recipe_close96 import clearance_level_targets,Rejected
        from types import SimpleNamespace
        from unittest.mock import patch
        s=SimpleNamespace(vertices=np.zeros((1,3)))
        pose=np.eye(4)
        pose[2,3]=.004
        with patch("wine_landing29.release_floor_gate") as gate:
            self.assertEqual(len(clearance_level_targets(pose,0,s)),1)
            gate.assert_not_called()
            path=clearance_level_targets(pose,0,s,[0,0])
            np.testing.assert_allclose(path[-1][:3,3],[0,-.008,.004])
            self.assertLessEqual(np.max(abs(np.diff(np.array(path)[:,1,3]))),.000201)
            gate.assert_called_once()
            pivot=clearance_level_targets(pose,0,s,[0,0],pivot=True)
            self.assertEqual(len(pivot),101)
            np.testing.assert_allclose(pivot[-1][:3,3],[0,-.006,.004])
            np.testing.assert_allclose(pivot[-1][:3,2],[0,0,1])
            self.assertAlmostEqual(np.degrees(np.arctan2(pivot[-1][1,0],pivot[-1][0,0])),10)
            with self.assertRaises(Rejected):
                clearance_level_targets(pose,0,s,[0,.003])
            gate.side_effect=Rejected("no support")
            with self.assertRaises(Rejected):
                clearance_level_targets(pose,0,s,[0,0])

    def test_held_camera_transfer(self):
        from full_shelf_temporal_track import prior_head_views,Rejected
        from full_shelf_recipe_close96 import held_view_options
        from types import SimpleNamespace
        prior={k:(None,None,None,np.eye(4)) for k in ("head","right_head","wrist")}
        prior["right_head"][3][0,3]=.1
        camera=np.eye(4)
        with self.assertRaises(Rejected):
            prior_head_views(camera,prior)
        camera[1,3]=.08
        projected=prior_head_views(camera,prior)
        self.assertEqual(len(projected),2)
        np.testing.assert_allclose(projected[1][3][:3,3],[.1,.08,0.])
        guard=SimpleNamespace(held=lambda:False,aisle_reference_views=prior)
        with self.assertRaises(Rejected):
            held_view_options(guard,False)
        guard.held=lambda:True
        self.assertIs(held_view_options(guard,False)["prior"],prior)
        with self.assertRaises(Rejected):
            held_view_options(guard,True)

    def test_home_depth(self):
        from shape_skill import profile_home_views
        z=np.array([[.350,.801,0.,np.nan]],dtype=np.float32)
        raw={"head":(z,None,None,None)}
        corrected=profile_home_views(raw)
        np.testing.assert_allclose(corrected["head"][0],[[.3505,.8015,0.,np.nan]])
        self.assertEqual(raw["head"][0][0,0],np.float32(.350))
        with self.assertRaises(ValueError):
            profile_home_views(corrected)

    def test_view_selection(self):
        from full_shelf_recipe_close96 import pooled_barrel_views
        self.assertTrue(pooled_barrel_views(dict(compound_transfer=True)))
        self.assertFalse(pooled_barrel_views(dict(shape_release=True)))
        self.assertFalse(pooled_barrel_views(dict(contact_barrel=True)))
        self.assertTrue(pooled_barrel_views(dict(shape_release=True,contact_barrel=True)))

    def test_mesh_level_requires_current_verified_hover(self):
        from full_shelf_recipe_close96 import staged_mesh_level
        from scipy.spatial.transform import Rotation
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler("y",4.4,degrees=True).as_matrix()
        fit=dict(status="three_view_contact_pose",pose=pose.tolist())
        preview=dict(stage="hover",reserved_descent_m=.00343,bias_source="matched_shape_encoders",
                     hover=dict(refinement=fit))
        r=dict(landing_depth="native_mesh",contact_three_view=True,shape_release=True,
               paired_turn_required=True,return_preview=preview)
        self.assertTrue(staged_mesh_level(r,pose))
        for k in r:
            self.assertFalse(staged_mesh_level({a:b for a,b in r.items() if a!=k},pose))
        for k in preview:
            self.assertFalse(staged_mesh_level(dict(r,return_preview={a:b for a,b in preview.items() if a!=k}),pose))
        self.assertFalse(staged_mesh_level(r,np.eye(4)))
        for angle in (2.9,5.1):
            pose[:3,:3]=Rotation.from_euler("y",angle,degrees=True).as_matrix()
            fit["pose"]=pose.tolist()
            self.assertFalse(staged_mesh_level(r,pose))

    def test_landing_depth_selection_uses_geometry_not_product_name(self):
        from types import SimpleNamespace
        from radial_pose import RadialProfile
        from full_shelf_temporal_track import prepare_landing_depth,ring_profile,Rejected
        model=RadialProfile(np.linspace(0,.15,65),np.full(65,.032))
        def cylinder(n):
            theta=2*np.pi*np.arange(n)/n
            xyz=np.array([[.032*np.cos(a),.032*np.sin(a),z] for z in (0,.08,.15) for a in theta])
            return SimpleNamespace(vertices=xyz,faces=np.array([[0,1,n]]))
        self.assertEqual(prepare_landing_depth(cylinder(48),model),"regular_rings")
        from full_shelf_temporal_track import seat_visual,SingleSidedVisual
        regular=cylinder(48)
        mode,optical=seat_visual(regular,model)
        self.assertEqual(mode,"regular_rings")
        self.assertIs(optical,regular)
        native=cylinder(32)
        native.triangles_center=np.array([[0,0,.08]])
        native.face_normals=np.array([[1.,0,0]])
        mode,optical=seat_visual(native,model)
        self.assertEqual(mode,"native_mesh")
        self.assertIsInstance(optical,SingleSidedVisual)
        self.assertIs(optical.native_visual_profile,model)
        mesh=cylinder(32)
        self.assertEqual(prepare_landing_depth(mesh,model),"native_mesh")
        self.assertIs(ring_profile(mesh).visual_mesh,mesh)
        for offset in ([.002,0,0],[0,0,.001],[0,np.nan,0]):
            invalid=cylinder(32)
            invalid.vertices+=offset
            with self.assertRaises(Rejected):
                prepare_landing_depth(invalid,model)

    def test_native_depth_occlusion_and_recess(self):
        from types import SimpleNamespace
        from radial_pose import RadialProfile
        from full_shelf_temporal_track import radial_depth,ring_profile
        mesh=SimpleNamespace(vertices=np.array([[-2.,-2,2],[4,-2,2],[-2,4,2],
                                                [-1,-1,1],[1,-1,1],[-1,1,1]]),
                             faces=np.array([[0,1,2],[3,4,5]]))
        mesh.native_visual_profile=RadialProfile(np.array([0,.1]),np.array([.04,.04]),mesh)
        depth=radial_depth(ring_profile(mesh),np.eye(4),(2,2),np.eye(3),np.eye(4))
        np.testing.assert_allclose(depth,[[1.,2.],[2.,np.inf]])

    def test_reserved_descent_is_vertical_and_bounded(self):
        from full_shelf_recipe_close96 import reserve_vertical_step, Rejected
        xyz=np.array([[0.,0.,.012],[.00075,0.,.00208],[.00073,0.,-.00135]])
        self.assertEqual(reserve_vertical_step(xyz,np.zeros(3),1),2)
        for change in ([.001,0,0],[0,0,.005],[0,0,-.003]):
            with self.assertRaises(Rejected):
                reserve_vertical_step(xyz+np.array([[0]*3,[0]*3,change]),np.zeros(3),1)
        with self.assertRaises(Rejected):
            reserve_vertical_step(xyz,np.array([.01,0,0]),1)

    def test_short_can_hover_stops_before_low_final_sample(self):
        from full_shelf_recipe_close96 import hover_prefix_length, Rejected
        xyz=np.array([[.33412,-.22328,.98809],[.33413,-.22329,.98467],[.33414,-.22330,.98124]])
        hover=np.array([.33459652,-.22299996,.98378202])
        self.assertEqual(hover_prefix_length(xyz,hover,1),2)
        xyz[-1,0]+=.001
        with self.assertRaises(Rejected):
            hover_prefix_length(xyz,hover,1)

    def test_hover_reference(self):
        from shared_wall_batch import shape_hover_reference,Rejected
        verdict=dict(steps=90,disturbance_steps=10,collisions=[],initial_collisions=[],
                     disturbance_collisions=[],surface=dict(steps=100,hits=[]))
        audit=dict(stage="hover",status="dry_sweep_checked",
                   aisle=dict(refinement=dict(status="held_profile_consistent")))
        rows=[dict(commanded_rad=[0.]*7,measured_rad=[.001]*7,left=dict(force_n=11.),
                   right=dict(force_n=12.),motion="not control input") for _ in range(8)]
        view=dict(status="yogurt_return_guarded_stop",reason="return wrist pose unresolved",
                  contact_verdict=verdict,contact_plan_sha="plan",return_sha="turn",
                  return_trace=rows,return_preview=audit)
        trial=dict(case="item",active_view=view)
        def read():
            return shape_hover_reference(trial,"item","plan","turn")
        self.assertEqual(len(read()),8)
        self.assertNotIn("motion",read()[0])
        for row,key,value in [(trial,"case","other"),(view,"contact_plan_sha","other"),
                              (view,"return_sha","other"),(view,"reason","lost object"),
                              (audit,"stage","aisle"),(verdict,"collisions",["neighbor"]),
                              (verdict["surface"],"steps",99),(view,"return_trace",rows[:7]),
                              (rows[-1]["left"],"force_n",0.),(rows[-1]["right"],"force_n",51.),
                              (rows[-1],"measured_rad",[.003]*7)]:
            old=row[key]
            row[key]=value
            with self.assertRaises(Rejected,msg=key):
                read()
            row[key]=old

    def test_bridge(self):
        from full_shelf_recipe_close96 import bridge_relief,Rejected
        limits=np.tile([-2.,2.],(7,1))
        path=np.zeros((31,7))
        path[:,4]=-1.99
        path[15,4]=-2.
        bias=path[0].copy()
        bias[4]-=.000114
        fixed,delta=bridge_relief(path,16,path[0],path[0],bias,limits)
        self.assertAlmostEqual(delta,.002114)
        np.testing.assert_array_equal(fixed[[0,-1]],path[[0,-1]])
        path[15,4]=-2.01
        with self.assertRaises(Rejected):
            bridge_relief(path,16,path[0],path[0],bias,limits)

    def test_short_can_two_stage_rechecks_visual_pose(self):
        from scipy.spatial.transform import Rotation
        from full_shelf_recipe_close96 import half_level_targets,verify_half_level,level_targets,Rejected
        from types import SimpleNamespace
        pose=np.eye(4)
        pose[2,3]=.00546
        pose[:3,:3]=Rotation.from_euler("y",4.738,degrees=True).as_matrix()
        support=SimpleNamespace(vertices=np.zeros((1,3)))
        with self.assertRaises(Rejected):
            list(level_targets(pose,0,support))
        nodes=list(half_level_targets(pose))
        self.assertTrue(all(np.array_equal(n[:3,3],pose[:3,3]) for n in nodes))
        mid=nodes[-1]
        self.assertAlmostEqual(np.rad2deg(np.arccos(mid[2,2])),2.369)
        shifted=list(half_level_targets(pose,[0.,0.]))
        self.assertEqual(len(shifted),len(nodes)+100)
        diag=list(half_level_targets(pose,[0.,0.],diagonal=True))
        np.testing.assert_allclose(diag[-1][:3,3],mid[:3,3]-[.014,.0086,0])
        np.testing.assert_allclose(diag[-1][:3,:3],
            Rotation.from_euler("z",4,degrees=True).as_matrix()@mid[:3,:3],atol=1e-12)
        with self.assertRaises(Rejected):
            list(half_level_targets(pose,[.006,0.],diagonal=True))
        np.testing.assert_allclose(shifted[-1][:3,3],mid[:3,3]-[0,.006,0])
        np.testing.assert_allclose(shifted[-1][:3,:3],
                                   Rotation.from_euler("z",10,degrees=True).as_matrix()@mid[:3,:3],atol=1e-12)
        for home in ([0,.004],[.020,0],[0,np.nan]):
            with self.assertRaises(Rejected):
                list(half_level_targets(pose,home))
        verify_half_level(mid,mid)
        final=list(level_targets(mid,0,support))[-1]
        self.assertAlmostEqual(final[2,2],1.)
        self.assertAlmostEqual(final[2,3],.004)
        for delta in (.0011,np.nan):
            bad=mid.copy()
            bad[0,3]=delta
            with self.assertRaises(Rejected):
                verify_half_level(bad,mid)
        with self.assertRaises(Rejected):
            verify_half_level(pose,mid)
        pose[:3,:3]=Rotation.from_euler("y",5.1,degrees=True).as_matrix()
        with self.assertRaises(Rejected):
            list(half_level_targets(pose))

    def test_only_identical_nominal_sweep_is_reused(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        from full_shelf_recipe_close96 import return_preview
        fk=Mock()
        fk.get_link_pose.return_value.to_transformation_matrix.return_value=np.eye(4)
        robot=SimpleNamespace(pinocchio_model=fk,move_group_link_id=1,joint_limits=[[-1,1]]*7)
        checker=SimpleNamespace(pp=robot,start=np.zeros(7),indices=np.arange(7),
            scene=SimpleNamespace(plan_from_slot=np.eye(4)),shelf_arm_frames=Mock())
        checker.shelf_arm_frames.audit.return_value={"status":"shelf_arm_frames_passed"}
        preview=dict(stage="fixed_center",bridge_samples=1,reverse_samples=1,hover_pose_shelf=np.eye(4),
                     prefix_arm_paths_rad=[[np.zeros(7)]],arm_path_rad=np.zeros((2,7)))
        for nominal,offset,count in [(True,0.,1),(True,1e-10,2),(False,0.,2)]:
            audit={}
            with patch("full_shelf_recipe_close96.check_lift_prefix",return_value=[{"support_contacts":[]}]) as sweep:
                return_preview(checker,checker,np.eye(4),np.full(7,offset),np.zeros(7),preview,audit,
                               nominal_only=nominal)
            self.assertEqual(sweep.call_count,count)
            self.assertEqual(audit.get("drive_reused_identical_nominal_path",False),count==1)
            self.assertEqual(audit["status"],"dry_sweep_checked")

    def test_shape_receipts_are_not_inherited(self):
        from shape_skill import SHAPE_TRIALS
        for digest,trial in SHAPE_TRIALS.items():
            self.assertEqual(len(bytes.fromhex(digest)),32)
            if trial.mirror_sweep and trial.grip:
                from full_shelf_recipe_close96 import SHAPE_LEGS
                self.assertEqual(SHAPE_LEGS[digest],trial.prefix_lengths)
                self.assertTrue(all(n>0 for n in trial.prefix_lengths))
            if trial.grip:
                self.assertEqual(len(bytes.fromhex(trial.entry)),32)
                self.assertEqual(len(bytes.fromhex(trial.grip)),32)
                self.assertGreater(trial.closure_steps,0)
            else:
                self.assertIsNone(trial.closure_steps)
        old=SHAPE_TRIALS["69a178bee1987b60f3e89c2e1aa5ba13f4af4007ddb60ed5474c183e41715e7d"]
        new=SHAPE_TRIALS["b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187"]
        self.assertEqual(old.sku,new.sku)
        self.assertNotEqual(old.host,new.host)
        self.assertIsNone(old.grip)
        self.assertEqual(new.closure_steps,81)

    def test_route(self):
        from full_shelf_recipe_close96 import reviewed_leg_count,SHAPE_LEGS,Rejected,water_withdraw
        from types import SimpleNamespace
        for key,lengths in SHAPE_LEGS.items():
            n=len(lengths)-2
            route=dict(status="dry_transfer_to_hover_verified",
                       retreat_corridor=dict(waypoints=n,payload_centers_shelf_m=np.zeros((n,3))),
                       completed_prefix=["lift"]+[f"retreat_corridor_{i:02}" for i in range(1,n+1)]+["right_in_aisle"],
                       prefix_arm_paths_rad=[np.zeros((k,7)) for k in lengths])
            self.assertEqual(reviewed_leg_count(route,plan_sha=key),n)
            leg=min(9,n)
            report=dict(contact_plan_sha=key,yogurt_lift_sha="test",observed_lift_m=.025,
                        status="yogurt_retreat_partial",retreat=[{} for _ in range(leg-1)])
            def step(state,index=leg):
                guard=SimpleNamespace(hold=None,held=lambda:False)
                water_withdraw(guard,None,None,None,dict(carry_preview=route),
                               *([None]*6),state,corridor=index)
            with self.assertRaisesRegex(Rejected,"confirmed preceding segment"):
                step(dict(report,retreat=[{} for _ in range(n)]),n+1)
            with self.assertRaisesRegex(Rejected,"unverified yogurt retreat sequence"):
                step(dict(report,retreat=[]))
            with self.assertRaisesRegex(Rejected,"sustained free-space grasp"):
                step(report)
            self.assertEqual(report["status"],"yogurt_retreat_guarded_stop")
            if n not in (7,8):
                with self.assertRaises(Rejected):
                    reviewed_leg_count(route)
            with self.assertRaises(Rejected):
                reviewed_leg_count(dict(route,prefix_arm_paths_rad=route["prefix_arm_paths_rad"][:-1]),plan_sha=key)
            route["prefix_arm_paths_rad"][leg][0,0]=np.nan
            with self.assertRaises(Rejected):
                reviewed_leg_count(route,plan_sha=key)

    def test_split(self):
        from shape_skill import worklist
        rows=worklist()
        hosts={row["sku"]:row["host"] for row in rows}
        self.assertEqual(len(hosts),36)
        self.assertEqual((hosts["YogurtDrinkBottle"],hosts["GrapefruitSodaCan"]),(29,96))
        for host in (29,96):
            self.assertEqual(list(hosts.values()).count(host),18)

    def test_profile(self):
        ref=next(i for i in library() if i["sku"]=="TonicWaterCan")
        h,r=ref["height"],np.array(ref["rad"])
        original=proposals(h,r,[ref])[1][0]
        other=proposals(h*1.1,r*1.05,[ref],-1)[1][0]
        self.assertEqual((original["mode"],other["mode"]),("same","adapt"))
        self.assertAlmostEqual(other["site"][0],original["site"][0]*1.1)
        self.assertEqual(other["site"][1],-original["site"][1])
        self.assertFalse(proposals(150,np.full(65,46),[ref])[1])
        with self.assertRaises(ValueError):
            proposals(h,r,[ref],0)

    def test_transfer_prioritizes_demonstrated_grip_without_copying_success(self):
        refs=library()
        profiles={x["sku"]:x for x in refs}
        for name in ("CoconutWaterPET","KombuchaBottle","OrangeJuicePET"):
            item=profiles[name]
            a=proposals(item["height"],item["rad"],refs)[1]
            b=proposals(item["height"],item["rad"],reversed(refs))[1]
            self.assertEqual(a,b)
            self.assertEqual((a[0]["template"],a[0]["mode"]),("AppleJuicePET","adapt"))
            self.assertEqual(a[1]["template"],"YogurtDrinkBottle")
            self.assertEqual((a[0]["preferred_jaw"],a[0]["evidence"]),(1,"full_recovery"))
            self.assertEqual((a[0]["source_clearance_out_mm"],a[0]["source_yaw_deg"]),(8.6,4))
            self.assertEqual((a[0]["source_lateral_mm"],a[0]["source_pivot_stage"]),(-14,"before_half"))
            self.assertEqual(len(a[0]["source_recovery_sha256"]),64)
            self.assertEqual(len(a[1]["source_hover_sha256"]),64)
            self.assertIsNone(item["recipe"])
        exact=profiles["AppleJuicePET"]
        self.assertEqual(proposals(exact["height"],exact["rad"],refs)[1][0]["mode"],"same")

    def test_paired_shape_plan(self):
        from shape_skill import survey_plan
        import csv
        from pathlib import Path
        with Path(__file__).with_name("fall_vision_pair_72.csv").open() as f:
            rows=list(csv.DictReader(f))
        result={r[0]:r[1:] for r in survey_plan(rows)}
        self.assertEqual(len(result),36)
        self.assertEqual(result["MilkCoffeeCan"][1],"MilkCoffeeCan")
        milk=next(p for p in library() if p["sku"]=="MilkCoffeeCan")
        sites=proposals(milk["height"],milk["rad"],library(),transfer_only=True)[1]
        self.assertEqual([r["template"] for r in sites[:2]],["MilkCoffeeCan","BlackCoffeeCan"])
        self.assertTrue(sites[0]["source_trim_axis"] and sites[0]["source_fine_seat"])
        self.assertEqual(sites[0]["source_pivot_stage"],"before_level")
        self.assertEqual(result["CocaColaPETProxy"][-1],"new_geometry_check")
        self.assertEqual(result["FantaSaborNaranja2L"][-1],"review_scene")
        with self.assertRaises(ValueError):
            list(survey_plan(rows[:-1]))
        with self.assertRaises(ValueError):
            list(survey_plan(rows+rows[:1]))

    def test_catalog(self):
        refs=library()
        self.assertEqual(len({r["sku"] for r in refs}),36)
        for r in refs:
            choices=proposals(r["height"],r["rad"],refs)[1]
            self.assertTrue(choices,r["sku"])
            for c in choices:
                self.assertLess(c["radius_mm"]+5,50)
                if c["mode"]=="geometry":
                    self.assertEqual(c["evidence"],"unverified")
