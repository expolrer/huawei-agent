import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from audit_side_support import check_readback, opening_trace


class RegraspScreen(unittest.TestCase):
    def test_seat_tail_bounds(self):
        from full_shelf_recipe_close96 import gentle_seat_tail,Rejected
        path=np.zeros((144,7))
        path[:132,2]=np.arange(132)*.00004
        path[132:]=path[131]
        out=gentle_seat_tail(path,22,.00528,.05)
        np.testing.assert_array_equal(out[:132],path[:132])
        np.testing.assert_allclose(out[135:,2]-path[-1,2],.000060)
        np.testing.assert_allclose(np.diff(out[131:136,2]),.000015)
        for bad in (path[:-1],path[::-1],path*10,path*np.nan):
            with self.assertRaises(Rejected):
                gentle_seat_tail(bad,22,.00528,.05)

    def test_vertical_lead_keeps_original_endpoints(self):
        from full_shelf_recipe_close96 import lead_vertical_transfer,Rejected
        w=lead_vertical_transfer([1,.8,.25,0,0],.05)
        self.assertEqual(len(w),35)
        np.testing.assert_allclose(w[[0,30,31,32,33,34]],[1,.7,.56,.175,0,0])
        np.testing.assert_allclose(np.diff(w[:31]),-.01)
        pre=lead_vertical_transfer([1,.8,.25,0,0],.05,before_open=True)
        self.assertEqual(len(pre),205)
        self.assertEqual(pre[0],1)
        self.assertTrue(np.all((-0.01<=np.diff(pre)) & (np.diff(pre)<=0)))
        np.testing.assert_array_equal(pre[190:],0)
        for a,dt in [([1,0],.02),([1,.2,.3,0],.05),([1,np.nan,0],.05)]:
            with self.assertRaises(Rejected):
                lead_vertical_transfer(a,dt)

    def test_reduced_preload_requires_matched_readback(self):
        from full_shelf_recipe_close96 import payload_fraction, Rejected
        pad=dict(force_n=9.5,passes_grasp_check=True)
        state=dict(left=pad,right=pad,jaws_m=[.0295,.0304],grip=0.,support_ticks=62)
        args=(np.linspace(0,.65,250),[.0304,.0295],np.full(7,.0035),.05)
        weights=payload_fraction(*args,delayed=True,reduced_state=state)
        self.assertEqual((weights[0],weights[-1]),(1.,0.))
        self.assertTrue(np.all(np.diff(weights)<=0))
        for bad in (None,dict(state,support_ticks=39),dict(state,grip=.01),
                    dict(state,jaws_m=state["jaws_m"][::-1]),
                    dict(state,left=dict(pad,force_n=9.1)),
                    dict(state,right=dict(pad,passes_grasp_check=False))):
            with self.assertRaises(Rejected):
                payload_fraction(*args,delayed=True,reduced_state=bad)

    def test_hover_center_checks_measured_opening(self):
        from supported_center import hover_pad_center,Rejected
        checker=Mock(jaws=[0,1],label="can")
        q=np.array([.031,.032])
        state={k:dict(force_n=9.,passes_grasp_check=True) for k in ("left","right")}
        def pair(l,r):
            return {("can",k+"_gripper_finger_link"):d for k,d in zip(("l","r"),(l,r))}
        with patch("wine_landing29.pad_axes",return_value=np.array([[1.,0.,0.]])), \
             patch("carry_check.contact_depths") as contacts:
            probes=[pair(.00076,.00036),pair(.00096,.00056)]
            contacts.side_effect=probes+[pair(.00016,.00016)]
            result=hover_pad_center(checker,q,np.eye(4),state,{})
            self.assertAlmostEqual(result[0,3],-.0002)
            np.testing.assert_array_equal(q,[.031,.032])
            for bad in (pair(.00016,.00001),{},pair(.0001,0)):
                contacts.side_effect=probes+[bad]
                with self.assertRaises(Rejected):
                    hover_pad_center(checker,q,np.eye(4),state,{})
                self.assertIs(checker.place.call_args.args[1],q)

    def test_pad_estimate_is_horizontal_and_bounded(self):
        from supported_center import pad_center_estimate,Rejected
        p=np.eye(4)
        args=[p,[.6,.8,0],[.0004,.0001],[12,12.1]]
        result=pad_center_estimate(*args)
        np.testing.assert_allclose(result[:3,3],[-.00009,-.00012,0])
        np.testing.assert_array_equal(result[:3,:3],p[:3,:3])
        for i,v in [(1,[0,0,1]),(2,[0,.0001]),(2,[.0008,.0001]),
                    (3,[11,14]),(3,[51,51]),(3,[np.nan,12])]:
            bad=args.copy()
            bad[i]=v
            with self.assertRaises(Rejected):
                pad_center_estimate(*bad)

    def test_release_requires_reproduced_seat(self):
        from supported_center import match_seat,Rejected
        leg=dict(lateral_m=-.004,checks=[dict(clear=True)])
        seat=dict(observed=np.eye(4),hover_sha256="sample",lateral_m=-.004)
        live=dict(observed=np.eye(4),hover_sha256="sample",status="held_support_visually_verified",
                  descent=dict(support_ticks=40,release_commands=0),
                  live_landing=dict(attempts=[dict(retreat_candidates=[leg])]))
        match_seat(live,seat)
        for patch in [dict(status="lowering"),dict(hover_sha256="other"),
                      dict(descent=dict(support_ticks=39,release_commands=0)),
                      dict(observed=np.full((4,4),np.nan))]:
            with self.assertRaises(Rejected):
                match_seat(dict(live,**patch),seat)
        leg["lateral_m"]=0.
        with self.assertRaises(Rejected):
            match_seat(live,seat)

    def test_front_barrel_conditioning(self):
        from supported_center import barrel_center,Rejected
        angle=np.linspace(-1.1,1.1,36)
        xy=.033*np.column_stack([np.sin(angle),-np.cos(angle)])+[.0002,-.0001]
        np.testing.assert_allclose(barrel_center(xy,[0,0],.033)["xy_m"],[.0002,-.0001],atol=1e-7)
        for bad in [xy[:12],xy+.004,xy*1.45,np.zeros_like(xy),np.full_like(xy,np.nan)]:
            with self.assertRaises(Rejected):
                barrel_center(bad,[0,0],.033)

    def test_height_refit_preserves_grasp_frame(self):
        from supported_center import landing_height_only,Rejected
        p=np.eye(4)
        q=p.copy()
        q[:3,3]=[.000267,.0002323,.0004044]
        log={}
        fused=landing_height_only(p,q,log)
        np.testing.assert_array_equal(fused[:2],p[:2])
        self.assertEqual(fused[2,3],q[2,3])
        self.assertEqual(p[2,3],0.)
        np.testing.assert_allclose(log["refit_delta_mm"],[.267,.2323,.4044])
        for key,val in [((0,3),.00051),((2,3),.0016),((2,2),.999),((1,3),np.nan)]:
            bad=q.copy()
            bad[key]=val
            with self.assertRaises(Rejected):
                landing_height_only(p,bad,{})

    def test_descent_requires_reproduced_level_hover(self):
        from supported_center import check_descent_hover,Rejected
        base=np.eye(4)
        goal=base.copy()
        goal[2,3]=.004
        check_descent_hover(goal,goal,base)
        for k,val in [((0,3),.0016),((1,3),.003),((2,2),.999),((2,3),np.nan)]:
            pose=goal.copy()
            pose[k]=val
            with self.assertRaises(Rejected):
                check_descent_hover(pose,goal,base)

    def test_return_interpolation_preserves_waypoints_and_guards(self):
        from full_shelf_recipe_close96 import loaded_segment, Rejected
        q=np.zeros(7)
        nodes=np.full((2,7),.015)
        nodes[1]*=2
        commands,measured=loaded_segment(q,nodes,q,q+.001,.05,interpolation=10)
        np.testing.assert_allclose(measured[9::10],nodes)
        np.testing.assert_allclose(commands[9::10],nodes+.001)
        for factor,dt in ((2,.05),(10,.01)):
            with self.assertRaises(Rejected):
                loaded_segment(q,nodes,q,q,dt,interpolation=factor)

    def test_hover_is_above_landing(self):
        from supported_center import hover_offsets,Rejected
        base=np.eye(4)
        goal=base.copy()
        goal[2,3]=.004
        offsets=hover_offsets(goal,base,goal)
        self.assertEqual(offsets["hover_error_m"],[0.,0.,0.])
        self.assertEqual(offsets["from_landing_m"],[0.,0.,.004])
        for z in (-.002,.010,np.nan):
            p=goal.copy()
            p[2,3]=z
            with self.assertRaises(Rejected):
                hover_offsets(p,base,goal)

    def test_reviewed_return(self):
        from supported_center import reviewed_legs, Rejected
        path=np.arange(140*7).reshape(140,7)*.001
        p=dict(status="dry_transfer_to_hover_verified",yaw_deg=30.,
               completed_prefix=["lift"]+[f"retreat_corridor_{i:02d}" for i in range(1,6)]+["right_in_aisle"],
               prefix_arm_paths_rad=[path[:4]]*7,arm_path_rad=path)
        legs=reviewed_legs(p,p)
        np.testing.assert_array_equal(np.vstack([q for _,q in legs[7:]]),path)
        for kw in (dict(arm_path_rad=path+.006),dict(yaw_deg=0.),dict(status="blocked"),
                   dict(arm_path_rad=path[:-1]),dict(arm_path_rad=np.full_like(path,np.nan))):
            with self.assertRaises(Rejected):
                reviewed_legs(dict(p,**kw),p)

    def test_axial_split_keeps_every_waypoint(self):
        from supported_center import reviewed_legs,Rejected
        path=np.arange(193*7).reshape(193,7)*.001
        p=dict(status="dry_transfer_to_hover_verified",yaw_deg=30.,
               completed_prefix=["lift"]+[f"retreat_corridor_{i:02d}" for i in range(1,7)]+["right_in_aisle"],
               prefix_arm_paths_rad=np.split(path[:68],[6,10,14,18,22,25,29]),arm_path_rad=path[68:])
        legs=reviewed_legs(p,p,axial=True)
        self.assertEqual([name for name,_ in legs[7:9]],["partial_righting","right_in_aisle"])
        np.testing.assert_array_equal(np.vstack([q for _,q in legs]),path)
        with self.assertRaises(Rejected):
            reviewed_legs(p,p)
        outward=dict(p,completed_prefix=p["completed_prefix"][:-1]+["retreat_corridor_07","right_in_aisle"],
                     prefix_arm_paths_rad=np.split(path[:69],[5,9,13,16,20,23,26,30]))
        outward["arm_path_rad"]=np.vstack([path[69:],path[-1:]])
        with self.assertRaises(Rejected):
            reviewed_legs(p,outward,axial=True)
        segments=reviewed_legs(outward,outward,axial=True)
        np.testing.assert_array_equal(np.vstack([q for _,q in segments]),np.vstack([path,path[-1:]]))

    def test_bounded_lift_feedback(self):
        from supported_center import lift_residual, Rejected
        self.assertAlmostEqual(lift_residual(.00492,.00434),.00408)
        self.assertEqual(lift_residual(.003,.0025),.005)
        for args in ((.006,.002),(.009,.0075),(.001,.001),(float("nan"),.004)):
            with self.assertRaises(Rejected):
                lift_residual(*args)

    def test_second_lift_replans_and_restores_seed(self):
        from supported_center import vertical_probe_route, Rejected
        checker=SimpleNamespace(start=np.zeros(9),indices=np.arange(7),
                                scene=SimpleNamespace(plan_from_slot=np.eye(4)),
                                pp=SimpleNamespace(joint_limits=[[-1.,1.]]*9))
        frames=Mock()
        frames.audit.return_value={"status":"shelf_arm_frames_passed"}
        with patch("full_shelf_recipe_close96.solve_palm_translation",
                   side_effect=lambda checker,delta,**kw:np.r_[delta,np.zeros(4)]), \
             patch("full_shelf_recipe_close96.check_lift_prefix") as sweep:
            held=np.full(7,.001)
            path,_=vertical_probe_route(checker,frames,np.eye(4),held,.05)
            np.testing.assert_allclose(path[-1]-held,[0,0,.009,0,0,0,0])
            np.testing.assert_array_equal(checker.start,np.zeros(9))
            self.assertEqual(sweep.call_count,2)
            frames.audit.return_value={"status":"blocked"}
            with self.assertRaises(Rejected):
                vertical_probe_route(checker,frames,np.eye(4),held,.05)
            with self.assertRaises(Rejected):
                vertical_probe_route(checker,frames,np.eye(4),held*6,.05)

    def test_visual_center_offset(self):
        from supported_center import jaw_center_delta, Rejected
        pose=np.eye(4)
        pose[:3,3]=[.01,-.001,.022]
        np.testing.assert_allclose(jaw_center_delta(np.eye(4),pose),[0,-.0006,0])
        pose[1,3]=.00024
        np.testing.assert_allclose(jaw_center_delta(np.eye(4),pose),[0,.00024,0])
        pose[1,3]=.004
        with self.assertRaises(Rejected):
            jaw_center_delta(np.eye(4),pose)

    def test_reject_crossing_and_collision_without_updating_seed(self):
        from supported_center import regrasp_screen
        checker=SimpleNamespace(start=np.zeros(9),indices=np.arange(7),
                                scene=SimpleNamespace(plan_from_slot=np.eye(4)),
                                pp=SimpleNamespace(joint_limits=[[-1.,1.]]*9),
                                place=Mock(),world=object())
        frames=Mock()
        frames.audit.side_effect=[{"status":"blocked"},{"status":"shelf_arm_frames_passed"}]
        pose=np.eye(4)
        pose[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
        with patch("full_shelf_recipe_close96.solve_palm_translation",return_value=np.ones(7)*.0001), \
             patch("carry_check.contact_depths",return_value={("pad","can"):.0002}):
            rows=regrasp_screen(checker,frames,pose,.05,None)
        self.assertEqual([row["verified"] for row in rows],[False,False])
        self.assertIn("lane",rows[0]["reason"])
        self.assertIn("contact",rows[1]["reason"])
        self.assertEqual(checker.place.call_count,1)
        np.testing.assert_array_equal(checker.start,np.zeros(9))
        np.testing.assert_array_equal(frames.audit.call_args.args[0],np.zeros(7))


class OpeningTrace(unittest.TestCase):
    def test_isolated_cola_support_comparison(self):
        from supported_center import compare_support, Rejected
        compare_support([.012]*5,.01526,.03046,.00019)
        compare_support([.018]*5,.026,.056,.00019,"96")
        with self.assertRaises(Rejected):
            compare_support([.018]*5,.026,.056,.00019,"29")
        for case in [([0]*5,.018,.033,0),([.01]*5,.026,.033,0),
                     ([.012]*5,.018,.06,0),([.012]*5,.018,.033,.004),
                     ([.01]*4,.018,.033,0),([.018]*5,float("nan"),.033,0)]:
            with self.subTest(case=case), self.assertRaises(Rejected):
                compare_support(*case)

    def setUp(self):
        self.point = ["deck",[0,0,.018],0,[0,0,0]]
        row = dict(phase="supported_roll",points=[self.point],
                   velocity=[0,0,0],position=[0,0,0])
        self.rows = [row]*5 + [dict(row,phase="release",points=[
            ["deck",[0,0,.019],0,[0,0,0]],
            ["l_gripper_finger_link",[.02,0,0],0,[0,0,0]]])]

    def test_first_step(self):
        data = opening_trace(self.rows)
        self.assertAlmostEqual(data["max_rise"],.001)
        self.assertAlmostEqual(data["last"]["pads"]["l_gripper_finger_link"],.02)

    def test_missing(self):
        with self.assertRaisesRegex(ValueError,"short history"):
            opening_trace(self.rows[1:])
        self.rows[-1]["points"]=[]
        with self.assertRaisesRegex(ValueError,"interrupted"):
            opening_trace(self.rows)

    def test_neighbor(self):
        self.point[0]="rear_can"
        with self.assertRaisesRegex(ValueError,"unexpected contact"):
            opening_trace(self.rows)


class SideSupport(unittest.TestCase):
    def setUp(self):
        point = dict(j=[.016, 0, .012], normal=[.8, 0, .6], gap=.015)
        row = dict(n=1, sleeping=False, velocity=[0]*3, position=[0]*3,
                   vertical=dict(deck=.012, other=0, l_gripper_finger_link=0,
                                 r_gripper_finger_link=0), peak=.02,
                   vectors=[dict(pair=["can", "mixed_shelf"], points=[point])])
        self.view = dict(status="awake_side_support", hz=100, gravity=[0,0,-10],
                         mass_kg=.2, rows=[row,row])

    def test_projection(self):
        r = check_readback(self.view)
        self.assertAlmostEqual(r["scalar_max_error_ns"], 0)
        self.assertAlmostEqual(r["projected_mean_error_ns"], .008)
        self.assertEqual(r["legacy_over"], 2)

    def test_horizontal_neighbor(self):
        self.view["rows"][0]["vectors"].append(dict(pair=["can","neighbor"],
            points=[dict(j=[.001,0,0], normal=[1,0,0], gap=0)]))
        with self.assertRaisesRegex(ValueError, "non-deck"):
            check_readback(self.view)

    def test_sleep(self):
        self.view["rows"][0]["sleeping"] = True
        with self.assertRaises(ValueError):
            check_readback(self.view)
