import unittest

class PassiveSeatTest(unittest.TestCase):
    def test_pad_start_separates_independent_sides_and_rejects_obstacles(self):
        from stock_contact_audit import separated_seat_start
        from recovery import Rejected
        import numpy as np
        q=np.array([.1,.033,.033])
        def contacts(a):
            return {(side+"_gripper_finger_link","bottle"):limit-a[i]
                    for i,side,limit in [(1,"l",.03375),(2,"r",.03365)] if a[i]<limit}
        opened=separated_seat_start(q,[1,2],contacts,"bottle")
        self.assertFalse(contacts(opened))
        self.assertGreater(opened[1],opened[2])
        self.assertAlmostEqual(opened[0],q[0])
        with self.assertRaises(Rejected):
            separated_seat_start(q,[1,2],lambda _: {("gripper_link","shelf"):.001},"bottle")

    def test_seat_subframes_are_rigid(self):
        import numpy as np
        from stock_contact_audit import seat_at
        poses=np.stack([np.eye(4),np.eye(4)])
        poses[1,:2,:2]=[[0,-1],[1,0]]
        poses[1,0,3]=.002
        m=seat_at(poses,.5)
        self.assertAlmostEqual(m[0,3],.001)
        self.assertAlmostEqual(m[0,0],2**-.5)
        self.assertAlmostEqual(np.linalg.det(m),1.)
        with self.assertRaises(ValueError):
            seat_at(poses,-.1)

    def test_pad_clearance_does_not_allow_recontact(self):
        from stock_contact_audit import seat_pad_limits
        from recovery import Rejected
        pad=("l_gripper_finger_link","target")
        known=seat_pad_limits(None,{pad:.001},"target")
        self.assertEqual(seat_pad_limits(known,{},"target"),{})
        for previous,pair,gap in [({},pad,.00001),(known,pad,.002),
                                  (None,("gripper_link","shelf"),0.),(None,pad,float("nan"))]:
            with self.assertRaises(Rejected):
                seat_pad_limits(previous,{pair:gap},"target")

    def test_seat_transform_and_interval(self):
        import numpy as np
        from stock_contact_audit import passive_seat_metrics
        frame=np.eye(4)
        frame[0,3]=2
        poses=np.tile(frame,(101,1,1,1))
        poses[0,0,2,2]=np.cos(np.deg2rad(4.5))
        poses[-1,0,0,3]+=.001
        result=passive_seat_metrics(poses,0,frame,np.zeros(3),100)
        self.assertAlmostEqual(result["initial_deg"],4.5)
        self.assertEqual(result["last_second_max_deg"],0.)
        self.assertAlmostEqual(result["last_second_span_mm"],1.)
        self.assertAlmostEqual(result["offset_mm"][0],1.)
        with self.assertRaises(ValueError):
            passive_seat_metrics(poses[:100],0,frame,np.zeros(3),100)

from types import SimpleNamespace as Row
from stock_contact_audit import Contacts, ARM_LINKS, collision_coverage


class Coverage(unittest.TestCase):
    def test_shifted_front_arc(self):
        from supported_center import displaced_barrel,Rejected
        import numpy as np
        theta=np.linspace(-1.,1.,32)
        arc=.027*np.column_stack((np.sin(theta),-np.cos(theta)))+[.191,-.222]
        np.testing.assert_allclose(displaced_barrel(arc,.027)["xy_m"],[.191,-.222],atol=.0001)
        with self.assertRaises(Rejected):
            displaced_barrel(np.vstack((arc,arc+[.03,0.])),.027)

    def test_continuous_pad_round_trip(self):
        import numpy as np
        from short_bottle_upright_push import continuous_pad_preview,Rejected
        guide=np.tile(np.arange(10,dtype=float),(301,1))
        arm=np.arange(1,8)
        guide[:,arm]+=np.linspace(0,.14,301)[:,None]
        route=continuous_pad_preview(guide,arm,.05,{})
        np.testing.assert_allclose(route[[0,-1]],guide[[0,-1]])
        np.testing.assert_allclose(route[:,[0,8,9]],np.tile([0,8,9],(len(route),1)))
        cycle=np.vstack((route[0],route,route[::-1],route[0]))
        self.assertLessEqual(np.max(abs(np.diff(cycle,axis=0)))/.05,.9)
        self.assertLessEqual(np.max(abs(np.diff(cycle,n=2,axis=0)))/.05**2,2.5)
        guide[100,2]=np.nan
        with self.assertRaises(Rejected):
            continuous_pad_preview(guide,arm,.05,{})

    def test_free_tilt_and_recontact_require_distinct_events(self):
        from stock_contact_audit import TouchHistory
        h=TouchHistory(0)
        for step,angle,hand in [(1,0,True),(2,48,True),(3,84,False),(4,83,True),(5,2,True)]:
            h.sample(step,angle,hand,True)
        for step in range(6,106):
            h.sample(step,2,False,True)
        e=h.report(100)
        self.assertEqual((e["first_touch"],e["free_tilt"],e["second_touch"],e["standing_since"]),(1,3,4,6))
        self.assertTrue(e["standing_one_second"])
        h.sample(106,2,False,False)
        self.assertFalse(h.report(100)["standing_one_second"])

    def test_probe_counts_commands_not_substeps_or_force_only(self):
        from short_bottle_upright_push import contact_command_count
        one = dict(command=1, contacts=["l_gripper_finger_link"])
        empty = dict(command=2, contacts=[], left_n=.002)
        self.assertEqual(contact_command_count([empty]),0)
        self.assertEqual(contact_command_count([one,one,empty,dict(one,command=3)]),2)

    def test_touch_without_tip_requires_actual_initial_contact(self):
        from stock_contact_audit import TouchHistory,arm_recovery_evidence
        trial=dict(disturbance_source="arm_touch_probe",imposed_disturbance=[])
        for angle,contact,expected in (
                (0,False,"not_verified_arm_contact"),
                (7,True,"not_upright_at_first_contact"),
                (0,True,"no_tip_from_upright")):
            h=TouchHistory(angle)
            h.sample(1,angle,contact,True)
            self.assertEqual(arm_recovery_evidence(trial,dict(touch_history=h.report(100))),expected)

    def test_arm_sequence_requires_free_tip_recontact_and_clean_stand(self):
        from stock_contact_audit import TouchHistory,arm_recovery_evidence
        trial=dict(disturbance_source="arm_touch_probe",imposed_disturbance=[])
        def episode(mid):
            h=TouchHistory(0)
            for i,(deg,hand) in enumerate([(0,True),(50,False),(mid,False),(60,True)]+[(0,False)]*100,1):
                h.sample(i,deg,hand,True)
                if i==3:
                    h.retreat_boundary(dict(status="shoulder_touch_and_return_verified",stage="retreat"))
            return dict(steps=i,disturbance_steps=20,initial_collisions=[],disturbance_collisions=[],
                        hits=[],surface=dict(steps=i+20,hits=[]),touch_history=h.report(100))
        a=episode(60)
        self.assertEqual(arm_recovery_evidence(trial,a),"arm_tip_regrasp_and_stand_observed")
        for invalid in (dict(probe_end=4),dict(probe_end=1),dict(probe_end_deg=4),
                        dict(probe_end_clear=False),dict(probe_end=0)):
            audit=dict(a,touch_history=dict(a["touch_history"],**invalid))
            self.assertEqual(arm_recovery_evidence(trial,audit),"no_verified_retreat_before_regrasp")
        self.assertEqual(arm_recovery_evidence(trial,episode(0)),"no_distinct_regrasp")
        self.assertEqual(arm_recovery_evidence(dict(trial,imposed_disturbance=[{}]),a),"not_verified_arm_contact")
        self.assertEqual(arm_recovery_evidence(trial,dict(a,surface=None)),"contact_audit_not_clear")
        a["hits"].append(dict(kind="target_stock"))
        self.assertEqual(arm_recovery_evidence(trial,a),"contact_audit_not_clear")

    def test_grazing_without_tip_is_not_recovery(self):
        from stock_contact_audit import TouchHistory
        h=TouchHistory(0)
        for i in range(1,103):
            h.sample(i,0,i<=2,True)
        self.assertNotIn("free_tilt",h.report(100))
        self.assertNotIn("second_touch",h.report(100))
        with self.assertRaises(ValueError):
            h.sample(104,0,False,True)

    def test_arm_geometry_never_imposes_motion(self):
        from pathlib import Path
        from unittest.mock import patch
        from shared_wall_batch import stationary_arm_preview,Rejected
        with patch("short_bottle_upright_push.preview_shoulder_entry") as fn:
            event,scan=stationary_arm_preview(Path("planner"),Path("scene"))
            self.assertTrue(event.stationary_preview)
            self.assertIsNone(event(None,None,None,1))
            fn.return_value=dict(arm_commands=0,motion_authorized=False)
            self.assertEqual(scan()["arm_commands"],0)
            self.assertNotIn("touch_proof",fn.call_args.kwargs)
            fn.return_value=dict(arm_commands=1,motion_authorized=False)
            with self.assertRaises(Rejected):
                scan()

    def test_height_from_occluded_fixed_views(self):
        from full_shelf_temporal_track import resolved_fixed_height
        self.assertTrue(resolved_fixed_height([8,0,2],[43,28,27]))
        self.assertTrue(resolved_fixed_height([37,16,22],[76,50,57]))
        self.assertFalse(resolved_fixed_height([8,9,2],[43,10,10]))
        self.assertFalse(resolved_fixed_height([10,0,0],[25,0,0]))
        self.assertFalse(resolved_fixed_height([32,30,32],[48,47,48]))

    def test_contact_history_requires_both_phases_and_every_frame(self):
        from shared_wall_batch import clean_contact_history
        v=dict(steps=12,disturbance_steps=8,disturbance_collisions=[],collisions=[],
               initial_collisions=[],surface=dict(steps=20,hits=[]))
        self.assertTrue(clean_contact_history(dict(contact_verdict=v)))
        for change in (dict(steps=0,disturbance_steps=20),dict(steps=20,disturbance_steps=0),
                       dict(collisions=[{}]),dict(disturbance_collisions=[{}]),
                       dict(initial_collisions=[{}]),dict(surface=dict(steps=19,hits=[])),
                       dict(surface=dict(steps=20,hits=[{}]))):
            self.assertFalse(clean_contact_history(dict(contact_verdict=dict(v,**change))))

    def test_compound_corridor_requires_all_five_legs(self):
        from full_shelf_recipe_close96 import reviewed_leg_count, Rejected
        import numpy as np
        names=["lift"]+[f"retreat_corridor_{i:02}" for i in range(1,6)]+["right_in_aisle"]
        paths=[np.zeros((n,7)) for n in (6,3,4,3,3,4,31)]
        route=dict(status="dry_transfer_to_hover_verified",completed_prefix=names,
                   prefix_arm_paths_rad=paths,retreat_corridor=dict(waypoints=5,
                   payload_centers_shelf_m=np.zeros((5,3))))
        self.assertEqual(reviewed_leg_count(route,compound=True),5)
        for invalid in (dict(completed_prefix=names[::-1]),dict(prefix_arm_paths_rad=paths[:-1]),
                        dict(prefix_arm_paths_rad=[paths[0]+np.nan]+paths[1:]),
                        dict(status="carry_blocked")):
            with self.assertRaises(Rejected):
                reviewed_leg_count(dict(route,**invalid),compound=True)
        with self.assertRaises(Rejected):
            reviewed_leg_count(route)

    def test_planner_must_include_every_compound(self):
        from profile_collision import checked_counts
        stock={i:3 for i in range(108)}
        plan={i:(3,3) for i in stock}
        self.assertEqual(checked_counts(stock,plan),324)
        for value in ((1,1),(3,2),(2,3)):
            with self.assertRaises(ValueError):
                checked_counts(stock,{**plan,99:value})
        del plan[107]
        with self.assertRaises(ValueError):
            checked_counts(stock,plan)

    def test_archived_load_stays_constant_in_magnitude(self):
        import numpy as np
        import xml.etree.ElementTree as ET
        from stock_contact_audit import archived_gravity_series
        from scipy.spatial.transform import Rotation
        robot=ET.Element("robot")
        names=list("abcdefg")
        for name in [*names,"gripper_axis"]:
            joint=ET.SubElement(robot,"joint",name=name)
            ET.SubElement(joint,"origin")
            ET.SubElement(joint,"axis",xyz="1 0 0")
        start=np.eye(4)
        start[:3,:3]=Rotation.from_euler("x",90,degrees=True).as_matrix()
        middle=np.zeros(7)
        middle[0]=-np.pi/4
        preview=dict(prefix_arm_paths_rad=[[middle]],arm_path_rad=[2*middle],hover_pose_shelf=np.eye(4))
        series=archived_gravity_series(robot,names,[np.zeros(7)],preview,np.eye(4),start,[0,0,-9.81])
        self.assertEqual(series.shape,(351,3))
        np.testing.assert_allclose(series[0],[0,0,-9.81],atol=1e-8)
        np.testing.assert_allclose(series[200:],np.tile([0,9.81,0],(151,1)),atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(series,axis=1),9.81)
        preview["hover_pose_shelf"]=start
        with self.assertRaises(ValueError):
            archived_gravity_series(robot,names,[np.zeros(7)],preview,np.eye(4),start,[0,0,-9.81])

    def test_first_touch_resolves_only_overlapping_slices(self):
        import numpy as np
        from stock_contact_audit import pad_first_touch
        cube=np.array([[i&1,(i>>1)&1,i>>2] for i in range(8)])*.01
        for overlap in (-.0003,0.,.0006):
            other=cube+[0,.02,0]
            pad=cube+[.01-overlap,0,0]
            self.assertAlmostEqual(pad_first_touch([other,cube],pad,[1,0,0]),overlap)
            self.assertAlmostEqual(pad_first_touch([pad],cube,[-1,0,0]),overlap)
        with self.assertRaises(ValueError):
            pad_first_touch([other],cube,[1,0,0])

    def test_directional_shadow_and_signed_depth(self):
        from stock_contact_audit import depth_discrepancy
        import numpy as np
        vertices=np.array([[i&1,(i>>1)&1,i>>2] for i in range(8)])*[.02,.04,.06]
        box=vertices[[face for a,b,c in ((1,2,4),(2,4,1),(4,1,2)) for d in (0,c)
                      for face in ([d,d+a,d+b],[d+a,d+b,d+a+b])]]
        rows=depth_discrepancy(box,box+[.004,0,0])
        self.assertEqual(len(rows),6)
        self.assertAlmostEqual(rows[1]["excess_mm"],4)
        self.assertAlmostEqual(rows[0]["missing_mm"],4)
        self.assertEqual(rows[1]["excess_over_3mm"],600)
        self.assertEqual(rows[2]["physical_only"],60)
        self.assertEqual(rows[4]["visual_only"],40)
        self.assertTrue(all(x["excess_over_3mm"]==0 for x in depth_discrepancy(box,box)))

    def test_measured_rim_requires_full_bottom(self):
        import numpy as np
        from profile_collision import measured_duff_ring
        t=np.arange(64)*np.pi/32
        v=np.c_[.026884*np.cos(t),.026884*np.sin(t),np.zeros(64)]
        foot=measured_duff_ring(np.vstack([v,v+[0.,0.,.1]]),0.)
        self.assertEqual(foot.shape,(64,3))
        self.assertTrue(np.all(foot[:,2]==0))
        for bad in (v[:-1],v+[.002,0,0],v+[0,0,.001]):
            with self.assertRaises(ValueError):
                measured_duff_ring(bad,0.)

    def test_sections_share_mesh_edges_without_losing_support(self):
        import numpy as np
        from profile_collision import section_mesh
        try:
            import trimesh
        except ModuleNotFoundError:
            self.skipTest("run mesh section test inside the simulation environment")
        mesh=trimesh.creation.cylinder(radius=.03,height=.1,sections=32)
        mesh.apply_translation([0.,0.,.05])
        p=np.asarray(mesh.vertices)
        a,b,c=section_mesh(mesh,[20,70],p)
        np.testing.assert_allclose(a[:,2].min(),0.)
        np.testing.assert_allclose(c[:,2].max(),.1)
        for first,second in [(a,b),(b,c)]:
            np.testing.assert_array_equal(first[np.isclose(first[:,2],first[:,2].max(),atol=1e-12,rtol=0)],
                                          second[np.isclose(second[:,2],second[:,2].min(),atol=1e-12,rtol=0)])
        with self.assertRaises(ValueError):
            section_mesh(mesh,[200],p)

    def test_surface_pairs_include_all_arm_links_and_neighbours(self):
        from surface_contact import candidates
        import numpy as np
        c=np.zeros((119,3))
        pairs=set(candidates(c,np.ones_like(c),108))
        expected={(i,j) for i in [0,*range(108,118)] for j in range(1,108)}
        expected.update((i,118) for i in range(108,118))
        self.assertEqual(pairs,expected)
        c[1]=[2.,0,0]
        c[2]=[2.001,0,0]
        pairs=set(candidates(c,np.ones_like(c),108))
        self.assertIn((0,1),pairs)
        self.assertNotIn((0,2),pairs)

    def test_physical_and_rendered_extents(self):
        from stock_contact_audit import envelope_delta
        import numpy as np
        v=np.array([[0.,0.,0.],[0.,.1,.2]])
        report=envelope_delta(v,v+[.001,0.,0.])
        self.assertAlmostEqual(report["missing_mm"],1.)
        self.assertAlmostEqual(report["excess_mm"],1.)
        with self.assertRaises(ValueError):
            envelope_delta(v,v+np.nan)

    def test_profile_keeps_shared_edges_and_flat_base(self):
        from profile_collision import split_rings
        import numpy as np
        profile=[(0,.0003),(.001,.028),(.01,.03),(.04,.027),(.05,.03),(.12,.03),(.14,.001)]
        v=np.array([[s*r,0,h] for h,r in profile for s in (-1,1)])
        a,b=split_rings(v)
        np.testing.assert_array_equal(a[-2:],b[:2])
        self.assertEqual(a[-1,2],.04)
        self.assertEqual(a[3,2],0.)
        self.assertEqual(v[3,2],.001)
        with self.assertRaises(ValueError):
            split_rings(v[2:])

    def test_departure_stays_between_current_and_aisle(self):
        import numpy as np
        from full_shelf_supported_transfer import departure_from_clearance,Rejected
        p=np.eye(4)
        end=p.copy()
        end[1,3]=-.05
        q=departure_from_clearance(p,end,.04)
        np.testing.assert_allclose(q[:3,3],[0,-.04,.002])
        np.testing.assert_array_equal(p,np.eye(4))
        with self.assertRaises(Rejected):
            departure_from_clearance(p,end,.06)

    def test_increment_carries_measured_deflection(self):
        import numpy as np
        from supported_center import loaded_increment,Rejected
        q=np.zeros(7)
        m=np.array([0,.006,0,.004,0,0,0])
        np.testing.assert_allclose(loaded_increment(m,q,q+.001),m+.001)
        for measured,command in [(2*m,q),(m,q+.004),(q+np.nan,q)]:
            with self.assertRaises(Rejected):
                loaded_increment(measured,q,command)

    def test_lift_corridor_requires_one_consistent_prior_configuration(self):
        import numpy as np
        from supported_center import lift_corridor,Rejected
        start=np.zeros(7)
        path=[start,start+.01]
        self.assertEqual(lift_corridor(start+.001,path)["nearest"],0)
        for actual in ([0,.01,0,0,0,0,0],start+.016,start+np.nan):
            with self.assertRaises(Rejected):
                lift_corridor(actual,path)
        with self.assertRaises(Rejected):
            lift_corridor(start,path+[start+.03])

    def test_axial_lift_rejects_unverified_grip(self):
        from full_shelf_recipe_close96 import axial_grip_record,MID_GRIP_STEPS,Rejected
        for digest in MID_GRIP_STEPS:
            with self.assertRaises(Rejected):
                axial_grip_record(__file__,digest)

    def test_regrasp_centers_visual_axis_in_pad_plane(self):
        import numpy as np
        from supported_center import cylinder_pad_targets,Rejected
        p=np.eye(4)
        p[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]]
        p[:3,3]=[-.12,.001,.028]
        cross,rows=cylinder_pad_targets(np.eye(4),p)
        np.testing.assert_allclose(cross,[0,.001,.028])
        self.assertAlmostEqual(rows[0][1],.008)
        p[:3,3]+=.04*p[:3,2]
        np.testing.assert_allclose(cylinder_pad_targets(np.eye(4),p)[0],cross)
        with self.assertRaises(Rejected):
            cylinder_pad_targets(np.eye(4),np.eye(4))

    def test_observed_roll_rejects_missing_depth(self):
        import numpy as np
        from supported_center import roll_prior
        model=Row(z=[0.,.2],radius=[.03,.03])
        p=np.eye(4)
        p[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]]
        p[:3,3]=[-.1,0.,.25]
        k=np.array([[240.,0.,60],[0.,240.,40],[0.,0.,1.]])
        rays=(np.arange(80)[:,None]-40)/240.
        for y in (-.001,.001):
            b=.25+rays*y
            disc=b*b-(1+rays*rays)*(.25**2+y*y-.03**2)
            depth=np.where(disc>0,(b-np.sqrt(np.maximum(0,disc)))/(1+rays*rays),0.)
            self.assertAlmostEqual(roll_prior((depth.repeat(120,1),None,k,np.eye(4)),p,model),y,delta=.00012)
        self.assertIsNone(roll_prior((np.zeros((80,120)),None,k,np.eye(4)),p,model))

    def test_axial_pull_aims_home(self):
        import numpy as np
        from full_shelf_recipe_close96 import axial_pull_offsets,Rejected
        from scipy.spatial.transform import Rotation
        pose=np.eye(4)
        home=np.zeros((2,3))
        for side in (1,-1):
            pose[:3,:3]=Rotation.from_rotvec([0,side*np.pi/2,0]).as_matrix()
            path=axial_pull_offsets(pose,.24,home)
            np.testing.assert_allclose(path[-1],[-side*.034,0.,.00065])
            self.assertTrue((side*np.diff(path[:,0])<0).all())
            eased=axial_pull_offsets(pose,.24,home,unload=True)
            self.assertTrue((eased[:20,0]==0).all())
            np.testing.assert_allclose(eased[19:,2],.003)
            np.testing.assert_allclose(eased[-1],[-side*.034,0.,.003])
        with self.assertRaises(Rejected):
            axial_pull_offsets(np.eye(4),.24,home)

    def test_midpoint_cancels_wrist_travel(self):
        import numpy as np
        from full_shelf_recipe_close96 import measured_pad_center,require_pad_travel,Rejected
        class FK:
            def compute_forward_kinematics(self,q):
                self.q=q
            def get_link_names(self):
                return ["l_gripper_finger_link","r_gripper_finger_link"]
            def get_link_pose(self,i):
                m=np.eye(4)
                m[1,3]=self.q[0]+(2*i-1)*self.q[i+1]
                return Row(to_transformation_matrix=lambda:m)
        c=Row(start=np.zeros(3),indices=[0],jaws=[1,2],
              pp=Row(pinocchio_model=FK()),scene=Row(plan_from_slot=np.eye(4)))
        start=measured_pad_center(c,[0],[.034,.034])
        require_pad_travel(measured_pad_center(c,[-.0015],[.034,.034])-start)
        with self.assertRaises(Rejected):
            require_pad_travel(measured_pad_center(c,[-.0015],[.033,.035])-start)

    def test_staged_pull_needs_encoder_confirmation(self):
        import numpy as np
        from full_shelf_recipe_close96 import staged_outward_path,measured_outward_check,Rejected
        path,t=staged_outward_path(np.zeros(7),np.ones((18,7)))
        self.assertEqual(path.shape,(30,7))
        self.assertTrue((path[:12]==0).all() and (t[11:]==1).all())
        p=np.eye(4)
        for y in (0.,.0015,-.0009,-.0025,np.nan):
            p[1,3]=y
            with self.assertRaises(Rejected):
                measured_outward_check(np.eye(4),p)
        p[1,3]=-.0015
        self.assertEqual(measured_outward_check(np.eye(4),p)[1],-.0015)

    def test_rotation_about_grasp_is_not_axis_center_slip(self):
        import numpy as np
        from full_shelf_recipe_close96 import axis_motion
        from scipy.spatial.transform import Rotation
        a=np.eye(4)
        b=a.copy()
        b[:3,:3]=Rotation.from_rotvec([.045,0.,0.]).as_matrix()
        b[:3,3]=.074*(a[:3,2]-b[:3,2])
        res=axis_motion(a,b,.074)
        self.assertGreater(res["origin_m"],.003)
        self.assertAlmostEqual(res["center_m"],0.)
        b[0,3]+=.001
        self.assertAlmostEqual(axis_motion(a,b,.074)["center_m"],.001)

    def test_continuous_lift_retains_nodes(self):
        import numpy as np
        from full_shelf_recipe_close96 import continuous_lift_path,Rejected
        nodes=np.arange(1.,7.)[:,None]*np.ones((1,7))*.01
        path=continuous_lift_path(np.zeros(7),nodes)
        np.testing.assert_allclose(path[2::3],nodes)
        self.assertTrue(np.all(np.diff(path,axis=0)>0))
        with self.assertRaises(Rejected):
            continuous_lift_path(np.zeros(7),nodes[:2])

    def test_inward_grip_sites(self):
        from full_shelf_supported_transfer import inward_grip_sites
        sites=[(-.057,-68.,.81,-8.),(-.012,-67.,.83,-8.)]
        self.assertAlmostEqual(inward_grip_sites(sites,"shift")[0][0],-.038)
        pitch=inward_grip_sites(sites,"pitch")
        self.assertAlmostEqual(pitch[0][0],-.033)
        self.assertTrue(all(abs(s[3])<=8. for s in pitch))
        self.assertEqual(pitch[0][1],-71.)
        self.assertTrue(all(x<=0 for x,*rest in pitch))
        self.assertEqual(sites[0][0],-.057)

    def test_planar_gate(self):
        from full_shelf_recipe_close96 import verified_plane_sweeps as gate,Rejected
        rows=[dict(offset_mm=i/10,**{k:[dict(samples=n,lateral_mm=i/10,support_contacts=[])]
              for k,n in (("measured",80),("drive",82))}) for i in range(-8,2)]
        w=dict(status="wrist_pose_confirmed_against_offsets",nominal=dict(passed=True))
        f={s:dict(force_n=12,passes_grasp_check=True) for s in ("left","right")}
        self.assertEqual(len(gate(rows,w,f)[0]),10)
        with self.assertRaises(Rejected):
            gate(rows,w,f,full=True)
        for r in rows:
            r["measured"][0]["samples"]=264
            r["drive"][0]["samples"]=266
        self.assertEqual(len(gate(rows,w,f,full=True)[1]),10)
        for r in rows:
            r["measured"][0]["samples"]=80
            r["drive"][0]["samples"]=82
        for args in ((rows,{},f),(rows,w,{}),(rows[:-1],w,f)):
            with self.assertRaises(Rejected):
                gate(*args)
        rows[4]["drive"]={"blocked":"neighbor"}
        with self.assertRaises(Rejected):
            gate(rows,w,f)

    def test_bilateral_band_never_filters_obstacles(self):
        from full_shelf_recipe_close96 import supported_jaw_band,Rejected
        rows=[dict(offset_mm=i/10,arm=[dict(pair=[s+"_gripper_finger_link","target"],
               depth_m=.0001) for s in ("lr" if -6<=i<=-1 else "r")]) for i in range(-10,11)]
        rows[8]["stock"]=[{"obstacle":"neighbor"}]
        self.assertEqual(supported_jaw_band(rows,"target"),[i/10 for i in range(-8,2)])
        rows[8]["arm"]=[]
        with self.assertRaises(Rejected):
            supported_jaw_band(rows,"target")

    def test_plane_probe_preserves_finger_projection(self):
        import numpy as np
        from full_shelf_recipe_close96 import support_plane_axis
        for axis in (np.array([0.,.8,.6]),np.array([-.6,0.,-.8])):
            flat=support_plane_axis(axis)
            self.assertEqual(flat[2],0.)
            self.assertAlmostEqual(float(flat @ axis),1.)
        self.assertIsNone(support_plane_axis([0.,0.,1.]))

    def test_catalog_paths(self):
        from pathlib import Path
        from full_shelf_visual_probe import package_asset, NATIVE_PACKAGES
        root=Path("fixture")
        self.assertEqual(len(set(NATIVE_PACKAGES.values())),4)
        for sku,file in NATIVE_PACKAGES.items():
            self.assertEqual(package_asset(root,sku),root/"RoboBenchMart"/"assets"/"preprocessed"/file)
        self.assertEqual(package_asset(root,"CocaColaPETProxy"),root/"shelf"/"scene"/"bottles"/"CocaColaPETProxy.glb")
        with self.assertRaises(ValueError):
            package_asset(root,"../unknown")

    def test_filters(self):
        shape=Row(get_collision_groups=lambda:(1,1,0,0))
        stock={i:[shape] for i in range(108)}
        links={k:[shape] for k in ARM_LINKS}
        self.assertEqual(len(collision_coverage(stock,links,[shape])),10)
        for invalid in ([], [Row(get_collision_groups=lambda:(2,2,0,0))]):
            with self.assertRaises(ValueError):
                collision_coverage(stock,dict(links,elbow_flex_link=invalid),[shape])
        stock[107]=[]
        with self.assertRaises(ValueError):
            collision_coverage(stock,links,[shape])


def pair(a,b,gap):
    return Row(bodies=[Row(name=a),Row(name=b)],points=[Row(separation=gap)])


class SeatTests(unittest.TestCase):
    def test_empty_retreat_preserves_screened_samples(self):
        import numpy as np
        from full_shelf_recipe_close96 import return_commands
        q=np.zeros(7)
        nodes=np.zeros((3,7))
        nodes[:,3]=[.015,.0667,.082]
        path=return_commands(q,nodes,.05,unloaded_exit=True)
        self.assertLessEqual(np.abs(np.diff(np.vstack([q,path]),axis=0)).max(),.002000001)
        original=np.vstack([np.linspace(a,b,7)[1:] for a,b in zip([q,*nodes[:-1]],nodes)])
        np.testing.assert_allclose(path[4:-12:5],original)
        np.testing.assert_allclose(path[-12:],np.repeat(nodes[-1:],12,axis=0))

    def test_encoder_release_fades_only_along_load(self):
        import numpy as np
        from full_shelf_recipe_close96 import release_bias_fraction as step,Rejected
        b=np.array([0.,-.003,-.006,0.,0.,0.,0.])
        q=np.zeros(7)
        self.assertEqual(step(b,q,q,1.,.05,0),1.)
        self.assertEqual(step(b,-b,q,.8,.05,0),.8)
        f=step(b,b,q,1.,.05,0)
        self.assertAlmostEqual((1.-f)*.006,.00035)
        for _ in range(20):
            f=step(b,q,q,f,.05,20)
        self.assertEqual(f,0.)
        with self.assertRaises(Rejected):
            step(b,q+np.nan,q,1.,.05,0)

    def test_seated_pad_rise_is_logged_and_force_limit_is_preserved(self):
        from full_shelf_recipe_close96 import check_load_impulse,Rejected
        tick={}
        check_load_impulse(.134,0.,100,seated_trace=tick)
        check_load_impulse(.012,0.,100,seated_trace=tick)
        self.assertEqual(tick["pad_rise_ns_audit_only"],.134)
        with self.assertRaises(Rejected):
            check_load_impulse(.501,.50,100,seated_trace=tick)
        with self.assertRaises(Rejected):
            check_load_impulse(.134,0.,100)

    def setUp(self):
        self.contacts=[pair("deck","target",0)]
        self.g=Row(physical_seat=True,phase="release",target_names={"target"},
                   fingers={"finger"},deck={"deck"},seat_gap_ticks=0,free_ticks=0,
                   release_ticks=[],env=Row(scene=Row(get_contacts=lambda:self.contacts)))

    def tick(self):
        from full_shelf_recipe_close96 import check_unloading
        self.g.release_ticks.append({})
        check_unloading(self.g,set(),False,{},None)
        return self.g.free_ticks

    def test_no_force_contact_and_noncontact_candidates(self):
        self.assertEqual(self.tick(),1)
        self.contacts.append(pair("finger","target",.00001))
        self.assertEqual(self.tick(),2)
        self.contacts.append(pair("finger","target",0))
        self.assertEqual(self.tick(),0)
        self.assertEqual(self.g.release_ticks[-1]["physical_pads"],["finger"])
        self.g.phase="withdraw"
        from recovery import Rejected
        with self.assertRaises(Rejected):
            self.tick()

    def test_loaded_without_penetration_is_still_support(self):
        from full_shelf_recipe_close96 import check_unloading
        self.contacts[0].points[0].separation=.000006
        for _ in range(3):
            self.g.release_ticks.append({})
            check_unloading(self.g,{"finger"},True,{},None)
        self.assertEqual(self.g.free_ticks,0)
        self.assertFalse(self.g.release_ticks[-1]["surface_support"])
        self.assertTrue(self.g.release_ticks[-1]["physical_support"])

    def test_support_gap_resets_independent_window(self):
        from recovery import Rejected
        self.assertEqual(self.tick(),1)
        deck=self.contacts.pop()
        self.assertEqual(self.tick(),0)
        self.contacts.append(deck)
        self.assertEqual(self.tick(),1)
        self.contacts.clear()
        for _ in range(2):
            self.assertEqual(self.tick(),0)
        with self.assertRaises(Rejected):
            self.tick()


class TestContacts(unittest.TestCase):
    def setUp(self):
        self.w=Contacts({"target","next","other"},{"target"},{"elbow","finger"},{"deck"})
        self.w.update([pair("target","finger",0)])
        for _ in range(100):
            self.assertEqual(self.w.update([pair("target","deck",-.0001)]),(False,True))

    def test_standing(self):
        self.w.update([pair("next","target",.000001),pair("next","other",0)])
        self.assertTrue(self.w.verdict(True,100,100,True))
        for args in [(False,100,100,True),(True,99,100,True),(True,100,100,False)]:
            self.assertFalse(self.w.verdict(*args))

    def test_reaction_without_penetration(self):
        support=pair("target","deck",.000006)
        pad=pair("target","finger",.000012)
        self.assertEqual(self.w.update([support,pad]),(False,False))
        support.points[0].impulse=(0.,0.,.001)
        self.assertEqual(self.w.update([support,pad]),(False,True))
        pad.points[0].impulse=(0.,.001,0.)
        self.assertEqual(self.w.update([support,pad]),(True,True))

    def test_solver_engaged_external_contact(self):
        for a,b in (("target","next"),("elbow","next"),("elbow","deck")):
            watch=Contacts({"target","next"},{"target"},{"elbow"},{"deck"})
            contact=pair(a,b,.0000012)
            watch.update([contact])
            self.assertFalse(watch.hits)
            contact.points[0].impulse=(0.,1e-8,0.)
            watch.update([contact])
            hit=watch.report()["hits"][0]
            self.assertEqual(hit["first_loaded_positive_gap"],2)
            self.assertEqual(hit["loaded_positive_gap_m"],.0000012)

    def test_impact_survives_separation_before_recovery(self):
        for a,b in (("target","next"),("elbow","next"),("elbow","deck")):
            fall=Contacts({"target","next"},{"target"},{"elbow"},{"deck"})
            fall.update([pair(a,b,-.0001)])
            fall.update([])
            result={}
            audit=self.w.finish(result,90,0,100,100,disturbance=fall)
            self.assertTrue(audit["recovery_only_passed"])
            self.assertFalse(result["task_success"])
            self.assertEqual(len(audit["disturbance_collisions"]),1)

    def test_intersection_without_solver_hit_cannot_pass(self):
        fall=Contacts({"target","next"},{"target"},{"elbow"},{"deck"})
        fall.update([])
        for phase in ("disturbance","recovery"):
            surface=dict(steps=self.w.steps+1,hits=[dict(phase=phase)])
            row={}
            outcome=self.w.finish(row,90,0,100,100,disturbance=fall,surface=surface)
            self.assertFalse(row["task_success"])
            self.assertFalse(outcome["passed"])
            self.assertEqual(outcome["recovery_only_passed"],phase=="disturbance")
        with self.assertRaises(ValueError):
            self.w.finish({},90,0,100,100,disturbance=fall,surface=dict(steps=0,hits=[]))

    def test_unloaded_proximity_during_fall(self):
        fall=Contacts({"target","next"},{"target"},{"elbow"},{"deck"})
        self.assertFalse(self.w.finish({},90,0,100,100,disturbance=fall)["passed"])
        fall.update([pair("target","next",.00001)])
        self.assertTrue(self.w.finish({},90,0,100,100,disturbance=fall)["passed"])

    def test_primary_score_is_physical(self):
        row=dict(task_success=False,status="diagnostic",release_score={"passed":False})
        self.assertTrue(self.w.finish(row,90,1,100,100)["passed"])
        self.assertTrue(row["task_success"])
        self.assertEqual(row["status"],"diagnostic")
        self.assertFalse(self.w.finish(None,90,1,100,100)["passed"])
        self.assertFalse(self.w.finish(row,90,1,0,100)["passed"])
        self.w.update([pair("elbow","next",0)])
        self.assertFalse(self.w.finish(row,90,1,100,100)["passed"])
        self.assertFalse(row["task_success"])
        self.assertEqual(row["contact_verdict"]["collisions"][0]["kind"],"arm_stock")

    def test_initial_contact_is_not_an_arm_motion_event(self):
        before=Contacts({"target","next"},{"target"},{"finger"},{"deck"})
        before.update([pair("target","next",-.000001)])
        row={}
        audit=self.w.finish(row,90,0,100,100,before_motion=before)
        self.assertFalse(row["task_success"])
        self.assertEqual(audit["steps"],101)
        self.assertEqual(audit["initial_collisions"][0]["kind"],"target_stock")
        self.assertEqual(row["contact_verdict"]["collisions"],[])

    def test_bottle(self):
        self.w.update([pair("next","target",0)])
        self.assertFalse(self.w.verdict(True,100,100,True))

    def test_arm(self):
        self.w.update([pair("elbow","next",-.000001)])
        self.assertFalse(self.w.verdict(True,100,100,True))

    def test_shelf(self):
        self.w.update([pair("elbow","deck",0)])
        self.assertFalse(self.w.verdict(True,100,100,True))

    def test_missing(self):
        with self.assertRaises(ValueError):
            self.w.update([pair("target","next",float("nan"))])
