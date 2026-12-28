import unittest
import numpy as np
from audit_can_opening import midpoint_shift, replay
from can_pad_feedback import correction, encoder_rl


class OpeningTest(unittest.TestCase):
    def test_lift_common_motion_and_slip(self):
        from audit_can_opening import lift_pad_residual
        trace=[dict(command=i,measured_jaws_m=[.029,.031],
                    motion=dict(translation_in_palm_m=[x,.001,0.]))
               for i,x in enumerate((0.,.0003),1)]
        view=dict(preload_trace=[dict(measured_m=[.03,.03])],lift_force_trace=trace,lift_commands=2)
        result=lift_pad_residual(view)
        self.assertAlmostEqual(result["rows"][0]["residual_m"],0.)
        self.assertAlmostEqual(result["peak_residual_m"],.0003)
        trace[1]["command"]=3
        with self.assertRaises(ValueError):
            lift_pad_residual(view)

    def test_joint_budget_for_vertical_and_midpoint(self):
        from can_pad_feedback import shared_slew
        for sign in [1,-1]:
            base=sign*np.array([.00005,-.00008,0,0,0,0,0])
            axis=np.array([4.,-2.,0,0,0,0,0])
            old=.00005
            new=shared_slew(base,axis,old,old+sign*.000015,.05)
            self.assertAlmostEqual((new-old)*sign,.000010)
            self.assertLessEqual(max(abs(base+axis*(new-old))),.0001)
            self.assertEqual(shared_slew(base,axis,old,old-sign*.000015,.05),old-sign*.000015)
            for bad in (base*2,base*np.nan):
                with self.assertRaises(ValueError):
                    shared_slew(bad,axis,old,old,.05)

    def test_whole_hand_feedback(self):
        from can_pad_feedback import pad_drift
        a=np.array([[0.,-.03,0.],[0.,.03,0.]])
        b=a+[0.,-.00008,-.0003]
        b[:,1]+=[-.0002,.0002]
        error=pad_drift(a,b)
        self.assertAlmostEqual(error,-.00008)
        jaws=[.03,.03]
        result=correction(jaws,jaws,0,.05,projection={},drift=error)
        self.assertAlmostEqual(result,.000015)
        with self.assertRaises(ValueError):
            correction(jaws,jaws,0,.05,projection={},drift=.00011)
        with self.assertRaises(ValueError):
            pad_drift(a,b*np.nan)

    def test_projected_can_stops(self):
        for sign in (-1,1):
            for request, previous in [(604.615,592.490),(600.606,597.512)]:
                log = {}
                start = sign*previous*1e-6
                jaws = [.03+2*sign*request*1e-6,.03]
                value = correction([.03,.03],jaws,start,.05,projection=log)
                self.assertTrue(log['saturated'])
                self.assertAlmostEqual(value,sign*.0006)
                self.assertLessEqual(abs(value-start),.000015)
                self.assertAlmostEqual(log['request_m'],sign*request*1e-6)
                with self.assertRaises(ValueError):
                    correction([.03,.03],jaws,start,.05)
        with self.assertRaisesRegex(ValueError,'projection residual'):
            correction([.03,.03],[.032,.03],0,.05,projection={})
        self.assertAlmostEqual(correction([.03,.03],[.032,.03],.0006,.05,True,
                                          projection={}),.000585)

    def test_nonvertical_shelf_contact(self):
        from can_load_comparison import check_deck_points
        good=["deck",[0,0,.005],.000002]
        check_deck_points(dict(points=[good]))
        for bad in (["deck",[0,0,.005]],["deck",[0,0,.005],.00444],
                    ["deck",[0,.01,.005],0.],["deck",[0,0,-.01],0.]):
            with self.assertRaises(ValueError):
                check_deck_points(dict(points=[good,bad]))

    def test_load_comparison(self):
        from can_load_comparison import Comparison
        ref=dict(mass=.4,peak_fraction=.48,static_ns=.03924,peak_point_ns=.017)
        def row(deck, fingers, phase="release", vz=0.):
            points = [["deck",[0,0,d],0.] for d in deck]
            points += [["l_gripper_finger_link",[d,0,0]] for d in fingers]
            return dict(points=points,hz=100,mass=.4,gravity=-9.81,phase=phase,velocity=[0.,0.,vz])
        initial = row([.014,.014],[.05,.04],"lower")
        def start():
            return Comparison(ref,[initial]*5,{})
        comp=start()
        comp.inspect(row([.018,.014],[.053,.031]))
        ev=comp.inspect(row([.019,.014],[.055,.027]))
        self.assertTrue(ev["legacy_deck"])
        self.assertTrue(ev["pads"]["l_gripper_finger_link"]["legacy"])
        for bad in [row([],[]),row([.032],[]),row([.014]*4,[]),
                    row([.018],[],vz=-.005),row([.01],[.053,.043]),
                    row([.01],[.055,.025]),row([.01],[float("nan")])]:
            with self.assertRaises(ValueError):
                start().inspect(bad)
        comp.inspect(row([.018,.014],[]))
        with self.assertRaises(ValueError):
            comp.inspect(row([.018,.014],[.001]))

    def test_upright_reference(self):
        from audit_can_support import upright_reference
        row=dict(vz=0.,upright=1.,impulses_ns=[.02,.01,.01],max_ns=.02,
                 other_contacts=[],sleeping=False)
        doc=dict(protocol="upright_stand_no_disturbance_no_grasp",sim_hz=100,mass=.4,
                 gravity_z=-10.,case="can",rows=[dict(row,vz=-.1)]*10+[row]*31+
                 [dict(row,sleeping=True)]*459)
        ref=upright_reference(doc)
        self.assertEqual(ref["over_point"],31)
        self.assertEqual(ref["samples"],31)
        self.assertAlmostEqual(ref["peak_total_excess_ns"],0.)
        doc["rows"][30]=dict(row,other_contacts=["finger"])
        with self.assertRaises(ValueError):
            upright_reference(doc)

    def test_current_substep_only(self):
        from unittest.mock import patch, Mock
        from full_shelf_recipe_close96 import LiveGuard
        guard = Mock(target_names={"can"}, fingers={"left","right"})
        accepted = guard.env.agent.is_grasping.return_value.item
        accepted.return_value = True
        both = {("left","can"):.01, ("can","right"):.02}
        with patch("full_shelf_recipe_close96.scene_contacts",return_value={}) as read:
            self.assertTrue(LiveGuard.held(guard,both))
            self.assertFalse(LiveGuard.held(guard,{}))
            self.assertFalse(LiveGuard.held(guard,{("left","can"):.01,("right","other"):.01}))
            accepted.return_value = False
            self.assertFalse(LiveGuard.held(guard,both))
            read.assert_not_called()
            self.assertFalse(LiveGuard.held(guard))
            read.assert_called_once_with(guard.env)

    def test_only_vertical_until_clear(self):
        from can_pad_feedback import vertical_schedule
        def fk(q):
            out=np.eye(4)
            out[:3,3]=q[:3]
            return out
        bias=np.array([-.001,.002,.004,0,0,0,0])
        weights=np.linspace(1,0,121)
        path,meta=vertical_schedule(fk,np.zeros(7),bias,weights,.05)
        np.testing.assert_allclose(path[:121,:2],np.tile(bias[:2],(121,1)))
        np.testing.assert_allclose(path[-1],np.zeros(7))
        self.assertAlmostEqual(path[120,2],.0025)
        self.assertAlmostEqual(meta["remaining_m"],.0025)
        for bad in ([1.,0.], [1.,.2,.8,0.], [1.,np.nan,0.]):
            with self.assertRaises(ValueError):
                vertical_schedule(fk,np.zeros(7),bias,bad,.05)

    def test_support_and_redistribution(self):
        from audit_can_support import summarize
        def row(phase, loads):
            points = [["deck",[0,0,.01],0,[0,0,0]]]
            points.extend(["l_gripper_finger_link",[v,0,0],0,[0,0,z]]
                          for z,v in zip([.07,.09],loads))
            return dict(phase=phase,points=points,position=[0,0,0],mass=.5,gravity=-10,hz=100)
        history = [row("lower",[.04,.05])]*40
        release = [row("release",[.04,.04]),row("release",[.05,.02])]
        result = summarize(history,release)
        self.assertAlmostEqual(result["baseline_z_fraction"],.2)
        self.assertEqual(result["left"]["interval"],[1,2])
        self.assertAlmostEqual(result["left"]["rise_ns"],.01)
        self.assertAlmostEqual(result["left"]["high"]["force_n"],7.)
        self.assertEqual(result["right"]["rise_ns"],0)
        with self.assertRaises(ValueError):
            summarize(history[:-1],release)
        with self.assertRaises(ValueError):
            summarize(history,[dict(release[0],hz=200)])

    def test_seated_bias(self):
        from full_shelf_recipe_close96 import seated_bias_schedule, PAYLOAD_RETURN_STEPS, Rejected
        for jaws,grip,peak in [([.028376,.029525],-.136896,.00250),([.032961,.034105],.021136,.00348)]:
            bias = np.linspace(-peak,peak,7)
            drives = np.linspace(grip,.75,400)
            residual = seated_bias_schedule(drives,jaws,bias,.05)
            self.assertEqual(residual.shape,(399+PAYLOAD_RETURN_STEPS,7))
            self.assertTrue(np.all(np.diff(abs(residual),axis=0)<=0))
            self.assertTrue(np.all(residual[np.argmax(.02+.03*drives>=min(jaws))-1:]==0))
            self.assertLess(np.max(abs(np.diff(np.vstack([bias,residual]),axis=0))),.00005)
            with self.assertRaises(Rejected):
                seated_bias_schedule(drives[::-1],jaws,bias,.05)

    def test_head_and_finger_permutations(self):
        from can_pad_feedback import verify_mapping
        arm = list("abcdefg")
        names = ["pan","tilt"]+arm+["r_gripper_finger_joint","l_gripper_finger_joint"]
        verify_mapping(names,arm,range(2,9),[10,9])
        live = ["pan",arm[0],"tilt"]+arm[1:]+names[-2:]
        verify_mapping(live,arm,[1,3,4,5,6,7,8],[10,9])
        with self.assertRaises(ValueError):
            verify_mapping(names,arm,range(7),[10,9])
        with self.assertRaises(ValueError):
            verify_mapping(names,arm,range(2,9),[9,10])

    def test_station_order(self):
        names = ("l_gripper_finger_joint","r_gripper_finger_joint")
        for labels, values in [(names,[.031,.029]),(names[::-1],[.029,.031])]:
            rl = encoder_rl(labels,values)
            self.assertAlmostEqual(midpoint_shift([.03,.03],rl),-.001)
        with self.assertRaises(ValueError):
            encoder_rl([names[0]]*2,[.03,.03])

    def test_bounded_feedback(self):
        initial = [.03,.03]
        for sign in (-1,1):
            moved = [.03+sign*.0005,.03-sign*.0005]
            dx = correction(initial,moved,0,.05)
            self.assertAlmostEqual(dx,sign*.000015)
            for _ in range(48):
                dx = correction(initial,moved,dx,.05)
            self.assertAlmostEqual(dx,sign*.0005)
            for _ in range(48):
                dx = correction(initial,moved,dx,.05,True)
            self.assertEqual(dx,0.)
        with self.assertRaises(ValueError):
            correction(initial,[.032,.03],0,.05)

    def test_encoders(self):
        for sign in [-1,1]:
            self.assertAlmostEqual(midpoint_shift([.03,.03],[.03+sign*.001,.03-sign*.001]), sign*.001)
        self.assertAlmostEqual(midpoint_shift([.03,.031],[.032,.033]),0.)
        for bad in ([np.nan,.03],[.03,.051],[-.001,.01]):
            with self.assertRaises(ValueError):
                midpoint_shift([.03,.03],bad)

    def test_delay_and_axis(self):
        for sign in [1,-1]:
            def fk(s):
                r,l = s["jaws_m"]
                return np.array([[0.,0.,0.],[0.,-sign*r,0.],[0.,sign*l,0.]])+np.array(s["arm_rad"][:3])
            start = dict(arm_rad=[0.]*7,jaws_m=[.03,.03])
            moved = dict(start,jaws_m=[.0306,.0298])
            first,last = replay(fk,start,[moved,moved])
            np.testing.assert_allclose(first["delayed"],first["original"])
            np.testing.assert_allclose(last["delayed"],[0.,.0002,.0002],atol=1e-10)
            np.testing.assert_allclose(first["adjusted"],last["delayed"])
            with self.assertRaises(ValueError):
                replay(lambda s: fk(start),start,[moved])
