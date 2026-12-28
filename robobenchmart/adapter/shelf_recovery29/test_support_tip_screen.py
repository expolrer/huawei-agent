import unittest
import numpy as np
from support_tip_screen import tip_screen,inventory_screen,pad_incident_summary


class SupportTests(unittest.TestCase):
    def test_directed_contact(self):
        from support_tip_screen import directional_pad_gap
        for sign in (-1,1):
            for gap in (.005,0.,-.002):
                pad=np.array(self.v)+[sign*(.06+gap),0,0]
                hit=directional_pad_gap([self.v],[pad],[-sign,0,0])
                self.assertAlmostEqual(hit["gap_mm"],1000*gap)
        self.assertIsNone(directional_pad_gap([self.v],[pad],[1,0,0]) if False else
                          directional_pad_gap([self.v],[np.array(self.v)+[.08,0,0]],[1,0,0]))
        self.assertIsNone(directional_pad_gap([self.v],[np.array(self.v)+[0,.1,0]],[1,0,0]))

    def test_pivot_overhang_with_supported_center(self):
        from support_tip_screen import pivot_corridor
        def run(bounds):
            return pivot_corridor([self.v],[0,0],[1,0],[[.30,0,.02]],-.04,
                                  [0,0,.075],sides=bounds)
        self.assertLess(run((-.2,.14))["side_bound_mm"],-39)
        self.assertGreater(run((-.2,.2))["side_bound_mm"],15)
        with self.assertRaises(ValueError):
            run((.2,-.2))

    def test_proxy_history(self):
        def row(n=0,t=0,x=0):
            return dict(force_n=n,tilt_deg=t,delta_m=[x,0,0])
        a=dict(status="isolated_cycle_observed",phase="settle",
               samples=[row(1),row(0,8)]+[row()]*100)
        self.assertEqual(pad_incident_summary(a)["kind"],"upright_without_regrasp")
        a["status"]="isolated_screen_stopped"
        self.assertEqual(pad_incident_summary(a)["kind"],"tilted")
        a["samples"][1]=row(x=.04)
        self.assertEqual(pad_incident_summary(a)["kind"],"slide")
        a["samples"][1]=row(x=np.nan)
        with self.assertRaises(ValueError):
            pad_incident_summary(a)

    def setUp(self):
        self.v=[[x,y,z] for x in (-.03,.03) for y in (-.02,.02) for z in (0.,.15)]

    def test_direction_and_mass_offset(self):
        forward=tip_screen([self.v],[.1],(1,0),center_xy=(.006,0))
        backward=tip_screen([self.v],[.1],(-1,0),center_xy=(.006,0))
        self.assertAlmostEqual(forward["threshold_mm"],80.)
        self.assertAlmostEqual(backward["threshold_mm"],120.)
        self.assertAlmostEqual(tip_screen([self.v],[.1],(0,1))["radius_mm"],20.)
        self.assertFalse(forward["motion_authorized"])

    def test_invalid_inputs(self):
        for vertices,h in [(self.v,[.16]),(self.v[:2],[.1]),(self.v,[float("nan")])]:
            with self.assertRaises(ValueError):
                tip_screen([vertices],h)
        with self.assertRaises(ValueError):
            tip_screen([self.v],[.1],center_xy=(0,.03))

    def test_complete_inventory(self):
        rows=[dict(pose=np.eye(4),center_m=[0.,0.,.075],friction=[.3],
                   actor=f"product.{n}:0",parts=[self.v]) for n in range(36)]
        data=dict(rows=rows,deck_friction=[.3])
        self.assertEqual(len(list(inventory_screen(data))),36)
        rows[0]["friction"]=[.1]
        with self.assertRaises(ValueError):
            list(inventory_screen(data))
        rows.pop(0)
        with self.assertRaises(ValueError):
            list(inventory_screen(data))

    def test_brush_height_uses_body_wall(self):
        from support_tip_screen import BRUSH_PROFILES,brush_preview
        from shape_skill import library
        from types import SimpleNamespace
        items={item["sku"]:item for item in library()}
        for sku in BRUSH_PROFILES:
            item=items[sku]
            h=item["height"]*.001
            model=SimpleNamespace(z=np.linspace(0,h,65),radius=np.array(item["rad"])*.001)
            row=brush_preview(sku,model,.68*h)
            from support_tip_screen import pivot_pad_offsets
            advance=np.array([row["travel_m"]+.006,0,0])
            path=np.array([[0,0,0],[.005,0,0],advance,advance+[0,-.1,0]])
            arc=pivot_pad_offsets(path,advance,[0,0,1],row)
            np.testing.assert_allclose(arc[:2],path[:2])
            np.testing.assert_allclose(arc[:,:2],path[:,:2])
            self.assertGreater(arc[-1,2],.005)
            self.assertAlmostEqual(arc[-1,2],arc[-2,2])
            with self.assertRaises(ValueError):
                pivot_pad_offsets(path,advance,[1,0,0],row)
            self.assertAlmostEqual(row["height_m"]/h,.84 if sku.endswith("Can") else .68)
            self.assertFalse(row["motion_authorized"])
            with self.assertRaises(ValueError):
                brush_preview(sku,model,.5*h)

    def test_load_trace_alignment(self):
        from support_tip_screen import contact_energy
        poses=np.tile(np.eye(4),(10,3,1,1))
        poses[6:,1,0,3]=.0001
        samples=[dict(command=2,left_n=f) for f in [0,2,0,0,0]]
        args=(poses,np.zeros((3,3)),100,.3,.025,.06)
        row=contact_energy(samples,*args)
        self.assertEqual(row["first_loaded_step"],7)
        self.assertAlmostEqual(row["first_speed_mm_s"],10.)
        self.assertAlmostEqual(row["travel_scale_mj"],.2)
        self.assertAlmostEqual(row["pivot_barrier_mj"],14.715)
        for bad in (samples[:-1],samples+[samples[0]],samples[:1]*5):
            with self.assertRaises(ValueError):
                contact_energy(bad,*args)

    def test_roll_envelope(self):
        from support_tip_screen import pivot_corridor
        def run(u):
            return pivot_corridor([self.v],[0,0],u,[[.17,0,.02],[-.3,0,.02]],-.04,[0,0,.075])
        self.assertLess(run((1,0))["clearance_bound_mm"],0)
        self.assertGreater(run((-1,0))["clearance_bound_mm"],0)
        self.assertLess(run((0,-1))["end_center_front_mm"],0)
        self.assertFalse(run((1,0))["motion_authorized"])
        with self.assertRaises(ValueError):
            run((0,0))
