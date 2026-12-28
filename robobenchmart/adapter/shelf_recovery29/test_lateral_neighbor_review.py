import unittest
import json
from pathlib import Path
from lateral_neighbor_review import lateral_review


class HiddenColumnTest(unittest.TestCase):
    def test_edge_requires_independent_margins_before_dry_plan(self):
        from review_fallen_neighbors import edge_screen_only
        edge=dict(rear_gap_mm=17.,deck_margin_mm=17.,nonfloor_mm=19.,
                  motion_authorized=False,status="rear_and_post_observed")
        observed=dict(warning="edge_check_post_and_rear",votes=[0,0],neighbor_gap=23.,edge=edge)
        self.assertTrue(edge_screen_only(observed))
        for key in ("rear_gap_mm","deck_margin_mm","nonfloor_mm"):
            for value in (4.,-1.,float("nan")):
                self.assertFalse(edge_screen_only(dict(observed,edge=dict(edge,**{key:value}))))
        for change in (dict(votes=[0]),dict(votes=[1,0]),dict(neighbor_gap=None),
                       dict(warning="neighbor_changed"),dict(edge=dict(edge,motion_authorized=True))):
            self.assertFalse(edge_screen_only(dict(observed,**change)))

    def test_side_post_intersection_has_zero_clearance(self):
        from types import SimpleNamespace
        import numpy as np
        from review_fallen_neighbors import nonfloor_clearance
        model=SimpleNamespace(z=np.array([0,.18]),radius=np.array([.03,.03]))
        triangles=np.array([[[.2,0,0],[.2,.01,0],[.2,0,.3]],[[0,0,0],[0,1,0],[1,1,0]]])
        def clearance(x):
            return nonfloor_clearance(model,[x,0,.03],np.array([1,0,0]),triangles,0.)
        self.assertAlmostEqual(clearance(0),.02)
        self.assertEqual(clearance(.03),0.)

    def test_deck_overhang_is_signed_for_both_edges(self):
        from types import SimpleNamespace
        import numpy as np
        from review_fallen_neighbors import edge_margins,Rejected
        model=SimpleNamespace(z=np.array([0,.18]),radius=np.array([.03,.03]))
        cell=SimpleNamespace(x_min=-1.,x_max=1.)
        for side in (-1,1):
            axis=np.array([side,0,0])
            for x,gap in ((.80,.02),(.87,-.05)):
                self.assertAlmostEqual(edge_margins(model,[side*x,0,0],axis,cell,side),gap)
            with self.assertRaises(Rejected):
                edge_margins(model,[0,0,0],axis,cell,-side)

    def test_hidden_second_item_blocks_despite_visible_gap(self):
        import numpy as np
        from review_fallen_neighbors import column_gaps
        center=np.array([.1,-.2])
        front,column=column_gaps(np.array([[.13,-.13]]),center,np.array([.035]))
        self.assertGreater(front,.004)
        self.assertAlmostEqual(column,-.005)
        front,column=column_gaps(np.array([[.13,-.27]]),center,np.array([.035]))
        self.assertEqual(round(front,8),round(column,8))

class NeighborReview(unittest.TestCase):
    def test_incomplete_evidence(self):
        for gap in [None, float('nan'), 4.0, -1.0]:
            self.assertNotEqual(lateral_review(5,12,1,gap,[0,0]), "no_lateral_warning")
        self.assertEqual(lateral_review(5,12,1,20,[0]), "insufficient_views")
        self.assertEqual(lateral_review(5,12,1,20,[6,0,8]), "neighbor_changed")

    def test_edge_direction(self):
        for col,direction in [(1,-1),(12,1)]:
            self.assertEqual(lateral_review(col,12,direction,None,[0,0]),"edge_check_post_and_rear")
            self.assertEqual(lateral_review(col,12,-direction,None,[0,0]),"occluded")

    def test_snapshot_coverage(self):
        for host,total in [(96,7),(29,3)]:
            path=Path(__file__).with_name(f"neighbor_evidence_{host}.jsonl")
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(len({r["case"] for r in rows}),36)
            touching=[r for r in rows if r["physical_touch_before_motion"]]
            self.assertEqual(len(touching),total)
            self.assertFalse(any(r["lateral_review"]=="no_lateral_warning" for r in touching))
            for row in rows:
                if row["side_fit_gap_mm"] is not None:
                    self.assertEqual(lateral_review(6,12,1,row["side_fit_gap_mm"],row["change_pixels"]),row["lateral_review"])
