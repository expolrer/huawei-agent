import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from recovery_acceptance import full_shelf_release_score, supported_departure_evidence, placement_bounds


def simulated_ticks(x, y):
    phases = ["approach", "right", "release", "withdraw"] + ["standing"] * 20
    ticks = []
    for i, phase in enumerate(phases):
        pose = np.eye(4)
        pose[:3, 3] = [x, y, .58]
        if not i:
            pose[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        ticks.append(dict(tick=i, actor_pose_slot=pose.tolist(), phase=phase, held=False,
                          arm_supporting=False, hand_withdrawn=phase == "standing",
                          target_neighbor_contact=False, neighbor_disturbed=False, on_deck_support=True,
                          non_target_arm_contacts=[], new_product_contacts=[]))
    return ticks


class FullShelfReleaseScoreTest(unittest.TestCase):
    def test_front_recovery_protocol(self):
        def score(x=.020,y=-.214,tilt=5.,count=101,hz=100,change=None):
            rows = simulated_ticks(x,y)[:4]
            for i in range(count):
                t = simulated_ticks(x,y)[4]
                t["tick"] = i+4
                pose = np.asarray(t["actor_pose_slot"])
                pose[:3,:3] = Rotation.from_euler("x",tilt,degrees=True).as_matrix()
                t["actor_pose_slot"] = pose.tolist()
                rows.append(t)
            for t in rows:
                t["target_span_x_m"] = [-.02,.06]
            if change:
                rows[-1].update(change)
            return full_shelf_release_score(rows, placement_xy_bounds_m=placement_bounds([0,-.224]),
                                            physics_hz=hz,lane_x=[-.08,.08])["status"]
        ok = "full_shelf_release_verified"
        self.assertEqual(score(),ok)
        self.assertEqual(score(-.020,-.234,count=51,hz=50),ok)
        for kw in [dict(x=.02001),dict(y=-.21399),dict(tilt=5.01),dict(count=100),
                   dict(change=dict(target_span_x_m=[-.02,.081])),
                   dict(change=dict(neighbor_disturbed=True)),dict(change=dict(hand_withdrawn=False)),
                   dict(change=dict(arm_supporting=True)),dict(change=dict(tick=999))]:
            with self.subTest(kw=kw):
                self.assertNotEqual(score(**kw),ok)

    bounds = ((-1.04, -1.0), (-.25, -.22))

    def test_correct_slot_and_independent_standing(self):
        self.assertEqual(full_shelf_release_score(simulated_ticks(-1.02, -.24),
                         placement_xy_bounds_m=self.bounds)["status"], "full_shelf_release_verified")

    def test_coffee_requires_continuous_depth_and_clean_release(self):
        bounds = ((.151406,.155406),(-.225011,-.224854))
        rows = simulated_ticks(.1534,-.22493)
        def score():
            return full_shelf_release_score(rows,placement_xy_bounds_m=bounds)["status"]
        self.assertEqual(score(),"full_shelf_release_verified")
        rows[9]["actor_pose_slot"][1][3] = -.22503
        self.assertEqual(score(),"full_shelf_release_wrong_slot")
        rows[9]["actor_pose_slot"][1][3] = -.22493
        rows[10]["arm_supporting"] = True
        self.assertEqual(score(),"full_shelf_release_not_verified")
        rows[10]["arm_supporting"] = False
        rows[3]["non_target_arm_contacts"] = ["rear_can"]
        self.assertEqual(score(),"full_shelf_release_not_verified")

    def test_stable_wrong_slot_does_not_count(self):
        self.assertEqual(full_shelf_release_score(simulated_ticks(-.85, -.24),
                         placement_xy_bounds_m=self.bounds)["status"], "full_shelf_release_wrong_slot")

    def test_incomplete_and_supported_are_not_verified(self):
        self.assertEqual(full_shelf_release_score([], placement_xy_bounds_m=self.bounds)["status"],
                         "full_shelf_release_not_evaluated")
        rows = simulated_ticks(-1.02, -.24)
        rows[-1]["arm_supporting"] = True
        self.assertEqual(full_shelf_release_score(rows, placement_xy_bounds_m=self.bounds)["status"],
                         "full_shelf_release_not_verified")

    def test_palm_release_requires_prior_contact_and_independent_standing(self):
        evidence = dict(initial_contact_ns=.01, still_touching=False, clean_substeps=100,
                        required_substeps=100, deck_substeps=100, settle=(.0002, .1, 2.))
        self.assertEqual(supported_departure_evidence(**evidence), "independent_deck_standing_verified")
        for change, status in [
            (dict(initial_contact_ns=0.), "palm_support_not_established"),
            (dict(still_touching=True), "still_supported_by_hand"),
            (dict(clean_substeps=99), "separation_not_sustained"),
            (dict(deck_substeps=None, settle=None), "separated_standing_not_checked"),
            (dict(deck_substeps=99), "deck_support_not_sustained"),
            (dict(settle=(.0002, .1, 90.)), "object_not_standing_stably"),
            (dict(settle=(.0013, .1, 2.)), "object_not_standing_stably"),
            (dict(settle=(np.nan, .1, 2.)), "standing_evidence_missing"),
        ]:
            with self.subTest(status=status, change=change):
                self.assertEqual(supported_departure_evidence(**dict(evidence, **change)), status)


if __name__ == "__main__":
    unittest.main()
