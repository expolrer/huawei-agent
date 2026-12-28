import unittest

import numpy as np

from loaded_joint_departure import scan_loaded_joint_departure


class LoadedJointTests(unittest.TestCase):
    def run_case(self, delta, observer, bias=None, **kwargs):
        d = np.r_[delta, np.zeros(5)]
        return scan_loaded_joint_departure(
            [d], np.zeros(7) if bias is None else bias, observer,
            hypotheses=[0.], models=[(.6, 0.), (1., 1.)], support_names={"deck"}, **kwargs,
        )

    def test_accepts_a_departure_only_when_all_responses_open_both_gaps(self):
        def observe(angle, d):
            x, z = d[:2]
            return ({"deck": max(0., .0004-z)} if z <= .0004 else {}, [.002+x, .002+z])

        good = self.run_case([.001, .001], observe)
        self.assertEqual(good["status"], "loaded_joint_candidates_found")
        self.assertFalse(good["motion_authorized"])
        bad = self.run_case([.001, .001], observe, np.r_[0., -.0008, np.zeros(5)])
        self.assertEqual(bad["status"], "no_loaded_joint_candidate")

    def test_refuses_intermediate_contact_despite_clear_endpoint(self):
        def observe(angle, d):
            x, z = d[:2]
            return ({"stock": .0001} if .00020 < z < .00045 else {}, [.002+x, .002+z])

        trial = self.run_case([.001, .001], observe)
        self.assertEqual(trial["rejection_counts"]["edge_new_or_renewed_contact"], 1)

    def test_does_not_filter_initial_pose_with_new_stock_contact(self):
        result = self.run_case([.001, .001], lambda _, d: ({"stock": .0001}, [.002, .002]))
        self.assertEqual(result["status"], "loaded_start_not_admitted")
        self.assertEqual(result["tested"], 0)

    def test_supported_prefix_can_widen_one_gap_while_support_remains(self):
        def observe(angle, d):
            x, z = d[:2]
            return {"deck": .0004-z}, [.002+x, .002]

        full = self.run_case([.001, .0002], observe)
        work = self.run_case([.001, .0002], observe, supported_prefix=True)
        self.assertEqual(full["status"], "no_loaded_joint_candidate")
        self.assertEqual(work["status"], "loaded_joint_candidates_found")
        self.assertEqual(work["phase"], "supported_prefix")
        self.assertFalse(work["motion_authorized"])

    def test_supported_prefix_cannot_deepen_held_contact_or_trade_away_other_clearance(self):
        def deepen(angle, d):
            return {"deck": .0004+d[1]}, [.002+d[0], .002]

        def trade(angle, d):
            return {"deck": .0004-d[1]}, [.002+d[0], .002-d[0]/4]

        for observe, reason in ((deepen, "edge_support_intensified"), (trade, "endpoint_clearance_gain")):
            with self.subTest(reason=reason):
                result = self.run_case([.001, .0002], observe, supported_prefix=True)
                self.assertEqual(result["rejection_counts"], {reason: 1})

    def test_lift_gate_rejects_a_centroid_rise_if_lowest_point_drops(self):
        def observe(_, d):
            return {}, [.002+d[0], .002+d[0]]

        result = self.run_case([.001, .0003], observe, supported_prefix=True,
                               support_levels=lambda _, q: [-q[1], q[1]])
        self.assertEqual(result["rejection_counts"], {"endpoint_payload_does_not_lift": 1})

    def test_lift_gate_refuses_a_dip_and_ranks_admitted_moves_by_lift(self):
        def observe(_, d):
            return {}, [.002+d[0], .002+d[0]]

        def level(_, d):
            return [.02+d[1], .06+d[1]]

        def dips(_, d):
            lv = np.array(level(None, d))
            if .0001 < d[1] < .0004:
                lv[0] = .019
            return lv

        rejected = self.run_case([.001, .001], observe, supported_prefix=True, support_levels=dips)
        self.assertEqual(rejected["rejection_counts"], {"edge_payload_drops": 1})
        result = scan_loaded_joint_departure([np.r_[.001, .0003, np.zeros(5)], np.r_[.0003, .001, np.zeros(5)]],
                                             np.zeros(7), observe, support_names=set(), hypotheses=[0.],
                                             models=[(1., 0.)], support_levels=level)
        self.assertAlmostEqual(result["candidates"][0]["minimum_payload_lift_m"], .001)


if __name__ == "__main__":
    unittest.main()
