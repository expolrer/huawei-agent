import unittest

from audit_depth_grasp_rear_contact import contact_evidence


class RearStockContactTest(unittest.TestCase):
    @staticmethod
    def example(*pairs, peak=.08):
        contacts=[dict(pair=[a,b],robot=robot,impulse_ns=.03) for a,b,robot in pairs]
        return dict(steps=[dict(step=200)],stock_contacts=dict(
            total_substeps=1000,max_robot_stock_impulse_ns=peak,max_robot_fixture_impulse_ns=0.,
            last_substeps=[dict(substep=999,control_step=200,contacts=contacts),
                           dict(substep=1000,control_step=200,contacts=[])]))

    def test_front_contact_chain_is_distinct_from_direct_rear_contact(self):
        chain=self.example(("finger","front",True),("front","rear",False))
        got=contact_evidence(chain,"front",{"rear"})
        self.assertEqual(got["evidence"],"robot_front_and_front_rear_contacts")
        self.assertEqual(got["terminal_window_contacts"]["front_rear"]["peak_ns"],.03)
        self.assertEqual(got["terminal_window_front_contact_order"],"same_substep")
        direct=self.example(("finger","rear",True))
        self.assertEqual(contact_evidence(direct,"front",{"rear"})["evidence"],"robot_rear_contact")

    def test_stock_first_is_not_sorted_as_robot_causing_the_initial_contact(self):
        trace=self.example(("front","rear",False),("finger","front",True))
        window=trace["stock_contacts"]["last_substeps"]
        window[1]["contacts"]=[window[0]["contacts"].pop()]
        window[0]["control_step"]=199
        result=contact_evidence(trace,"front",{"rear"})
        self.assertEqual(result["terminal_window_front_contact_order"],"front_rear_first")
        self.assertEqual(result["terminal_window_contacts"]["front_rear"]["first_control_step"],199)

    def test_stock_contact_without_robot_impulse_is_not_policy_contact(self):
        trace=self.example(("front","rear",False),peak=0.)
        self.assertEqual(contact_evidence(trace,"front",{"rear"})["evidence"],
                         "no_measured_robot_stock_or_fixture_impulse")
        trace["stock_contacts"]["max_robot_stock_impulse_ns"]=.045
        self.assertEqual(contact_evidence(trace,"front",{"rear"})["evidence"],"no_resolved_contact_pattern")

    def test_guarded_contact_with_other_column_is_not_suppressed_by_zero_impulses(self):
        trace=self.example(peak=0.)
        picked=[["robot_neighbor","gripper_link","other_column"]]
        trace["steps"][-1]["contacts"]=picked
        got=contact_evidence(trace,"front",{"rear"})
        self.assertEqual(got["evidence"],"guarded_contact_without_resolved_impulse")
        self.assertEqual(got["terminal_guard_contact_step"],200)
        self.assertEqual(got["terminal_guard_contacts"],picked)
        trace["stock_contacts"]=None
        self.assertEqual(contact_evidence(trace,"front",{"rear"})["evidence"],got["evidence"])

    def test_refuses_to_interpret_a_missing_terminal_substep(self):
        trace=self.example()
        del trace["stock_contacts"]["last_substeps"][-1]
        with self.assertRaisesRegex(ValueError,"terminal contact window"):
            contact_evidence(trace,"front",{"rear"})
