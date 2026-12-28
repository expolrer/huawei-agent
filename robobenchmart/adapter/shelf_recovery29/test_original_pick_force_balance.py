import unittest

from original_pick_handoff import terminal_force_balance


class OriginalPickForceBalanceTest(unittest.TestCase):
    def test_large_normal_load_is_not_suspended_load(self):
        row = dict(phase="2", other_loaded_contacts=[], target_xyz_m=[0., 0., .1],
                   force_on_fingers_world_n=[[46., 0., -.67], [-46., 0., -.67]])
        balance = terminal_force_balance([row] * 160, .7, [0., 0., -9.81], 100)
        self.assertEqual(balance["status"], "force_balance_unresolved")
        self.assertAlmostEqual(balance["residual_n"][2], 1.34 - .7 * 9.81)

    def test_only_contiguous_carry_without_support_is_scored(self):
        row = dict(phase="2", other_loaded_contacts=[], target_xyz_m=[0., 0., .1],
                   force_on_fingers_world_n=[[5., 0., -3.4335], [-5., 0., -3.4335]])
        self.assertEqual(terminal_force_balance([row] * 160, .7, [0., 0., -9.81], 100)["status"],
                         "force_balance_consistent")
        rows = [row] * 159 + [dict(row, other_loaded_contacts=[["bottle", "deck"]])]
        self.assertEqual(terminal_force_balance(rows, .7, [0., 0., -9.81], 100)["status"],
                         "no_contiguous_free_carry_window")
