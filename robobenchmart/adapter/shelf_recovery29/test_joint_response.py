import unittest

import numpy as np

from joint_response import fit_joint_response, response_curves, response_direction_seeds
from loaded_joint_departure import scan_loaded_joint_departure


class JointResponseTests(unittest.TestCase):
    def test_subtracts_hold_drift_before_fitting_a_gain(self):
        hold = np.array([np.full(7, -.0004), np.full(7, -.0006)])
        command = np.full(7, .002)
        observations = hold + np.array([[.0002], [.0007]])
        model = fit_joint_response(hold, [(command, observations)])
        np.testing.assert_allclose(model["gains"][:, 0], [.10, .35])
        np.testing.assert_allclose(response_curves(model, command)[0, [3, 7], :], observations)
        np.testing.assert_allclose(response_curves(model, np.zeros(7))[0, [3, 7], :], hold)

    def test_checks_the_interior_of_the_measured_curve(self):
        def observe(_, q):
            return ({"product": .0001} if q[1] > .0005 else {}, [.001+q[0], .001+q[0]])

        delta = np.r_[.002, np.zeros(6)]
        curve = np.repeat(delta[None, :], 8, axis=0)
        curve[2, 1] = .001
        audit = scan_loaded_joint_departure([delta], np.zeros(7), observe, support_names=set(), models=[(1., 0.)],
                                            hypotheses=[0.], response_paths=lambda _: [curve])
        self.assertEqual(audit["rejection_counts"], {"edge_new_or_renewed_contact": 1})

    def test_seeds_compensate_drift_without_spending_other_clearance(self):
        fraction = np.arange(1, 9)[:, None]/8.
        def trajectories(q):
            return np.array([fraction*(q+np.r_[-.0004, np.zeros(6)])])

        def measure(q):
            return [.02+q[0], .02-q[1], .005+q[1]+q[0]]

        seeds, rows = response_direction_seeds(trajectories, [measure], cap_rad=.001, lift_channels=1)
        self.assertTrue(seeds)
        self.assertTrue(all(row["status"] == 0 for row in rows))
        self.assertTrue(all(q[0] >= .00044 for q in seeds))


if __name__ == "__main__":
    unittest.main()
