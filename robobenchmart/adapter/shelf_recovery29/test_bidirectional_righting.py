import unittest

import numpy as np

from bidirectional_righting import search_pose_layers


def joint(x,y=0.):
    return np.array([x,y,0.,0.,0.,0.,0.])


class BidirectionalTests(unittest.TestCase):
    def test_path_is_ordered_from_measured_start_to_goal(self):
        result=search_pose_layers(range(9),joint(0.),[joint(.8)],
                                  lambda i,_:[joint(i*.1)],lambda a,b:True)
        self.assertEqual(result["status"],"continuous_ik_join")
        self.assertTrue(np.allclose(result["joint_waypoints"][0],joint(0.)))
        self.assertTrue(np.allclose(result["joint_waypoints"][-1],joint(.8)))
        self.assertLessEqual(np.max(abs(np.diff(result["joint_waypoints"],axis=0))),.23)

    def test_two_joint_branches_do_not_join_just_because_the_pose_matches(self):
        result=search_pose_layers(range(5),joint(-1.),[joint(1.)],
                                  lambda i,_:[joint(-1.,.1*i),joint(1.,.1*i)],lambda a,b:True)
        self.assertEqual(result["status"],"no_continuous_ik_join")
        self.assertEqual(result["smallest_join_jump_rad"],2.)

    def test_edge_collision_is_rejected(self):
        result=search_pose_layers(range(5),joint(0.),[joint(.4)],
                                  lambda i,_:[joint(.1*i)],lambda a,b:not(min(a[0],b[0])<.24<max(a[0],b[0])))
        self.assertEqual(result["status"],"no_continuous_ik_join")

    def test_invalid_goal_is_not_used_as_a_joinable_state(self):
        with self.assertRaises(ValueError):
            search_pose_layers(range(2),joint(0.),[np.ones(1)],lambda i,_:[],lambda a,b:True)

    def test_bridge_candidates_preserve_both_real_paths(self):
        result=search_pose_layers(range(20),joint(-.8),[joint(.8,.38)],
                                  lambda i,_:[joint(-.8,.02*i),joint(.8,.02*i)],lambda a,b:True,
                                  bridge_layers={1,2,10,18},bridge_limit=3)
        self.assertEqual(result["status"],"no_continuous_ik_join")
        layers=sorted(b["layer"] for b in result["bridges"])
        self.assertIn(layers,([1,10,18],[2,10,18]))
        for bridge in result["bridges"]:
            self.assertAlmostEqual(bridge["largest_joint_difference_rad"],1.6)
            self.assertTrue(np.allclose(bridge["prefix"][0],joint(-.8)))
            self.assertTrue(np.allclose(bridge["suffix"][-1],joint(.8,.38)))
            self.assertAlmostEqual(bridge["prefix"][-1,1],bridge["suffix"][0,1])


if __name__=="__main__":
    unittest.main()
