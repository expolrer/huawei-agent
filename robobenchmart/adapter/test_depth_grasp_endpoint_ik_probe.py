import unittest
from types import SimpleNamespace

import numpy as np

from depth_grasp_endpoint_ik_probe import solve_buckets


class EndpointBucketsTest(unittest.TestCase):
    def test_phases_are_distinct_and_queries_restore_the_planning_state(self):
        solutions=iter(((np.zeros(3),False),(np.array([9.,0.,.4]),True),(np.array([.1,0.,.5]),True),
                        (np.array([.2,0.,.4]),True),(np.array([.3,0.,.4]),True),(np.array([.4,0.,.4]),True)))
        state={}

        def solve(link,pose,seed,mask):
            self.assertEqual(link,2)
            self.assertEqual(seed[2],.4)
            self.assertTrue(mask[2])
            q,ok=next(solutions)
            return q,ok,None

        def collisions():
            return ([SimpleNamespace(object_name1="robot",link_name1="tool",object_name2="shelf",link_name2="board")]
                    if state["world"][0]==.3 else [])

        pin=SimpleNamespace(compute_IK_CLIK=solve,get_random_configuration=lambda:np.ones(3),
            compute_forward_kinematics=lambda q:state.update(fk=q.copy()),get_link_pose=lambda i:state["fk"])
        world=SimpleNamespace(set_qpos_all=lambda q:state.update(world=q.copy()),check_collision=collisions)
        pp=SimpleNamespace(move_group_joint_indices=[0,1],move_group_link_id=2,pinocchio_model=pin,
            planning_world=world,wrap_joint_limit=lambda q:np.max(q)<=3.)
        pose=SimpleNamespace(distance=lambda q:.01 if q[0]==.2 else .0004)
        result=solve_buckets(pp,pose,[0.,0.,.4],[False,False,True],samples=6)
        self.assertEqual(result["counts"],dict(solver_no_convergence=1,joint_limit_or_nonfinite=1,
            changed_locked_joint=1,pose_tolerance=1,collision_filtered=1,clear_endpoint=1))
        self.assertEqual(result["collision_pairs"],[dict(pair=("robot/tool","shelf/board"),solutions=1)])
        self.assertEqual(result["nearest_clear_max_joint_delta_rad"],.4)
        np.testing.assert_array_equal(state["fk"],[0.,0.,.4])
        np.testing.assert_array_equal(state["world"],[0.,0.])
