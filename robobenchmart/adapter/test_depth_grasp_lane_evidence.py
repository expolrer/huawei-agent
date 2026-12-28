import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from verify_depth_grasp_lane_evidence import (corrected_scene_training_gate, inspect_held_prefix, matched_prefix_mae, paired_stock_differential, rotation_deg,
                                              select_capture_lanes, verify_pass)


class LaneEvidenceTest(unittest.TestCase):
    def test_passive_pose_motion_is_compared_at_the_same_substeps(self):
        q=[1.,0.,0.,0.]
        initial={"row_2":([0.,0.,0.],q)}
        passive={"row_2":([.003,0.,0.],q)}
        active={"row_2":([.006,0.,0.],q)}
        self.assertIsNone(paired_stock_differential([initial,passive],[initial,passive])["first_differential_limit"])
        result=paired_stock_differential([initial,active],[initial,passive])["first_differential_limit"]
        self.assertEqual((result["substep"],result["actor"]),(2,"row_2"))
        self.assertAlmostEqual(result["differential_shift_m"],.003)
        with self.assertRaisesRegex(ValueError,"substep prefix"):
            paired_stock_differential([initial,active],[initial])

    def test_arrival_return_preserves_every_unpicked_actor_and_measured_pose(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            lane=[dict(actor=f"bottle_{i}",row=i) for i in range(1,4)]
            protocol=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.,
                          maximum_base_rotation_deg=1.,requires_physical_return_to_arrival=True)
            result=dict(reset_after_start=False,rows=[],measured_arrival_home=[0.]*7+[.05])
            frame=dict(base_xyz=[0.]*3,base_quat=[1.,0.,0.,0.],lift_m=.1,
                       max_base_drift_m=0.,max_lift_drift_m=0.,completed_guard_step=True,contacts=[],
                       phase=2,command_gripper=-1.,event=dict(held=True,clearance_m=.02,target_neighbor_contact=False))
            for i,job in enumerate(lane):
                trace=f"row_{i}.json"
                returned=dict(frame,phase=0,event=dict(frame["event"],held=False))
                (root/trace).write_text(json.dumps(dict(preparation=[],steps=[frame]*6,
                                                       between_pick_transition=[returned] if i else [])))
                row=dict(job,trace=trace,from_live_scene=i>0,held_clear=True,steps=6,retired_after_verified_exit=i<2,
                         future_pose_peaks_m_deg={j["actor"]:[.001,.5] for j in lane[i+1:]},
                         initial_fingerprint=dict(arm=result["measured_arrival_home"].copy()))
                if i:
                    row.update(arrival_return=dict(ticks=1,executed=True),
                               transition_future_pose_peaks_m_deg={j["actor"]:[.0015,1.] for j in lane[i:]})
                result["rows"].append(row)
            self.assertEqual(verify_pass(root,lane,result,protocol)["max_later_stock_shift_m"],.0015)
            result["rows"][1]["initial_fingerprint"]["arm"][3]=.1
            with self.assertRaisesRegex(ValueError,"arrival hand pose"):
                verify_pass(root,lane,result,protocol)
            result["rows"][1]["initial_fingerprint"]["arm"][3]=0.
            result["rows"][1]["transition_future_pose_peaks_m_deg"].pop("bottle_2")
            with self.assertRaisesRegex(ValueError,"all the still-unpicked"):
                verify_pass(root,lane,result,protocol)

    def test_quaternion_readback_does_not_invent_motion_from_float32(self):
        pose=np.array([.999996,.00031,-.00234,.00111],dtype=np.float32)
        self.assertEqual(rotation_deg(pose,pose.tolist()),0.)
        self.assertEqual(rotation_deg(-pose,pose.tolist()),0.)
        half=math.radians(.021)*.5
        self.assertAlmostEqual(rotation_deg([1.,0.,0.,0.],[math.cos(half),0.,0.,math.sin(half)]),.021,places=12)

    def test_matched_trajectory_mae_needs_through_prefix_guards(self):
        reference=dict(completed_guard_step=True,command_arm=[.2]*7,measured_arm=[.11]*7)
        candidate=dict(completed_guard_step=True,command_arm=[.1]*7,measured_arm=[.105]*7)
        out=matched_prefix_mae([reference]*60,[candidate]*60)
        self.assertAlmostEqual(out['command_arm_mae_rad'],.1)
        self.assertAlmostEqual(out['measured_arm_mae_rad'],.005)
        self.assertIsNone(matched_prefix_mae([reference]*60,[candidate]*59))
        rejected=dict(candidate,completed_guard_step=False)
        self.assertIsNone(matched_prefix_mae([reference]*60,[candidate]*59+[rejected]))

    def test_corrected_fit_requires_complete_lanes_and_all_layers(self):
        records=[dict(job=dict(level=l,column=c,row=r,actor=f"{l}-{c}-{r}",split="train"))
                 for l in (2,3,4) for c in (1,2) for r in (1,2,3)]
        self.assertEqual(corrected_scene_training_gate(records,[(3,3)]),(True,6,[2,3,4]))
        self.assertEqual(corrected_scene_training_gate(records[:15],[]),(False,5,[2,3,4]))
        with self.assertRaisesRegex(ValueError,"partial"):
            corrected_scene_training_gate(records[:-1],[])
        with self.assertRaisesRegex(ValueError,"validation"):
            corrected_scene_training_gate(records,[(2,1)])

    def test_capture_excludes_entire_validation_column_and_unverified_lanes(self):
        lanes = [[dict(level=2, column=c, sku=str(c), row=r) for r in (1, 2, 3)] for c in (1, 2, 3)]
        evidence = [dict(lane[0], result=status) for lane, status in zip(
            lanes, ("verified_three_picks", "pass_evidence_incomplete", "verified_three_picks"))]
        selected, excluded = select_capture_lanes(dict(lanes=lanes), dict(lanes=evidence),
                                                  [dict(job=lanes[0][1])])
        self.assertEqual(selected, [lanes[2]])
        self.assertEqual(excluded, [(2, 1)])

    def test_three_picks_cannot_hide_a_position_jump_or_lost_grasp(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            lane=[dict(actor=f"item_{row}",row=row) for row in (1,2,3)]
            protocol=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.,
                          maximum_base_rotation_deg=1.)
            record=dict(reset_after_start=False,rows=[])
            frame=dict(base_xyz=[0.,0.,0.],base_quat=[1.,0.,0.,0.],lift_m=.15,
                       max_base_drift_m=0.,max_lift_drift_m=0.,completed_guard_step=True,contacts=[],
                       phase=2,command_gripper=-1.,event=dict(held=True,clearance_m=.023,target_neighbor_contact=False))
            for i,job in enumerate(lane):
                path=root/f"trace_{i}.json"
                path.write_text(json.dumps(dict(preparation=[],steps=[frame]*8)))
                record["rows"].append(dict(job,held_clear=True,from_live_scene=i>0,
                    retired_after_verified_exit=i<2,steps=8,trace=path.name,
                    future_pose_peaks_m_deg={j["actor"]:[.001,.1] for j in lane[i+1:]}))
            self.assertEqual(verify_pass(root,lane,record,protocol)["max_later_stock_shift_m"],.001)
            # Physical exit evidence is useful without silently granting a strict pass.
            pre=record["rows"][:2]
            not_saturated=dict(frame,command_gripper=-.8)
            earlier=root/pre[0]["trace"]
            earlier.write_text(json.dumps(dict(preparation=[],steps=[not_saturated]*8)))
            partial=inspect_held_prefix(root,lane,dict(record,rows=pre),protocol)
            self.assertEqual((partial["physical_held_exits"],partial["strict_held_exits"]),(2,0))
            with self.assertRaisesRegex(ValueError,"open or unheld"):
                verify_pass(root,lane,record,protocol)
            pre[1]["future_pose_peaks_m_deg"][lane[2]["actor"]]=[.003,.1]
            blocked=inspect_held_prefix(root,lane,dict(record,rows=pre),protocol)
            self.assertEqual(blocked["physical_held_exits"],1)
            self.assertIn("fixed-position",blocked["physical_rejection"])
            pre[1]["future_pose_peaks_m_deg"][lane[2]["actor"]]=[.001,.1]
            earlier.write_text(json.dumps(dict(preparation=[],steps=[frame]*8)))
            shifted=dict(frame,base_xyz=[.021,0.,0.])
            path.write_text(json.dumps(dict(preparation=[],steps=[shifted]*8)))
            with self.assertRaisesRegex(ValueError,"fixed-position"):
                verify_pass(root,lane,record,protocol)
            lost=dict(frame,event=dict(frame["event"],held=False))
            path.write_text(json.dumps(dict(preparation=[],steps=[lost]+[frame]*7)))
            with self.assertRaisesRegex(ValueError,"unheld step"):
                verify_pass(root,lane,record,protocol)
