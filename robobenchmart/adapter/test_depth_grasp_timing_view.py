import unittest

import numpy as np

from audit_depth_grasp_timing_replacement import compare_labels, timing_observations, unchanged_first_rows
from capture_depth_grasp_timing_view import identical_replay, strict_lane_receipt, synchronized_arrays


class TimingViewTest(unittest.TestCase):
    def test_first_row_comparison_refuses_changed_source_bytes(self):
        first={"job":{"row":1,"sku":"cola"},"sha256":"first"}
        later={"job":{"row":2,"sku":"cola"},"sha256":"later"}
        retimed=dict(later,sha256="changed later")
        self.assertEqual(unchanged_first_rows([first,later],[first,retimed]),[first])
        with self.assertRaisesRegex(ValueError,"first-row reference changed"):
            unchanged_first_rows([first,later],[dict(first,sha256="different"),retimed])

    def test_timing_observation_compares_same_instant_and_separates_labels(self):
        n=48
        base={"state":np.zeros((n,8),np.float32),"slot_in_arm":np.repeat(np.eye(4)[None],n,axis=0),
              "action":np.zeros((n,8),np.float32),"head_mask":np.ones((n,2,2),np.uint8)}
        for side in ("head","wrist"):
            base[f"{side}_depth_fused_mm"]=np.full((n,2,2),1000,np.uint16)
            for kind in ("raw","fused"):
                base[f"{side}_valid_{kind}"]=np.ones((n,2,2),np.uint8)
        base["action"][:,7]=.7
        base["action"][27:,7]=-1.
        adjusted={k:v.copy() for k,v in base.items()}
        adjusted["action"][20:27,7]=-1.
        adjusted["wrist_depth_fused_mm"][27,0,0]+=1
        candidate=dict(hypothetical_close_frame=20,recorded_close_frame=27)
        before,onset,settled=timing_observations(base,adjusted,{"allowed_mutation_zero_based_half_open":[20,27]},candidate)
        self.assertEqual((before["frame"],onset["frame"],settled["frame"]),(14,20,27))
        self.assertTrue(onset["same_raw_observation"])
        self.assertEqual(onset["changed_encoded_elements"],dict(state=0,head=0,wrist=0))
        self.assertTrue(all(x>0 for x in onset["gripper_reference"][0]))
        self.assertEqual(onset["gripper_reference"][1],[-1.]*6)
        self.assertGreater(settled["changed_encoded_elements"]["wrist"],0)

    def test_audit_binds_gripper_changes_and_unchanged_successor_actions(self):
        phase=np.repeat(np.arange(4,dtype=np.uint8),[32,14,12,6])
        action=np.zeros((len(phase),8),dtype=np.float32)
        action[:32,7]=.75
        action[32:,7]=-1.
        original=dict(phase=phase,action=action,stamp_s=np.arange(len(phase))/20.)
        candidate=dict(hypothetical_close_frame=25,recorded_close_frame=32,requires_physical_replay=True,
                       tcp_displacement_m=0.,tcp_turn_deg=0.,target_displacement_m=0.,max_arm_delta_rad=0.)
        measured={k:v.copy() for k,v in original.items()}
        measured["phase"][25:32]=1
        measured["action"][25:32,7]=-1.
        self.assertEqual(compare_labels(original,original,measured,candidate)["changed_gripper_ticks"],7)
        self.assertEqual(compare_labels(original,original,original)["changed_gripper_ticks"],0)
        with self.assertRaisesRegex(ValueError,"outside the sealed retiming"):
            compare_labels(original,original,measured)
        measured["action"][29,1]=.01
        with self.assertRaisesRegex(ValueError,"outside the sealed retiming"):
            compare_labels(original,original,measured,candidate)

    def test_retained_sensor_frames_cannot_change_the_arm_command(self):
        phase=np.repeat(np.arange(4,dtype=np.uint8),[32,14,12,6])
        action=np.zeros((len(phase),8),dtype=np.float32)
        action[:32,7]=.75
        action[32:,7]=-1.
        original=dict(action=action,phase=phase,state=action.copy())
        candidate=dict(actor="second",row=2,hypothetical_close_frame=25,recorded_close_frame=32,
                       requires_physical_replay=True,tcp_displacement_m=0.,tcp_turn_deg=0.,
                       target_displacement_m=0.,max_arm_delta_rad=0.)
        frames=[{k:x[i].copy() for k,x in original.items()} for i in range(len(phase))]
        for r in frames[25:32]:
            r["phase"]=np.uint8(1)
            r["action"][7]=-1.
        job=dict(actor="second",row=2)
        output=synchronized_arrays(job,original,frames,[],candidate)
        self.assertEqual(int(np.argmax(output["phase"]==1)),25)
        self.assertEqual(action[25,7],.75)
        frames[44]["action"][4]=.01
        with self.assertRaisesRegex(ValueError,"changed arm"):
            synchronized_arrays(job,original,frames,[],candidate)

    def test_replay_requires_identical_integer_observations(self):
        a=dict(depth=np.array([1000],np.uint16),state=np.array([.2],np.float32))
        b=dict(depth=a["depth"].copy(),state=a["state"]+.000005)
        self.assertTrue(identical_replay(a,b))
        b["depth"][0]+=1
        self.assertFalse(identical_replay(a,b))

    def test_acceptance_rejects_unmeasured_or_disturbed_later_stock(self):
        jobs=[dict(row=i,actor=f"item{i}") for i in (1,2,3)]
        rows=[dict(j,next_stock_max_m_deg={v["actor"]:[.001,1.] for v in jobs[i+1:]})
              for i,j in enumerate(jobs)]
        measurements=[dict(row=i,minimum_final_clearance_m=.03,max_base_drift_m=.004,max_lift_drift_m=.003)
                      for i in (1,2,3)]
        proof=dict(rows=rows,held_clear_rows=measurements,passed_mutation_frames=7,expected_mutation_frames=7)
        self.assertTrue(strict_lane_receipt(proof,jobs))
        rows[1]["next_stock_max_m_deg"]["item3"][1]=2.01
        self.assertFalse(strict_lane_receipt(proof,jobs))
        rows[1]["next_stock_max_m_deg"].clear()
        self.assertFalse(strict_lane_receipt(proof,jobs))
