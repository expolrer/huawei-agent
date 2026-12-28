import unittest

import numpy as np

from depth_grasp_recovery_handoff import brake_path, collision_probes, prepend_handoff


class RecoveryHandoffTest(unittest.TestCase):
    def test_brake_preserves_velocity_continuity_and_ends_stationary(self):
        last=np.zeros(7)
        previous=np.linspace(-.045,.045,7)
        limit=np.tile([-2.,2.],(7,1))
        path=brake_path(previous,last,limit)
        speed=np.diff(np.vstack([previous,last,path]),axis=0)*20
        self.assertLessEqual(float(np.abs(speed).max()),.90000001)
        self.assertLessEqual(float(np.abs(np.diff(speed,axis=0)*20).max()),2.50000001)
        np.testing.assert_array_equal(speed[-1],np.zeros(7))

    def test_no_motion_when_braking_room_is_missing(self):
        last=np.full(7,.099)
        limits=np.tile([-.1,.1],(7,1))
        with self.assertRaisesRegex(ValueError,"brake"):
            brake_path(last-.045,last,limits)

    def test_collision_interpolation_contains_the_actual_tracking_offset(self):
        measured=np.full(7,-.061)
        command=np.zeros(7)
        path=np.array([np.full(7,.031),np.full(7,.06)])
        probes=collision_probes(measured,command,path)
        np.testing.assert_array_equal(probes[0],measured)
        self.assertTrue(np.any(np.all(probes==command,axis=1)))
        np.testing.assert_array_equal(probes[-1],path[-1])
        self.assertLessEqual(float(np.abs(np.diff(probes,axis=0)).max()),.005000001)

    def test_replayed_braking_starts_with_current_observation_and_preserves_the_tail(self):
        tail=dict(state=np.full((6,8),.4,dtype=np.float32),
                  action=np.ones((6,8),dtype=np.float32),phase=np.array([0,1,2,3,3,3],dtype=np.uint8),
                  stamp_s=np.arange(6,dtype=np.float64)/20)
        trace=[]
        samples=[]
        for i in range(4):
            action=np.array([.1*(i+1)]*7+[.7],dtype=np.float32)
            trace.append(dict(step=181+i,phase=0,completed_guard_step=True,contacts=[],
                event=dict(held=False,target_neighbor_contact=False),
                command_arm=action[:7].tolist(),command_gripper=float(action[7]),
                measured_arm=action[:7].tolist(),measured_gripper=float(.1*(i+1))))
            samples.append(dict(state=np.full(8,.1*i,dtype=np.float32),action=action,phase=np.uint8(0),
                                stamp_s=np.float64((180+i)/20)))
        info=dict(brake_ticks=1,settle_ticks=3)
        joined=prepend_handoff(tail,samples,trace,info,20)
        np.testing.assert_allclose(joined["stamp_s"],np.arange(10)/20)
        np.testing.assert_array_equal(joined["action"][4:],tail["action"])
        np.testing.assert_array_equal(joined["state"][:4],np.stack([s["state"] for s in samples]))
        samples[2]["state"][7]+=.005
        with self.assertRaisesRegex(ValueError,"arm/gripper observations"):
            prepend_handoff(tail,samples,trace,info,20)
        samples[2]["state"][7]-=.005
        tail["state"][0,7]-=.005
        with self.assertRaisesRegex(ValueError,"arm/gripper state"):
            prepend_handoff(tail,samples,trace,info,20)
        tail["state"][0,7]+=.005
        samples[2]["state"]+=1.
        with self.assertRaisesRegex(ValueError,"consecutive"):
            prepend_handoff(tail,samples,trace,info,20)
        samples[2]["state"]-=1.
        trace[2]["contacts"]=[["robot","target"]]
        with self.assertRaisesRegex(ValueError,"certified"):
            prepend_handoff(tail,samples,trace,info,20)
