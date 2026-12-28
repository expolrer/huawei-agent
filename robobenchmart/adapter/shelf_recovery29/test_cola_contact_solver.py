import hashlib
import json
from types import SimpleNamespace
import unittest

from cola_near_contact_audit96 import set_cola_velocity_iterations
from cola_solver_comparison import admit_guarded_grasp, checked_axial_sweeps, checked_open_proof
from recovery import Rejected


class Bottle:
    is_sleeping = True
    linear_velocity = (0., 0., 0.)
    angular_velocity = (0., 0., 0.)

    def __init__(self, position=15, velocity=1, accepts_change=True):
        self.position = position
        self.velocity = velocity
        self.accepts_change = accepts_change

    def get_solver_position_iterations(self):
        return self.position

    def get_solver_velocity_iterations(self):
        return self.velocity

    def set_solver_velocity_iterations(self, count):
        if self.accepts_change:
            self.velocity = count


class ColaContactSolverTest(unittest.TestCase):
    def test_records_one_change_to_all_three_verified_bottles(self):
        bodies = {role: Bottle() for role in ("front", "second", "third")}
        readings = set_cola_velocity_iterations(bodies, 4, ValueError)
        for role, body in bodies.items():
            self.assertEqual((body.position, body.velocity), (15, 4))
            self.assertEqual(readings[role]["velocity_iterations_before"], 1)
            self.assertEqual(readings[role]["velocity_iterations_after"], 4)
            self.assertTrue(readings[role]["dynamics_after"]["sleeping"])

    def test_rejects_existing_override_before_writing_any_body(self):
        bodies = {role: Bottle() for role in ("front", "second", "third")}
        bodies["third"].position = 30
        with self.assertRaisesRegex(ValueError, "unexpected initial"):
            set_cola_velocity_iterations(bodies, 4, ValueError)
        self.assertEqual([body.velocity for body in bodies.values()], [1, 1, 1])

    def test_readback_mismatch_stops_collection(self):
        bodies = {role: Bottle() for role in ("front", "second", "third")}
        bodies["third"].accepts_change = False
        with self.assertRaisesRegex(ValueError, "did not read back"):
            set_cola_velocity_iterations(bodies, 4, ValueError)


class GuardedGraspAdmissionTest(unittest.TestCase):
    def proof(self, **overrides):
        replay = {"commands": 951, "sha256": "frozen"}
        active = dict(status="open_approach_and_pad_geometry_verified", approach_commands=959, closure_commands=0,
                      source_replay=replay, peak_neighbor_m=.0012, preclose_pad_geometry={"ready": True})
        active.update(overrides)
        trial = dict(case="cola", slot=[2, 1, 1], impulse="cola_outer_edge", active_view=active)
        raw = json.dumps(dict(aligned_stations_sha256="station", trials=[trial])).encode()
        return SimpleNamespace(read_bytes=lambda: raw), hashlib.sha256(raw).hexdigest(), replay, "station"

    def test_accepts_a_complete_open_replay(self):
        proof = self.proof()
        self.assertEqual(checked_open_proof(*proof), proof[1])

    def test_rejects_partial_replay_or_excessive_neighbor_movement(self):
        for bad in (dict(approach_commands=662), dict(peak_neighbor_m=.001501), dict(closure_commands=1)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "completed guarded open replay"):
                checked_open_proof(*self.proof(**bad))

    def test_requires_live_solver_readback(self):
        with self.assertRaisesRegex(Rejected, "no live four-iteration"):
            admit_guarded_grasp(SimpleNamespace(), proof="verified")
        guard = SimpleNamespace(verified_cola_velocity_iteration_count=4)
        self.assertEqual(admit_guarded_grasp(guard, proof="verified")["cola_velocity_iterations"], 4)

    def test_axial_receipt_requires_all_three_complete_sweeps(self):
        stages = [dict(lateral_pose_shift_mm=shift, probes=240, sampled=240, initial_contacts=[], failure=None)
                  for shift in (-1, 0, 1)]
        approach = dict(hypotheses=stages, runtime_pose_recheck_required=True,
                        shelf_arm_frames={"status": "shelf_arm_frames_passed"})
        self.assertTrue(checked_axial_sweeps(approach, 120))
        stages[1]["initial_contacts"] = ["finger:target"]
        self.assertFalse(checked_axial_sweeps(approach, 120))
        stages[1]["initial_contacts"] = []
        stages[1]["sampled"] -= 1
        self.assertFalse(checked_axial_sweeps(approach, 120))


if __name__ == "__main__":
    unittest.main()
