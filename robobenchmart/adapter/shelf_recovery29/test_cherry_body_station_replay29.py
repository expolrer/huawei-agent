import unittest

from cherry_body_station_replay29 import complete_receipt
from recovery import Rejected


class StationReplayTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [[0.] * 7, [.008] * 7]
        self.receipt = dict(status="recorded_station_geometry_checked", source_receipt_sha256="original",
                            carried_prefix=20, verified_hypotheses=22, pose_hypotheses=22, samples=2,
                            checked_hypotheses=[dict(index=20), dict(index=21)], nodes_rad=self.nodes,
                            arm_commands=0, contact_commands=0)

    def verify(self):
        complete_receipt(self.receipt, "original", self.nodes, 20, 2, 22)

    def test_accepts_complete_unchanged_geometry(self):
        self.verify()

    def test_rejects_skipped_or_duplicated_index(self):
        self.receipt["checked_hypotheses"][0]["index"] = 21
        with self.assertRaises(Rejected):
            self.verify()

    def test_rejects_changed_joint_nodes(self):
        self.receipt["nodes_rad"] = [[0.] * 7, [.006] * 7]
        with self.assertRaises(Rejected):
            self.verify()
