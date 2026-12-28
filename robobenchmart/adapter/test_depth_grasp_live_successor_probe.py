import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from probe_depth_grasp_live_successor import SOURCE_POLICY, plan, protected_history


def trace():
    return [dict(step=i,phase=0 if i<=6 else 2,command_arm=[0.]*7,command_gripper=-1.,
                 completed_guard_step=True,contacts=[],event=dict(held=True,clearance_m=.017,
                     target_neighbor_contact=False)) for i in range(1,13)]


class LiveSuccessorProbeTest(unittest.TestCase):
    def test_held_out_replay_binds_both_completed_picks_and_never_selects_a_train_column(self):
        comparison=Path("source/comparison")
        folder=comparison/"learned"
        rebuilt=Path("reference")
        lane=[dict(row=i,level=2,column=6,sku="MineralWater",actor=f"actor{i}") for i in range(1,4)]
        protocol=dict(protocol=SOURCE_POLICY,rebuilt_provenance_sha256="sealed",lanes=[lane],held_out_columns=[[2,6]],
                      trained_columns=[],gripper_transition_sources_sha256="sealed",
                      aligned_training_view_sha256="sealed",corrective_training_view_sha256="sealed",
                      late_corrective_training_view_sha256="sealed")
        fit=dict(protocol,rebuilt_manifest_sha256="sealed")
        rows=[dict(row=i,actor=f"actor{i}",trace=f"row_{i}.json",steps=12,from_live_scene=i>1,
                   initial_fingerprint=dict(stock={f"actor{k}":[] for k in range(i,4)})) for i in range(1,4)]
        files={comparison/"protocol.json":protocol,comparison.parent/"fit/protocol.json":fit,
               folder/"level_2_column_06.json":dict(rows=rows,reset_after_start=False)}
        files.update({folder/row["trace"]:dict(steps=trace(),preparation=[],between_pick_transition=[]) for row in rows})
        with (patch("probe_depth_grasp_live_successor.audit",return_value=dict(counts=dict(completed=1),
                 terminal=False,checked_weight_sha256="sealed")),
              patch("probe_depth_grasp_live_successor.inspect_held_prefix",return_value=dict(physical_held_exits=2)),
              patch("probe_depth_grasp_live_successor.load",side_effect=files.__getitem__),
              patch("probe_depth_grasp_live_successor.digest",return_value="sealed"),
              patch("pathlib.Path.is_file",return_value=True)):
            result=plan(rebuilt,comparison)
            self.assertFalse(result["terminal_source"])
            case,=result["cases"]
            self.assertEqual([x["path"] for x in case["contexts"]],["row_1.json","row_2.json"])
            self.assertEqual(case["target_actor"],"actor3")
            self.assertFalse(case["trainable"])
            self.assertEqual(result["training_records_written"],0)
            protocol["trained_columns"]=[[2,6]]
            with self.assertRaisesRegex(ValueError,"may not use a training column"):
                plan(rebuilt,comparison)

    def test_prefix_rejects_added_preparation_or_guard_failures(self):
        good=dict(steps=trace(),preparation=[],between_pick_transition=[])
        row=dict(trace="prefix.json",steps=12)
        bad=copy.deepcopy(good)
        bad["steps"][10]["completed_guard_step"]=False
        for fake in (dict(good,preparation=[{}]),bad):
            with patch("probe_depth_grasp_live_successor.load",return_value=fake):
                with self.assertRaises(ValueError):
                    protected_history(Path("folder"),row)
