import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from force_restart_agent import ROOT,under_root,validate_plan,cleanup


class RestartWindowTests(unittest.TestCase):
    def plan(self):
        return dict(root=str(ROOT),control_dir=str(ROOT/'control/restart_window'),
            outputs=dict(scratch=str(ROOT/'outputs/scratch_restart'),warm=str(ROOT/'outputs/warm_resume')),
            initial_checkpoints=dict(scratch=dict(path=str(ROOT/'snapshots/scratch_initial/checkpoint.ckpt')),
                warm=dict(path=str(ROOT/'outputs/continuation/warm/latest.ckpt'))),
            start_epoch=1,save_stop_epoch=2,end_epoch=3)

    def test_accepts_contained_plan(self):validate_plan(self.plan())

    def test_rejects_output_outside_force(self):
        p=self.plan();p['outputs']['scratch']='/root/not_allowed'
        with self.assertRaises(ValueError):validate_plan(p)

    def test_rejects_path_escape(self):
        with self.assertRaises(ValueError):under_root('/ssd/force/../../root')

    def test_rejects_invalid_window(self):
        p=self.plan();p['save_stop_epoch']=p['end_epoch']
        with self.assertRaises(ValueError):validate_plan(p)

    def test_cleanup_refuses_unowned_group_member(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
            directory=Path(temp)
            (directory/'owned_training_groups.json').write_text(json.dumps(dict(owner_token='ours',
                runs=[dict(variant='scratch',pgid=99)])))
            with patch('force_restart_agent.owned_members',return_value=([10],[11])),patch('os.killpg') as kill:
                result=cleanup(directory,dict(owner_token='ours'),15)
                kill.assert_not_called();self.assertTrue(result[0]['refused'])

    def test_cleanup_rejects_wrong_token(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
            directory=Path(temp)
            (directory/'owned_training_groups.json').write_text(json.dumps(dict(owner_token='other',runs=[])))
            with self.assertRaises(ValueError):cleanup(directory,dict(owner_token='ours'),15)

    def test_variant_cleanup_does_not_touch_other_model(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
            directory=Path(temp)
            (directory/'owned_training_groups.json').write_text(json.dumps(dict(owner_token='ours',runs=[
                dict(variant='warm',pgid=99)])))
            with patch('force_restart_agent.owned_members') as members,patch('os.killpg') as kill:
                self.assertEqual(cleanup(directory,dict(owner_token='ours'),15,variant='scratch'),[])
                members.assert_not_called();kill.assert_not_called()


if __name__=='__main__':unittest.main()
