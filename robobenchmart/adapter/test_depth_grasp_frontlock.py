import unittest
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from depth_grasp_frontlock import FrontLock, rays, world_slot
from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read_prediction
from score_depth_grasp_frontlock_stock import verify_steps


class FrontLockTest(unittest.TestCase):
    def setUp(self):
        self.pose=np.array([[1,0,0,0],[0,0,-1,-.3],[0,1,0,.07],[0,0,0,1.]])
        self.k=np.array([[175,0,64],[0,175,64],[0,0,1.]])
        self.ray=rays((128,128),self.k)
        self.slot=np.eye(4)

    def render(self,centres):
        directions=self.ray @ self.pose[:3,:3].T
        distances=np.full(self.ray.shape[:2],np.inf)
        for y in centres:
            origin=self.pose[:2,3]-[0,y]
            a=(directions[:,:,:2]**2).sum(axis=2)
            b=directions[:,:,:2]@origin
            disc=b*b-a*(origin@origin-.033**2)
            near=(-b-np.sqrt(np.maximum(disc,0)))/a
            ok=(disc>=0)&(near>0)
            distances[ok]=np.minimum(distances[ok],near[ok])
        return np.rint(1000*np.where(np.isfinite(distances),distances,0)).astype(np.uint16)

    def feed(self,tracker,centres):
        depth=self.render(centres)
        return tracker.update([depth,depth],[self.ray]*2,[self.pose]*2,self.slot)

    def test_zero_gap_locks_visible_front_not_rear(self):
        mode,fit,pix=self.feed(FrontLock(),[.055,.121,.187])
        self.assertEqual(mode,"observed")
        self.assertAlmostEqual(fit[1],.055,delta=.005)
        self.assertGreater(len(pix[0]),8)

    def test_lost_identity_cannot_reinitialise_onto_next_row(self):
        tr=FrontLock()
        self.feed(tr,[.055,.121])
        for _ in range(3):
            mode,_,_=self.feed(tr,[.121])
            self.assertNotEqual(mode,"observed")
        self.assertEqual(self.feed(tr,[.121])[0],"lost")

    def test_cold_start_rear_only_is_indistinguishable_without_handoff(self):
        # Documents a real observability limitation, not a certificate of an empty front row.
        mode,fit,_=self.feed(FrontLock(),[.121,.187])
        self.assertEqual(mode,"observed")
        self.assertAlmostEqual(fit[1],.121,delta=.005)

    def test_slot_uses_lateral_and_height_not_nominal_stock_depth(self):
        graph=[]
        for y in (.05,.15,.25):
            t=np.eye(4); t[:3,3]=[.2,y,.4]
            graph.append(["world","food.drinks.Example:0",{"matrix":t}])
        got=world_slot(np.eye(4),[0,0],plan_xz(graph,"Example"))
        np.testing.assert_allclose(got[:3,3],[.2,0,.4])
        bad=np.eye(4); bad[0,0]=-1
        with self.assertRaises(ValueError):
            world_slot(bad,[0,0],[0,0])

    def test_mismatched_temporal_alignment_is_not_scored(self):
        f=dict(step=1,command_arm=[0.]*7,command_gripper=1.,measured_arm=[.1]*7,measured_gripper=0.,phase=0)
        s=[f,dict(f,step=2)]
        d=dict(action=np.array([[0.]*7+[1.]]*2),state=np.array([[0.]*8,[.1]*7+[0.]]),phase=np.zeros(2))
        verify_steps(d,s)
        d["state"][1,0]=.2
        with self.assertRaises(ValueError):
            verify_steps(d,s)

    def test_frozen_predictions_require_exact_hash_and_episode_identity(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/"ep.npz"
            episode=root/"episode.json.gz"
            episode.write_bytes(gzip.compress(json.dumps(
                [["observed",[0,.05,.03],[[0,2],[7]]]]).encode()))
            job=dict(sku="Bottle",row=1)
            receipt=dict(**job,source=str(source),predictions=episode.name,prediction_sha256=sha(episode))
            mode,centre,views=read_prediction(root,receipt,source,job)[0]
            self.assertEqual((mode,centre,views[0].tolist()),("observed",[0,.05,.03],[0,2]))
            with self.assertRaises(ValueError):
                read_prediction(root,receipt,source,dict(job,row=2))
            with self.assertRaises(ValueError):
                read_prediction(root,receipt,root/"other.npz",job)
            episode.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                read_prediction(root,receipt,source,job)


if __name__=="__main__":
    unittest.main()
