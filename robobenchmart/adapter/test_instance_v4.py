import unittest
import numpy as np
from instance_grounding_v4 import projected_support,negative_points,segment_instance,tight_box


class FakePredictor:
    def set_image(self,image):self.shape=image.shape[:2]
    def reset_image(self):pass
    def predict(self,box,point_coords,point_labels,multimask_output):
        self.labels=point_labels
        h,w=self.shape
        single=np.zeros((h,w),bool);single[5:15,5:15]=True
        merged=single.copy();merged[5:15,15:25]=True
        return np.stack([merged,single]),np.array([.99,.7]),None


class InstanceTests(unittest.TestCase):
    def test_support_ignores_template_padding(self):
        t=np.zeros((10,10,4),np.uint8);t[3:7,4:6,3]=255
        mask=projected_support(t,[10,10,30,30],(50,50))
        self.assertEqual(tight_box(mask),[18,16,22,24])

    def test_out_of_image_support_is_clipped(self):
        t=np.ones((10,10,4),np.uint8)*255
        self.assertEqual(tight_box(projected_support(t,[-5,-5,5,5],(20,20))),[0,0,5,5])

    def test_negative_anchor_rejects_merged_neighbor(self):
        predictor=FakePredictor();image=np.zeros((30,30,3),np.uint8)
        mask=segment_instance(predictor,image,[5,5,15,15],[[7,7],[12,12]],[[20,10]])
        self.assertEqual(int(mask.sum()),100)
        self.assertEqual(predictor.labels.tolist(),[1,1,0])

    def test_no_ground_truth_runtime_arguments(self):
        import inspect
        params=inspect.signature(segment_instance).parameters
        self.assertFalse({'segmentation','target_id','truth','oracle_mask'} & set(params))


if __name__=='__main__':unittest.main()
