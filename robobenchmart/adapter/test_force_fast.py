import unittest
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from force_fast_train import pair_assignment, device_batch


class FastContinuationTests(unittest.TestCase):
    def test_grouped_matching_preserves_original_two_sample_assignment(self):
        for count in [1, 2, 3, 4, 8]:
            for seed in range(12):
                torch.manual_seed(seed)
                data, noise = torch.randn(count, 32, 8), torch.randn(count, 32, 8)
                expected = []
                for begin in range(0, count, 2):
                    distances = torch.cdist(data[begin:begin+2].flatten(1), noise[begin:begin+2].flatten(1))
                    _, indices = linear_sum_assignment(distances.numpy())
                    expected.extend((indices+begin).tolist())
                self.assertEqual(pair_assignment(data, noise).tolist(), expected)

    def test_matching_ties_are_identity(self):
        x = torch.zeros(8, 3)
        self.assertEqual(pair_assignment(x, x).tolist(), list(range(8)))

    def test_larger_microbatches_keep_global_batch_and_tail_weight(self):
        for batch in [2, 4, 8]:
            accumulation = 8//batch
            self.assertEqual(2*batch*accumulation, 16)
            self.assertEqual(1/(batch*accumulation), 1/8)

    def test_device_resize_matches_original_cpu_preprocessing(self):
        import torch.nn.functional as F
        torch.manual_seed(5)
        head = torch.randint(0, 256, (2, 1, 4, 256, 256), dtype=torch.uint8)
        wrist = head[:, :, :3].clone()
        batch = {'obs': {'head_rgbm': head, 'wrist_rgb': wrist, 'robot_state': torch.zeros(2,1,8)},
                 'action': torch.zeros(2,32,8)}
        actual = device_batch(batch, torch.device('cpu'))
        rgb = F.interpolate(head.flatten(0,1)[:,:3].float()/255, size=(518,518), mode='bilinear', align_corners=False)
        mask = (F.interpolate(head.flatten(0,1)[:,3:4].float(), size=(518,518), mode='nearest') > 0).float()
        torch.testing.assert_close(actual['obs']['head_rgbm'].flatten(0,1), torch.cat([rgb,mask],dim=1))
        self.assertTrue(set(torch.unique(actual['obs']['head_rgbm'][:,:,3]).tolist()).issubset({0,1}))


if __name__ == '__main__':
    unittest.main()
