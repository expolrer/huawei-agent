import unittest
import numpy as np
from chunk_trace_metrics import block_metrics,delivered_error


class ChunkTraceTests(unittest.TestCase):
    def test_late_open_distinguished_from_no_open(self):
        a=np.zeros((32,8),np.float32);a[:,7]=-1;a[10:,7]=1
        self.assertTrue(block_metrics(a,4)['opening_only_in_unexecuted_tail'])
        self.assertTrue(block_metrics(a,8)['opening_only_in_unexecuted_tail'])
        self.assertFalse(block_metrics(a,16)['opening_only_in_unexecuted_tail'])
        self.assertFalse(block_metrics(a,32)['opening_only_in_unexecuted_tail'])
        a[:,7]=-1
        self.assertIsNone(block_metrics(a,4)['first_open_offset'])

    def test_prefix_delivery_and_terminal_partial_chunk(self):
        a=np.arange(256,dtype=np.float32).reshape(32,8)
        actual=np.concatenate([a[:4],a[:2]],axis=0);actual[:,7]=np.clip(actual[:,7],-1,1)
        self.assertEqual(delivered_error([a,a],actual,4),0)
        actual[5,0]+=1
        self.assertEqual(delivered_error([a,a],actual,4),1)

    def test_invalid_shape_or_chunk_rejected(self):
        with self.assertRaises(ValueError):block_metrics(np.zeros((4,8)),4)
        with self.assertRaises(ValueError):block_metrics(np.zeros((32,8)),5)
        with self.assertRaises(ValueError):delivered_error([np.zeros((32,8))],np.zeros((5,8)),4)


if __name__=='__main__':unittest.main()
