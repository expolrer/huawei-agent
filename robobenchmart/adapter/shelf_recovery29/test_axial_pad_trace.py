import unittest

from axial_pad_trace import trace_call
from recovery import Rejected


class TraceTest(unittest.TestCase):
    def test_preserves_success_and_failure(self):
        row={}
        observed=[]
        result={'jaws_m':[.031,.031]}
        conflict=Rejected('outside pad')

        def contact(record):
            for i in range(20):
                record(dict(sample=i,depth_m=.001))
            return result

        def failed(record):
            contact(record)
            record(dict(sample=20,depth_m=.0031))
            raise conflict

        self.assertIs(trace_call(row,0,contact,observed.append),result)
        with self.assertRaises(Rejected) as error:
            trace_call(row,1,failed,observed.append)
        self.assertIs(error.exception,conflict)
        first,last=row['axial_pad_trials']
        self.assertEqual(first['samples']+last['samples'],observed)
        self.assertEqual((last['shift'],last['status'],last['reason']),(1,'rejected','outside pad'))
        self.assertEqual(last['samples'][20]['depth_m'],.0031)
        self.assertNotIn('pads',last)
