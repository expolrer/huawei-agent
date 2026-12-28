import copy
import json
import unittest

from audit_depth_grasp_successor_capture_stream import PROTOCOL, verify_stream
from queue_depth_grasp_second_retirement import NEW_CONTEXTS


def exported():
    sku,level,column=NEW_CONTEXTS[0]
    header=dict(protocol=PROTOCOL,terminal_source=True,candidates=NEW_CONTEXTS,source_checkpoint_sha256="a"*64,
                verified_view_sha256="c"*64,receipt=dict(attempted=3,verified=1,promoted=False,training_view_sha256="c"*64))
    start=[0.]*7+[.02]
    blank=dict(measured_arm=start[:7],measured_gripper=start[7],command_arm=[.01]*7,command_gripper=-1.,phase=0)
    end=dict(blank,phase=2)
    rows=[]
    for row in (2,3):
        opening=[blank]*15 if row==3 else []
        seq=opening+[end]
        rows.append(dict(job=dict(sku=sku,level=level,column=column,row=row,split="train",id=row,actor=str(row)),
                         sha256=str(row)*64,frames=len(seq),start_arm=start,
                         previous=dict(steps=[end]),history=dict(preparation=opening,steps=[end]),
                         arrays=dict(state=["float32",[start]*len(seq)],action=["float32",[[.01]*7+[-1.]]*len(seq)],
                                     phase=["uint8",[f["phase"] for f in seq]])))
    return [header,*rows]


class CaptureStreamTest(unittest.TestCase):
    def test_complete_independently_accepted_suffix_pair(self):
        report=verify_stream(map(json.dumps,exported()),"a"*64)
        self.assertEqual((report["attempted_columns"],report["verified_columns"],report["verified_frames"]),(3,1,17))

    def test_unsealed_wrong_source_or_partial_row_never_passes(self):
        raw=exported()
        with self.assertRaisesRegex(ValueError,"same|exact sealed"):
            verify_stream(map(json.dumps,raw),"b"*64)
        bad=copy.deepcopy(raw)
        bad[0]["terminal_source"]=False
        with self.assertRaisesRegex(ValueError,"exact sealed"):
            verify_stream(map(json.dumps,bad),"a"*64)
        with self.assertRaisesRegex(ValueError,"coverage"):
            verify_stream(map(json.dumps,raw[:2]),"a"*64)
        bad=copy.deepcopy(raw)
        bad[2]["arrays"]["action"][1][0]=[0.]*8
        with self.assertRaisesRegex(ValueError,"synchronized"):
            verify_stream(map(json.dumps,bad),"a"*64)
