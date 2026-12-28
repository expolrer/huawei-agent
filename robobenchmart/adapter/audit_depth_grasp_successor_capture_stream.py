"""Check numerical training data exported from a frozen, independently replayed capture."""

import argparse
import json
import re
import sys

import numpy as np

from capture_depth_grasp_next_rows import verify_recorded_successor
from queue_depth_grasp_second_retirement import NEW_CONTEXTS, verify_new_suffixes


PROTOCOL="sealed_successor_alignment_stream_v1"
SHA256=re.compile(r"[0-9a-f]{64}")


def verify_stream(lines,checkpoint,cases=NEW_CONTEXTS):
    records=iter(map(json.loads,lines))
    header=next(records,None)
    if (header is None or header["protocol"]!=PROTOCOL or not SHA256.fullmatch(checkpoint)
            or header["source_checkpoint_sha256"]!=checkpoint
            or tuple(map(tuple,header["candidates"]))!=cases or not header["terminal_source"]):
        raise ValueError("Not the exact sealed predecessor and requested successor roster")
    receipt=header["receipt"]
    view=header["verified_view_sha256"]
    if not SHA256.fullmatch(view) or receipt["training_view_sha256"]!=view:
        raise ValueError("The frozen capture receipt and verified view disagree")
    result=[]
    ids,actors,hashes=set(),set(),set()
    for record in records:
        job=record["job"]
        sha=record["sha256"]
        if (job["id"] in ids or job["actor"] in actors or sha in hashes or not SHA256.fullmatch(sha)
                or set(record["arrays"])!={"state","action","phase"}):
            raise ValueError("Duplicate or invalid training sample in the capture stream")
        arrays={k:np.asarray(v,dtype=d) for k,(d,v) in record["arrays"].items()}
        n=record["frames"]
        if (not 1<=n<=600 or arrays["state"].shape!=(n,8) or arrays["action"].shape!=(n,8)
                or arrays["phase"].shape!=(n,) or any(not np.isfinite(x).all() for x in arrays.values())):
            raise ValueError("Incomplete physical trace data")
        verify_recorded_successor(record["previous"],record["start_arm"],record["history"],arrays,job["row"])
        result.append(dict(job=job,frames=n,sha256=sha))
        ids.add(job["id"])
        actors.add(job["actor"])
        hashes.add(sha)
    verify_new_suffixes(receipt,result,cases)
    return dict(source_checkpoint_sha256=checkpoint,verified_view_sha256=view,
                attempted_columns=receipt["attempted"],verified_columns=receipt["verified"],
                verified_frames=sum(r["frames"] for r in result),rows=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint",required=True)
    args=parser.parse_args()
    print(json.dumps(verify_stream(sys.stdin,args.source_checkpoint),indent=2))
