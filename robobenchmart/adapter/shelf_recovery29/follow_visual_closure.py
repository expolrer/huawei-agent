"""Run the same camera-only closure prediction on the four locked transfer cases."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback

from audit_multi_pose import audit, sources, CAN_BUNDLE, CAN_CASES
from can_visual_closure import predict
from follow_can_poses import ready


def main():
    here=Path(__file__).resolve().parent
    job=here.parent/"canPoses29.mjScBIzb"
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    with (job.parent/"canPoses29.mjScBIzb.visual.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources(job,CAN_BUNDLE)
        if sys.argv[1:]==["--check"]:
            print("checked",CAN_CASES)
            return
        assert sys.argv[1:]==["--run"]
        end=time.monotonic()+7200
        while not ready(job) or Path("/proc/565831").exists():
            if time.monotonic()>=end:
                raise TimeoutError("survey not complete")
            time.sleep(10)
        rows=list(audit(job))
        assert len(rows)==4 and {r["case"] for r in rows}==set(CAN_CASES)
        with (here/"visual.jsonl").open("x") as out:
            for i in range(5):
                vision=job/f"fixture_{i}"/"vision"
                trials=json.loads((vision/"full_shelf_visual_readback.json").read_bytes())["trials"]
                for row in rows:
                    sku=row["case"]
                    entry=dict(case=sku,index=i,disturbance=row["trials"][i]["contact"])
                    if entry["disturbance"]=="clear":
                        try:
                            t,=[r for r in trials if r["case"]==sku]
                            entry["geometry"]=predict(vision/(sku+"_tip"),
                                job.parents[2]/"shelf_recovery_assets_v01",sku,t["station"],
                                t["shelf_from_world"],t["nominal_box_shelf_m"],t["search_box_shelf_m"])
                            json.dumps(entry,allow_nan=False)
                        except Exception:
                            entry.pop("geometry",None)
                            entry["rejection"]=traceback.format_exc()
                    print(json.dumps(entry,allow_nan=False),file=out,flush=True)
        print("20 geometry records",flush=True)


if __name__=="__main__":
    main()
