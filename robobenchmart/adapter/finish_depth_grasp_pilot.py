"""Bounded repair of the exact missing cases, followed by verified 50-case training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from assemble_depth_grasp_cohort import assemble,select_recordings
from collect_depth_grasp_pilot import ROOT
from depth_grasp_contract import save_json


def wait_for_parent(run,seconds,after_repair=False):
    """The frozen first pass must release its lock and report a terminal state."""
    import fcntl
    deadline=time.monotonic()+seconds
    gate_name="repair_queue.lock" if after_repair else "queue.lock"
    status=run/"repair_missing_v02/status.json" if after_repair else run/"pipeline_status.json"
    with (run/gate_name).open("rb") as gate:
        while time.monotonic()<deadline:
            try:
                fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(15)
                continue
            result=json.loads(status.read_text())
            expected=("unresolved","training_finished","original_training_finished") if after_repair else (
                      "collection_needs_review","training_finished")
            if result["phase"] not in expected:
                raise RuntimeError(f"Original queue stopped in unexpected phase: {result}")
            return result
    raise TimeoutError("Original queue is still working")


def run_repair(args):
    import fcntl
    root=args.run.resolve(strict=True)
    work=args.work.resolve(strict=True)
    if root not in work.parents:
        raise ValueError("Repair must live in the run directory")
    current=work/"status.json"
    log=work/"repair.log"
    code=Path(__file__).resolve().parent
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(args.gpu),
             OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
    own_gate="verified_rear_queue.lock" if args.after_repair else "repair_queue.lock"
    gate=(root/own_gate).open("a")
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def mark(phase,**extra):
        record=dict(phase=phase,pid=os.getpid(),**extra)
        save_json(current,record)
        print(json.dumps(record),flush=True)

    def gpu_ready():
        busy=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-compute-apps=pid",
                                      "--format=csv,noheader"],text=True).strip()
        if busy:
            raise RuntimeError(f"Requested GPU is occupied: {busy}")

    def execute(script,*argv):
        return subprocess.run([sys.executable,"-u","-B",str(code/script),*map(str,argv)],
                              env=env,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode

    mark("waiting_for_original")
    try:
        original=wait_for_parent(root,args.wait_minutes*60,args.after_repair)
        if original["phase"] in ("training_finished","original_training_finished"):
            mark("original_training_finished",checkpoint=original["checkpoint"])
            return 0
        if original.get("returncode"):
            raise RuntimeError("Original collector ended with an infrastructure error; inspect before repair")
        source=root/"episodes"
        plan_file=source/"plan.json"
        inputs=[source]
        if args.after_repair:
            previous=root/"repair_missing_v02"
            inputs.extend(previous/name for name in ("closer_standoff","connected_insert"))
            attempts=(("verified_rear","collect_depth_grasp_verified_rear.py",[],{34,47}),
                      ("verified_rear_connected","collect_depth_grasp_verified_rear.py",
                       ["--connected-insert"],{34,47}))
        else:
            attempts=(("closer_standoff","collect_depth_grasp_pilot.py",["--deep-standoff"],None),
                      ("connected_insert","collect_depth_grasp_pilot.py",
                       ["--deep-standoff","--connected-insert"],None))
        with log.open("xb") as stream:
            for name,script,flags,eligible in attempts:
                plan,chosen=select_recordings(plan_file,inputs)
                if args.after_repair and any(
                        job["id"] in eligible and (job["sku"]!="ColaZeroCan" or job["row"] not in (1,2))
                        for job in plan):
                    raise RuntimeError("The contact recovery cannot modify a different cohort")
                missing=[job["id"] for job in plan if job["id"] not in chosen and
                         (eligible is None or job["id"] in eligible)]
                if not missing:
                    break
                mark("repairing",strategy=name,accepted=len(chosen),missing=missing)
                gpu_ready()
                out=work/name
                rc=execute(script,"--mode","pilot","--output",out,
                           "--max-minutes",90,"--case-id",*missing,*flags)
                if rc:
                    raise RuntimeError(f"{name} collector exited with code {rc}")
                inputs.append(out)
            plan,chosen=select_recordings(plan_file,inputs)
            missing=[job["id"] for job in plan if job["id"] not in chosen]
            if missing:
                mark("unresolved",accepted=len(chosen),missing=missing)
                return 2
            mark("verifying_cohort",accepted=50)
            data=work/"verified_episodes"
            assemble(plan_file,inputs,data,hardlink=True)
            with (ROOT/"data/after_contact_collection.lock").open("rb") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                gpu_ready()
                model=work/"model"
                mark("training",accepted=50,data=str(data))
                rc=execute("train_depth_grasp_dit.py","--data",data,"--output",model,"--epochs",1)
            if rc or not (model/"latest.pt").is_file():
                mark("training_failed",returncode=rc)
                return rc or 3
            mark("training_finished",accepted=50,checkpoint=str(model/"latest.pt"))
            return 0
    except Exception as error:
        mark("repair_needs_review",error=str(error))
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--wait-minutes",type=int,default=210)
    p.add_argument("--after-repair",action="store_true",
                   help="Wait for the first repair and recheck only the two audited Cola Zero cases")
    sys.exit(run_repair(p.parse_args()))
