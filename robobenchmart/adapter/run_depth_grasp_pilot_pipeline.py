"""Bounded server-side collector; launch training only after the fixed cohort passes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from depth_grasp_contract import save_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    run=a.run.resolve(strict=True)
    source=Path(__file__).resolve().parent
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CUDA_DEVICE_ORDER="PCI_BUS_ID",
             OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
    gate=(run/"queue.lock").open("a")
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def gpu_gate():
        busy=subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-compute-apps=pid",
                                      "--format=csv,noheader"],text=True).strip()
        if busy:
            raise RuntimeError(f"GPU {a.gpu} occupied: {busy}")

    def execute(script,args):
        return subprocess.run([sys.executable,"-u","-B",str(source/script),*map(str,args)],
                              env=env,check=False).returncode

    def status(phase,**extra):
        save_json(run/"pipeline_status.json",dict(phase=phase,pid=os.getpid(),**extra))

    data=run/"episodes"
    result=run/"model"
    provenance={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in source.glob("*.py")}
    status("preflight",source_sha256=provenance)
    try:
        gpu_gate()
        rc=execute("evaluate_depth_grasp_dit.py",["--output",run/"eval_config"])
        if rc:
            status("evaluation_config_failed",returncode=rc)
            return rc
        arrival=run/"arrival_preflight"
        status("checking_arrival",source_sha256=provenance)
        rc=execute("collect_depth_grasp_pilot.py",["--mode","arrival","--output",arrival])
        tested=arrival/"progress.json"
        passed=json.loads(tested.read_text()) if tested.is_file() else []
        if rc or len(passed)!=9 or any(x["status"]!="accepted" for x in passed):
            status("arrival_preflight_failed",returncode=rc,tested=len(passed),
                   accepted=sum(x["status"]=="accepted" for x in passed))
            return rc or 4
        status("collecting",source_sha256=provenance)
        rc=execute("collect_depth_grasp_pilot.py",["--mode","pilot","--output",data,"--max-minutes",210])
        progress=data/"progress.json"
        rows=json.loads(progress.read_text()) if progress.is_file() else []
        accepted=sum(x["status"]=="accepted" for x in rows)
        if rc or len(rows)!=50 or accepted!=50:
            status("collection_needs_review",attempted=len(rows),accepted=accepted,returncode=rc)
            return rc or 2
        from collect_depth_grasp_pilot import ROOT
        with (ROOT/"data/after_contact_collection.lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu_gate()
            status("training",accepted=accepted)
            rc=execute("train_depth_grasp_dit.py",["--data",data,"--output",result,"--epochs",1])
        if rc or not (result/"latest.pt").is_file():
            status("training_failed",accepted=accepted,returncode=rc)
            return rc or 3
        status("training_finished",accepted=accepted,checkpoint=str(result/"latest.pt"))
        return 0
    except Exception as error:
        status("pipeline_error",error=str(error))
        raise

if __name__=="__main__":
    sys.exit(main())
