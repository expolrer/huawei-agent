"""Resume-safe contact-verified collection with independent scene/seed splits."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from assemble_fanta_100 import stage,verified_episodes


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--item",choices=["nivea","slam"],required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent;rbm=Path.home()/"robot/RoboBenchMart"
    folder=root/"data"/(a.item+"_75");pools=folder/"contact_v1";pools.mkdir(parents=True,exist_ok=True)
    lock=(pools/"worker.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env_id="PickToBasketCont"+a.item.title()+"Env"
    scene="pick_to_basket" if a.item=="nivea" else "test_unseen_items_pick_to_basket"
    official=(rbm/"demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json"
              if a.item=="nivea" else root/"data/ood_8scenes_248seeds.json")
    state_path=pools/"state.json"

    def entries(path):
        return verified_episodes(path) if (path/"attempts.jsonl").exists() else []

    def update(phase,**details):
        counts={s:len({r["seed"] for path in pools.glob(s+"_*") if path.is_dir() for r in entries(path)}) for s in ["train","val"]}
        state={"item":a.item,"expert":"shelf_contact_v1","gpu":a.gpu,"phase":phase,"verified":counts,**details}
        temporary=state_path.with_suffix(".tmp");temporary.write_text(json.dumps(state,indent=2)+"\n");temporary.replace(state_path)
        print(json.dumps(state),flush=True)

    # Reuse the independently replayed proof trajectory without rewriting it.
    pilot=root/"audits/grasp_fix_20261020"/(a.item+"_contact")
    first=pools/"train_135"
    if not (first/"attempts.jsonl").exists():
        record=json.loads((pilot/"result.json").read_text())
        source=Path(record["path"]);report=source.with_suffix(".replay.json")
        if not record.get("success") or not json.loads(report.read_text()).get("verified"):
            raise ValueError("Proof demonstration is not independently replay verified")
        record={**record,"expert_version":"shelf_contact_v1","diagnostic_proof":True}
        stage([{"npz":str(source),"report":str(report),"attempt":record}],first)

    def collect(split,stand,target,index,probe=False):
        destination=pools/f"{split}_{int(round(stand*100))}"
        command=[sys.executable,str(root/"collect_fanta_split.py"),"--split",split,"--target",str(target),
                 "--gpu",str(a.gpu),"--output",str(destination),"--env-id",env_id,
                 "--scene-dir",str(rbm/"demo_envs"/(scene+ ("_train" if split=="train" else "_validation"))),
                 "--official-seeds-json",str(official),"--standoff",str(stand),"--target-rank","0",
                 "--grasp-count","10","--approach-step","0.025","--max-approach-steps","36",
                 "--setup-reachability-search","--allow-early-ee-failure","--allow-setup-lift-failure",
                 "--transfer-waypoint","--shelf-contact-expert"]
        if split=="val":
            start=(120000 if a.item=="nivea" else 240000)+index*1000
            command += ["--seed-start",str(start),"--seed-end",str(start+600)]
        else:
            previous=[str(p) for p in pools.glob("train_*") if p.is_dir() and p!=destination]
            if previous:command += ["--existing-train-dirs",*previous]
        if probe:command += ["--max-candidates","5"]
        update("validation_probe" if probe else "collecting_"+split,stand=stand)
        with (pools/f"{split}_{int(round(stand*100))}.log").open("a") as log:
            log.write(json.dumps(command)+"\n");log.flush()
            return subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=False,
                                  env={**os.environ,"CUDA_VISIBLE_DEVICES":str(a.gpu),"OMP_NUM_THREADS":"1"}).returncode

    collect("val",1.35,1,0,probe=True)
    staged={}
    for split,total in [("train",25),("val",50)]:
        previous=[]
        for index,stand in enumerate([1.35,1.6,1.15]):
            destination=pools/f"{split}_{int(round(stand*100))}"
            needed=total-len({r["seed"] for r in previous})
            if needed<=0:break
            collect(split,stand,needed,index)
            previous += entries(destination)
        unique={}
        for row in previous:unique.setdefault(row["seed"],row)
        if len(unique)<total:
            update("collection_shortfall",split=split,required=total,actual=len(unique))
            raise SystemExit(2)
        selected=sorted(unique.values(),key=lambda r:r["seed"])[:total]
        aggregate=pools/(split+"_selected")
        stage(selected,aggregate)
        staged[split]=aggregate
    update("assembling")
    command=[sys.executable,str(root/"assemble_item_75.py"),"--env-id",env_id,"--train-dir",str(staged["train"]),
             "--validation-dir",str(staged["val"]),"--official-seeds-json",str(official),
             "--train-scene-dir",str(rbm/"demo_envs"/(scene+"_train")),
             "--validation-scene-dir",str(rbm/"demo_envs"/(scene+"_validation")),"--output",str(folder)]
    subprocess.run(command,check=True)
    update("complete")


if __name__=="__main__":main()
