"""Bounded reachability/grasp search, then collect both disjoint scene splits."""
import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--item",choices=["nivea","slam"],required=True)
    p.add_argument("--gpu",type=int,default=1)
    p.add_argument("--search-version",choices=["v3","v4"],default="v3")
    p.add_argument("--standoffs",type=float,nargs="+",default=[0.9,1.05])
    p.add_argument("--max-approach-steps",type=int,default=24)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    rbm=Path.home()/"robot/RoboBenchMart"
    folder=root/"data"/(a.item+"_75")
    if (folder/"split_manifest.json").exists():
        print("Existing complete split; no collection",flush=True)
        return
    env="PickToBasketCont"+a.item.title()+"Env"
    scene_name="pick_to_basket" if a.item=="nivea" else "test_unseen_items_pick_to_basket"
    seeds=(rbm/"demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json"
           if a.item=="nivea" else root/"data/ood_8scenes_248seeds.json")
    official=[r["episode_seed"] for r in json.loads(seeds.read_text())["episodes"]][:-51]
    search=folder/("grasp_search_"+a.search_version)
    search.mkdir(parents=True,exist_ok=True)
    environment={**os.environ,"CUDA_VISIBLE_DEVICES":str(a.gpu),"OMP_NUM_THREADS":"1"}

    def run(command,log,timeout=900):
        with log.open("a") as handle:
            handle.write("\n"+json.dumps(command)+"\n")
            handle.flush()
            try:
                proc=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,
                                      env=environment,start_new_session=True)
                try:
                    return proc.wait(timeout=timeout)==0
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
                    return False
            except Exception as exc:
                handle.write(repr(exc)+"\n")
                return False

    chosen=None
    # Vary actual target instances and vertical grasp contact, not sensor labels.
    ranks=[5,3,1,0] if a.item=="nivea" else [0,1,3]
    profiles=list(itertools.product(ranks,[-0.08,-0.04,0.0],a.standoffs))
    for index,(rank,z,stand) in enumerate(profiles):
        trial=search/f"profile_{index:02d}"
        trial.mkdir(exist_ok=True)
        params=["--target-rank",str(rank),"--grasp-z-offset",str(z),"--standoff",str(stand),
                "--grasp-count","10","--approach-step","0.025","--max-approach-steps",str(a.max_approach_steps),
                "--setup-reachability-search","--allow-early-ee-failure","--allow-setup-lift-failure","--transfer-waypoint"]
        print(json.dumps({"event":"profile_start","item":a.item,"index":index,"parameters":params}),flush=True)
        for seed in official[:2]:
            episode=trial/f"seed_{seed:06d}.npz"
            log=trial/f"seed_{seed:06d}.log"
            command=[sys.executable,str(root/"collect_single_fanta.py"),"--seed",str(seed),
                     "--split","train","--env-id",env,"--scene-dir",str(rbm/"demo_envs"/(scene_name+"_train")),
                     "--official-seeds-json",str(seeds),"--output",str(trial),*params]
            if not episode.exists():
                run(command,log)
            if not episode.exists():
                continue
            verified=run([sys.executable,str(root/"replay_episode.py"),"--episode",str(episode),
                          "--scene-dir",str(rbm/"demo_envs"/(scene_name+"_train")),"--env-id",env],log)
            if verified:
                chosen=params
                break
        if chosen is not None:
            break
    state={"item":a.item,"profile":chosen,"status":"collecting" if chosen else "bounded_search_exhausted"}
    (search/"state.json").write_text(json.dumps(state,indent=2)+"\n")
    if chosen is None:
        raise SystemExit(4)
    for split,count,scene in [("train",25,"train"),("val",50,"validation")]:
        output=folder/(("train_disjoint_" if split=="train" else "val_validation_scene_")+a.search_version)
        command=[sys.executable,str(root/"collect_fanta_split.py"),"--split",split,"--target",str(count),
                 "--gpu",str(a.gpu),"--env-id",env,"--scene-dir",str(rbm/"demo_envs"/(scene_name+"_"+scene)),
                 "--official-seeds-json",str(seeds),"--output",str(output),*chosen]
        if split=="val":
            start=120000 if a.item=="nivea" else 240000
            command += ["--seed-start",str(start),"--seed-end",str(start+600)]
        if not run(command,search/(split+".log"),timeout=172800):
            raise SystemExit(5)
    ok=run([sys.executable,str(root/"assemble_item_75.py"),"--env-id",env,
            "--train-dir",str(folder/("train_disjoint_"+a.search_version)),"--validation-dir",str(folder/("val_validation_scene_"+a.search_version)),
            "--train-scene-dir",str(rbm/"demo_envs"/(scene_name+"_train")),
            "--validation-scene-dir",str(rbm/"demo_envs"/(scene_name+"_validation")),
            "--official-seeds-json",str(seeds),"--output",str(folder)],search/"assemble.log",timeout=7200)
    if not ok:
        raise SystemExit(6)


if __name__=="__main__":
    main()
