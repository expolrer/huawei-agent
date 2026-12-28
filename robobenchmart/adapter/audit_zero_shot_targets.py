"""Score recorded initial boxes against simulator identities, never policy inputs."""
import argparse
import collections
import json
import os
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

from collect_fixed_arm import (RBM_ROOT, HEAD_CAMERA, as_numpy, choose_target,
                              preposition)
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver


def box_metrics(mask, box):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return {"area": 0, "coverage": 0., "bbox_iou": 0., "gt_bbox": None}
    h, w = mask.shape
    x1, y1, x2, y2 = np.asarray(box, dtype=float)
    if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid recorded box")
    ix1, iy1 = np.clip(np.floor([x1, y1]).astype(int), 0, [w, h])
    ix2, iy2 = np.clip(np.ceil([x2, y2]).astype(int), 0, [w, h])
    gt = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]
    inter = max(0, min(x2, gt[2])-max(x1, gt[0])) * max(0, min(y2, gt[3])-max(y1, gt[1]))
    union = (x2-x1)*(y2-y1) + (gt[2]-gt[0])*(gt[3]-gt[1]) - inter
    return {"area": int(mask.sum()), "coverage": float(mask[iy1:iy2, ix1:ix2].sum()/mask.sum()),
            "bbox_iou": float(inter/union), "gt_bbox": gt}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--item", choices=["nivea", "stars", "nestle", "slam"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=50)
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    a.output = a.output.resolve()/a.item
    a.output.mkdir(parents=True, exist_ok=True)
    source = root/"evaluations/zero_shot_fanta50_multigroup"/(a.item+"_50")
    results = [json.loads(s) for s in (source/"results_auto.jsonl").read_text().splitlines()]
    events = collections.defaultdict(list)
    for path in sorted(source.glob("pipeline_*/pipeline_events.jsonl")):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            events[event.get("episode_seed")].append({**event, "source_log": str(path)})
    env_name = {"nivea": "Nivea", "stars": "Stars", "nestle": "Nestle", "slam": "Slam"}[a.item]
    scene = RBM_ROOT/"demo_envs"/("pick_to_basket" if a.item in ["nivea", "stars"] else "test_unseen_items_pick_to_basket")
    os.chdir(RBM_ROOT)
    output_path = a.output/"boxes.jsonl"
    done = {json.loads(l)["seed"] for l in output_path.read_text().splitlines()} if output_path.exists() else set()
    for result in results[:a.limit]:
        seed = result["seed"]
        if seed in done:
            continue
        row = {"seed": seed, "item": a.item, "original_result": result,
               "audit_scope": "recorded_initial_box_only_not_tracking"}
        matches = [e for e in events[seed] if e["event"] == "planner_target"]
        if len(matches) != 1:
            row.update(status="no_unique_recorded_box", box_event_count=len(matches),
                       failures=[e for e in events[seed] if e["event"] == "target_initialization_failed"])
        else:
            env = None
            try:
                event = matches[0]
                env = gym.make("PickToBasketCont"+env_name+"Env", robot_uids="ds_fetch_basket",
                               config_dir_path=str(scene), num_envs=1, control_mode="pd_joint_pos",
                               sim_backend="cpu", render_mode="rgb_array", obs_mode="rgb+segmentation",
                               parallel_in_single_scene=False)
                env.reset(seed=seed, options={"reconfigure": True})
                base = env.unwrapped
                target_name, target = choose_target(base)
                if target_name != result["target_actor"]:
                    raise ValueError("Recreated instance differs from logged target")
                planner = FetchMotionPlanningSapienSolver(env, debug=False, vis=False,
                                                          print_env_info=False, verbose=False)
                if preposition(base, planner, target, result["standoff"], result["torso_extra"]) == -1:
                    raise ValueError("Preparation replay failed")
                sensor = base.get_obs()["sensor_data"][HEAD_CAMERA]
                rgb = as_numpy(sensor["rgb"])[0].astype(np.uint8)
                seg = as_numpy(sensor["segmentation"])[0, :, :, 0]
                target_names = set(base.target_products_df["actor_name"])
                candidates = []
                ids = []
                for name, actor in base.actors["products"].items():
                    identity = int(as_numpy(actor.per_scene_id).reshape(-1)[0])
                    score = box_metrics(seg == identity, event["bbox"])
                    if score["area"]:
                        candidates.append({"actor": name, "id": identity, "correct_sku": name in target_names, **score})
                        ids.append(identity)
                candidates.sort(key=lambda r: r["bbox_iou"], reverse=True)
                selected_id = int(as_numpy(target.per_scene_id).reshape(-1)[0])
                selected = box_metrics(seg == selected_id, event["bbox"])
                best_sku = max((c for c in candidates if c["correct_sku"]), key=lambda c:c["bbox_iou"], default=None)
                cap = cv2.VideoCapture(str(source/f"seed_{seed:06d}_auto.mp4"))
                ok, first = cap.read()
                cap.release()
                video_mae = float(np.abs(cv2.cvtColor(first[:, :256], cv2.COLOR_BGR2RGB).astype(float)-rgb).mean()) if ok else None
                row.update(status="scored", instruction=event["instruction"], bbox=event["bbox"],
                           source_log=event["source_log"], selected_actor=target_name, selected=selected,
                           best_sku=best_sku, best_overall=candidates[0] if candidates else None,
                           candidates=candidates, first_video_rgb_mae=video_mae,
                           setup_match_warning=video_mae is None or video_mae > 8,
                           valid_sku_box=bool(best_sku and best_sku["bbox_iou"]>=0.5),
                           valid_selected_box=bool(selected["bbox_iou"]>=0.5))
                np.savez_compressed(a.output/f"seed_{seed:06d}_initial.npz", rgb=rgb,
                                    segmentation=seg, box=event["bbox"], selected_id=selected_id,
                                    sku_ids=np.array([c["id"] for c in candidates if c["correct_sku"]]))
                canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                for box, color in [(event["bbox"], (0,255,255)), (selected["gt_bbox"], (0,255,0))]:
                    if box is not None:
                        x1,y1,x2,y2 = np.asarray(box,dtype=int)
                        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,1)
                canvas = cv2.resize(canvas, (768,768), interpolation=cv2.INTER_NEAREST)
                cv2.putText(canvas, f'{a.item} seed={seed} IoU={selected["bbox_iou"]:.3f}', (8,25), cv2.FONT_HERSHEY_SIMPLEX, .65,(255,255,255),2)
                cv2.imwrite(str(a.output/f"seed_{seed:06d}.jpg"),canvas)
            except Exception as exc:
                import traceback
                row.update(status="audit_error", error=repr(exc), traceback=traceback.format_exc())
            finally:
                if env is not None:
                    env.close()
        with output_path.open("a") as handle:
            handle.write(json.dumps(row)+"\n")
        print(json.dumps({k:v for k,v in row.items() if k not in ["candidates", "original_result", "traceback"]}), flush=True)
    rows = [json.loads(l) for l in output_path.read_text().splitlines()]
    reliable = [r for r in rows if r["status"] == "scored" and not r["setup_match_warning"]]
    summary = {"item": a.item, "episodes": len(rows), "status_counts": dict(collections.Counter(r["status"] for r in rows)),
               "video_matched": len(reliable), "sku_iou_ge_05": sum(r["valid_sku_box"] for r in reliable),
               "selected_iou_ge_05": sum(r["valid_selected_box"] for r in reliable),
               "mean_selected_iou": float(np.mean([r["selected"]["bbox_iou"] for r in reliable])) if reliable else None}
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
