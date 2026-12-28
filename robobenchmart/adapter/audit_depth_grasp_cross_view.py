"""Blind wrist-to-head ablation for the frozen 39-recording development roster."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import sha
from depth_grasp_frontlock import rays
from depth_grasp_frontlock_mask import overlap_metrics
from depth_grasp_cross_view import projection


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, allow_nan=False)


def run(folder, old, out):
    v1 = folder / "mask_v1"
    src_manifest = folder / "training_manifest.json"
    if sha(src_manifest) != "6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6":
        raise ValueError("Unexpected dataset")
    indexed = {i["sha256"]:i for i in read(src_manifest)["examples"]}
    frozen = read(v1 / "blind_manifest.json")
    if (frozen["used_truth"] or frozen["commands_sent"] or len(frozen["records"]) != 39
            or {r["source_sha256"] for r in frozen["records"]} != set(indexed)):
        raise ValueError("Unexpected predictions or coverage")
    out.mkdir()
    todo = []
    for r in frozen["records"]:
        item = indexed[r["source_sha256"]]
        srcs = [root/r["episode"] for root in (old, folder) if (root/r["episode"]).is_file()]
        if (len(srcs) != 1 or item["job"]["split"] != "train" or item["job"]["sku"] != r["sku"]
                or item["job"]["row"] != r["row"] or sha(srcs[0]) != r["source_sha256"]
                or sha(v1/r["predicted"]) != r["prediction_sha256"]):
            raise ValueError("Input identity mismatch")
        path = srcs[0]
        with np.load(path, allow_pickle=False) as raw, np.load(v1/r["predicted"], allow_pickle=False) as base:
            head, wrist = base["head"], base["wrist"]
            candidate = head.copy()
            frames = np.flatnonzero(~head.any(axis=(1,2)) & wrist.any(axis=(1,2)))
            wd, hd = (raw[s+"_depth_raw_mm"] for s in ("wrist","head"))
            wp, hp = (raw[s+"_cam2world_gl"] for s in ("wrist","head"))
            wk, hk = (raw[s+"_intrinsic_cv"] for s in ("wrist","head"))
            if not (len(wd) == len(hd) == len(wp) == len(hp) == len(wk) == len(hk) == len(candidate)):
                raise ValueError("Camera streams not synchronized by frame")
            if not np.allclose(wk, wk[0]):
                raise ValueError("Source intrinsics changed")
            ray = rays(wd.shape[1:], wk[0])
            for n in frames:
                candidate[n] = projection(wd[n], wrist[n], ray, hd[n], hk[n], wp[n], hp[n])
            dest = out/r["predicted"]
            with dest.open("xb") as stream:
                np.savez_compressed(stream, head=candidate, wrist=wrist)
        todo.append((r,path,dict(r, prediction_sha256=sha(dest), parent_sha256=r["prediction_sha256"])))
    seal = out/"blind_manifest.json"
    write(seal, dict(protocol="unique_measured_component_crossview_v2", used_truth=False, commands_sent=0,
                     parent_manifest_sha256=sha(v1/"blind_manifest.json"), source_sha256=sha(Path(__file__)),
                     projection_sha256=sha(Path(__file__).with_name("depth_grasp_cross_view.py")),
                     records=[s for _,_,s in todo]))
    episodes = []
    for r,path,s in todo:
        if sha(out/r["predicted"]) != s["prediction_sha256"]:
            raise ValueError("Changed prediction after sealing")
        with np.load(v1/r["predicted"]) as a, np.load(out/r["predicted"]) as b, np.load(path) as raw:
            x, y, gt = a["head"], b["head"], raw["head_mask"]
            nonempty = x.any(axis=(1,2))
            if not (np.array_equal(x[nonempty],y[nonempty]) and np.array_equal(a["wrist"], b["wrist"])):
                raise ValueError("Nonempty control predictions or source masks changed")
            frames = overlap_metrics(y, gt)
            for i, (f, phase) in enumerate(zip(frames, raw["phase"])):
                f.update(frame=i, phase=int(phase), new=bool(not nonempty[i] and f["predicted"]))
            episodes.append(dict(sku=r["sku"], row=r["row"], frames=frames))
    frames = [f for ep in episodes for f in ep["frames"]]
    added = [f for f in frames if f["new"]]
    v = [f for f in frames if f["visible"]]
    def stats(fs):
        return dict(count=len(fs), zero_overlap=sum(f["intersection"]==0 for f in fs),
                    iou_ge_half=sum(f["iou"] is not None and f["iou"]>=.5 for f in fs),
                    precision_ge_80=sum(f["intersection"]>=.8*f["predicted"] for f in fs))
    result = dict(frames=len(frames), visible=len(v), remaining_empty=sum(not f["predicted"] for f in v),
                  head_mean_iou=float(np.mean([f["iou"] for f in v])), added=stats(added),
                  hallucinated_when_invisible=sum(not f["visible"] and bool(f["predicted"]) for f in frames),
                  phases={k:stats([f for f in added if f["phase"]==k]) for k in range(4)})
    write(out/"scores.json", dict(manifest_sha256=sha(seal), stats=result, episodes=episodes))
    print(result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("folder","old","out"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    run(a.folder,a.old,a.out)
