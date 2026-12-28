"""Check actual Lid/Cola frontend outcomes without mixing feed and diagnostic counts."""

import argparse
from functools import partial
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import diagnose_depth_grasp_station_lock as station
import evaluate_depth_grasp_depth_spacing as depth
import evaluate_depth_grasp_lateral_spacing as base
from probe_depth_grasp_gravity_feed import cycle
from render_depth_grasp_paired_review import encoder


DIRECT = Path("/work/storage/depth/dit103_gravity_feed_Vp5spl")
DOCK = Path("/work/storage/depth/dit103_gravity_feed_leveldock_iRM1HN")
DIRECT_SHA = "94e102f445ae615d66c31d40f4d9127d988243fdecd3d9c3ac10fec037f03535"
LIT_RESULT_SHA = "73d8adae3e30336f28defadd91a6e80207af085ed6a080b3d705cbdd49256b38"
COLA_PASSIVE_SHA = "d1b9c11a35382e48daebd7d34d37dad7b9c8b9708f4c06cfdbae985b7d6a77e3"


def check(out, **ctx):
    frozen = DIRECT / "probe_depth_grasp_gravity_feed.py"
    lit_prior = DIRECT / "lit/policy/result.json"
    cola_prior = DOCK / "cola/passive_10/result.json"
    if any(base.digest(p) != sha for p, sha in (
            (frozen, DIRECT_SHA), (lit_prior, LIT_RESULT_SHA), (cola_prior, COLA_PASSIVE_SHA))):
        raise ValueError("A required experiment archive changed")
    spec = importlib.util.spec_from_file_location("sealed_direct_incline", frozen)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    preview = out / "verified_preview"
    preview.mkdir()
    records, media = {}, {}
    sim = ctx["sim"]
    base.save(out / "protocol.json", dict(checkpoint_sha256=base.MODEL_SHA,
        cola="Single-front controlled diagnostic; not autonomous refill.",
        lit="Exact direct incline 10 deg setup; continue to second pick only after passive refill and new mask.",
        frozen_direct_sha256=DIRECT_SHA, source_lit_result_sha256=LIT_RESULT_SHA,
        source_cola_passive_sha256=COLA_PASSIVE_SHA))
    for key, (short, name) in station.CASES.items():
        lane, = (l for l in ctx["lanes"] if (l[0]["level"], l[0]["column"]) == key)
        src, scene, env_product = station.depth_entry(ctx, lane,
            station.SOURCE / f"level_{key[0]}_column_{key[1]:02}", key)
        before, after = f"{short}_before.mp4", f"{short}_after.mp4"

        def run(folder, fun, filename, mechanical, **opts):
            print(f"CHECK {short} {folder.name}", flush=True)
            cfg = station.copy_scene(src, folder)
            with depth.environment(sim, cfg, env_product) as env, encoder(preview / filename) as io:
                result = fun(ctx, env, lane, scene, 10., mechanical, io, **opts)
            for i, row in enumerate(result["picks"], 1):
                if "trace" in row:
                    base.save(folder / f"pick_{i}_trace.json", row.pop("trace"))
                    row["trace_file"] = f"pick_{i}_trace.json"
            base.save(folder / "result.json", result)
            return result

        if short == "cola":
            mechanical = run(out / short / "mechanical", cycle, before, True)
            if mechanical != base.read(cola_prior):
                raise ValueError("Recorded no-ready CocaCola gravity-feed trial did not reproduce")
            run_result = run(out / short / "single_front", cycle, after, False, policy_limit=1, single_front=True)
            note = "只放首瓶，后两件不参与。不是自动补货成绩。"
            mechanical_note = "水平承托位 10°，三件在架；前挡附近没有达到停稳门槛。"
        else:
            receipt = base.read(DIRECT / "verified_preview/preview_receipt.json")
            source = DIRECT / "verified_preview" / before
            if base.digest(source) != receipt["pairs"]["lit"]["clips"]["before"]["sha256"]:
                raise ValueError("Sealed Lit mechanical footage changed")
            shutil.copyfile(source, preview / before)
            mechanical = base.read(DIRECT / "lit/passive_preview/result.json")
            run_result = run(out / short / "two_front_picks", module.cycle, after, False, policy_limit=2)
            old = base.read(lit_prior)
            if (not run_result["picks"] or run_result["picks"][0] != old["picks"][0]
                    or base.read(out / short / "two_front_picks/pick_1_trace.json") !=
                       base.read(DIRECT / "lit/policy/pick_1_trace.json")):
                raise ValueError("Lit frontend trace differs from the sealed first-pick outcome")
            note = "直斜面 10°；只有真实退架后才腾空前位。后件靠重力滑入，再用当前观测和实例 mask 取件。"
            mechanical_note = "前两件自动滑到前挡并停稳，第三件倾倒。机械阶段由程序移走前件，不计模型成绩。"
        picks = run_result["picks"]
        count = dict(attempted=len(picks), strong_close=sum(r["first_strong_close"] is not None for r in picks),
                     stable_grasp=sum(r["stable_grasp"] for r in picks), held_clear=sum(r["held_clear"] for r in picks),
                     strict=sum(r["strict_closed_withdrawal"] for r in picks))
        records[short] = dict(sku=lane[0]["sku"], mechanical=mechanical, policy=run_result, counts=count, scope=note)
        base.save(out / "results.json", records)
        for f in (before, after):
            subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(preview / f),"-f","null","-"],check=True)
        media[short] = dict(title=name, clips={
            "before": dict(file=before, sha256=base.digest(preview / before), gap_m=[], held_exits=0,
                           caption=mechanical_note),
            "after": dict(file=after, sha256=base.digest(preview / after), gap_m=[], held_exits=count["held_clear"],
                          caption=note + f" 实际发起 {count['attempted']} 次，强闭爪 {count['strong_close']}，"
                          f"稳定持物 {count['stable_grasp']}，完整退架 {count['held_clear']}。")})
        print("CHECKED " + json.dumps(dict(case=short, counts=count, stop=run_result["stop"])), flush=True)
    base.save(preview / "preview_receipt.json", dict(comparison_kind="gravity_feed", pairs=media, video_errors={}))
    base.save(out / "status.json", dict(state="finished", cases=len(records), verified_pairs=len(media)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path)
    parser.add_argument("--bind")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--token")
    args = parser.parse_args()
    if args.bind:
        depth.serve(args.output, args.bind, args.port, args.token, 120)
    else:
        base.evaluate(args.output, args.rebuilt, depth_trial=partial(check, args.output))
