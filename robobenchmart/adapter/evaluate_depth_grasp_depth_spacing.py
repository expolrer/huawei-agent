"""Evaluate only the depth gap on the sealed lateral-spacing DiT103 scenes."""

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic

import evaluate_depth_grasp_lateral_spacing as lateral
from render_depth_grasp_paired_review import encoder, HEIGHT, HZ, WIDTH


P = Path("/work/storage/depth")
BEFORE = P / "dit103_lateral_gap_fix1_bHE3Lt"
RECHECK = P / "dit103_lateral_gap_monotonic_P6nKeO"
BASE_ARM = "one_width_gap"
ARCHIVES = (
    (BEFORE, "4d8b5c070b963c396ee97b791294d59de8afedf505ac96d8025c47f47012bb37", 36),
    (RECHECK, "e93bef25c4db5815255ebe0f819db272dc6b55b8485c4b1db912b115aea9e2ba", 6),
)
CLIPS = {(3, 2): ("lit", "Lit 能量饮料 · 第 3 层第 2 列"),
         (4, 8): ("plum", "梅酒瓶 · 第 4 层第 8 列")}
LAYOUT = "layout_data_pick_to_basket_1_c018431d_5.json"


def depth_plan(boxes):
    """Use the larger physical depth of each adjacent pair, not center pitch."""
    if len(boxes) != 3 or any(hi <= lo for lo, hi in boxes):
        raise ValueError("Expected three nonempty depth envelopes")
    widths = [hi - lo for lo, hi in boxes]
    gaps = [max(widths[i], widths[i + 1], boxes[i + 1][0] - boxes[i][1]) for i in range(2)]
    lo = [boxes[0][0]]
    for width, gap in zip(widths, gaps):
        lo.append(lo[-1] + width + gap)
    return [v - old[0] for v, old in zip(lo, boxes)], gaps


def archives():
    filtered = {}
    for archive, expected_hash, count in ARCHIVES:
        p = archive / "results.json"
        protocol, status = (lateral.read(archive / name) for name in ("protocol.json", "status.json"))
        if (lateral.digest(p) != expected_hash or status["state"] != "finished"
                or status[BASE_ARM]["completed"] != count or protocol["original_checkpoint_sha256"] != lateral.MODEL_SHA):
            raise ValueError("Lateral baseline identity changed")
        rows = lateral.read(p)
        keys = [(r["level"], r["column"], r["sku"]) for r in rows]
        if len(set(keys)) != count or keys != [tuple(x) for x in protocol["planned"]]:
            raise ValueError("Lateral result is missing cases")
        for row in rows:
            key = row["level"], row["column"]
            if archive == RECHECK and (key not in filtered or filtered[key][1]["sku"] != row["sku"]):
                raise ValueError("Invalid no-shrink override")
            name = f"level_{key[0]}_column_{key[1]:02}"
            filtered[key] = (archive / name / BASE_ARM, row)
    return filtered


@contextmanager
def environment(sim, cfg, env_product):
    from dsynth.envs.pick_to_basket import PickToBasketContFantaEnv
    original = PickToBasketContFantaEnv.TARGET_PRODUCT_NAME
    PickToBasketContFantaEnv.TARGET_PRODUCT_NAME = env_product
    env = None
    try:
        env = sim.get_env(cfg)
        if env.unwrapped.markers_enabled:
            raise ValueError("The unused placement selector cannot change the images")
        yield env
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            PickToBasketContFantaEnv.TARGET_PRODUCT_NAME = original


def summarize(cases):
    fields = ("first_started", "first_strong_close", "first_stable_grasp",
              "first_held_clear", "strict_first_exit", "strict_three")
    ans = {}
    for arm in ("before", "after"):
        rows = [c[arm] for c in cases if arm in c]
        ans[arm] = {"completed": len(rows), **{f: sum(r[f] for r in rows) for f in fields},
                    "stop_reasons": Counter(r["stop"] for r in rows)}
    ans["after_only_first_exit"] = [c["sku"] for c in cases if c.get("after", {}).get("first_held_clear")
                                    and not c["before"]["first_held_clear"]]
    ans["before_only_first_exit"] = [c["sku"] for c in cases if c["before"]["first_held_clear"]
                                     and "after" in c and not c["after"]["first_held_clear"]]
    return ans


def normalize(d):
    return dict(d, first_held_clear=d["physical_held_exits"] > 0, strict_first_exit=d["strict_held_exits"] > 0)


def canonical_contacts(record):
    """SAPIEN contact enumeration is unordered; preserve all values and identities."""
    record = copy.deepcopy(record)
    stock = record.get("stock_contacts")
    if stock is not None:
        for substep in stock["last_substeps"]:
            substep["contacts"].sort(key=lambda c: (tuple(c["pair"]), c["robot"], c["impulse_ns"]))
    return record


def verify_rendered(out, preview):
    """Recover complete renders when contact iteration order was the only mismatch."""
    prior = archives()
    plan = lateral.read(out / "protocol.json")
    final = lateral.read(out / "status.json")
    results = lateral.read(out / "results.json")
    if (final["state"] != "finished" or final["after"]["completed"] != 36 or len(results) != 36
            or plan["checkpoint_sha256"] != lateral.MODEL_SHA):
        raise ValueError("The source evaluation must be complete")
    media = {}
    preview.mkdir(exist_ok=False)
    for (level, column), (short, title) in CLIPS.items():
        case = next(r for r in results if (r["level"], r["column"]) == (level, column))
        pair = dict(title=title, clips={})
        for label in ("before", "after"):
            stored = prior[level, column][0] if label == "before" else out / f"level_{level}_column_{column:02}"
            produced = out / "video_replay" / short / label
            expected, actual = (lateral.read(f / "lane.json") for f in (stored, produced))
            if expected != actual:
                raise ValueError(f"Lane evidence changed: {short}/{label}")
            frame_count = 0
            for row in expected["rows"]:
                x, y = (lateral.read(f / row["trace"]) for f in (stored, produced))
                if canonical_contacts(x) != canonical_contacts(y):
                    raise ValueError(f"Replay trace differs beyond contact order: {short}/{label}/row{row['row']}")
                frame_count += len(x["steps"]) + 2 * HZ
            name = f"{short}_{label}.mp4"
            src = out / name
            if not src.is_file():
                src = out / f"{short}_{label}.encoding.mp4"
            cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=codec_name,avg_frame_rate,width,height,nb_frames", "-of", "json", str(src)]
            track, = json.loads(subprocess.check_output(cmd))["streams"]
            if (track["codec_name"], track["avg_frame_rate"], track["width"], track["height"], int(track["nb_frames"])) != (
                    "h264", f"{HZ}/1", WIDTH, HEIGHT, frame_count):
                raise ValueError(f"Render is incomplete: {src}")
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(src), "-f", "null", "-"],
                           check=True)
            shutil.copyfile(src, preview / name)
            pair["clips"][label] = dict(file=name, sha256=lateral.digest(preview / name),
                gap_m=case[label]["depth_gaps_m"], held_exits=case[label]["physical_held_exits"],
                stop=case[label]["stop"], frames=frame_count, lane_sha256=lateral.digest(stored / "lane.json"))
        media[short] = pair
    lateral.save(preview / "preview_receipt.json", dict(pairs=media, video_errors={},
        full_evaluation_source=str(out), exact_actions_outcomes_and_contact_values=True,
        only_contact_enumeration_order_normalized=True))


def print_frame(sim, capture, stream, title, line, stop=False):
    import cv2
    import numpy as np

    image = np.full((HEIGHT, WIDTH, 3), (30, 26, 22), np.uint8)
    for i, (name, camera) in enumerate(zip(("HEAD", "WRIST"), (sim.collect.HEAD_CAMERA, sim.collect.WRIST_CAMERA))):
        rgb = sim.collect.as_numpy(capture.obs["sensor_data"][camera]["rgb"])[0, ..., :3]
        if rgb.dtype.kind == "f":
            rgb = np.uint8(np.clip(rgb, 0, 1) * 255)
        pane = cv2.resize(rgb, (368, 368), interpolation=cv2.INTER_LINEAR)
        x = 12 + i * 376
        image[48:416, x:x + 368] = cv2.cvtColor(pane, cv2.COLOR_RGB2BGR)
        cv2.putText(image, name, (x + 10, 73), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(image, line, (12, 444), cv2.FONT_HERSHEY_SIMPLEX, .52,
                (118, 186, 252) if stop else (212, 233, 232), 1, cv2.LINE_AA)
    stream.write(image.tobytes())


def replay_clip(sim, seq, env, lane, ref, scene, tucked, trace, stored, audit, path, title, depth):
    expected = lateral.read(stored / "lane.json")
    render_rows = expected["rows"]
    if not render_rows:
        raise ValueError("A paired recording needs at least the first pick entry")
    depth_label = "/".join(f"{v * 1000:.0f}" for v in depth) + " mm"
    with encoder(path) as stream:
        def pick(e, actors, origin):
            obs, actor, shelf, slot, body, _, job = actors
            row = render_rows[job["row"] - 1]
            fact = lateral.read(stored / row["trace"])
            if row["actor"] != job["actor"] or fact["preparation"] or fact["between_pick_transition"]:
                raise ValueError("Cannot render a different or externally assisted pick")
            ticks = fact["steps"]
            with sim.Capture(e, obs, actor, shelf, slot, retain_frames=False, body_target=body) as cap:
                cap.origin = origin.copy()
                cap.register_rear(job)
                for _ in range(HZ):
                    print_frame(sim, cap, stream, title, f"Row {job['row']} | initial depth gaps {depth_label}")
                for i, original in enumerate(ticks, 1):
                    cap.phase = original["phase"]
                    error = None
                    try:
                        cap.tick(original["command_arm"], original["command_gripper"])
                    except sim.Rejected as exc:
                        error = str(exc)
                    if trace[-1] != original or error != (row["error"] if i == len(ticks) else None):
                        raise ValueError(f"Recorded guarded command diverged in row {job['row']} step {i}")
                    print_frame(sim, cap, stream, title,
                        f"Row {job['row']} | step {i:03d} | gripper {original['command_gripper']:+.2f}")
                tag = ("HELD CLEAR" if row["held_clear"] else "STOP - STOCK GUARD" if
                       (row.get("error") or "").startswith("Future row disturbed") else
                       "STOP - GUARD / REJECTED" if row.get("error") else "TIMEOUT - NOT HELD CLEAR")
                for _ in range(HZ):
                    print_frame(sim, cap, stream, title, f"Row {job['row']} | {tag}", not row["held_clear"])
            return {k: v for k, v in row.items() if k not in (
                "trace", "initial_fingerprint", "grasp_selection", "future_pose_peaks_m_deg",
                "lane_base_rotation_peak_deg", "retired_after_verified_exit")}

        actual = seq.run_lane(env, lane, ref, scene, None, tucked, audit / "lane.json", trace,
                              None, False, 0., True, True, trace_stock_contacts=True, live_pick=pick, audit_starts=True)
        if len(actual["rows"]) != len(render_rows) or actual.get("error") != expected.get("error"):
            raise ValueError("Recorded row count/outcome did not reproduce")
        fields = ("initial_fingerprint", "future_pose_peaks_m_deg", "lane_base_rotation_peak_deg",
                  "error", "held_clear", "retired_after_verified_exit")
        for old, new in zip(render_rows, actual["rows"]):
            if (any(old.get(k) != new.get(k) for k in fields)
                    or canonical_contacts(lateral.read(audit / new["trace"])) !=
                       canonical_contacts(lateral.read(stored / old["trace"]))):
                raise ValueError("Replay evidence differs from the sealed trace")


def run_trial(out, video_only=False, **ctx):
    import numpy as np
    from verify_depth_grasp_lane_evidence import inspect_held_prefix, verify_pass

    sim, seq, lanes, exact, rack = (ctx[k] for k in ("sim", "seq", "lanes", "exact", "rack"))
    ref, tucked, trace = (ctx[k] for k in ("ref", "tucked", "trace"))
    source, scene = ctx["source"], ctx["scene"]
    seed = ctx["proof"]["seed"]
    baseline = archives()
    by_id = {j["actor"]: j for lane in lanes for j in lane}
    if len(baseline) != len(lanes) or set(baseline) != {(l[0]["level"], l[0]["column"]) for l in lanes}:
        raise ValueError("Depth comparison must cover the original 36 columns")
    original_graph = {name: props for _, name, props in lateral.read(source / lateral.GRAPH)["graph"]}
    entries = []
    margin = float("inf")
    for lane in lanes:
        first = lane[0]
        l, c = first["level"], first["column"]
        before, report = baseline[l, c]
        cfg = before / "scene"
        before_graph = lateral.read(cfg / lateral.GRAPH)
        original_check = lateral.read(before / "layout_check.json")
        if any(lateral.digest(cfg / f) != lateral.digest(source / f) for f in ("input_config.yaml", LAYOUT)):
            raise ValueError("Visual or fixture configuration changed in lateral archive")
        keys = set()
        keep = lateral.window(c)
        for parent, name, data in before_graph["graph"]:
            actor = "[ENV#0]_" + name
            old = np.asarray(original_graph[name]["matrix"])
            now = np.asarray(data["matrix"]).copy()
            now[0, 3] = old[0, 3]
            if parent != "world" or not np.array_equal(now, old) or actor in keys:
                raise ValueError("Lateral archive modified something other than x")
            keys.add(actor)
        if keys != {j["actor"] for j in by_id.values() if j["column"] in keep}:
            raise ValueError("Expected the same 27 products as lateral trial")
        shifts, planned_depths = {}, {}
        for level in (2, 3, 4):
            for col in keep:
                js = sorted((by_id[a] for a in keys if by_id[a]["level"] == level and by_id[a]["column"] == col),
                            key=lambda x: x["row"])
                box = [(float(exact[j["actor"]][0][1]), float(exact[j["actor"]][1][1])) for j in js]
                dy, gaps = depth_plan(box)
                margin = min(margin, float(rack[1][1]) - box[2][1] - dy[2])
                shifts.update({j["actor"]: y for j, y in zip(js, dy)})
                planned_depths[level, col] = dict(before=[box[i+1][0] - box[i][1] for i in range(2)], after=gaps)
        if margin < .003:
            raise ValueError("The proposed third row exceeds the original shelf support")
        after_graph = copy.deepcopy(before_graph)
        for _, name, data in after_graph["graph"]:
            data["matrix"][1][3] += shifts["[ENV#0]_" + name]
        after_graph["scene_cache"] = {}
        env_product = original_check.get("environment_target_product_label", "Fanta Sabor Naranja 2L")
        if env_product not in {ctx["asset_name"](a) for a in keys}:
            raise ValueError("Unused placement selector in lateral baseline is not present")
        entries.append(dict(level=l, column=c, sku=first["sku"], lane=lane, split=report["split"],
            before=before, before_row=normalize(report[BASE_ARM]), before_graph=before_graph, after_graph=after_graph,
            shifts=shifts, keys=keys, depth=planned_depths, env_product=env_product,
            gap=original_check["measured_initial_gaps_m"]))

    def selected(entry, graph, shifts):
        items = []
        for _, name, d in graph["graph"]:
            actor = "[ENV#0]_" + name
            job = copy.deepcopy(by_id[actor])
            dx = d["matrix"][0][3] - original_graph[name]["matrix"][0][3]
            for field in ("collision_min_m", "collision_max_m"):
                job[field][0] += dx
                job[field][1] += shifts.get(actor, 0.)
            items.append(job)
        return dict(scene, placement_records=items)

    def setup_folder(folder, entry, after=True):
        cfg = folder / "scene"
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copytree(entry["before"] / "scene", cfg, ignore=shutil.ignore_patterns("scene_items.csv"))
        graph = entry["after_graph" if after else "before_graph"]
        if after:
            lateral.save(cfg / lateral.GRAPH, graph)
        return cfg, graph

    def physical_check(env, entry, graph):
        env.reset(seed=1, options={"reconfigure": True})
        actual_rack, obs = ctx["scene_bounds"](env)
        if obs.keys() != entry["keys"] or not np.allclose(actual_rack, rack, atol=.0002, rtol=0):
            raise ValueError("Rack or roster differs from the lateral run")
        for _, name, data in graph["graph"]:
            a = "[ENV#0]_" + name
            delta = np.asarray(data["matrix"])[:3, 3] - np.asarray(original_graph[name]["matrix"])[:3, 3]
            if not np.allclose(obs[a], np.asarray(exact[a]) + delta, atol=.0002, rtol=0):
                raise ValueError(f"Unexpected physical shape or translation: {a}")
        measured = {}
        for (l, c), depth in entry["depth"].items():
            items = sorted((by_id[a] for a in obs if by_id[a]["level"] == l and by_id[a]["column"] == c),
                           key=lambda a:a["row"])
            pos = [obs[j["actor"]] for j in items]
            gaps = [float(b[0][1] - a[1][1]) for a, b in zip(pos, pos[1:])]
            if not np.allclose(gaps, depth["after"], atol=.0002, rtol=0):
                raise ValueError(f"Incorrect measured depth clearance: L{l} C{c}")
            measured[f"{l}:{c}"] = gaps
        return measured

    def run_one(entry, folder):
        lane = entry["lane"]
        cfg, graph = setup_folder(folder, entry)
        with environment(sim, cfg, entry["env_product"]) as env:
            gaps = physical_check(env, entry, graph)
            name = f"{entry['level']}:{entry['column']}"
            lateral.save(folder / "layout_check.json", dict(
                all_measured_depth_gaps_m=gaps, lateral_gaps_preserved_m=entry["gap"],
                same_front_poses=True, after_scene_graph_sha256=lateral.digest(cfg / lateral.GRAPH),
                before_scene_graph_sha256=lateral.digest(entry["before"] / "scene" / lateral.GRAPH)))
            sim.mplib.set_global_seed(seed)
            def pick(e, actors, origin):
                ctx["policy"].reset()
                from evaluate_depth_grasp_dit import rollout_prepared
                return rollout_prepared(sim, e, ctx["policy"], actors, ctx["controls"], guard_origin=origin)

            result = seq.run_lane(env, lane, ref, selected(entry, graph, entry["shifts"]), None, tucked,
                folder / "lane.json", trace, None, False, 0., True, True,
                trace_stock_contacts=True, live_pick=pick, audit_starts=True)
        details = inspect_held_prefix(folder, lane, result, ctx["limits"])
        strict = False
        if result["completed_without_prior_row_disturbance"]:
            try:
                result["independent_verification"] = verify_pass(folder, lane, result, ctx["limits"])
                strict = True
            except ValueError as exc:
                result["independent_rejection"] = str(exc)
        lateral.save(folder / "lane.json", result)
        first = next(iter(result["rows"]), {})
        last = next(reversed(result["rows"]), {})
        frames = lateral.read(folder / first["trace"])["steps"] if first.get("trace") else []
        err = last.get("error") or result.get("error") or ""
        stop = ("future_stock_guard" if err.startswith("Future row disturbed") else
                "forbidden_contact" if "unexpected physical contact" in err else
                "station_guard" if "Base rotation" in err or "base or lift drifted" in err else
                "start_rejected" if not frames else "other_guard" if err else
                "strict_complete" if strict else "end_without_strict_pass")
        return normalize(dict(first_started=bool(frames),
            first_strong_close=any(x["command_gripper"] < -.5 for x in frames),
            first_stable_grasp=bool(first.get("reached_grasp")), strict_three=strict,
            first_steps=len(frames), rows_started=len(result["rows"]), stop=stop, error=err,
            depth_gaps_m=gaps[name], **details))

    if not video_only:
        lateral.save(out / "protocol.json", dict(
            protocol="dit103_preserve_lateral_widen_depth_v1", checkpoint_sha256=lateral.MODEL_SHA,
            original_comparison_sha256=lateral.digest(lateral.BASE / "comparison/protocol.json"),
            planned=[[e["level"], e["column"], e["sku"]] for e in entries],
            before_archives={str(p): sha for p, sha, _ in ARCHIVES}, controls=ctx["controls"], limits=ctx["limits"],
            minimum_rear_rack_margin_m=margin, rack_depth_m=float(rack[1][1] - rack[0][1]),
            row_gap_rule="at least the larger adjacent object's measured collision depth",
            no_changes_to_x_first_row_pose_or_shelf=True, placement_tested=False,
            preset_video_cases=list(CLIPS)))
        cases = []
        for e in entries:
            key = e["level"], e["column"]
            name = f"level_{key[0]}_column_{key[1]:02}"
            lateral.save(out / "status.json", dict(state="running", active=name, **summarize(cases)))
            current = run_one(e, out / name)
            depth = e["depth"][key]
            cases.append(dict(level=key[0], column=key[1], sku=e["sku"], split=e["split"],
                before=dict(e["before_row"], depth_gaps_m=depth["before"]), after=current,
                baseline_source=str(e["before"])))
            lateral.save(out / "results.json", cases)
            print(json.dumps(dict(case=name, sku=e["sku"], **current)), flush=True)
        lateral.save(out / "status.json", dict(state="evaluation_finished", **summarize(cases)))
    else:
        cases = lateral.read(out / "results.json")
        if len(cases) != 36 or lateral.read(out / "protocol.json")["checkpoint_sha256"] != lateral.MODEL_SHA:
            raise ValueError("Video-only recovery needs the original complete 36 results")

    clips = {}
    video_errors = {}
    for e in entries:
        key = e["level"], e["column"]
        if key not in CLIPS:
            continue
        short, title = CLIPS[key]
        name = f"level_{key[0]}_column_{key[1]:02}"
        reference = next(c for c in cases if (c["level"], c["column"]) == key)
        pair = dict(title=title, clips={})
        for label in ("before", "after"):
            audit = out / "video_replay" / short / label
            stored = e["before"] if label == "before" else out / name
            path = out / f"{short}_{label}.mp4"
            try:
                cfg, graph = setup_folder(audit, e, label == "after")
                with environment(sim, cfg, e["env_product"]) as env:
                    sim.mplib.set_global_seed(seed)
                    replay_clip(sim, seq, env, e["lane"], ref,
                         selected(e, graph, e["shifts"] if label == "after" else {}),
                         tucked, trace, stored, audit, path,
                         f"{e['sku']} | " + ("After" if label == "after" else "Before"),
                         reference[label]["depth_gaps_m"])
                pair["clips"][label] = dict(file=path.name, sha256=lateral.digest(path),
                     gap_m=reference[label]["depth_gaps_m"], held_exits=reference[label]["physical_held_exits"],
                     stop=reference[label]["stop"])
                print(f"VIDEO VERIFIED {short} {label}", flush=True)
            except (ValueError, RuntimeError, OSError) as exc:
                video_errors[f"{short}_{label}"] = str(exc)
                print(f"VIDEO ERROR {short} {label}: {exc}", flush=True)
        if len(pair["clips"]) == 2:
            clips[short] = pair
    lateral.save(out / "preview_receipt.json", dict(pairs=clips, video_errors=video_errors))
    lateral.save(out / "status.json", dict(state="finished", video_pairs=len(clips),
                                         video_errors=video_errors, **summarize(cases)))


def serve(out, bind, port, token, minutes):
    from training_gallery_server import byte_range

    if not re.fullmatch("[a-f0-9]{32}", token):
        raise ValueError("Expected the unlisted preview token")
    receipt = lateral.read(out / "preview_receipt.json")
    if not receipt["pairs"]:
        raise ValueError("No verified paired videos")
    media = {}
    sections = []
    station = receipt.get("comparison_kind") == "station_lock"
    feed = receipt.get("comparison_kind") == "gravity_feed"
    cola_guided = receipt.get("comparison_kind") == "cola_guided_feed"
    headings = ("调整前", "调整后") if cola_guided else (("仅机械补货：不运行 DiT", "首排取件：固定站位 DiT") if feed else (
        ("调整前：原底盘控制", "调整后：底盘和升降柱固定") if station else (
        "调整前：只拉宽横向", "调整后：纵深也留一件")))
    for pair in receipt["pairs"].values():
        cards = []
        for label, title in zip(("before", "after"), headings):
            clip = pair["clips"][label]
            file = clip["file"]
            dest = out / file
            if not re.fullmatch(r"(cola|cola_feed|lit|plum)_(before|after)\.mp4", file) or lateral.digest(dest) != clip["sha256"]:
                raise ValueError("Video signature or whitelist failed")
            media[file] = dest
            gap = " / ".join(f"{max(0, g) * 100:.1f}" for g in clip["gap_m"])
            note = escape(clip["caption"]) if feed or cola_guided else f'前后净空：{gap} cm · 持物退架 {clip["held_exits"]} 排'
            cards.append(f'<div><h3>{title}</h3><video controls playsinline preload="metadata" src="{file}"></video>'
                         f'<p>{note}</p></div>')
        sections.append(f'<section><h2>{escape(pair["title"])}</h2><div class="pair">{"".join(cards)}</div></section>')
    heading = "可乐 · 首排导向与夹爪净空对照" if cola_guided else ("DiT 103 · 斜面前挡首排取件" if feed else (
        "DiT 103 · 固定底盘与升降柱前后对照" if station else "DiT 103 · 同一货列纵深前后对照"))
    intro = ("10° 斜面，底盘和升降柱固定。机械补货与纯 DiT 结果分别记录。" if cola_guided else
             ("左侧只验证后件能否自行滑到前挡；移除前件用于模拟腾空，不算抓取。右侧才是纯 DiT。"
              if feed else ("头部与腕部 RGB 仿真回放。两组货架和物体间距相同，只比较抓取和退架。" if station else
              "头部与腕部 RGB 仿真回放。两组横向间距相同，只比较抓取和退架。")))
    html = ('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="referrer" content="no-referrer">
<title>DiT 103 · 仿真抓取对照</title><style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f2;color:#20302c;font:16px/1.55 system-ui,sans-serif}
main{max-width:1360px;margin:auto;padding:24px}h1{font-size:26px;margin:0}h2{font-size:21px;margin:0 0 12px}
h3{font-size:16px;margin:0 0 8px}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
section{border-top:2px solid #4b7968;padding-top:15px;margin-top:22px}
.pair>div{min-width:0}video{width:100%;aspect-ratio:768/464;background:#181c1b;display:block}
.note,p{color:#42564e}p{overflow-wrap:anywhere}@media(max-width:720px){main{padding:16px}.pair{grid-template-columns:1fr}}
</style><main>'''
        + f'<h1>{heading}</h1><p class="note">{intro}</p>'
        + "".join(sections) + "</main></html>").encode("utf-8")
    prefix = f"/{token}/"

    class Preview(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def respond(self, body):
            url = self.path.split("?", 1)[0]
            if url == prefix:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(html)
                return
            if not url.startswith(prefix) or url[len(prefix):] not in media:
                self.send_error(404)
                return
            f = media[url[len(prefix):]]
            size = f.stat().st_size
            try:
                bounds = byte_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            start, end = bounds or (0, size - 1)
            n = end - start + 1
            self.send_response(206 if bounds else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(n))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if bounds:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if body:
                try:
                    with f.open("rb") as stream:
                        stream.seek(start)
                        while n and (chunk := stream.read(min(n, 262144))):
                            self.wfile.write(chunk)
                            n -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    with ThreadingHTTPServer((bind, port), Preview) as server:
        server.timeout = 1
        deadline = monotonic() + 60 * minutes
        print(f"http://{bind}:{server.server_port}{prefix}", flush=True)
        while monotonic() < deadline:
            server.handle_request()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path)
    parser.add_argument("--video-only", action="store_true")
    parser.add_argument("--verify-rendered-to", type=Path)
    parser.add_argument("--bind")
    parser.add_argument("--port", type=int, default=8784)
    parser.add_argument("--token")
    parser.add_argument("--minutes", type=int, default=120)
    args = parser.parse_args()
    if args.verify_rendered_to:
        verify_rendered(args.output, args.verify_rendered_to)
    elif args.bind:
        serve(args.output, args.bind, args.port, args.token, args.minutes)
    else:
        lateral.evaluate(args.output, args.rebuilt, depth_trial=partial(run_trial, args.output, args.video_only))
