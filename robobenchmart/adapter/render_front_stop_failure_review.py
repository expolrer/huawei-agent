"""Render and verify failed first-pick DiT trials from the sealed full-rack batch."""
import argparse
from functools import partial
import json
from pathlib import Path
import shutil
import traceback

import evaluate_depth_grasp_front_stop as front
import evaluate_depth_grasp_lateral_spacing as base
import probe_depth_grasp_gravity_feed as feed
from render_depth_grasp_paired_review import encoder, HZ, WIDTH, HEIGHT


def same_digest(path, expected):
    if base.digest(path) != expected:
        raise ValueError(f"Archived evidence changed: {path.name}")


class VideoFrames:
    def __init__(self, stream):
        self.stream = stream
        self.count = 0
        self.last = None

    def write(self, data):
        self.stream.write(data)
        self.last = data
        self.count += 1

    def finish(self, detail):
        import cv2
        import numpy as np

        if not self.last:
            raise ValueError("Replay produced no camera frames")
        frame = np.frombuffer(self.last, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
        cv2.rectangle(frame, (8, 423), (WIDTH - 8, HEIGHT - 2), (30, 25, 22), -1)
        cv2.putText(frame, detail, (12, 450), cv2.FONT_HERSHEY_SIMPLEX, .56, (125, 196, 255), 1, cv2.LINE_AA)
        for _ in range(HZ):
            self.write(frame.tobytes())


def settling_result(record):
    unsettled = record["unsettled_front"]
    contacts = sorted(unsettled["last_step_contacts"], key=lambda contact: json.dumps(contact, sort_keys=True))
    return {**record, "unsettled_front": {**unsettled, "last_step_contacts": contacts}}


def render_one(out, archive_root, item, jobs, **ctx):
    root = out / "private" / item["id"]
    root.mkdir()
    receipt_path = archive_root / "jobs" / "dit-front" / item["case"] / "verified.json"
    evidence = base.read(receipt_path)
    if evidence["state"] != "finished" or len(evidence["trials"]) != 50:
        raise ValueError("Expected a sealed 50-trial receipt")
    original, = (r for r in evidence["trials"] if r["trial"] == item["trial"])
    if original["held_clear"] or original["infrastructure_error"]:
        raise ValueError("The requested trial is not a recorded grasp failure")
    attempt = receipt_path.parent / original["source_attempt"]
    archived = attempt / original["result"]
    same_digest(archived, original["result_sha256"])
    original_record = base.read(archived)
    original_trace = archived.with_name("trace.json")
    if original["trace_sha256"]:
        same_digest(original_trace, original["trace_sha256"])
    protocol = base.read(attempt / "protocol.json")
    if protocol["selected"] != [item["case"]] or protocol["methods"] != ["dit-front"]:
        raise ValueError("Archived case settings differ from the selected trial")
    trials = protocol["trial_indices"]
    if protocol["start_offsets_m"][trials.index(item["trial"])] != original["initial_lateral_offset_m"]:
        raise ValueError("Initial offset differs from the archived protocol")
    if jobs[item["case"]]["sku"] != original["sku"] or jobs[item["case"]]["rollout_seed"] != original["rollout_seed"]:
        raise ValueError("Archived SKU or seed changed")

    old_cycle, old_film = feed.cycle, feed.film
    title = f"DiT replay | {item['sku']} | Trial {item['trial']:02}"
    tray = camera = None
    replay_out = root / "evaluation"
    replay_out.mkdir()

    with encoder(root / "clip.mp4") as stream:
        frames = VideoFrames(stream)

        def observed_cycle(*args, **kwargs):
            original_factory = kwargs["tray_factory"]

            def observed_factory(*args, **kwargs):
                nonlocal tray
                tray = original_factory(*args, **kwargs)
                return tray

            kwargs["tray_factory"] = observed_factory
            return old_cycle(*args, **kwargs)

        def observed_film(sim, cap, _, stream, _title, line):
            nonlocal camera
            if camera is None:
                camera = tray.render_camera()
            prior = cap.obs
            try:
                if not prior:
                    cap.obs = cap.unwrapped.get_obs()
                if line.startswith("pick") and cap.events:
                    event = cap.events[-1]
                    grip = "HELD" if event["held"] else "UNHELD"
                    line += f" | {grip} | clearance {1000 * event['clearance_m']:.1f} mm"
                old_film(sim, cap, camera, frames, title, line)
            finally:
                cap.obs = prior

        feed.cycle, feed.film = observed_cycle, observed_film
        try:
            front.run(replay_out, [item["case"]], ["dit-front"], 50,
                      candidate_profile=protocol["vision_profile"], seed_policy=protocol["seed_policy"],
                      grip_latch=protocol["grip_latch"], shared_withdrawal=protocol["shared_withdrawal"],
                      resume=False, guide_front=protocol["guided_front_dock"],
                      retract_occupied_start=protocol["retract_occupied_start"],
                      trial_indices=[item["trial"]], held_exit_extension=protocol["held_exit_extension"],
                      lateral_observation_step=protocol["lateral_observation_step"],
                      settle_extra_ticks=protocol["settle_extra_ticks"], low_guide=protocol["low_guide"],
                      anchored_close_ticks=protocol["anchored_close_ticks"],
                      observe_on_read=protocol["observe_on_read"], latch_window=protocol["latch_window"],
                      grippy_dock=protocol["grippy_dock"], guide_lit=protocol["guide_lit"], **ctx)
        finally:
            feed.cycle, feed.film = old_cycle, old_film

        replay, = base.read(replay_out / "results.json")[item["case"]]["dit-front"]
        if replay["held_clear"] or replay["infrastructure_error"] or replay["stop"] != original["stop"]:
            raise ValueError(f"Replay stop differs from the archived failure: {replay['stop']}")
        computed = replay_out / replay["result"]
        replay_record = base.read(computed)
        if not original["trace_sha256"] and "unsettled_front" in original_record:
            # The simulator can report the same settling contacts in a different order.
            original_record = settling_result(original_record)
            replay_record = settling_result(replay_record)
        if replay_record != original_record:
            raise ValueError("Replay result does not match the archived result")
        if original["trace_sha256"]:
            same_digest(computed.with_name("trace.json"), original["trace_sha256"])
        frames.finish("STOP | " + item["overlay"])

    target = out / "media" / f"{item['id']}.mp4"
    (root / "clip.mp4").rename(target)
    base.save(out / "receipts" / f"{item['id']}.json", dict(
        id=item["id"], state="ready", case=item["case"], trial=item["trial"], frames=frames.count, fps=HZ,
        pose_offset_mm=1000 * original["initial_lateral_offset_m"], stop=original["stop"],
        original_result_sha256=original["result_sha256"], original_trace_sha256=original["trace_sha256"],
        video_sha256=base.digest(target),
    ))
    shutil.rmtree(replay_out)
    print(f"READY {item['id']} {frames.count} frames", flush=True)


def worker(out, archive_root, slot, slots, **ctx):
    plan = base.read(archive_root / "manifest.json")
    jobs = {j["case"]: j for j in plan["jobs"] if j["method"] == "dit-front"}
    for item in base.read(out / "manifest.json")["clips"][slot::slots]:
        if (out / "receipts" / f"{item['id']}.json").exists():
            continue
        try:
            render_one(out, archive_root, item, jobs, **ctx)
        except Exception as error:
            traceback.print_exc()
            base.save(out / "receipts" / f"{item['id']}.json", dict(
                id=item["id"], state="error", error=str(error),
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()
    out = args.output.resolve(strict=True)
    source = args.source.resolve(strict=True)
    if not 0 <= args.slot < args.slots:
        parser.error("Invalid replay worker slot")
    plan = base.read(source / "manifest.json")
    for name, expected in plan["source_sha256"].items():
        same_digest(source / "code" / name, expected)
    if base.read(source / "final.json")["state"] != "finished":
        raise ValueError("Source batch has not completed")
    with front.isolated_runtime_scenes(out / f"runtime_{args.slot}"):
        base.evaluate(out, args.rebuilt, depth_trial=partial(worker, out, source, args.slot, args.slots))


if __name__ == "__main__":
    main()
