"""Render a frozen policy trace and its independently accepted corrective replay."""

import argparse
from contextlib import contextmanager
from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
from time import monotonic


P = Path("/work/storage/depth")
B = P / "depth_grasp_pilot50_third_retirement_frozen_refit_v01/comparison"
RUN = Path("/work/robot/robobenchmart-dexgraspvla/data/depth_grasp_pilot50_v03")
CKPT = "5ca3e0ecf1cb30a98c48c0c914878eac994842e71735440f31e6e3af5a60130f"
SKU = "PlumWineBottle"
NAME = "level_4_column_08"
QA = P / "dit_sealed10_replay_tail_v01/PlumWineBottle"
HZ = 20
WIDTH, HEIGHT = 768, 464
FILES = ("dit_103.mp4", "expert_correction.mp4")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def encoder(path):
    staged = path.with_suffix(".encoding.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-n", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "bgr24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(HZ),
        "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
        "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as child:
        yield child.stdin
        child.stdin.close()
        if child.wait() != 0:
            raise RuntimeError("Video encoder failed")
    staged.rename(path)


def render(output, rebuilt):
    import cv2
    import numpy as np
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as seq
    from collect_depth_grasp_uninterrupted import replay
    from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
    from evaluate_depth_grasp_rebuilt_scene import roster
    from evaluate_depth_grasp_dit import build_manifest
    from train_depth_grasp_phase_bc import read_cohort
    from depth_grasp_support_geometry import same_mass_properties

    protocol_file = B / "protocol.json"
    protocol = read(protocol_file)
    provenance = rebuilt / "collection/protocol.json"
    proved = read(provenance)
    case = QA / NAME
    accepted = read(case / "acceptance.json")
    corrective = read(QA / "protocol.json")
    candidate, = (r for r in corrective["rows"] if r.get("sku") == SKU)
    original = read(B / "learned" / f"{NAME}.json")
    row, = original["rows"]
    archived = B / "learned" / row["trace"]
    source = read(archived)
    expert = read(case / "lane.json")
    n = candidate["prefix_steps"]
    handoff = accepted["replay"]["verified_recovery_handoff"]
    brake = handoff["brake_ticks"] + handoff["settle_ticks"]
    if (protocol["checkpoint_sha256"] != CKPT or protocol["rebuilt_provenance_sha256"] != sha(provenance)
            or corrective["source"]["checkpoint_sha256"] != CKPT or not accepted["accepted"]
            or row["held_clear"] or source["preparation"] or source["between_pick_transition"]
            or candidate["learned_trace_sha256"] != sha(archived)
            or source["steps"][:n] != candidate["expected_frames"]
            or corrective["manifest_sha256"] != sha(rebuilt / "training_manifest.json")):
        raise ValueError("Source lineage does not match the accepted paired case")
    scene_root = Path(sim.SCENE_ROOT)
    scene = read(scene_root / "manifest.json")
    if sha(scene_root / "manifest.json") != proved["source_scene_sha256"]:
        raise ValueError("Scene manifest changed")
    for item in accepted["recordings"]:
        path = Path(item["file"]).resolve(strict=True)
        if not path.is_relative_to(case / "episodes") or sha(path) != item["sha256"]:
            raise ValueError("Accepted recording changed")
    lanes = roster(build_manifest(scene))
    by_sku = {lane[0]["sku"]: lane for lane in lanes}
    lane = by_sku[SKU]
    data = RUN / "verified_pilot50/verified_episodes"
    train, _ = read_cohort(data)
    tuck, tucked = seq.training_tuck(data, [r for r in train if r["job"]["id"] not in {7,11,15,31,33}])
    if tuck != proved["tuck_id"] or proved["seed"] != corrective["seed"]:
        raise ValueError("Recorded start uses a different scene setup")
    assets, mass_specs = {}, {}
    for sku, spec in proved["assets"].items():
        src = (scene_root / "scene/bottles" / (sku + ".glb")).resolve(strict=True)
        dest = Path(spec["path"]).resolve(strict=True)
        if sha(src) != spec["visual_sha256"] or sha(dest) != spec["sha256"]:
            raise ValueError("Collision asset changed")
        assets[src] = dest
        mass_specs[src] = by_sku[sku]

    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    trace = seq.install_trace()

    def write_frame(stream, capture, title, line, step, last=False):
        backdrop = np.full((HEIGHT, WIDTH, 3), (29, 26, 23), np.uint8)
        cams = (sim.collect.HEAD_CAMERA, sim.collect.WRIST_CAMERA)
        for i, (name, camera) in enumerate(zip(("HEAD", "WRIST"), cams)):
            rgb = sim.collect.as_numpy(capture.obs["sensor_data"][camera]["rgb"])[0, ..., :3]
            if rgb.dtype.kind == "f":
                rgb = np.uint8(np.clip(rgb, 0., 1.) * 255)
            image = cv2.resize(rgb, (368, 368), interpolation=cv2.INTER_LINEAR)
            offset = 12 + i * 376
            backdrop[48:416, offset:offset + 368] = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.putText(backdrop, name, (offset + 10, 73), cv2.FONT_HERSHEY_SIMPLEX,
                        .53, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(backdrop, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .68,
                    (244, 244, 244), 2, cv2.LINE_AA)
        cv2.putText(backdrop, f"{step:03}  {line}", (12, 444), cv2.FONT_HERSHEY_SIMPLEX, .54,
                    (124, 190, 255) if last else (210, 230, 230), 1, cv2.LINE_AA)
        stream.write(backdrop.tobytes())

    def policy_replay(stream, env, actors, origin):
        obs, actor, shelf, slot, body, _, job = actors
        expected = source["steps"]
        with sim.Capture(env, obs, actor, shelf, slot, retain_frames=False, body_target=body) as cap:
            cap.origin = origin.copy()
            cap.register_rear(job)
            title = "DiT 103 | Autonomous evaluation replay"
            write_frame(stream, cap, title, "Row 1 | original start", 0)
            for i, old in enumerate(expected, 1):
                cap.phase = old["phase"]
                error = None
                try:
                    cap.tick(old["command_arm"], old["command_gripper"])
                except sim.Rejected as exc:
                    error = str(exc)
                if trace[-1] != old or error != (row["error"] if i == len(expected) else None):
                    raise ValueError(f"Original DiT replay diverged at step {i}: {error}")
                status = ("STOP: rear stock guard, no grasp" if error else
                          f"Row 1 | gripper command {old['command_gripper']:+.2f}")
                write_frame(stream, cap, title, status, i, last=bool(error))
                if error:
                    for _ in range(HZ):
                        write_frame(stream, cap, title, status, i, last=True)
        return {k: v for k, v in row.items() if k not in {
            "trace", "initial_fingerprint", "grasp_selection", "future_pose_peaks_m_deg",
            "lane_base_rotation_peak_deg"}}

    def expert_replay(stream, env):
        base, steady = sim.Capture, seq.await_stable_stock
        active = False
        frame = 0
        row_index = {job["actor"]: j for j, job in enumerate(lane, 1)}
        ends = {}
        for j, record in enumerate(expert["rows"], 1):
            save = read(case / record["trace"])
            ends[j] = len(save["preparation"]) + len(save["steps"])
        counters = dict.fromkeys(row_index.values(), 0)

        def prepared(*args, **kwargs):
            nonlocal active
            result = steady(*args, **kwargs)
            active = True
            return result

        class RecordCapture(base):
            def register_rear(self, job):
                self.video_row = row_index[job["actor"]]
                super().register_rear(job)

            def tick(self, q, g):
                nonlocal frame
                super().tick(q, g)
                if not active:
                    return
                j = self.video_row
                counters[j] += 1
                i = counters[j]
                owner = ("DiT prefix" if j == 1 and i <= n else
                         "Brake / settle" if j == 1 and i <= n + brake else "Expert")
                done = i == ends[j]
                status = (f"Row {j} | HELD CLEAR" if done else
                          f"Row {j} | {owner} | gripper command {g:+.2f}")
                frame += 1
                write_frame(stream, self, "Expert correction | Verified three-row replay", status, frame, done)
                if done:
                    for _ in range(HZ):
                        write_frame(stream, self, "Expert correction | Verified three-row replay", status, frame, True)

        sim.Capture, seq.await_stable_stock = RecordCapture, prepared
        try:
            audit = {}
            replay(env, lane, ref, scene, tucked, expert, case, replay_audit=audit, recovery_prefix=candidate)
            if (counters != ends or audit["verified_recovery_transition_steps"] != n
                    or audit["verified_recovery_handoff"] != handoff
                    or audit["held_clear_rows"] != accepted["replay"]["held_clear_rows"]):
                raise ValueError("Expert render replay diverged from its accepted evidence")
            return audit
        finally:
            sim.Capture, seq.await_stable_stock = base, steady

    with sim.extended_lift():
        raw = sim.get_env(scene_root / "scene")
        try:
            sim.mplib.set_global_seed(proved["seed"])
            snapshot(raw, lanes[0], ref, scene, tucked)
            products = raw.unwrapped.actors["products"]
            masses = {}
            for asset, jobs in mass_specs.items():
                mass = physical_attributes(products[jobs[0]["actor"]])
                if any(not same_mass_properties(mass, physical_attributes(products[j["actor"]])) for j in jobs[1:]):
                    raise ValueError("Stock mass properties differ")
                masses[asset] = mass
        finally:
            raw.close()
        with collision_overrides(assets, masses):
            env = sim.get_env(scene_root / "scene")
            try:
                sim.mplib.set_global_seed(proved["seed"])
                with encoder(output / FILES[0]) as stream:
                    actual = seq.run_lane(
                        env, lane, ref, scene, None, tucked, output / "rendered_lane.json", trace, None,
                        False, 0., True, True, trace_stock_contacts=True, audit_starts=True,
                        live_pick=partial(policy_replay, stream),
                    )
                    a, = actual["rows"]
                    if any(a[k] != row[k] for k in ("initial_fingerprint", "future_pose_peaks_m_deg",
                                                    "lane_base_rotation_peak_deg", "error", "held_clear")):
                        raise ValueError("Original first-pick evidence did not match")
                print("Autonomous archived commands: exact guarded replay verified", flush=True)
                sim.mplib.set_global_seed(proved["seed"])
                with encoder(output / FILES[1]) as stream:
                    audit = expert_replay(stream, env)
                print("Expert replay: three verified held-clear rows", flush=True)
            finally:
                env.close()
    receipt = dict(case=SKU, level=4, column=8, model_checkpoint_sha256=CKPT, replay_only=True,
                   policy_steps=row["steps"], original_stop=row["error"], expert_takeover_step=n,
                   expert=audit, source_policy_trace_sha256=sha(archived),
                   source_expert_acceptance_sha256=sha(case / "acceptance.json"),
                   media={f: sha(output / f) for f in FILES})
    (output / "preview_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def serve(output, bind, port, token, minutes):
    from training_gallery_server import byte_range
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Use an unlisted preview token")
    if not (output / "preview_receipt.json").is_file() or not all((output / f).is_file() for f in FILES):
        raise ValueError("Only verified complete previews can be served")
    index = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer"><title>梅酒抓取回放对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f3;color:#1e2c29;font:16px/1.6 system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:24px}h1{font-size:26px;margin:0}h2{font-size:18px;margin:0 0 10px}
.intro{margin:5px 0 24px;color:#415753}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
section{min-width:0;border-top:3px solid #24695a;padding-top:12px}section:first-child{border-color:#a4593c}
video{width:100%;aspect-ratio:768/464;display:block;background:#171a1a}p{overflow-wrap:anywhere}a{color:#1c6456}
@media(max-width:800px){.pair{grid-template-columns:1fr}main{padding:16px}}
</style><main><h1>梅酒瓶 · 第 4 层第 8 列</h1>
<p class="intro">同一起点的头部／腕部 RGB 仿真回放 · 抓取与退架，不含放篮</p><div class="pair">
<section><h2>DiT 自主抓取 · 103 条训练版</h2>
<video controls playsinline preload="metadata" src="dit_103.mp4"></video>
<p>首排第 128 步触发后排库存保护，未完成抓取。<a href="dit_103.mp4">打开 MP4</a></p></section>
<section><h2>专家纠偏示教 · 三排退架</h2>
<video controls playsinline preload="metadata" src="expert_correction.mp4"></video>
<p>保留 36 步 DiT 前缀，制动并停稳后由专家接管。<a href="expert_correction.mp4">打开 MP4</a></p></section>
</div></main></html>""".encode("utf-8")

    class Preview(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.serve(False)

        def do_GET(self):
            self.serve(True)

        def serve(self, body):
            route = self.path.split("?", 1)[0]
            prefix = f"/{token}/"
            if route == prefix:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(index)
                return
            if not route.startswith(prefix) or route[len(prefix):] not in FILES:
                self.send_error(404)
                return
            media = output / route[len(prefix):]
            size = media.stat().st_size
            try:
                bounds = byte_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = bounds or (0, size - 1)
            length = end - start + 1
            self.send_response(206 if bounds else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if bounds:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not body:
                return
            try:
                with media.open("rb") as stream:
                    stream.seek(start)
                    if bounds is None:
                        shutil.copyfileobj(stream, self.wfile, length=256 * 1024)
                    else:
                        while length and (chunk := stream.read(min(length, 256 * 1024))):
                            self.wfile.write(chunk)
                            length -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer((bind, port), Preview) as server:
        server.timeout = 1
        print(f"http://{bind}:{server.server_port}/{token}/", flush=True)
        until = monotonic() + 60 * minutes
        while monotonic() < until:
            server.handle_request()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path)
    parser.add_argument("--bind")
    parser.add_argument("--port", type=int, default=8783)
    parser.add_argument("--token")
    parser.add_argument("--minutes", type=int, default=120)
    args = parser.parse_args()
    if args.bind:
        serve(args.output, args.bind, args.port, args.token, args.minutes)
    else:
        render(args.output, args.rebuilt)
