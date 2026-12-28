"""Render a paired replay from recorded evaluation actions without running a policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_base_hold import hold_arrival_pose
from depth_grasp_contract import save_json


WIDTH, HEIGHT, HZ = 720, 540, 20
TRACE_DIRS = ("drift_diagnostics_v02", "drift_diagnostics_base_hold_v01")


def camera_for(base, shelf, x):
    scene = base.scene.sub_scenes[0]
    cam = scene.add_camera("drift_compare_fixed", WIDTH, HEIGHT, .86, .01, 15.)
    eye = np.array([x + 1.38, -2.28, 1.68])
    forward = np.array([x, -.72, .70]) - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0., 0., 1.], forward)
    left /= np.linalg.norm(left)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
    pose[:3, 3] = eye
    cam.set_pose(sim.pose(sim.transform(shelf.pose) @ pose))
    return cam


def frame(cap, camera, title, index, total, terminal):
    cap.unwrapped.scene.update_render()
    camera.take_picture()
    pixels = np.asarray(camera.get_picture("Color"))[..., :3]
    rgb = (np.uint8(np.clip(pixels, 0., 1.) * 255)
           if np.issubdtype(pixels.dtype, np.floating) else pixels.astype(np.uint8, copy=False))
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    obs = sim.collect.as_numpy(cap.obs["sensor_data"][sim.collect.HEAD_CAMERA]["rgb"])[0, :, :, :3]
    img[HEIGHT-182:HEIGHT-14, WIDTH-182:WIDTH-14] = cv2.cvtColor(
        cv2.resize(obs, (168, 168), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    img[:86, :, :] = (23, 24, 26)
    cv2.putText(img, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .79, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"Step {index:3d}/{total}   Peak base drift {cap.max_base_drift*1000:5.2f} / 12.00 mm",
                (16, 65), cv2.FONT_HERSHEY_SIMPLEX, .62, (233, 236, 236), 1, cv2.LINE_AA)
    if terminal:
        cv2.rectangle(img, (12, HEIGHT - 48), (WIDTH - 194, HEIGHT - 12), (23, 24, 26), -1)
        cv2.putText(img, terminal, (22, HEIGHT - 24), cv2.FONT_HERSHEY_SIMPLEX, .56,
                    (93, 190, 255), 2, cv2.LINE_AA)
    return img


def replay(env, ref, scene, job, trace, out, hold):
    expected, frames = trace["result"], trace["frames"]
    if (job["id"] != expected["job_id"] or job["actor"] != expected["actor"]
            or len(frames) != expected["steps"]):
        raise ValueError("Replay job/trace mismatch")
    obs, actor, shelf, slot, body, arrival = sim.prepare_exposed_slot(env, job, ref, scene)
    if not np.allclose(arrival["realized_base_in_shelf"], expected["realized_base_in_shelf"], atol=1e-6, rtol=0):
        raise ValueError("Replay start pose differs from evaluation")
    if hold:
        target = hold_arrival_pose(env)
        if not np.allclose(target, expected["base_hold_joint_target"], atol=1e-6, rtol=0):
            raise ValueError("Replay drive target differs from evaluation")
    cam = camera_for(env.unwrapped, shelf, float(arrival["realized_base_in_shelf"][0][3]))
    title = "AFTER | Finite-force position hold" if hold else "BEFORE | Zero base velocity"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(HZ), "-i", "-", "-c:v", "libx264",
           "-threads", "2", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)]
    base_error = target_error = lift_error = 0.
    stop = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        with sim.Capture(env, obs, actor, shelf, slot, retain_frames=False, body_target=body) as cap:
            cap.register_rear(job)
            if cap.unwrapped.control_freq != HZ:
                raise ValueError("Replay time base differs from recorded controls")
            enc.stdin.write(frame(cap, cam, title, 0, len(frames), None).tobytes())
            for i, row in enumerate(frames, 1):
                cap.phase = row["phase"]
                try:
                    cap.tick(np.asarray(row["command_arm"], dtype=np.float32), row["command_gripper"])
                except sim.Rejected as e:
                    stop = str(e)
                    if i != len(frames):
                        raise ValueError(f"Unexpected replay stop at {i}") from e
                state = sim.collect.fixed_body_state(cap.unwrapped)
                base_error = max(base_error, float(np.linalg.norm(state[-7:-4] - row["base_xyz"])))
                target_error = max(target_error, float(np.linalg.norm(actor.pose.sp.p - row["target_xyz"])))
                lift_error = max(lift_error, abs(float(state[2]) - row["lift_m"]))
                terminal = None
                if i == len(frames):
                    terminal = "TIMEOUT - no grasp" if hold else "STOPPED - drift guard"
                enc.stdin.write(frame(cap, cam, title, i, len(frames), terminal).tobytes())
            if stop != expected["error"] or max(base_error, target_error, lift_error) > .0005:
                raise ValueError(f"Replay diverged: {stop}, {base_error}, {target_error}, {lift_error}")
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("Video encoder failed")
    return dict(frames=len(frames) + 1, max_base_error_m=base_error, max_target_error_m=target_error,
                max_lift_error_m=lift_error, end_reason=expected["end_reason"])


def main(run, out, gpu):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise ValueError("Unexpected render GPU assignment")
    busy = subprocess.check_output(("nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                                    "--format=csv,noheader"), text=True).strip()
    if busy:
        raise RuntimeError(f"Replay GPU {gpu} is occupied: {busy}")
    evals = run / "evaluations"
    pair = json.loads((evals / "compare_epoch15_epoch125_three_layers_v01/comparison_plan.json").read_text())
    job, = (j for j in pair["cases"] if j["level"] == 2 and j["id"] == 0)
    sources = [evals / label / "data/2_nominal_epoch15.json" for label in TRACE_DIRS]
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    out.mkdir(exist_ok=False)
    sim.initialize_sim()
    ref = sim.reconstruct_reference()
    report = dict(job=job, trace_sha256={}, replay={})
    clips = [out / "before.mp4", out / "after.mp4"]
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for src, dest, hold in zip(sources, clips, (False, True)):
                data = src.read_bytes()
                report["trace_sha256"][dest.stem] = hashlib.sha256(data).hexdigest()
                report["replay"][dest.stem] = replay(env, ref, scene, job, json.loads(data), dest, hold)
                print(json.dumps(report["replay"][dest.stem]), flush=True)
        finally:
            env.close()
    combined = out / "base_hold_before_after.mp4"
    pad = (report["replay"]["after"]["frames"] - report["replay"]["before"]["frames"]) / HZ
    filt = (f"[0:v]tpad=stop_mode=clone:stop_duration={pad:.3f}[left];"
            "[left][1:v]hstack=inputs=2:shortest=1,fps=30")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-filter_complex_threads", "1",
                    "-i", str(clips[0]), "-i", str(clips[1]), "-filter_complex", filt, "-an",
                    "-c:v", "libx264", "-threads", "2", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(combined)], check=True)
    report["video_sha256"] = hashlib.sha256(combined.read_bytes()).hexdigest()
    save_json(out / "replay_report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    args = p.parse_args()
    main(args.run.resolve(strict=True), args.output.resolve(), args.gpu)
