"""Export an original policy rollout with a separately labeled transport audit."""
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np

from export_verified_success_video import digest
from verified_video_metrics import mask_box


def main():
    root = Path(__file__).resolve().parent
    experiment = root / "evaluations/slam_full_only_20261028"
    group = experiment / "scratch_slam_oracle50"
    seed = 240053
    audit_path = group / f"seed_{seed}_transport_audit.json"
    audit = json.loads(audit_path.read_text())
    result = next(json.loads(line) for line in (group / "results_oracle.jsonl").read_text().splitlines()
                  if json.loads(line)["seed"] == seed)
    if (audit.get("accepted_stable_transport_and_place") is not True
            or audit.get("released_and_stayed_in_basket") is not True
            or result.get("tracking_verdict", {}).get("passed") is not True
            or not all(result.get(k) is True for k in ("environment_success", "body_lock_valid",
                       "grounded_target_grasped", "grounded_target_placed", "grounded_target_released"))):
        raise ValueError("Missing stable transport, target or placement evidence")
    source = group / f"seed_{seed}_oracle.mp4"
    masks_path = group / f"seed_{seed}_oracle_audit_masks.npz"
    with np.load(masks_path) as data:
        masks, steps = data["masks"], data["steps"]
    cap = cv2.VideoCapture(str(source))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) != len(masks) or not np.array_equal(steps, np.arange(len(frames))):
        raise ValueError("Video/mask alignment mismatch")
    out = experiment / "audited_transport_videos"
    out.mkdir(exist_ok=True)
    hz = result["source_control_hz"]
    height, width = frames[0].shape[:2]
    exports = []
    stem = f"slam_scratch60_oracle_seed{seed}_AUDITED_GRASP_TO_BASKET"
    for annotated in (False, True):
        path = out / f"{stem}_{'annotated' if annotated else 'rgb'}_30fps.mp4"
        process = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height+96}", "-r", "30",
            "-i", "-", "-an", "-c:v", "libx264", "-threads", "1", "-preset", "fast",
            "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        try:
            for k in range(math.ceil(len(frames) / hz * 30)):
                i = min(len(frames) - 1, int(k / 30 * hz))
                frame = frames[i].copy()
                if annotated:
                    for channel, color, offset in ((0, (0, 220, 255), 0), (2, (70, 235, 70), width // 2)):
                        box = mask_box(masks[i, ..., channel])
                        if box is not None:
                            x1, y1, x2, y2 = np.asarray(box) * [(width/2)/256, height/256, (width/2)/256, height/256]
                            cv2.rectangle(frame, (round(x1)+offset, round(y1)), (round(x2)+offset, round(y2)), color, 2)
                canvas = np.zeros((height + 96, width, 3), dtype=np.uint8)
                canvas[96:] = frame
                lines = ["AUDITED GRASP + BASKET PLACEMENT | SLAM | SCRATCH60 | ORACLE MASK",
                         "Original policy rollout | 6.9s continuous grasp; 0.89m transport | fixed-action audit: 2s settled",
                         ("Head: yellow policy-mask box; wrist: green GT audit box" if annotated else "Head + wrist RGB, no target overlays")
                         + f" | t={i/hz:.2f}s | 30fps"]
                for n, text in enumerate(lines):
                    cv2.putText(canvas, text, (10, 24+n*28), cv2.FONT_HERSHEY_SIMPLEX, .5, (235,235,235), 1, cv2.LINE_AA)
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Encoding failed")
        cap = cv2.VideoCapture(str(path))
        ok, _ = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ok or fps != 30:
            raise ValueError("Invalid video export")
        exports.append({"file": str(path), "sha256": digest(path), "fps": fps, "frames": count, "annotated": annotated})
    metadata = {"seed": seed, "item": "slam", "variant": "scratch60", "mode": "oracle",
        "original_result": result, "original_strict_positive_z_score_unchanged": True,
        "supplementary_physics_audit": audit, "audit_definition_is_posthoc": True,
        "not_an_automatic_mask_pipeline_success": True, "official_score": False,
        "checkpoint": json.loads((experiment / "protocol.json").read_text())["checkpoints"]["scratch"],
        "source_video": str(source), "source_sha256": digest(source), "masks_sha256": digest(masks_path),
        "actions_sha256": digest(Path(audit["source_actions"])), "audit_sha256": digest(audit_path),
        "playback": "Original 20Hz policy observations held/resampled to 30fps; no expert substitution or extra replay frames",
        "exports": exports}
    (out / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
