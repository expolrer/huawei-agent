"""Export reviewed policy RGB, without relabelling a failed full task as success."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def export(review_path, destination):
    review = json.loads(review_path.read_text())
    if review["stage_grasp_success"] is not True:
        raise ValueError("This replay has no verified grasp/lift event")
    source_actions = Path(review["source_actions"])
    source_video = source_actions.with_name(source_actions.name.replace("_actions.npz", ".mp4"))
    variant, item, mode = source_actions.parent.name.split("_")
    mode = mode.removesuffix("50")
    result_file = source_actions.parent / f"results_{mode}.jsonl"
    original = next(json.loads(line) for line in result_file.read_text().splitlines()
                    if json.loads(line)["seed"] == review["seed"])
    event = review["stage_evidence"]
    if event["actor"] != original["target_actor"]:
        raise ValueError("Grasped SKU instance differs from the designated instance")
    cap = cv2.VideoCapture(str(source_video))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) != review["action_frames"]:
        raise ValueError("Recorded RGB and action counts differ")
    hz = review["source_control_hz"]
    event_time = (event["first_qualified_step"] + 1) / hz
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"{item}_{variant}_{mode}_seed{review['seed']}_GRASP_STAGE_ONLY"
    exported = []
    for label, begin, end in (
        ("full", 0.0, len(frames) / hz),
        ("clip", max(0.0, event_time - 2.0), min(len(frames) / hz, event_time + 3.0)),
    ):
        path = destination / f"{stem}_{label}_30fps.mp4"
        height, width = frames[0].shape[:2]
        # Enlarging makes the status readable; it does not add image detail.
        size = (width * 2, height * 2 + 96)
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                   "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-threads", "1",
                   "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(path)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for index in range(math.ceil((end - begin) * 30)):
                time = begin + index / 30
                source_index = min(len(frames) - 1, int(time * hz + 1e-7))
                image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                image[96:] = cv2.resize(frames[source_index], (size[0], size[1] - 96))
                lines = [
                    "BRIEF GRASP/LIFT ONLY - FULL PICK-TO-BASKET FAILED",
                    f"{item} | {variant} | {mode.upper()} MASK | seed {review['seed']} | t={time:.2f}s",
                    "Head (left) + wrist (right) | RGB | 30fps / physical-time playback",
                ]
                for row, text in enumerate(lines):
                    cv2.putText(image, text, (12, 25 + row * 28), cv2.FONT_HERSHEY_SIMPLEX,
                                0.64, (80, 220, 255) if row == 0 else (245, 245, 245), 1, cv2.LINE_AA)
                process.stdin.write(image.tobytes())
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Video encoding failed")
        check = cv2.VideoCapture(str(path))
        video_info = {"fps": check.get(cv2.CAP_PROP_FPS),
                      "frames": int(check.get(cv2.CAP_PROP_FRAME_COUNT)),
                      "width": int(check.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      "height": int(check.get(cv2.CAP_PROP_FRAME_HEIGHT))}
        readable, _ = check.read()
        check.release()
        if not readable or video_info["fps"] != 30:
            raise ValueError("Export validation failed")
        exported.append({"file": path.name, "sha256": digest(path), "source_begin_s": begin,
                         "source_end_s": end, **video_info})
    metadata = {"label": "brief grasp/lift stage only; full task failed",
                "label_zh": "短暂抓起阶段成功，非完整取放成功；随后未入篮",
                "mask_mode": mode, "model_variant": variant,
                "source_video": str(source_video), "source_video_sha256": digest(source_video),
                "review": review, "original_evaluation": original,
                "playback": "20Hz source observations resampled to 30fps by frame holding; no interpolation",
                "not_a_new_evaluation": True, "exported": exported}
    (destination / f"{stem}.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"destination": str(destination), "files": exported}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.review.resolve(), args.output.resolve())
