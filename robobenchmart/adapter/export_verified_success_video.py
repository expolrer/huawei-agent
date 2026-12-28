"""Export audited complete policy rollouts; no expert substitution or clip relabeling."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np

from verified_video_metrics import mask_box, verified_success


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def export(group, seed, mode, item, variant, destination):
    rows = [json.loads(line) for line in (group / f"results_{mode}.jsonl").read_text().splitlines() if line.strip()]
    result = next(row for row in rows if int(row["seed"]) == seed)
    if result.get("verified_full_success") is not True or not verified_success(result):
        raise ValueError("This episode is not a fully verified pick-and-place success")
    source = group / f"seed_{seed:06d}_{mode}.mp4"
    masks_path = group / f"seed_{seed:06d}_{mode}_audit_masks.npz"
    with np.load(masks_path) as data:
        masks, steps = data["masks"], data["steps"]
    if len(masks) != result["steps"] + 1 or not np.array_equal(steps, np.arange(len(masks))):
        raise ValueError("Missing per-frame/terminal mask audit")
    cap = cv2.VideoCapture(str(source))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) != len(masks):
        raise ValueError("RGB and mask frame counts differ")
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"{item}_{variant}_{mode}_seed{seed}_FULL_PICK_TO_BASKET"
    hz = result["source_control_hz"]
    duration = (len(frames) - 1) / hz
    exports = []
    for annotated in (False, True):
        path = destination / f"{stem}_{'annotated' if annotated else 'rgb'}_30fps.mp4"
        h, w = frames[0].shape[:2]
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-s", f"{w}x{h + 96}", "-r", "30", "-i", "-",
                   "-an", "-c:v", "libx264", "-threads", "1", "-preset", "fast", "-crf", "19",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for index in range(math.ceil((duration + 2.0) * 30)):
                time_s = index / 30
                source_index = min(len(frames) - 1, int(time_s * hz + 1e-7))
                frame = frames[source_index].copy()
                if annotated:
                    for channel, color, x_offset in [(0, (0, 220, 255), 0), (1, (70, 235, 70), 0), (2, (70, 235, 70), w // 2)]:
                        box = mask_box(masks[source_index, ..., channel])
                        if box is not None:
                            x1, y1, x2, y2 = np.asarray(box) * [(w // 2) / 256, h / 256, (w // 2) / 256, h / 256]
                            cv2.rectangle(frame, (round(x1) + x_offset, round(y1)),
                                          (round(x2) + x_offset, round(y2)), color, 2)
                canvas = np.zeros((h + 96, w, 3), dtype=np.uint8)
                canvas[96:] = frame
                lines = [f"FULL PICK-TO-BASKET SUCCESS | {item} | {variant} | {mode.upper()} MASK",
                         "Head + wrist | yellow: policy head mask box; green: GT audit only" if annotated else "Head + wrist | RGB without target annotations",
                         f"seed {seed} | physical time {min(time_s, duration):.2f}s | 30fps" + (" | terminal frame hold" if time_s > duration else "")]
                for row, text in enumerate(lines):
                    cv2.putText(canvas, text, (12, 25 + row * 28), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (230, 230, 230), 1, cv2.LINE_AA)
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Encoding failed")
        check = cv2.VideoCapture(str(path))
        ok, _ = check.read()
        fps = check.get(cv2.CAP_PROP_FPS)
        check.release()
        if not ok or fps != 30:
            raise ValueError("Export is not a readable 30fps video")
        exports.append({"file": str(path), "sha256": digest(path), "fps": fps, "annotated": annotated})
    metadata = {"item": item, "variant": variant, "mode": mode, "seed": seed,
                "verified_full_success": True, "result": result, "source": str(source),
                "source_sha256": digest(source), "masks_sha256": digest(masks_path),
                "ground_truth_used_for_audit_and_green_overlays_only": mode == "auto",
                "playback": "20Hz observations held/resampled to 30fps; last successful observation held for 2s",
                "official_score": False, "exports": exports}
    path = destination / f"{stem}.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return path


def export_stage(group, seed, mode, item, variant, destination):
    result = next(json.loads(line) for line in (group / f"results_{mode}.jsonl").read_text().splitlines()
                  if json.loads(line)["seed"] == seed)
    evidence = result.get("stage_evidence")
    if (result.get("verified_grasp_stage") is not True or not evidence
            or result.get("stage_tracking_verdict", {}).get("passed") is not True
            or evidence.get("body_lock_valid_at_event") is not True):
        raise ValueError("No correctly tracked, physically verified grasp stage")
    with np.load(group / f"seed_{seed:06d}_{mode}_audit_masks.npz") as data:
        masks, steps = data["masks"], data["steps"]
    audit = [json.loads(line) for line in (group / f"seed_{seed:06d}_{mode}_target_audit.jsonl").read_text().splitlines()]
    hz = result["source_control_hz"]
    event_time = (evidence["first_qualified_step"] + 1) / hz
    confirmed_time = (evidence["confirmed_step"] + 1) / hz
    begin, end = max(0.0, event_time - 2.0), min((len(masks) - 1) / hz, event_time + 3.0)
    for row in audit:
        metric = row.get("grounded_instance", {})
        wrong = (metric.get("target_area", 0) >= 15 and ((metric.get("iou") or 0) < 0.25 or (metric.get("precision") or 0) < 0.6))
        if row["step"] / hz > confirmed_time and (wrong or row.get("max_body_drift", 0) > 0.03):
            end = min(end, row["step"] / hz)
            break
    if end < confirmed_time or not np.array_equal(steps, np.arange(len(masks))):
        raise ValueError("Cannot export a correctly annotated grasp clip")
    source = group / f"seed_{seed:06d}_{mode}.mp4"
    cap = cv2.VideoCapture(str(source))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) != len(masks):
        raise ValueError("Video/audit alignment mismatch")
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"{item}_{variant}_{mode}_seed{seed}_GRASP_STAGE_ONLY"
    exported = []
    for annotated in (False, True):
        path = destination / f"{stem}_{'annotated' if annotated else 'rgb'}_clip_30fps.mp4"
        h, w = frames[0].shape[:2]
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h + 96}", "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-threads", "1",
                   "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for index in range(math.ceil((end - begin) * 30)):
                t = begin + index / 30
                if t >= end - 1e-9:
                    break
                k = min(len(frames) - 1, int(t * hz + 1e-7))
                frame = frames[k].copy()
                if annotated:
                    for channel, color, offset in [(0, (0, 220, 255), 0), (1, (70, 235, 70), 0), (2, (70, 235, 70), w // 2)]:
                        box = mask_box(masks[k, ..., channel])
                        if box is not None:
                            x1, y1, x2, y2 = np.asarray(box) * [(w // 2) / 256, h / 256, (w // 2) / 256, h / 256]
                            cv2.rectangle(frame, (round(x1) + offset, round(y1)), (round(x2) + offset, round(y2)), color, 2)
                canvas = np.zeros((h + 96, w, 3), dtype=np.uint8)
                canvas[96:] = frame
                for row, text in enumerate(["GRASP/LIFT STAGE ONLY - NOT A FULL PICK-TO-BASKET SUCCESS",
                        f"{item} | {variant} | {mode.upper()} MASK | seed {seed} | t={t:.2f}s",
                        "Yellow: policy head box; green: GT audit only" if annotated else "Head + wrist RGB | physical-time 30fps"]):
                    cv2.putText(canvas, text, (12, 25 + row * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Stage video encoding failed")
        check = cv2.VideoCapture(str(path))
        readable, _ = check.read()
        fps = check.get(cv2.CAP_PROP_FPS)
        check.release()
        if not readable or fps != 30:
            raise ValueError("Unreadable stage video")
        exported.append({"file": str(path), "sha256": digest(path), "fps": fps, "annotated": annotated})
    metadata = {"item": item, "variant": variant, "mode": mode, "seed": seed,
                "verified_full_success": False, "verified_grasp_stage": True,
                "label": "Grasp/lift stage success only; not a full pick-to-basket success",
                "result": result, "source": str(source), "source_sha256": digest(source),
                "clip_begin_s": begin, "clip_end_s": end, "exports": exported, "official_score": False}
    path = destination / f"{stem}.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("auto", "oracle"), required=True)
    parser.add_argument("--item", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.group, args.seed, args.mode, args.item, args.variant, args.output), flush=True)
