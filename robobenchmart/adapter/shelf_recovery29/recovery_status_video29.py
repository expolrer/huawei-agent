"""Build an evidence montage without inventing frames between saved physics checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL = 320
WIDTH = PANEL * 3
HEIGHT = 464
FPS = 30
CAMERAS = (("head_rgb", "LEFT HEAD"), ("right_head_rgb", "RIGHT HEAD"), ("wrist_rgb", "WRIST"))
WINE = "wine_rolled_slide_compat29.eVV41L4e"
CHERRY = "cherry_roll_wrench29.veilkFZR"


def label(frame, text, x, y, scale, color=(236, 240, 244), thickness=1):
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def frame(path, title, stage, detail):
    canvas = np.full((HEIGHT, WIDTH, 3), (28, 25, 20), dtype=np.uint8)
    label(canvas, title, 16, 27, .72, thickness=2)
    label(canvas, "SERVER 29  |  SAVED SIMULATION FRAMES  |  NOT REAL-TIME VIDEO", 17, 50, .47, (191, 196, 202))
    with np.load(path, allow_pickle=False) as data:
        for i, (key, camera) in enumerate(CAMERAS):
            rgb = data[key]
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f"unexpected {key} in {path}")
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            image = cv2.resize(image, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
            canvas[63:383, i * PANEL:(i + 1) * PANEL] = image
            cv2.rectangle(canvas, (i * PANEL + 6, 69), (i * PANEL + 113, 91), (25, 23, 21), -1)
            label(canvas, camera, i * PANEL + 12, 85, .43)
    label(canvas, stage, 16, 414, .62, (104, 204, 255), thickness=2)
    label(canvas, detail, 16, 442, .51)
    return canvas


def frames(root):
    wine = root / WINE / "work"
    cherry = root / CHERRY / "work"
    wine_source = wine / "GenericRedWineBottle_nudge"
    cherry_source = cherry / "CherrySodaCan_cherry_pivot_threshold"
    physical = json.loads((wine / "full_shelf_visual_readback.json").read_text())["trials"][0]["active_view"]
    rolled = physical["inward_roll_steps"]
    push = physical["rolled_slide"]
    if (len(rolled) != 9 or push["status"] != "rolled_slide_guarded_stop"
            or push["motion"]["arm_commands"] != 14 or push["closure_commands"]):
        raise ValueError("the red-wine result does not match the documented episode")
    rows = [
        (wine_source / "upright.npz", "RED WINE BOTTLE", "01  Before disturbance", "Original item position on the shelf.", 1.5),
        (wine_source / "disturbed_080.npz", "RED WINE BOTTLE", "02  Bottle tipped", "The bottle is leaning outward, against the palm.", 2.0),
        (wine_source / "after_inward_roll_04.npz", "RED WINE BOTTLE", "03  Supported righting", "The palm guides the bottle inward while the shelf still supports it.", 1.5),
        (wine_source / "after_inward_roll_09.npz", "RED WINE BOTTLE", "04  6.4 deg inward lean", "Still palm-supported. The bottle base has not returned to its slot.", 2.0),
        (wine_source / "after_rolled_slide.npz", "RED WINE BOTTLE", "05  Guarded stop on inward push", "Stopped at command 14; no inward progress, no release.", 3.0),
        (cherry_source / "upright.npz", "CHERRY SODA CAN", "01  Before disturbance", "Original item position on the shelf.", 1.5),
        (cherry_source / "disturbed_080.npz", "CHERRY SODA CAN", "02  Can tipped", "Target can located from the camera observations.", 2.0),
        (cherry_source / "recipe_before_close.npz", "CHERRY SODA CAN", "03  Open-jaw approach", "Wrist approaches the can; the jaw has not closed yet.", 1.5),
        (cherry_source / "recipe_after_close.npz", "CHERRY SODA CAN", "04  Two-finger hold", "Both fingers contact the can. The can is still supported by the shelf.", 2.5),
        (cherry_source / "cherry_supported_roll_prefix.npz", "CHERRY SODA CAN", "05  Supported roll trial", "The can did not roll upright or return to its slot.", 3.0),
    ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    out = args.out / "recovery_checkpoints29.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("could not open the MP4 encoder")
    expected = 0
    checkpoints = []
    try:
        for source, title, stage, detail, duration in frames(args.audits):
            image = frame(source, title, stage, detail)
            checkpoints.append(dict(start_frame=expected, stage=stage, source=str(source),
                                    sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            for _ in range(round(duration * FPS)):
                writer.write(image)
                expected += 1
            if title == "RED WINE BOTTLE" and stage.startswith("04"):
                cv2.imwrite(str(args.out / "recovery_checkpoints29.jpg"), image)
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(out))
    n = 0
    while True:
        ok, image = reader.read()
        if not ok:
            break
        if image.shape != (HEIGHT, WIDTH, 3):
            raise RuntimeError("decoded image size does not match the export")
        n += 1
    fps = reader.get(cv2.CAP_PROP_FPS)
    reader.release()
    if n != expected or abs(fps - FPS) > .01:
        raise RuntimeError(f"unexpected MP4 decode: {n}/{expected} frames at {fps} fps")
    (args.out / "recovery_checkpoints29.json").write_text(json.dumps(dict(
        replay_kind="saved_physics_checkpoints_not_continuous", frame_count=n, fps=fps,
        checkpoints=checkpoints), indent=2) + "\n", encoding="utf-8")
    print(f"{n} frames, {fps:g} fps, {n / fps:g} seconds")


if __name__ == "__main__":
    main()
