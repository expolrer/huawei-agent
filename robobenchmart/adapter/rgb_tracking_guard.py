"""RGB-only motion/appearance checks for tiny, initially segmented objects."""
import cv2
import numpy as np


def overlap(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def motion_proposal(previous_rgb, previous_mask, current_rgb):
    mask = np.asarray(previous_mask, dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs) < 12 or previous_rgb.shape != current_rgb.shape:
        return None
    h, w = mask.shape
    margin = max(32, int(max(np.ptp(xs), np.ptp(ys))))
    left, top = max(0, xs.min() - margin), max(0, ys.min() - margin)
    right, bottom = min(w, xs.max() + margin + 1), min(h, ys.max() + margin + 1)
    first = cv2.cvtColor(previous_rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(current_rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(first, second, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    local_mask = mask[top:bottom, left:right] > 0
    vectors = flow[local_mask]
    shift = np.median(vectors, axis=0)
    dispersion = float(np.median(np.linalg.norm(vectors - shift, axis=1)))
    if not np.isfinite(shift).all() or np.linalg.norm(shift) > 48 or dispersion > 8:
        return None
    matrix = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float32)
    warped_mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)
    if not warped_mask.any():
        return None
    warped_rgb = cv2.warpAffine(previous_rgb, matrix, (w, h))
    differences = np.mean(np.abs(current_rgb.astype(np.float32) - warped_rgb.astype(np.float32)), axis=2) / 255
    core = cv2.erode(warped_mask, np.ones((3, 3), np.uint8)) > 0
    if not core.any():
        core = warped_mask > 0
    error = float(np.median(differences[core]))
    stable_pixels = ((differences < 0.18) & (warped_mask > 0)).astype(np.uint8)
    return {"mask": warped_mask, "shift": shift.tolist(), "dispersion": dispersion,
            "photometric_error": error, "stable_pixels": stable_pixels}


def positive_points(mask, maximum=3):
    available = np.asarray(mask, dtype=np.uint8).copy()
    if int(available.sum()) < 5:
        return None
    points = []
    for _ in range(maximum):
        distance = cv2.distanceTransform(available, cv2.DIST_L2, 3)
        _, peak, _, location = cv2.minMaxLoc(distance)
        if peak <= 0:
            break
        points.append(location)
        cv2.circle(available, location, max(2, round(peak)), 0, -1)
    return points or None
