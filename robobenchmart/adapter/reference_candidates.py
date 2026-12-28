"""RGB template proposals from training-only, foreground-masked catalog images."""
import cv2
import numpy as np


def overlap(first, second):
    a, b = np.asarray(first), np.asarray(second)
    extent = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(extent))
    return intersection / max(1.0, float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection))


def propose(rgb, reference_rgba, limit=12):
    rgb = cv2.GaussianBlur(np.asarray(rgb), (3, 3), 0).astype(np.float32) / 255
    proposals = []
    for template_index,reference in enumerate(reference_rgba):
        for scale in (0.75, 0.875, 1.0, 1.125, 1.25):
            size = tuple(max(4, round(n * scale)) for n in reference.shape[1::-1])
            if size[0] >= rgb.shape[1] or size[1] >= rgb.shape[0]:
                continue
            template = cv2.resize(reference[:, :, :3], size)
            template = cv2.GaussianBlur(template, (3, 3), 0).astype(np.float32) / 255
            mask = cv2.resize(reference[:, :, 3], size, interpolation=cv2.INTER_NEAREST)
            eroded = cv2.erode(mask, np.ones((3,3),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if np.count_nonzero(eroded) >= 10:
                mask = eroded
            scores = cv2.matchTemplate(rgb, template, cv2.TM_SQDIFF_NORMED, mask=mask)
            scores[~np.isfinite(scores)] = 1e6
            for _ in range(limit):
                score, _, location, _ = cv2.minMaxLoc(scores)
                if score > 0.45:
                    break
                x, y = location
                box = [x, y, x + size[0], y + size[1]]
                proposals.append({"bbox": box, "rgb_distance": float(score),"template_index":template_index})
                scores[max(0, y-size[1]//2):y+size[1]//2+1,
                       max(0, x-size[0]//2):x+size[0]//2+1] = 1e6
    selected = []
    for candidate in sorted(proposals, key=lambda row: row["rgb_distance"]):
        if all(overlap(candidate["bbox"], old["bbox"]) < 0.35 for old in selected):
            selected.append(candidate)
            if len(selected) == limit:
                break
    return selected


def foreground_points(reference,box):
    x1,y1,x2,y2=map(float,box)
    alpha=reference[:,:,3]>0
    eroded=cv2.erode(alpha.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    ys,xs=np.nonzero(eroded if eroded.any() else alpha)
    if not len(xs):
        raise ValueError("Catalog foreground is empty")
    pixels=np.column_stack((xs,ys))
    lo,hi=np.quantile(pixels,[0.15,0.85],axis=0)
    desired=[(lo+hi)/2,lo,hi,np.array([lo[0],hi[1]]),np.array([hi[0],lo[1]])]
    points=[]
    for point in desired:
        pixel=pixels[np.argmin(np.sum((pixels-point)**2,axis=1))]
        projected=np.array([x1,y1])+(pixel+0.5)/np.array([reference.shape[1],reference.shape[0]])*np.array([x2-x1,y2-y1])
        points.append(projected.tolist())
    return points
