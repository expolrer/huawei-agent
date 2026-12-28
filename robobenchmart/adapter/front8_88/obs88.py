"""Stateless, single-tick observations shared by simulation and training."""
import numpy as np

QREF = np.array([.05972461, -.70856285, -.02750861, 2.198219,
                 .02666938, -1.3289231, .01895401], dtype=np.float32)
_GRID = (np.arange(96) + .5) / 96


def _plane(frame, key):
    a = np.asarray(frame[key])
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2 or not a.size:
        raise ValueError(f"{key}: expected HxW or HxWx1, got {a.shape}")
    return a


def _origin(active, side):
    idx = np.flatnonzero(active)
    center = (idx[0] + idx[-1] + 1) // 2 if idx.size else active.size // 2
    return min(max(center - side // 2, 0), active.size - side)


def _camera(frame, camera):
    planes = [_plane(frame, camera + suffix)
              for suffix in ("_depth_fused_mm", "_valid_raw", "_valid_fused")]
    h, w = planes[0].shape
    y = x = 0
    height, width = h, w
    if camera == "head":
        mask = _plane(frame, "head_mask")
        planes.append(mask)
        # Fixed scale preserves apparent object size. No previous-frame state.
        height = width = max(1, min(h, w) // 2)
        y = _origin(mask.any(axis=1), height)
        x = _origin(mask.any(axis=0), width)
    if any(p.shape != (h, w) for p in planes):
        raise ValueError(f"{camera}: sensor planes are not aligned")
    # Sample all channels at identical pixels, including depth discontinuities.
    sample = np.ix_((y + height * _GRID).astype(int), (x + width * _GRID).astype(int))
    out = np.empty((len(planes), 96, 96), dtype=np.float32)
    for i, plane in enumerate(planes):
        values = plane[sample]
        out[i] = values != 0 if i else values
    out[0] *= .001
    out[0][out[2] == 0] = 0
    return out


def encode(frame):
    """Return CHW depth (m), raw/fused validity, optional mask; q-QREF and jaw (m)."""
    state = np.asarray(frame["state"], dtype=np.float32).copy()
    if state.shape != (8,):
        raise ValueError(f"expected state (8,), got {state.shape}")
    state[:7] -= QREF
    return _camera(frame, "head"), _camera(frame, "wrist"), state
