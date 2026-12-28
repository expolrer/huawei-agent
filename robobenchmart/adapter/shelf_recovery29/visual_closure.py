"""Visual geometry and commands for the fixed-station Fetch gripper."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def cola_visual_grasp_candidates(origin, axis, radius, height, points, *, alternate_contacts=False):
    """Vary the tool at the RGB-D-derived base-side grip, not the scene."""
    from pregrasp_check import round_approaches

    if alternate_contacts:
        offsets = (-.087, -.091, -.099, -.103, -.095)
        angles = (-56., -60., -52.)
        orientations = ((0., 10.), (0., 14.), (0., 6.), (5., 10.), (-5., 10.))
        jaw_sides = (1.,)
    else:
        offsets = (-.095,)
        angles = (-48., -56.)
        orientations = ((0., 10.), (0., -10.), (0., 18.), (0., -18.),
                        (10., 0.), (-10., 0.), (10., 10.), (-10., -10.))
        jaw_sides = (1., -1.)
    for lean, roll in orientations:
        for waypoint in round_approaches(origin, axis, radius, height, points,
                                        offsets=offsets, angles=angles, jaw_sides=jaw_sides, body_lean_deg=lean):
            if (alternate_contacts and waypoint["offset_m"] == -.095 and waypoint["angle_deg"] == -56.
                    and lean == 0. and roll == 10.):
                continue
            basis = np.asarray(waypoint["basis"])
            basis = Rotation.from_rotvec(np.deg2rad(roll) * basis[:, 0]).as_matrix() @ basis
            yield dict(waypoint, basis=basis.tolist(), tool_roll_deg=roll)


@dataclass(frozen=True)
class PadEnvelope:
    center_range_m: tuple[float, float]
    center_m: float
    contact_range_m: tuple[float, float]


def measure_pad_envelope(vertices, palm_from_payload, roll_degrees):
    """Bound the midline and first pad contact over candidate axial rolls.

    Vertices use the catalog object's bottom-origin frame. The crop describes
    the inner faces of the archived Fetch finger pads, in the palm frame.
    """
    vertices = np.asarray(vertices, dtype=float)
    pose = np.asarray(palm_from_payload, dtype=float)
    rolls = np.asarray(roll_degrees, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3
            or pose.shape != (4, 4) or rolls.ndim != 1 or not len(rolls)
            or not all(np.isfinite(a).all() for a in (vertices, pose, rolls))
            or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) <= 0.):
        raise ValueError("invalid catalog points or rigid palm transform")

    centers = []
    contacts = []
    for roll in Rotation.from_euler("z", rolls, degrees=True).as_matrix():
        rotation = pose[:3, :3] @ roll
        points = vertices @ rotation.T + pose[:3, 3]
        in_pads = ((np.abs(points[:, 0]) <= .014)
                   & (points[:, 2] >= -.024) & (points[:, 2] <= .026))
        if np.count_nonzero(in_pads) < 12:
            raise ValueError("a roll candidate has insufficient catalog surface in the pads")
        closing = points[in_pads, 1]
        low, high = float(closing.min()), float(closing.max())
        if not low < 0. < high:
            raise ValueError("the object does not lie between both pads")
        centers.append((low + high) / 2.)
        contacts.extend((-low, high))
    return PadEnvelope((min(centers), max(centers)), float(np.median(centers)),
                       (min(contacts), max(contacts)))


def bounded_mimic_close(envelope, previous_action, measured_jaws_m, dt):
    """Build a gentle position ramp; the runtime still has to guard and verify it."""
    measured = np.asarray(measured_jaws_m, dtype=float)
    lower, upper = envelope.contact_range_m
    previous = .02 + .03 * previous_action
    terminal = lower - .00055
    if (measured.shape != (2,) or not np.isfinite(measured).all()
            or not np.isfinite([previous, lower, upper, dt]).all()
            or not -1. <= previous_action <= 1. or not 0. < dt <= .1
            or max(abs(x) for x in envelope.center_range_m) > .001
            or not 0. <= upper - lower <= .0019
            or not .025 <= terminal < upper < previous
            or not .030 <= previous <= .050001 or np.max(np.abs(measured - previous)) > .002):
        raise ValueError("visual bounds or measured jaw state do not admit closure")
    # Keep the proven step size and speed bounds when the control period changes.
    step = min(.00035, .007 * dt)
    intervals = int(np.ceil((previous - terminal) / step))
    if intervals > 360:
        raise ValueError("bounded closure exceeds the command budget")
    positions = np.r_[np.linspace(previous, terminal, intervals + 1), np.full(14, terminal)]
    return (positions - .02) / .03


class EncoderLimitedClose:
    """Approach the RGB-D contact bracket, then limit command/encoder deflection."""

    def __init__(self, previous_action, pad_hypotheses, dt):
        self.position_m = .02 + .03 * previous_action
        pads = np.asarray(pad_hypotheses, dtype=float)
        if (pads.shape != (3, 2) or not np.isfinite(pads).all()
                or not .025 <= np.min(pads) <= np.max(pads) <= .048
                or not np.isfinite([self.position_m, dt]).all()
                or not np.max(pads) + .0025 < self.position_m <= .050001 or not 0. < dt <= .1):
            raise ValueError("encoder closure requires three checked pad widths and an open jaw")
        self.slow_mark_m = np.max(pads) + .0025
        self.floor_m = np.max(pads) - .0014
        self.fast_step_m = min(.00035, .007 * dt)
        self.fine_step_m = min(.00005, .001 * dt)
        self.latched = False

    def advance(self, measured_jaws_m):
        measured = np.asarray(measured_jaws_m, dtype=float)
        if measured.shape != (2,) or not np.isfinite(measured).all():
            raise ValueError("invalid measured jaw state during encoder-limited closure")
        deflection = measured - self.position_m
        if np.max(np.abs(deflection)) > .0015:
            raise ValueError("jaw deflection exceeded the encoder closure bound")
        if self.latched or np.min(deflection) >= .00065:
            self.latched = True
        elif self.position_m > self.slow_mark_m:
            self.position_m = max(self.slow_mark_m, self.position_m - self.fast_step_m)
        elif self.position_m <= self.floor_m + 1e-9:
            raise ValueError("no bilateral encoder deflection inside the checked pad bracket")
        else:
            self.position_m = max(self.floor_m, self.position_m - self.fine_step_m)
        return float((self.position_m - .02) / .03), self.latched
