"""Development branch for the visible label on the flat bottle at station 30."""
import numpy as np
from skill_path96 import READY_Q16, fk, hi, lo, orientation, rx, solve


def label_side(frames):
    crop = np.asarray(frames[-3:], dtype=np.int16)[:, 101:114, 107:149]
    assert crop.shape == (3, 13, 42, 3)
    r, g, b = crop.transpose(3, 0, 1, 2)
    purple = ((r > g + 20) & (b > g + 10)).sum((1, 2))
    white = (crop.min(-1) > 145).sum((1, 2))
    if np.all((purple >= 260) & (white < 280)):
        return 'front'
    if np.all((purple >= 70) & (purple < 165) & (white > 355)):
        return 'back'
    return 'ambiguous'


def reverse_upright(steps, grip_y):
    # The original wrist branch points -X up only for the forward turn.
    assert len(steps) == 28 and .02 < grip_y < .04
    assert [s[0] for s in steps[21:]] == ['turn','insert','insert','place','release','withdraw','withdraw']
    result = list(steps[:14])
    prev = result[-1][1]
    errors = []
    for i in range(14, 28):
        phase, original, gap, duration, _ = steps[i]
        p = fk(original)[:3, 3].copy()
        if i >= 26:
            p = fk(steps[25][1])[:3, 3] + [-.060 if i == 26 else -.112, -.010, 0.]
        if i >= 23:
            p[2] -= 2 * grip_y
        f = min(1., (i - 13) / 8.)
        a = np.interp(i, [13,15,17,19,21,23,25,26,27], [0,-.115,-.29,-.455,-.57,-.34,-.28,-.41,-.54])
        desired = orientation(f, side=-1) @ rx(a)
        seed = prev.copy()
        seed[2] = np.interp(i, [13,15,17,19,21,23,27], [.39,.07,-.4,-.94,-1.3,-1.32,-1.36])
        q, dist, angle = solve(p, desired, seed, .002, 70)
        errors.append((1000 * dist, np.degrees(angle)))
        result.append((phase, q, gap, max(duration, .95 * abs(q-prev).max()), dist))
        prev = q
    joints = np.array([READY_Q16[:7], *[row[1] for row in result]])
    if not (np.max(errors, axis=0) < [.5, .5]).all() or not ((joints >= lo) & (joints <= hi)).all():
        raise ValueError('reverse wrist IK or limits')
    return result, np.asarray(errors)
