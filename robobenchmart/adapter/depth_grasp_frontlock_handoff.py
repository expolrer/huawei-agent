"""Offline visible-trunk exit witness and explicitly interlocked pick counter."""
import numpy as np

from depth_grasp_frontlock_admission import SlotEnvelope


class PickCounter:
    def __init__(self, *, bind_attempts=False):
        self.removed=0
        self.block=None
        self._bind_attempts=bind_attempts
        self._active=None
        self._seen=set()

    def begin(self, row, attempt):
        if (not self._bind_attempts or self.block is not None or self.removed>=3
                or self._active is not None or type(row) is not int or row!=self.removed+1
                or not isinstance(attempt,str) or not attempt or attempt in self._seen):
            raise ValueError("Expected a fresh attempt for the current front item")
        self._active=attempt
        self._seen.add(attempt)

    def reject(self, attempt, reason):
        if self._active is None or attempt!=self._active:
            return False
        self._active=None
        self.block=reason
        return True

    def resolve(self, *, admitted, terminal_witness, independently_verified_exit,
                visual_attempt=None, exit_attempt=None):
        if self.block is not None or self.removed>=3:
            return False
        if self._bind_attempts:
            # Neither sensor evidence nor release feedback may retire a different pick.
            if self._active is None or self._active!=visual_attempt or self._active!=exit_attempt:
                return False
            self._active=None
        for passed,reason in ((admitted,"initial_identity_not_confirmed"),
                              (terminal_witness,"no_terminal_visual_exit"),
                              (independently_verified_exit,"no_independent_exit_confirmation")):
            if not passed:
                self.block=reason
                return False
        self.removed+=1
        return True


def observe_pick(blind_frames, wrist_xy, single_finger_m, envelope, confirmed_removed):
    """Input contains only camera hypotheses/support counts and measured encoders."""
    wrist=np.asarray(wrist_xy,float)
    opening=2*np.asarray(single_finger_m,float)
    n=len(blind_frames)
    if (not n or wrist.shape!=(n,2) or opening.shape!=(n,) or not np.isfinite(wrist).all()
            or not np.isfinite(opening).all() or not isinstance(envelope,SlotEnvelope)):
        raise ValueError("Missing synchronized witness inputs")
    admission=envelope.admit(blind_frames[0][0][1] if blind_frames[0][0] is not None else None,confirmed_removed)
    diameter=envelope.diameter_m
    motion=False
    streak=0
    first=None
    start=None
    origin=None
    labels=[]
    for i,(hyp,counts) in enumerate(blind_frames):
        if (hyp is None or len(counts)!=2 or min(counts)<8 or admission!="depth_consistent"
                or not .55*diameter<=opening[i]<=1.15*diameter):
            streak=0
            motion=False
            start=origin=None
            labels.append(False)
            continue
        x,y,r=map(float,hyp)
        xy=np.array([x,y])
        if not np.isfinite(hyp).all() or not .023<=r<=.052:
            raise ValueError("Invalid measured cylinder")
        if start is None or np.linalg.norm((xy-origin)-(wrist[i]-wrist[start]))>.015:
            # Accumulate fresh evidence only; cable/camera motion is not proof of holding.
            start,origin=i,xy
            motion=False
            streak=0
        if origin[1]-y>=diameter*.5 and wrist[start,1]-wrist[i,1]>=diameter*.5:
            motion=True
        # Use the larger measured/catalogue radius, plus a nonzero sensor allowance.
        clear=y+max(r,diameter*.5)+.005<=-.017
        streak=streak+1 if motion and clear else 0
        witness=streak>=6
        labels.append(witness)
        if witness and first is None:
            first=i
    return dict(admission=admission,first_witness_frame=first,terminal_witness=labels[-1],witness=labels)
