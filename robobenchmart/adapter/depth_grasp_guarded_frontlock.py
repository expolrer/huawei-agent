"""An inventory-gated acquisition for the camera-only round-body tracker."""
import math

from depth_grasp_normal_frontlock import NormalFrontLock


def precontact_admission(envelope, fit, removed):
    decision = envelope.admit(fit[1] if fit is not None else None, removed)
    if decision == "depth_consistent" and (not math.isfinite(fit[0]) or abs(fit[0])>=.032):
        return "outside_target_column"
    return decision


class GuardedFrontLock:
    """One pick only. Supply the count from an independent verified exit ledger."""
    def __init__(self, envelope, height, confirmed_removed):
        self.envelope = envelope
        self.height = height
        self._removed = confirmed_removed
        self._tracker = NormalFrontLock(envelope.diameter_m, height)
        self._locked = False
        self._invalidated = False

    def observe(self, depths, rays, poses, slot, *, precontact=True):
        # Use the stock band until contact; planned withdrawal must leave that band.
        if self._invalidated:
            return "precontact_identity_lost", None, ()
        if self.envelope.admit(None, self._removed) == "unverified_inventory":
            return "unverified_inventory", None, ()
        status, fit, pixels = self._tracker.observe(depths, rays, poses, slot)
        if status != "observed" or (self._locked and not precontact):
            return status, fit, pixels
        admission = precontact_admission(self.envelope,fit,self._removed)
        if admission != "depth_consistent":
            if self._locked:
                # A previously locked identity cannot be recovered by picking a new candidate.
                self._invalidated = True
                return "precontact_identity_lost", None, ()
            # A rejected camera hypothesis must not become the next frame's prior.
            self._tracker = NormalFrontLock(self.envelope.diameter_m, self.height)
            return admission, None, ()
        self._locked = True
        return status, fit, pixels
