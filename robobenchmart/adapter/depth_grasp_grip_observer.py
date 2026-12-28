"""Causal aperture evidence for an offline grip-hold candidate, not a grasp label."""

from collections import deque
import math


class ApertureHoldCandidate:
    """Use the measured mean finger joint position, not full jaw separation."""

    def __init__(self, *, minimum_m=.018, span_m=.001, command_at_most=-.90, steps=6):
        if (not math.isfinite(minimum_m+span_m+command_at_most) or not 0.<minimum_m
                or not 0.<=span_m<minimum_m or not -1.<=command_at_most<0.
                or type(steps) is not int or steps<2):
            raise ValueError("Invalid offline aperture evidence gate")
        self.minimum_m=minimum_m
        self.span_m=span_m
        self.command_at_most=command_at_most
        self.values=deque(maxlen=steps)
        self.previous=None

    def observe(self, step, command, aperture_m):
        if type(step) is not int or step<=0 or (self.previous is not None and step<=self.previous):
            raise ValueError("Aperture evidence requires increasing control step IDs")
        if self.previous is not None and step!=self.previous+1:
            self.values.clear()
        self.previous=step
        if (not math.isfinite(command) or not math.isfinite(aperture_m)
                or not -1.<=command<=self.command_at_most or aperture_m<self.minimum_m):
            self.values.clear()
            return False
        self.values.append(aperture_m)
        return len(self.values)==self.values.maxlen and max(self.values)-min(self.values)<=self.span_m


class WithdrawalGripLatch:
    """Keep the DiT gripper closed after a causal aperture stall until exit."""

    def __init__(self, *, steps=4):
        self.evidence = ApertureHoldCandidate(steps=steps)
        self.previous = None
        self.latched_at = None
        self.overrides = 0

    def command(self, step, requested, measured_aperture):
        if self.latched_at is None and self.previous is not None:
            if self.evidence.observe(step - 1, self.previous, measured_aperture):
                self.latched_at = step
        effective = min(requested, -.99) if self.latched_at is not None else requested
        self.overrides += int(effective != requested)
        self.previous = effective
        return effective
