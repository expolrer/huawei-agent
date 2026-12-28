"""Versioned Slam frontend: RGB motion/appearance retention plus SAM/Cutie."""
import cv2
import numpy as np
import torch

import fetch_policy_server as original
from local_sam_grounding import segment_candidate
from rgb_tracking_guard import motion_proposal, overlap, positive_points
from verified_video_metrics import mask_box


class RGBGuardedFetchModel(original.FetchModel):
    def __init__(self, args):
        self.previous_rgb = None
        self.previous_native_mask = None
        self.guard_frame = 0
        super().__init__(args)
        self._record("tracking_protocol", version="rgb_motion_sam_cutie_v4", applies_to="slam_auto_only",
                     ground_truth_inputs=False)

    def reset(self):
        self.previous_rgb = None
        self.previous_native_mask = None
        self.guard_frame = 0
        return super().reset()

    def _cutie_step(self, rgb, initial_mask=None):
        if self.mask_mode != "auto" or self.grounding_v3_item != "slam" or self.grounding_v3_catalog is None:
            return super()._cutie_step(rgb, initial_mask)
        native = np.asarray(self.observation["planner_rgb"])
        predicted = original.FullModel._cutie_step(self, native, initial_mask)
        selected = predicted
        reason = "cutie"
        proposal = None
        if initial_mask is not None:
            selected = np.asarray(initial_mask, dtype=np.uint8)
            reason = "initial_sam"
        elif self.previous_rgb is not None and self.previous_native_mask is not None:
            proposal = motion_proposal(self.previous_rgb, self.previous_native_mask, native)
            if proposal is not None:
                warped = proposal["mask"]
                if proposal["photometric_error"] < 0.06:
                    # Do not let tracker memory erase an unchanged visible surface.
                    selected = warped
                    reason = "rgb_photometric_retention"
                if proposal["photometric_error"] >= 0.06:
                    points = positive_points(proposal["stable_pixels"])
                    bounds = mask_box(warped)
                    if points is not None and bounds is not None:
                        try:
                            with torch.inference_mode():
                                refined = segment_candidate(self.predictor, native, bounds, points)
                            ratio = float(refined.sum() / max(1, warped.sum()))
                            if 0.3 <= ratio <= 3 and overlap(refined, warped) >= 0.3:
                                selected = refined
                                reason = "rgb_flow_local_sam_refresh"
                        except (ValueError, RuntimeError) as exc:
                            if isinstance(exc, torch.cuda.OutOfMemoryError):
                                raise
                            self._record("tracking_refresh_abstained", reason=repr(exc))
        if reason != "cutie" and overlap(selected, predicted) < 0.7:
            self.processor.clear_memory()
            original.FullModel._cutie_step(self, native, selected)
        self.previous_rgb = native.copy()
        self.previous_native_mask = (selected if selected.any() else (proposal["mask"] if proposal is not None else selected)).copy()
        self.guard_frame += 1
        self._record("rgb_tracking_guard", strategy=reason, area=int(selected.sum()),
                     photometric_error=None if proposal is None else proposal["photometric_error"])
        return cv2.resize(selected, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)


if __name__ == "__main__":
    original.FetchModel = RGBGuardedFetchModel
    original.main()
