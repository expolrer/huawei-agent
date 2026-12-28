"""Isolated RGB instance frontend; never overwrite the diagnostic baseline."""
import cv2
import numpy as np
import torch

import latest_controller_server  # Strict exported-controller initialization.
import fetch_policy_server as original
from fetch_rgb_guarded_policy_server import RGBGuardedFetchModel
from instance_grounding_v4 import InstanceGrounder,VERSION,segment_instance
from rgb_tracking_guard import motion_proposal,overlap,positive_points
from verified_video_metrics import mask_box


class InstanceFetchModel(RGBGuardedFetchModel):
    def __init__(self,args):
        self.previous_rgb=None
        self.previous_mask=None
        super().__init__(args)
        if self.mask_mode=='auto' and self.grounding_v3_item=='fanta':
            self.rgb_grounder=InstanceGrounder(args.planner_base_url)
        self._record('instance_frontend',version=VERSION,runtime_truth_inputs=False)

    def reset(self):
        self.previous_rgb=None
        self.previous_mask=None
        return super().reset()

    def _start_target(self):
        if self.mask_mode!='auto' or self.grounding_v3_item!='fanta':
            return super()._start_target()
        native=np.asarray(self.observation['planner_rgb'])
        result=self.rgb_grounder.locate_candidates(native,self.rgb_product,self.rgb_reference,self.rgb_templates,
                  self.observation['additional_info']['gripper_pixel'])
        h,w=native.shape[:2];box=np.asarray(result['bbox_2d'])*[w,h,w,h]/1000
        head=self._head_rgb();hh,ww=head.shape[:2]
        self._record('planner_target',instruction=self.task_prompt,normalized_bbox=result['bbox_2d'],
                     bbox=(np.asarray(result['bbox_2d'])*[ww,hh,ww,hh]/1000).tolist(),grounding_details=result)
        with torch.inference_mode():
            mask=segment_instance(self.predictor,native,box,result['foreground_points'],result['negative_points'])
        self.current_mask=self._cutie_step(head,mask)
        self._record('sam_cutie_initialized',sam_area=int(mask.sum()),tracked_area=int(self.current_mask.sum()))

    def _cutie_step(self,rgb,initial_mask=None):
        if self.mask_mode!='auto' or self.grounding_v3_item!='fanta':
            return super()._cutie_step(rgb,initial_mask)
        native=np.asarray(self.observation['planner_rgb'])
        tracked=original.FullModel._cutie_step(self,native,initial_mask)
        selected=tracked;strategy='cutie';agreement=None
        if initial_mask is not None:
            selected=np.asarray(initial_mask,dtype=np.uint8);strategy='initial_instance_sam'
        elif self.previous_rgb is not None and self.previous_mask is not None:
            motion=motion_proposal(self.previous_rgb,self.previous_mask,native)
            if motion is not None:
                agreement=overlap(tracked,motion['mask'])
                if agreement<.4 and motion['photometric_error']<.1:
                    points=positive_points(motion['stable_pixels']);box=mask_box(motion['mask'])
                    if points is not None and box is not None:
                        try:
                            with torch.inference_mode():
                                refined=segment_instance(self.predictor,native,box,points)
                            if overlap(refined,motion['mask'])>=.4:
                                selected=refined;strategy='rgb_motion_sam_reanchor'
                                self.processor.clear_memory()
                                original.FullModel._cutie_step(self,native,selected)
                        except (ValueError,RuntimeError) as exc:
                            if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                            self._record('instance_refresh_abstained',reason=repr(exc))
        self.previous_rgb=native.copy();self.previous_mask=selected.copy()
        self._record('instance_tracking',strategy=strategy,flow_iou=agreement,area=int(selected.sum()))
        return cv2.resize(selected,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)


if __name__=='__main__':
    original.FetchModel=InstanceFetchModel
    original.main()
