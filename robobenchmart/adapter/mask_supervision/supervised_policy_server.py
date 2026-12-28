"""Opt-in deployment of the supervised frontend; no simulator truth accepted."""
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import torch
import cv2
from PIL import Image

ROOT = Path(os.environ.get('FETCH_PROJECT_ROOT', Path.home() / 'robot/robobenchmart-dexgraspvla'))
sys.path.insert(0, str(ROOT))
import latest_controller_server
import fetch_policy_server as original
from grounding_v3 import ReferenceGrounder, image_url, SUPPORTED_PRODUCTS
from grounding_contract import grounding_prompt, parse_grounding


class SupervisedGrounder(ReferenceGrounder):
    def locate_candidates(self, rgb, product, reference, templates, gripper_pixel=None):
        if gripper_pixel is None:
            raise ValueError('Calibrated observable gripper projection is required')
        height, width = rgb.shape[:2]
        point = np.asarray(gripper_pixel, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('Invalid gripper projection')
        content = [dict(type='text', text=grounding_prompt(product, point * [1000/width, 1000/height])),
                   dict(type='image_url', image_url=dict(url=image_url(reference))),
                   dict(type='image_url', image_url=dict(url=image_url(rgb)))]
        result = parse_grounding(json.dumps(self.request(content)))
        if result['visible'] is not True:
            raise ValueError('Supervised planner abstained: no unique observable target')
        result['foreground_points'] = [(np.asarray(result['point_2d']) * [width/1000, height/1000]).tolist()]
        result['version'] = 'mask_supervised_v1'
        return result


class SupervisedFetchModel(original.FetchModel):
    def __init__(self, args):
        version = Path(os.environ['MASK_SUPERVISED_VERSION']).resolve()
        if args.mask_mode != 'auto' or args.grounding_v3_item not in SUPPORTED_PRODUCTS:
            raise ValueError('Supervised frontend requires auto mode and explicit supported product')
        release = json.loads((version / 'release.json').read_text())
        if not release.get('approved_for_closed_loop', False):
            raise ValueError('Frontend has not passed the separate perception validation gate')
        endpoint=args.planner_base_url.rstrip('/').removesuffix('/v1')+'/frontend_manifest'
        with urlopen(endpoint,timeout=15) as stream:
            identity=json.load(stream)
        if identity!=release['qwen_identity']:
            raise ValueError('Serving Qwen base/adapter/processor identity differs from release')
        # Bypass legacy template retrieval; this frontend learns direct instance grounding.
        legacy_catalog=args.grounding_v3_catalog
        args.grounding_v3_catalog=None
        try:
            super().__init__(args)
        finally:
            args.grounding_v3_catalog=legacy_catalog
        self.grounding_v3_catalog=version/'data/grounding/references'
        self.rgb_product=SUPPORTED_PRODUCTS[args.grounding_v3_item]
        self.rgb_templates=[]
        for name, path in [('sam', Path(args.sam_checkpoint)), ('cutie', version / 'cutie/best.pth')]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != release['sha256'][name]:
                raise ValueError('Released weights changed: ' + name)
        self.cutie.load_state_dict(torch.load(version / 'cutie/best.pth', map_location=self.device, weights_only=True), strict=True)
        self.cutie.eval()
        self.processor.clear_memory()
        self.processor.max_internal_size = 256
        reference = version / 'data/grounding/references' / (args.grounding_v3_item + '.png')
        self.rgb_reference = np.asarray(Image.open(reference).convert('RGB'))
        self.rgb_grounder = SupervisedGrounder(args.planner_base_url, model='mask-supervised-qwen')
        self._record('supervised_frontend', version='mask_supervised_v1', runtime_truth_inputs=False)

    def _cutie_step(self, rgb, initial_mask=None):
        # Keep temporal inference at the same resolution as the supervised clips.
        if initial_mask is not None:
            initial_mask = cv2.resize(initial_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return original.FullModel._cutie_step(self, rgb, initial_mask)

    def _start_target(self):
        native = np.asarray(self.observation['planner_rgb'])
        result = self.rgb_grounder.locate_candidates(native, self.rgb_product, self.rgb_reference,
                    self.rgb_templates, self.observation['additional_info']['gripper_pixel'])
        h,w = native.shape[:2]
        head=self._head_rgb()
        hh,ww=head.shape[:2]
        box = np.asarray(result['bbox_2d']) * [ww,hh,ww,hh] / 1000
        points = np.asarray(result['point_2d'], dtype=np.float32)[None] * [ww/1000,hh/1000]
        with torch.inference_mode():
            self.predictor.set_image(head)
            masks, _, _ = self.predictor.predict(box=box, point_coords=points,
                point_labels=np.ones(len(points),dtype=np.int32), multimask_output=False)
            self.predictor.reset_image()
        mask = masks[0].astype(np.uint8)
        if not mask.any():
            raise ValueError('Supervised SAM returned an empty target')
        self.current_mask = self._cutie_step(self._head_rgb(), mask)
        self._record('planner_target', normalized_bbox=result['bbox_2d'],
                     bbox=(np.asarray(result['bbox_2d'])*[ww,hh,ww,hh]/1000).tolist(),
                     grounding_details=result)
        self._record_dual_mask()
        self._record('sam_cutie_initialized',sam_area=int(mask.sum()),tracked_area=int(self.current_mask.sum()))


if __name__ == '__main__':
    original.FetchModel = SupervisedFetchModel
    original.main()
