"""Exported-controller oracle diagnostic: no Qwen, SAM or Cutie initialization."""
import argparse
from pathlib import Path

import numpy as np

import latest_controller_server
from fetch_policy_server import FullModel, ControllerModel, ModelServer
from verified_video_metrics import mask_box


def validate_oracle_mask(mask, rgb):
    value = np.asarray(mask)
    if value.dtype != np.uint8 or value.shape != rgb.shape[:2] or not np.isin(value, [0, 1]).all():
        raise ValueError('Expected a binary uint8 GT mask aligned with the current head RGB')
    return value.copy()


class OracleController(FullModel):
    def __init__(self, checkpoint, device):
        latest_controller_server.initialize_controller(self, checkpoint, 'left', device, 4)
        self.current_mask = None
        self.frame_index = 0
        self.deterministic_actions = True

    def reset(self):
        ControllerModel.reset(self)
        self.current_mask = None
        self.frame_index = 0

    def update_obs(self, observation):
        ControllerModel.update_obs(self, observation)
        self.current_mask = validate_oracle_mask(observation['oracle_mask'], self._head_rgb())
        self.frame_index += 1

    def get_action(self):
        if self.current_mask is None:
            raise RuntimeError('Current-frame oracle mask is required')
        return ControllerModel.get_action(self)

    def get_target_debug(self):
        return dict(bbox=mask_box(self.current_mask),
                    mask=None if self.current_mask is None else self.current_mask.copy(),
                    initialization_failed=False, frame_index=self.frame_index)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    model = OracleController(args.checkpoint.resolve(), args.device)
    print('ORACLE_CONTROLLER_READY; privileged per-frame GT; no visual frontend loaded', flush=True)
    ModelServer(model, host='127.0.0.1', port=args.port).start()
