"""Load exported controller-only weights into the existing Qwen/SAM/Cutie server."""
from pathlib import Path
import sys

import hydra
from omegaconf import OmegaConf
import torch

import fetch_rgb_guarded_policy_server as guarded


def initialize_controller(self, checkpoint, side, device, chunk_size):
    if side != 'left' or not 1 <= chunk_size <= 32:
        raise ValueError('This export is the fixed Fetch left-arm 7+1 controller')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = OmegaConf.create(payload['policy_config'])
    for view in ['head', 'wrist']:
        cfg.obs_encoder.model_config[view].local_weights_path = None
    original = torch.hub.load

    def offline(repo, model, *args, **kwargs):
        if repo != 'facebookresearch/dinov2:main':
            raise ValueError('Unexpected hub repository')
        kwargs.pop('force_reload', None)
        kwargs.pop('trust_repo', None)
        kwargs['pretrained'] = False
        return original(str(Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'),
                        model, *args, source='local', **kwargs)

    torch.hub.load = offline
    try:
        self.policy = hydra.utils.instantiate(cfg)
    finally:
        torch.hub.load = original
    self.policy.load_state_dict(payload['state_dict'], strict=True)
    self.policy.to(device).eval()
    self.side = side
    self.device = torch.device(device)
    self.chunk_size = chunk_size
    self.observation = None
    self.deterministic_actions = False
    self._action_query_index = 0
    print('CONTROLLER_EXPORT_STRICT_LOAD', checkpoint, payload['progress'], flush=True)


guarded.original.ControllerModel.__init__ = initialize_controller


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--cpu-check':
        import numpy as np
        torch.set_num_threads(2)
        model = guarded.original.ControllerModel(Path(sys.argv[2]), 'left', 'cpu', 4)
        model.update_obs({'vision': {'cam_head': {'color': np.zeros((256, 256, 3), np.uint8)},
                                    'cam_left_wrist': {'color': np.zeros((256, 256, 3), np.uint8)}},
                          'state': {'left_arm_joint_state': np.zeros(7, np.float32),
                                    'left_ee_joint_state': np.zeros(1, np.float32)}})
        result = model.get_action()
        assert len(result) == 4 and all(np.isfinite(r['left_arm_joint_state']).all() for r in result)
        print('CPU_INFERENCE_PASSED', flush=True)
    else:
        guarded.original.FetchModel = guarded.RGBGuardedFetchModel
        guarded.original.main()
