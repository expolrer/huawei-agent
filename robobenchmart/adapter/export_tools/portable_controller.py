"""Offline Fetch-controller inference, independent of training data and the planner."""
import argparse
import json
from pathlib import Path
import sys


def load_controller(root, variant, device='cpu'):
    import hydra
    import torch
    from omegaconf import OmegaConf
    root = Path(root).resolve()
    for directory in ['project', 'dexgraspvla', 'control']:
        sys.path.insert(0, str(root / directory))
    payload = torch.load(root / 'deployment' / variant / 'model.pt', map_location='cpu', weights_only=True)
    cfg = OmegaConf.create(payload['policy_config'])
    cfg.obs_encoder.model_config.head.local_weights_path = str(root / 'cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
    cfg.obs_encoder.model_config.wrist.local_weights_path = str(root / 'cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth')
    original = torch.hub.load
    def offline(repo, name, *args, **kwargs):
        if repo != 'facebookresearch/dinov2:main':
            raise ValueError('Unexpected network repository')
        kwargs.pop('force_reload', None)
        kwargs.pop('trust_repo', None)
        return original(str(root / 'cache/torch/hub/facebookresearch_dinov2_main'), name,
                        *args, source='local', **kwargs)
    torch.hub.load = offline
    try:
        model = hydra.utils.instantiate(cfg)
    finally:
        torch.hub.load = original
    model.load_state_dict(payload['state_dict'], strict=True)
    model.to(device).eval()
    return model, payload['progress']


def prepare_observation(head_rgb, wrist_rgb, head_mask, joint, device='cpu'):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    images = {}
    for key, image in [('head_rgbm', head_rgb), ('wrist_rgb', wrist_rgb)]:
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError('Images must be HWC RGB uint8, not BGR')
        value = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).to(device).float()[None] / 255
        images[key] = functional.interpolate(value, (518, 518), mode='bilinear', align_corners=False)
    mask = np.asarray(head_mask)
    if mask.shape != np.asarray(head_rgb).shape[:2] or not np.isin(mask, [0, 1, 255]).all():
        raise ValueError('Mask must align with head RGB, with values 0/1 or 0/255')
    mask = torch.from_numpy(np.ascontiguousarray(mask > 0)).to(device).float()[None, None]
    images['head_rgbm'] = torch.cat([images['head_rgbm'], functional.interpolate(mask, (518, 518), mode='nearest')], dim=1)
    state = torch.as_tensor(np.asarray(joint), dtype=torch.float32, device=device)
    if state.shape != (8,) or not torch.isfinite(state).all():
        raise ValueError('Eight finite Fetch state entries are required, in the original training order')
    return {**{key: value[:, None] for key, value in images.items()}, 'robot_state': state[None, None]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--variant', choices=['scratch', 'warm'], required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(2)
    model, progress = load_controller(args.root, args.variant, args.device)
    report = {'variant': args.variant, 'progress': progress, 'strict_load': True}
    if args.input or args.smoke:
        if args.input:
            with np.load(args.input, allow_pickle=False) as data:
                obs = prepare_observation(data['head_rgb'], data['wrist_rgb'], data['head_mask'], data['joint'], args.device)
        else:
            obs = prepare_observation(np.zeros((256, 256, 3), np.uint8), np.zeros((256, 256, 3), np.uint8),
                                      np.ones((256, 256), np.uint8), np.zeros(8, np.float32), args.device)
        with torch.inference_mode():
            actions = model.predict_action(obs)
        assert tuple(actions.shape) == (1, 32, 8) and torch.isfinite(actions).all()
        report.update(action_shape=list(actions.shape), finite=True)
        if args.output:
            np.savez_compressed(args.output, action=actions.detach().cpu().numpy())
    print(json.dumps(report))


if __name__ == '__main__':
    main()
