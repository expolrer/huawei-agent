"""Inference entry point for selected weights on an existing offline controller root."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--variant', choices=['scratch_latest', 'scratch_best', 'warm_best'], required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / 'control'))
    from portable_controller import load_controller, prepare_observation
    import json
    import numpy as np
    import torch
    torch.set_num_threads(2)
    model, progress = load_controller(args.root, args.variant, args.device)
    report = {'variant': args.variant, 'progress': progress, 'strict_load': True}
    if args.input or args.smoke:
        if args.input:
            with np.load(args.input, allow_pickle=False) as data:
                obs = prepare_observation(data['head_rgb'], data['wrist_rgb'],
                                          data['head_mask'], data['joint'], args.device)
        else:
            obs = prepare_observation(np.zeros((256, 256, 3), np.uint8),
                                      np.zeros((256, 256, 3), np.uint8),
                                      np.ones((256, 256), np.uint8), np.zeros(8, np.float32), args.device)
        with torch.inference_mode():
            action = model.predict_action(obs)
        assert tuple(action.shape) == (1, 32, 8) and torch.isfinite(action).all()
        report.update(action_shape=list(action.shape), finite=True)
        if args.output:
            np.savez_compressed(args.output, action=action.detach().cpu().numpy())
    print(json.dumps(report))


if __name__ == '__main__':
    main()
