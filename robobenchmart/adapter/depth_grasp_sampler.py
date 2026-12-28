"""An explicitly versioned, bounded DDIM path for the depth controller."""
import numpy as np


BOUNDED_DDIM = dict(start_timestep=95, denoise_steps=20, normalized_clean_clip=3.)


def sampling_steps(config):
    return np.linspace(config["start_timestep"], 0, config["denoise_steps"], dtype=int).tolist()


def ddim_update(z, eps, alpha, next_alpha, clip=None):
    clean = (z - (1 - alpha).sqrt() * eps) / alpha.sqrt()
    if clip is not None:
        clean = clean.clamp(-clip, clip)
        # Keep noise and the clipped clean estimate consistent with the same z.
        eps = (z - alpha.sqrt() * clean) / (1 - alpha).sqrt()
    if next_alpha is None:
        return clean
    return next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * eps
