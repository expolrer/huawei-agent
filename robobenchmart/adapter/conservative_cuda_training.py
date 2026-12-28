"""Opt-in CUDA backend workaround, without changing policy architecture."""
import os
import runpy
from pathlib import Path


def configure_backends():
    import torch

    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = False
    print("CUDA_BACKENDS mha_fastpath=false flash_sdp=false efficient_sdp=false math_sdp=true", flush=True)


if __name__ == "__main__":
    import sys

    configure_backends()
    dex = Path(os.environ.get("DEXGRASPVLA_ROOT", str(Path.home() / "robot/dexgraspvla")))
    sys.path.insert(0, str(dex))
    runpy.run_path(str(dex / "train.py"), run_name="__main__")
