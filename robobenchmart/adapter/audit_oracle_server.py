"""Controller-only oracle server for a known-model closed-loop positive control."""

import argparse
import sys
from pathlib import Path

import numpy as np

DEX = Path.home() / "robot/dexgraspvla"
sys.path.insert(0, str(DEX))
sys.path.insert(0, str(DEX / "scripts"))
from dexgraspvla_full_robotwin_policy import Model as FullModel
from dexgraspvla_robotwin_policy import Model as ControllerModel, ModelServer


class OracleModel(FullModel):
    def __init__(self, checkpoint):
        ControllerModel.__init__(self, checkpoint, "left", "cuda:0", 4)
        self.current_mask = None
        self.deterministic_actions = True

    def reset(self):
        ControllerModel.reset(self)
        self.current_mask = None

    def update_obs(self, observation):
        ControllerModel.update_obs(self, observation)
        self.current_mask = np.asarray(observation["oracle_mask"], dtype=np.uint8)

    def get_action(self):
        return ControllerModel.get_action(self)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19082)
    args = parser.parse_args()
    model = OracleModel(args.checkpoint.resolve())
    print("BASELINE_ORACLE_SERVER_READY", flush=True)
    ModelServer(model, host="127.0.0.1", port=args.port).start()
