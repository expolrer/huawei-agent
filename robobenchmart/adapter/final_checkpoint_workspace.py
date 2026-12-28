"""Save a synchronous final checkpoint and explicit run completion metadata."""

import json
from pathlib import Path

from omegaconf import OmegaConf

from controller.workspace.train_dexgraspvla_controller_workspace import (
    TrainDexGraspVLAControllerWorkspace,
)
from warm_start_fanta_workspace import WarmStartFantaWorkspace


class FinalCheckpointMixin:
    def save_checkpoint(self, path=None, *args, **kwargs):
        if (path is not None and Path(path).parent.name == "epoch_checkpoints"
                and not OmegaConf.select(self.cfg, "training.save_milestone_copies", default=True)):
            print("SKIPPED_EXTRA_MILESTONE_COPY " + str(path), flush=True)
            return str(path)
        return super().save_checkpoint(path, *args, **kwargs)

    def run(self):
        super().run()
        if self._saving_thread is not None:
            self._saving_thread.join()
        output = Path(self.output_dir)
        checkpoint = output / "checkpoints" / "final.ckpt"
        self.save_checkpoint(path=checkpoint, use_thread=False)
        source_epochs = int(OmegaConf.select(self.cfg, "completed_source_epochs", default=0))
        summary = {
            "final_checkpoint": str(checkpoint),
            "completed_run_epochs": int(self.epoch),
            "completed_source_epochs": source_epochs,
            "total_completed_epochs": source_epochs + int(self.epoch),
            "global_step": int(self.global_step),
            "initial_weights": OmegaConf.select(self.cfg, "fanta_init_checkpoint"),
            "optimizer_restart": bool(OmegaConf.select(self.cfg, "optimizer_restart", default=False)),
            "resume_checkpoint": OmegaConf.select(self.cfg, "training.resume_checkpoint_path"),
            "random_state_restored": False,
        }
        temporary = output / "training_complete.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(output / "training_complete.json")
        print("FINAL_CHECKPOINT " + json.dumps(summary), flush=True)


class FinalWarmStartWorkspace(FinalCheckpointMixin, WarmStartFantaWorkspace):
    pass


class FinalScratchWorkspace(FinalCheckpointMixin, TrainDexGraspVLAControllerWorkspace):
    pass
