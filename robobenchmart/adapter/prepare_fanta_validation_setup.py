"""Export legacy Fanta preparation only, with explicit identity for strict replay."""
import json
from pathlib import Path

import numpy as np


def main():
    root=Path(__file__).resolve().parent
    source=root/"data/fanta_100/split_manifest.json"
    manifest=json.loads(source.read_text())
    output=root/"data/fanta_100/validation_preparation_v2"
    output.mkdir(exist_ok=True)
    scene=str((Path.home()/"robot/RoboBenchMart/demo_envs/pick_to_basket").resolve())
    for entry in manifest["validation"]["episodes"]:
        original=entry["npz"]
        with np.load(original,allow_pickle=False) as data:
            if int(data["seed"])!=entry["seed"]:
                raise ValueError("Seed mismatch")
            actions=data["setup_actions"]
            if actions.ndim!=2 or actions.shape[1]!=13 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("Invalid setup")
        path=output/f"seed_{entry['seed']:06d}_setup.npz"
        np.savez_compressed(path,seed=entry["seed"],env_id="PickToBasketContFantaEnv",scene_dir=scene,
                            setup_actions=actions,target_actor=entry["attempt"]["target_actor"])
        entry.update(npz=str(path),source_demonstration=original)
    manifest["validation_use"]="matched preparation for independent closed-loop evaluation; no expert task actions supplied"
    (output/"split_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(output/"split_manifest.json",flush=True)


if __name__=="__main__":
    main()
