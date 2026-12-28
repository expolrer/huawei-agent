"""Load the published equal-clearance shelf into a separate simulation attempt."""

import copy
import json
import shutil

import numpy as np
import yaml

from full_shelf_recovery_probe import SOURCE_SHA, checked


SHA = {
    "manifest.json": "9470c01771525874ca994d60d37cd8e15988850ee99cfa071309473aa28a3adb",
    "scene/scene_items.csv": SOURCE_SHA["scene/scene_items.csv"],
    "scene/input_config.yaml": "e83f4f0b7f64407bd8d5f93f06312797ccffadc2f9855b4bdc3bd53dc67dc9fd",
    "scene/layout_data_pick_to_basket_1_c018431d_5.json": "67664cebba87ffa67b031af42311d37d2eebdb7d5aeb812096a63e973ae2747b",
    "scene/pick_to_basket_1_c018431d_5_mixed_shelf.json": "eb510037c19244dd2017c74d6a2143206b2d99bc73aa1a651fae0787e2fb7a99",
    "scene/shelf_metal_lateral_gap2.glb": "490f8dcaf874adb26fbf55c27ec1dc28add40d1ad3ad2eca880ff2db3e90c76f",
}
WIDE_MESH_NAME = "shelf_metal_lateral_gap2.glb"


class VerifiedShelf:
    def __init__(self, root, front):
        self.root = root.resolve(strict=True)
        files = {name: checked(self.root / name, digest) for name, digest in SHA.items()}
        manifest = json.loads(files["manifest.json"])
        if (manifest["status"] != "lateral_clearance_verified" or manifest["source_sha256"] != SOURCE_SHA
                or not np.isclose(manifest["uniform_lateral_clearance_m"], .12519, rtol=0., atol=1e-9)
                or manifest["minimum_lateral_deck_edge_clearance_m"] < .12519):
            raise ValueError("shelf release lacks its original geometry proof")
        records = {row["actor"]: row for row in manifest["placement_records"] if row["row"] == 1}
        self.front, self.dx = [], {}
        for row, key in front:
            revised = copy.deepcopy(records[row["actor"]])
            if any(revised[k] != row[k] for k in ("actor", "sku", "level", "column", "row", "yaw_deg")):
                raise ValueError("published shelf remaps a training slot")
            for side in ("collision_min_m", "collision_max_m"):
                revised[side][2] -= manifest["simulation_spawn_lift_m"]
            delta = np.array(revised["collision_min_m"]) - row["collision_min_m"]
            if np.max(np.abs(delta[1:])) > .0002:
                raise ValueError("published shelf changes the recorded depth or height")
            self.front.append((revised, key))
            self.dx[key] = float(delta[0])

    def stage(self, _rbm, scene):
        for filename in SHA:
            if not filename.startswith("scene/"):
                continue
            name = filename.removeprefix("scene/")
            if name not in ("scene_items.csv", "input_config.yaml"):
                source = self.root / filename
                checked(source, SHA[filename])
                shutil.copyfile(source, scene / name)
        # The existing product asset references remain from the current private staging.
        config = scene / "input_config.yaml"
        data = yaml.safe_load(config.read_text())
        variant = copy.deepcopy(data["assets"]["fixtures"]["shelf_metal"])
        variant["asset_file_path"] = str(scene / WIDE_MESH_NAME)
        data["assets"]["fixtures"]["shelf_metal_lateral_gap2"] = variant
        config.write_text(yaml.safe_dump(data, sort_keys=False))

    def profile(self, key, archived, shelf_world):
        shelf_horizontal = shelf_world[:3, 0]
        if abs(shelf_horizontal[2]) > 1e-5:
            raise ValueError("target rack is not level")
        result = copy.deepcopy(archived)
        result["base_world_xyz"] = (
            np.array(archived["base_world_xyz"]) + shelf_horizontal * self.dx[key]).tolist()
        return result
