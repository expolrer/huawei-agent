"""Reuse the two original feed-tray builders without importing model evaluators."""

import ast
import csv
import hashlib
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


SOURCE_SHA256 = {
    "probe_depth_grasp_gravity_feed.py": "d87b718c4e5b1b5c354650e233a5e87a63431867f36d09827242ab77a0c387c4",
    "probe_cola_guided_feed.py": "215e13e86644beb14e59dea01a75ede7290361d9f603d05923faf8af722a8820",
}


def load_symbols(path, names, supplied):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCE_SHA256[path.name]:
        raise ValueError(f"frozen fixture source SHA256 mismatch: {path.name}")
    tree = ast.parse(data, filename=str(path))
    body = []
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in names:
            if name in found:
                raise ValueError(f"duplicate archived fixture definition: {name}")
            body.append(node)
            found.add(name)
    if found != set(names):
        raise ValueError(f"missing archived fixture definitions: {set(names) - found}")
    namespace = dict(supplied)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names}), digest


def exact_lane(csv_file, case):
    asset = {"cola": "CocaColaPETProxy", "CherrySodaCan": "CherrySodaCan"}[case]
    with csv_file.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["asset_name"].rsplit(".", 1)[-1] == asset]
    columns = {(r["scene_idx"], r["board_idxs"], r["col_idxs"]) for r in rows}
    if len(columns) != 1 or sorted(int(r["row_idxs"]) for r in rows) != [0, 1, 2]:
        raise ValueError(f"source scene must identify one exact three-deep lane: {asset}")
    return [{"actor": r["actor_name"]} for r in sorted(rows, key=lambda r: int(r["row_idxs"]))]


def build_fixtures(env, case, scene_csv, source, expected):
    import sapien

    feed_path = source / "probe_depth_grasp_gravity_feed.py"
    guided_path = source / "probe_cola_guided_feed.py"
    feed, feed_sha = load_symbols(feed_path, ("LIP_HEIGHT", "LINER", "CONTACT_PARTS", "rotated_x", "Tray"),
                                 {"math": math})
    guided, guided_sha = load_symbols(guided_path, ("SLOPE", "STOP_HEIGHT_M", "GuidedTray"), {"feed": feed})
    lane = exact_lane(scene_csv, case)
    b = env.unwrapped
    shelf = b.actors["fixtures"]["shelves"][b.active_shelves[0][0]]

    def pose(m):
        q = Rotation.from_matrix(m[:3, :3]).as_quat()
        return sapien.Pose(m[:3, 3], q[[3, 0, 1, 2]])

    sim = SimpleNamespace(sapien=sapien, pose=pose, Rejected=ValueError,
                          transform=lambda p: np.asarray(p.sp.to_transformation_matrix(), dtype=float),
                          cloud=lambda a: np.asarray(a.get_collision_meshes(first_only=True).vertices))
    tray = guided.GuidedTray(sim, env, lane, shelf, expected["slope_deg"],
                             lower_rails=expected["guide_above_deck_m"] < .012,
                             grippy_dock=expected["dock_friction"][0] > .2)
    observed = tray.report()
    for field in ("slope_deg", "front_stop_m", "physical_side_guide_rails", "guide_above_deck_m",
                  "dock_friction", "gates_started_closed"):
        if not np.allclose(observed[field], expected[field], rtol=0, atol=1e-7):
            raise ValueError(f"reconstructed fixture mismatch for {field}: {observed[field]} != {expected[field]}")
    sources = {feed_path.name: feed_sha, guided_path.name: guided_sha}
    return tray, lane[0]["actor"], sources
