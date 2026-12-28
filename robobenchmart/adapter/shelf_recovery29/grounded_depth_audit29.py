"""Re-estimate seated bottle position from archived RGB-D and the calibrated deck."""

import argparse
import json
from pathlib import Path

import numpy as np

from full_shelf_recovery_probe import checked
from grounded_release_fixture29 import fit_grounded, supported_camera_fit
from radial_pose import RadialProfile
from shelf_arm_frames import cell_from_verified_shelf
from wine_departure_support29 import archived_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "capture", "recipe", "shelf", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("report", "capture", "recipe", "asset"):
        parser.add_argument("--" + name + "-sha256", required=True)
    a = parser.parse_args()
    source = json.loads(checked(a.report, a.report_sha256))
    recipe = json.loads(checked(a.recipe, a.recipe_sha256))
    trial, = source["trials"]
    provided, = recipe["trials"]
    if trial["case"] != "GenericRedWineBottle" or trial["slot"] != provided["slot"]:
        parser.error("expected matching red wine fixture and geometry")
    asset = Path(source["catalog_source"]["path"])
    checked(asset, a.asset_sha256)
    profile = RadialProfile.from_glb(asset)
    active = trial["active_view"]
    row, = [r for r in provided["active_view"]["attempts"] if r["status"] == "grounded_release_geometry_checked"]
    expected = np.asarray(row["landing_pose_shelf"], dtype=float)
    expected[1, 3] -= active["fixture_aisle_offset_m"]
    nominal = np.asarray(trial["nominal_box_shelf_m"])
    shelf = cell_from_verified_shelf(a.shelf, nominal)
    views = archived_views(a.capture, a.capture_sha256, np.asarray(trial["shelf_from_world"]))
    _, unconstrained = fit_grounded(views, nominal, profile, expected)
    truth = np.asarray(active["final_pose_shelf"])[:3, 3]
    fit = supported_camera_fit(views, nominal, profile, expected, shelf.floor)
    fit["off_line_pose_error_xy_m"] = float(np.linalg.norm(np.asarray(fit["origin_shelf_m"])[:2] - truth[:2]))
    a.out.write_text(json.dumps(dict(status="archive_depth_grounding_checked", source_sha256=a.report_sha256,
                                     capture_sha256=a.capture_sha256, executed_commands=0,
                                     original=unconstrained, supported=fit), allow_nan=False, indent=2) + "\n",
                     encoding="utf-8")


if __name__ == "__main__":
    main()
