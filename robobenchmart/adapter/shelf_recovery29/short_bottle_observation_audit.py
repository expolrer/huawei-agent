"""Refit a still held bottle from three verified, separately calibrated captures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from close_refit import rgb_bins
from full_shelf_recovery_probe import checked
from full_shelf_visual_probe import points_and_pixels
from post_close import refit_signed_held_can
from radial_pose import RadialProfile


class HeldFrames:
    def __init__(self, directory, closed="recipe_after_close.npz"):
        self.directory = directory
        self.closed = closed

    def __truediv__(self, name):
        alias = {"shared_closed_rgbd.npz": self.closed,
                 "shared_before_close_rgbd.npz": "recipe_before_close.npz"}
        return self.directory / alias.get(name, name)


def audit(path, digest):
    document = json.loads(checked(path, digest))
    trial, = document["trials"]
    active = trial["active_view"]
    physical = active["physical"]
    views = physical["supported_hold_views"]
    if (views["status"] != "head_acquisition_complete" or not physical["held_confirmed"]
            or views["peak_target_shift_m"] > .0001 or views["peak_target_turn_deg"] > .05
            or views["peak_arm_drift_rad"] > .001):
        raise ValueError("stationary observation evidence did not qualify")
    directory = path.parent / f"{trial['case']}_{trial['impulse']}"
    inverse = np.asarray(trial["shelf_from_world"])
    with np.load(directory / "upright.npz", allow_pickle=False) as z:
        baseline = {}
        for camera in ("head", "right_head", "wrist"):
            k = z[camera + "_intrinsic_cv"].copy()
            k[:2, 2] -= .5
            baseline[camera] = (z[camera + "_depth_m"], z[camera + "_rgb"], k,
                                inverse @ z[camera + "_world_from_camera_cv"])
    _, rgb, _ = points_and_pixels(baseline, np.asarray(trial["nominal_box_shelf_m"]))
    bins = np.bincount(rgb_bins(rgb), minlength=13)
    if not bins.sum():
        raise ValueError("missing pre-disturbance color evidence")
    asset = Path(document["catalog_source"]["path"])
    height = RadialProfile.from_glb(asset).z[-1]
    fit = active["observation"]["catalog_pose"]
    axis = np.asarray(fit["upright"])
    center = np.asarray(fit["origin_m"]) + .5 * height * axis
    prior = dict(status="signed_axis_tracked", final=dict(center=center, signed_axis=axis,
                                                          color_signature=bins / bins.sum(), tick=80))
    names = tuple(entry["file"] for entry in views["accepted"])
    frames = HeldFrames(directory)
    result = refit_signed_held_can(frames, np.linalg.inv(inverse), asset, prior, extra_observations=names)
    result["source_sha256"] = digest
    result["frame_sha256"] = {
        name: hashlib.sha256((frames / name).read_bytes()).hexdigest()
        for name in ("shared_before_close_rgbd.npz", "shared_closed_rgbd.npz", *names)
    }
    return result


def wrist_reprojection_audit(path, digest):
    """Evaluate archived wrist images independently of the simulated object pose."""
    from short_bottle_upright_audit import read_views
    from full_shelf_temporal_track import bounded_wrist_refit
    from payload_geometry import visual_matrix
    doc = json.loads(checked(path, digest))
    trial, = doc["trials"]
    motion = trial["active_view"]["physical"]
    directory = path.parent / f"{trial['case']}_{trial['impulse']}"
    inverse = np.asarray(trial["shelf_from_world"])
    nominal = np.asarray(trial["nominal_box_shelf_m"])
    _, colors, _ = points_and_pixels(read_views(directory/"upright.npz", inverse), nominal)
    model = RadialProfile.from_glb(Path(doc["catalog_source"]["path"]))
    legs = motion["retreat"]
    if len(legs) != 8 or "visual_tilt_deg" not in legs[-1]:
        raise ValueError("missing completed turn")
    preview = motion.get("return_preview", {})
    frames = [("turn","recipe_retreat_08",visual_matrix(legs[-1]["end"]))]
    for label in ("aisle","hover"):
        if "pose" in preview.get(label, {}):
            frames.append((label,"recipe_return_"+label,np.asarray(preview[label]["pose"])))
    result = dict(source_sha256=digest, frames={}, simulated_commands=0)
    def tilt(axis):
        return float(np.degrees(np.arctan2(np.linalg.norm(axis[:2]),axis[2])))
    for label, name, seed in frames:
        archive = directory/(name+".npz")
        wrist = read_views(archive,inverse)["wrist"]
        fit = bounded_wrist_refit(wrist,seed,model,colors)
        row = result["frames"][label] = dict(frame_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                                              initial_deg=tilt(seed[:3,2]),fit=fit)
        # Score only after both image fits; never use audit values as an initializer.
        if label == "turn":
            tick = legs[-1]["trace"][-1]["motion"]["substep"]
            truth = next(x for x in motion["lift_contact_audit_only"]["rows"] if x["tick"] == tick)
            axis = np.asarray(truth["axis"])
        else:
            actual = np.asarray(preview[label+"_audit_only"])
            axis = actual[:3,2]
            if "pose" in fit:
                row["base_error_mm"] = float(1000*np.linalg.norm(actual[:3,3]-np.asarray(fit["pose"])[:3,3]))
        row["audit_deg"] = tilt(axis)
        if "pose" in fit:
            normal = np.asarray(fit["pose"])[:3,2]
            row["axis_error_deg"] = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(normal,axis)),normal@axis)))
    return result


def paired_hover_audit(path, digest):
    """Replay the ambiguous home view with the recorded grip and no simulator."""
    import trimesh
    from short_bottle_upright_audit import read_views
    from full_shelf_temporal_track import refine_sim_landing
    from full_shelf_recipe_close96 import gap_hover_witness, GAP_CENTER_SHA
    doc = json.loads(checked(path, digest))
    trial, = doc["trials"]
    motion = trial["active_view"]["physical"]
    level = motion.get("yogurt_trim",motion["level"])["landing_fit"]
    if not doc["row_gap3"] or level["status"] != "held_profile_consistent":
        raise ValueError("missing confirmed starting pose")
    folder = path.parent / f"{trial['case']}_{trial['impulse']}"
    result = dict(source_sha256=digest, frame_sha256={}, cases={}, simulated_commands=0)
    def load(name):
        archive = folder/(name+".npz")
        result["frame_sha256"][name] = hashlib.sha256(archive.read_bytes()).hexdigest()
        return read_views(archive, np.asarray(trial["shelf_from_world"]))
    _, colors, _ = points_and_pixels(load("upright"), np.asarray(trial["nominal_box_shelf_m"]))
    mesh = trimesh.load(doc["catalog_source"]["path"], force="scene").to_mesh()
    first, last = load("recipe_air_trim" if "yogurt_trim" in motion else "recipe_level"), load("recipe_home")
    moved = last["wrist"][3] @ np.linalg.solve(first["wrist"][3], level["pose"])
    trace = motion["home"]["trace"]
    for name, dz in (("recorded",0), ("low",-6), ("high",6), ("lost_contact",0), ("duplicate_head",0)):
        seed = moved.copy()
        seed[2,3] += dz*.001
        proof = motion["home"]["proof"]
        fit = refine_sim_landing(last["wrist"], seed, mesh, colors, mean_facets=proof==GAP_CENTER_SHA)
        row = dict(fit=fit, trace=list(trace), proof=proof, trim_proof=motion.get("yogurt_trim",{}).get("proof"))
        if name == "lost_contact":
            mid = len(trace)//2
            row["trace"][mid] = dict(trace[mid], left=dict(trace[mid]["left"], passes_grasp_check=False))
        views = dict(last, right_head=last["head"]) if name == "duplicate_head" else last
        joint = gap_hover_witness(first, views, seed, mesh, colors, row)
        row.pop("trace")
        row["accepted"] = joint is not None
        if joint is not None:
            row["planned_error_mm"] = float(1000*np.linalg.norm(
                np.asarray(joint["pose"])[:3,3]-np.asarray(motion["home"]["end"])[:3,3]))
            if name != "recorded":
                raise ValueError(f"unexpected acceptance of {name}")
        result["cases"][name] = row
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--wrist-reprojection", action="store_true")
    modes.add_argument("--paired-hover", action="store_true")
    args = cli.parse_args()
    run = paired_hover_audit if args.paired_hover else wrist_reprojection_audit if args.wrist_reprojection else audit
    result = run(args.report, args.sha256)
    payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
    args.out.write_text(payload, encoding="utf-8")
    print(payload)
