"""Measure payload clearance before taking any physical recovery action."""

import numpy as np

from full_shelf_supported_transfer import (OFFSET_RETREAT_SEARCH_PADDING_M, aisle_waypoints, centered_payload_segment,
                                           front_clearance, monotone_retreat)
from recovery import Rejected


def audit_exit(scene, package, home, front, height, radius):
    stages = dict(aisle_waypoints(package, home, front, height, radius,
                                 axis_depth_extent=True, raise_during_withdrawal=True))
    start = stages["lift"]
    clear = stages["withdraw_while_horizontal"]
    upright = stages["right_in_aisle"]
    fixed_contacts = {name: scene.contacts(pose) for name, pose in stages.items()}
    candidates = []
    for dx in (0., -.025, -.05, .025):
        for dz in (0., .025, .05, .075):
            delta = np.array([dx, 0., dz])
            finish, rotated = clear.copy(), upright.copy()
            finish[:3, 3] += delta
            rotated[:3, 3] += delta
            row = dict(delta_m=delta.tolist(), endpoint_shelf_m=finish[:3, 3].tolist(),
                       endpoint_contacts=scene.contacts(finish))
            candidates.append(row)
            if row["endpoint_contacts"]:
                continue
            min_gap = np.inf
            for pose in centered_payload_segment(finish, rotated, height, radius):
                min_gap = min(min_gap, front_clearance(pose, front, height, radius))
                contacts = scene.contacts(pose)
                if contacts:
                    row["first_rotation_contact"] = dict(origin_m=pose[:3, 3].tolist(), contacts=contacts)
                    break
            row["rotation_clear"] = min_gap >= .001 and "first_rotation_contact" not in row
    # Separate the vertical and forward margins at the original lateral position.
    clearance_map = []
    for z in np.linspace(start[2, 3], clear[2, 3] + .075, 11):
        line = []
        for y in np.linspace(start[1, 3], clear[1, 3], 13):
            pose = start.copy()
            pose[1, 3], pose[2, 3] = y, z
            line.append(dict(y_m=float(y), contacts=scene.contacts(pose)))
        clearance_map.append(dict(z_m=float(z), points=line))
    return_offsets = []
    for dy in (0., -.001, -.002, -.004, -.006):
        row = dict(forward_offset_m=float(-dy), probes=[])
        for tolerance in (-.001, 0., .001):
            over = stages["reenter_upright"].copy()
            hover = stages["return_hover"].copy()
            over[1, 3] += dy + tolerance
            hover[1, 3] += dy + tolerance
            first_contact = []
            for pose in (over, *centered_payload_segment(over, hover, height, radius)):
                first_contact = scene.contacts(pose)
                if first_contact:
                    break
            row["probes"].append(dict(depth_tolerance_m=tolerance, first_contact=first_contact))
        row["payload_descent_clear"] = all(not probe["first_contact"] for probe in row["probes"])
        return_offsets.append(row)
    detour = {}
    finish = clear.copy()
    finish[0, 3] -= .05
    try:
        # Positive padding after the goal matches the signed direction of the original delta.
        nodes, checked = monotone_retreat(start, finish, lambda pose: not scene.contacts(pose),
                                         search_padding_m=OFFSET_RETREAT_SEARCH_PADDING_M)
    except Rejected as exc:
        detour.update(status="payload_detour_rejected", reason=str(exc))
    else:
        detour.update(status="payload_detour_geometry_checked", probes=checked,
                      waypoints=[node.tolist() for node in nodes])
    return dict(status="payload_exit_geometry_audited", baseline={name: pose.tolist() for name, pose in stages.items()},
                baseline_contacts=fixed_contacts, exit_candidates=candidates, clearance_map=clearance_map,
                return_offset_screen=return_offsets, bounded_payload_detour=detour,
                robot_commands=0)
