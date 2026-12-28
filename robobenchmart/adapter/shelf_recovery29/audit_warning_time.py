"""Offline stereo warning latency relative to first physical or mesh contact."""
import json
from pathlib import Path

import numpy as np


def compare_ticks(frame, hold_steps, contacts, surfaces):
    # Sensor frames are captured after the control tick, not at its start.
    steps = contacts["steps"]
    if (hold_steps != 160 or steps != 5 * hold_steps or surfaces["steps"] != steps
            or (frame is not None and frame not in range(1, 6))):
        raise ValueError("unsupported time base")
    first = [row["first"] for row in contacts["hits"] if row["kind"] in ("target_stock","stock_stock")]
    first.extend(row["first"] for row in surfaces["hits"] if row["phase"] == "disturbance")
    if any(not 1 <= tick <= steps for tick in first):
        raise ValueError("contact outside observed interval")
    start = (hold_steps - 100) * 5
    contact = min(first) - start if first else None
    lead = contact - frame * 5 if contact is not None and frame is not None else None
    return contact, lead


def audit(folder):
    from fallen_transfer import early_fall_warning
    from short_bottle_upright_audit import read_views
    folder = Path(folder)
    def load(name):
        return json.loads((folder / (name + ".json")).read_bytes())
    trial = load("visual_trial")
    if trial["disturbance_source"] != "external_impulse":
        raise ValueError("expected external fall survey")
    inv = np.asarray(trial["shelf_from_world"])
    def views(name):
        return read_views(folder / (name + ".npz"), inv, match_sensor=True)
    before = views("upright")
    frames = [views(f"early_{i:03}") for i in range(1,5)] + [views("disturbed_005")]
    result = early_fall_warning(before, frames, trial["nominal_box_shelf_m"])
    # Only now consult simulation events, never as perception inputs.
    contact, lead = compare_ticks(result.get("frame"),trial["hold"]["physics_steps"],
                                  load("disturbance_contacts"),load("surface_contacts"))
    impact, = trial["imposed_disturbance"]
    hz = load("recovery_contacts")["hz"] if (folder / "recovery_contacts.json").is_file() else None
    if impact["tick"] != 1 or hz not in (None, 100):
        raise ValueError("unverified disturbance clock")
    return [trial["case"], int(np.sign(impact["impulse_shelf_ns"][0])),
            result.get("frame"),result.get("sign"),contact,lead,hz]
