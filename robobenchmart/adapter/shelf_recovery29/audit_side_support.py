"""Offline check of deck-only records. Never grants release permission."""
import math


def opening_trace(rows):
    """Inspect the first legacy stop without extrapolating beyond the trace."""
    history = []
    released = []
    pads = ("l_gripper_finger_link", "r_gripper_finger_link")
    for row in rows:
        deck = []
        loads = dict.fromkeys(pads, 0.)
        for name, j, gap, xyz in row["points"]:
            val = math.hypot(*j)
            if not all(map(math.isfinite, [gap, val, *xyz])):
                raise ValueError("invalid contact")
            if name == "deck":
                deck.append(val)
            elif name in pads:
                loads[name] += val
            else:
                raise ValueError("unexpected contact: "+name)
        peak = max(deck, default=0.)
        if peak <= 1e-5:
            raise ValueError("interrupted support")
        if row["phase"] == "release":
            if len(history) < 5:
                raise ValueError("short history")
            released.append(dict(peak=peak, rise=peak-min(history[-5:]),
                                 deck_sum=sum(deck), pads=loads,
                                 vz_mm_s=row["velocity"][2]*1000,
                                 displacement_mm=1000*math.dist(origin,row["position"])))
        elif row["phase"] == "supported_roll" and not released:
            origin=row["position"]
        else:
            raise ValueError("unexpected phase")
        history.append(peak)
    if not released:
        raise ValueError("no opening data")
    return dict(substeps=len(released), start=released[0], last=released[-1],
                prior=history[-len(released)-5:-len(released)],
                max_rise=max(x["rise"] for x in released),
                max_abs_vz_mm_s=max(abs(x["vz_mm_s"]) for x in released),
                max_displacement_mm=max(x["displacement_mm"] for x in released))


def check_readback(view):
    """Compare two readbacks in a deck-only control, not a load estimator."""
    result = summarize(view)
    rows = view["rows"]
    errors, projected, gaps, normals = [], [], [], []
    for i, row in enumerate(rows):
        deck = []
        for contact in row["vectors"]:
            for point in contact["points"]:
                j = math.hypot(*point["j"])
                nz, gap = point["normal"][2], point["gap"]
                if not all(map(math.isfinite, (j, nz, gap))):
                    raise ValueError("nonfinite contact")
                if j <= 1e-6:
                    continue
                if not any("mixed_shelf" in s for s in contact["pair"]):
                    raise ValueError("non-deck load")
                deck.append(j)
                if i:
                    gaps.append(gap)
                    normals.append(nz)
        if not deck or abs(max(deck)-row["peak"]) > 1e-7:
            raise ValueError("inconsistent contact record")
        if i:
            dv = row["velocity"][2] - rows[i-1]["velocity"][2]
            expected = result["weight_per_tick_ns"] + view["mass_kg"]*dv
            errors.append(abs(expected - sum(deck)))
            projected.append(abs(expected - row["vertical"]["deck"]))
    result.update(scalar_max_error_ns=max(errors),
                  projected_mean_error_ns=sum(projected)/len(projected),
                  normal_z_range=[min(normals), max(normals)],
                  gap_range_m=[min(gaps), max(gaps)],
                  displacement_m=math.dist(rows[0]["position"], rows[-1]["position"]))
    return result


def summarize(view):
    rows = view["rows"]
    hz, mass, gravity = view["hz"], view["mass_kg"], -view["gravity"][2]
    if (view["status"] != "awake_side_support" or len(rows) < 2
            or not all(math.isfinite(v) and v > 0 for v in (hz, mass, gravity))):
        raise ValueError("need awake side support baseline")
    speeds, peaks, residuals = [], [], []
    for row in rows:
        z = row["vertical"]
        velocity = row["velocity"]
        if (row["sleeping"] or row["n"] < 1 or len(velocity) != 3
                or not all(math.isfinite(x) for x in (*velocity, row["peak"], *z.values()))
                or row["peak"] <= 0 or z["deck"] <= 0
                or any(abs(z[k]) > 1e-6 for k in (
                    "l_gripper_finger_link", "r_gripper_finger_link", "other"))):
            raise ValueError("invalid or confounded support record")
        if speeds:
            expected = mass * (gravity / hz + velocity[2] - speeds[-1][2])
            residuals.append(expected - z["deck"])
        speeds.append(velocity)
        peaks.append(row["peak"])
    return dict(samples=len(rows), legacy_over=sum(x > .015 for x in peaks),
                peak_range_ns=[min(peaks), max(peaks)],
                max_peak_change_ns=max(abs(a-b) for a,b in zip(peaks, peaks[1:])),
                max_abs_vz_mm_s=1000*max(abs(v[2]) for v in speeds),
                max_speed_mm_s=1000*max(math.hypot(*v) for v in speeds),
                weight_per_tick_ns=mass*gravity/hz,
                mean_unaccounted_z_ns=sum(residuals)/len(residuals))
