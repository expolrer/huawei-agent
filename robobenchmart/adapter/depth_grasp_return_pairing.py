"""Prove that a return intervention did not alter the first pick."""

import math
from pathlib import Path

from depth_grasp_target_anchor import digest, load


PURE_PROTOCOLS = {"full_combined_scene_rebuilt_prefix_dit_v1", "full_combined_scene_opening_aligned_dit_v1",
                  "full_combined_scene_observed_relative_dit_v1"}


def read_reference(root, lanes, model_sha, capture_sha, view_sha, limits, *, corrective_sha=None):
    proto = load(root/"protocol.json")
    summary = load(root/"summary.json")
    done = load(root/"finished.json")
    protocols=PURE_PROTOCOLS if corrective_sha is None else {"full_combined_scene_corrective_relative_dit_v1"}
    if (proto["protocol"] not in protocols or proto["checkpoint_sha256"] != model_sha
            or proto.get("corrective_training_view_sha256")!=corrective_sha
            or proto.get("late_corrective_training_view_sha256") is not None
            or proto["rebuilt_provenance_sha256"] != capture_sha or proto.get("aligned_training_view_sha256") != view_sha
            or not proto["all_fixed_stock_columns"] or proto["lanes"] != lanes or len(summary) != len(lanes)
            or len(lanes) != 36 or done["columns"] != len(lanes) or done["promoted"]
            or any(proto[k] != v for k,v in limits.items() if k != "requires_physical_return_to_arrival")):
        raise ValueError("Return replay requires the identical complete no-return policy and roster")
    for lane, row in zip(lanes,summary,strict=True):
        if any(lane[0][k]!=row[k] for k in ("level","column","sku")) or row["learned_full_pass"] is None:
            raise ValueError("Reference coverage or order changed")
    receipt = {f:digest(root/f) for f in ("protocol.json","summary.json","finished.json")}
    return summary, receipt


def read_first_retirement(root, trial, lane, limits):
    if trial["reset_after_start"]:
        raise ValueError("Reset is not allowed in a continuous comparison")
    if not trial["rows"] or not trial["rows"][0]["held_clear"]:
        return None
    r = trial["rows"][0]
    trace = r["trace"]
    if (not r["retired_after_verified_exit"] or r["row"]!=1 or r["actor"]!=lane[0]["actor"]
            or r["error"] or not r["initial_fingerprint"] or Path(trace).name != trace):
        raise ValueError("The first retirement record does not match the planned instance")
    log = load(root/trace)
    if (log["preparation"] or log.get("between_pick_transition") or len(log["steps"])!=r["steps"]
            or len(log["steps"])<6):
        raise ValueError("The tested first row must have its original full action record")
    for f in log["steps"]:
        if not f["completed_guard_step"] or not f["event"] or f["contacts"]:
            raise ValueError("First-row trace contains a rejected step")
    if not all(f["event"]["held"] and f["event"]["clearance_m"]>=.017
               and not f["event"]["target_neighbor_contact"] for f in log["steps"][-6:]):
        raise ValueError("The first row did not independently prove held exit")
    peaks = r["future_pose_peaks_m_deg"]
    if set(peaks)!={j["actor"] for j in lane[1:]} or any(
        not (math.isfinite(m) and math.isfinite(deg) and 0.<=m<=limits["maximum_future_translation_m"]
             and 0.<=deg<=limits["maximum_future_rotation_deg"]) for m,deg in peaks.values()):
        raise ValueError("First-row retirement did not protect both future targets")
    return dict(initial=r["initial_fingerprint"],steps=log["steps"],future_peaks=peaks)


def first_retirement_match(reference, returned):
    if reference is None or returned is None:
        return False
    return (reference["initial"]==returned["initial"] and reference["steps"]==returned["steps"]
            and reference["future_peaks"]==returned["future_peaks"])
