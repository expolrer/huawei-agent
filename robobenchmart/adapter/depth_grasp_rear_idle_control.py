"""Plan a no-pick stock motion control on exact starts of a sealed benchmark."""

from pathlib import Path

from audit_depth_grasp_rear_contact import audit
from depth_grasp_target_anchor import digest, load


PROTOCOL="fixed_station_rear_stock_stationary_control_v1"


def cases(comparison, rebuilt, fit, lanes):
    checked=audit(comparison,rebuilt,fit=fit)
    protocol=comparison/"protocol.json"
    if not checked["terminal"] or load(protocol)["lanes"]!=lanes:
        raise ValueError("Stationary controls need a sealed evaluation with the exact roster")
    out={}
    by_sku={lane[0]["sku"]:lane[0] for lane in lanes}
    for row in checked["rows"]:
        if (row["row"]!=1 or not row["same_start"]
                or row["evidence"]!="no_measured_robot_stock_or_fixture_impulse"):
            continue
        job=by_sku[row["sku"]]
        key=job["level"],job["column"]
        source=comparison/"learned"/f"level_{key[0]}_column_{key[1]:02d}.json"
        trial=load(source)
        pick=trial["rows"][0]
        if (trial["reset_after_start"] or pick["actor"]!=job["actor"] or pick["initial_fingerprint"] is None
                or not 1<=row["guard_step"]<=600 or Path(pick["trace"]).name!=pick["trace"]):
            raise ValueError("Invalid stationary-control source")
        out[key]=dict(actor=job["actor"],sku=job["sku"],ticks=row["guard_step"],split=row["split"],
                      expected_start=pick["initial_fingerprint"],trial_sha256=digest(source),
                      trace_sha256=digest(source.parent/pick["trace"]))
    return dict(comparison_protocol_sha256=digest(protocol),finished_sha256=digest(comparison/"finished.json"),
                attempted_cases=out)


def verdict(result, case):
    if not result["matched_start"]:
        return "unmatched_initial_state"
    if (result.get("error") or result.get("forbidden_contacts") or result["executed_ticks"]!=case["ticks"]
            or result["contacts"]["max_robot_stock_impulse_ns"]!=0.
            or result["contacts"]["max_robot_fixture_impulse_ns"]!=0.):
        return "inconclusive_control"
    crossing=result["first_crossing"]
    if crossing is None:
        return "stationary_crossing_not_reproduced"
    if not 1<=crossing["control_step"]<=result["executed_ticks"]:
        raise ValueError("Rear crossing is outside the control interval")
    return "stationary_rear_guard_crossing"
