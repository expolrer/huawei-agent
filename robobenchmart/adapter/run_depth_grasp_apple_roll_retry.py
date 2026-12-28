"""Keep Apple Juice's fixed prefix and test an isolated third-row planning alternative."""
import argparse
from pathlib import Path

from depth_grasp_contract import save_json
from queue_depth_grasp_endpoint_probe import ROOT, read, sha
from run_depth_grasp_sealed_window import PILOT, PROTOCOL_SHA, run as fixed_run


SKU = "AppleJuicePET"


def derive(buffered=False):
    plan = PILOT / "protocol.json"
    if sha(plan.read_bytes()) != PROTOCOL_SHA:
        raise ValueError("Changed fixed-window source")
    fixed, = [r for r in read(plan)["source"]["rows"] if r["sku"] == SKU and r["prefix_steps"] == 96]
    case = ROOT / "dit_sealed10_replay_tail_v01" / SKU
    trial, = case.glob("level_*_column_*")
    first, second, third = read(trial / "lane.json")["rows"]
    original = read(trial / "acceptance.json")
    error = third["error"]
    if (not first["held_clear"] or not second["held_clear"] or third["held_clear"] or original["accepted"]
            or first["actor"] != fixed["actor"] or not first.get("recovery_handoff")
            or not error.startswith("Closing probe ")
            or "required 0.003000 m" not in error or "adjacent_stock_shelf_lateral" not in error
            or read(trial / first["trace"])["preparation"][:96] != fixed["expected_frames"]):
        raise ValueError("Expected the exact third-row guarded clearance rejection")
    scope = dict(protocol="apple_third_row_rolled_gripper_diagnostic_v1", sku=SKU, fixed_prefix=96,
                 affected_actor=third["actor"], preserved_failure=str(trial / "acceptance.json"),
                 original_error=error, minimum_close_clearance_m=.003, no_training=True,
                 not_a_fixed_window_replacement=True)
    if buffered:
        old = ROOT / "dit_apple_roll_retry_v01" / SKU
        old_trial, = old.glob("level_*_column_*")
        old_last = read(old_trial / "lane.json")["rows"][-1]
        old_acceptance = old_trial / "acceptance.json"
        if (read(old_acceptance)["accepted"] or old_last["actor"] != third["actor"]
                or old_last["error"] != "episode planning budget expired" or old_last["steps"] != 15
                or not third["plan_audit"]["geometry_plans"][-1]["accepted"]):
            raise ValueError("A buffered retry requires the planned-then-rejected approach and archived roll timeout")
        scope.update(protocol="apple_third_row_nominal_buffer_diagnostic_v1",
                     planning_close_clearance_m=.0045, archived_roll_timeout=str(old_acceptance),
                     archived_roll_timeout_sha256=sha(old_acceptance.read_bytes()))
    return fixed, scope


def run(output, buffered=False):
    import capture_depth_grasp_recovery as pipeline
    import evaluate_depth_grasp_sequence as sequence

    fixed, scope = derive(buffered)
    capture = pipeline.capture
    next_plan = sequence.next_plan

    def third_choice(env, actors, policy, origin, audit, retime_budget, close_clearance_m,
                     roll_rescue=False, endpoint_probe=None):
        job = actors[-1]
        if job["actor"] != scope["affected_actor"] or job["row"] != 3 or job["sku"] != SKU:
            raise ValueError("Third-row alternative escaped the intended actor")
        if policy is not None or roll_rescue or endpoint_probe is not None or close_clearance_m != .003:
            raise ValueError("Third-row alternative must preserve the original guards")
        # next_plan checks candidate clearance; run_lane still independently checks
        # the measured pose against the original 3 mm floor before closing.
        planned = scope.get("planning_close_clearance_m", close_clearance_m)
        audit["diagnostic_planning_margin_m"] = planned
        audit["measured_close_clearance_floor_m"] = close_clearance_m
        return next_plan(env, actors, policy, origin, audit, retime_budget, planned, roll_rescue=not buffered)

    def diagnostic(make_env, lanes, ref, scene, tucked, out, selected, seed):
        if selected != [fixed]:
            raise ValueError("Fixed first row changed before third-row retry")
        save_json(out / ("third_row_buffer_scope.json" if buffered else "third_row_roll_scope.json"), scope)
        sequence.next_plan = third_choice
        try:
            return capture(make_env, lanes, ref, scene, tucked, out, selected, seed)
        finally:
            sequence.next_plan = next_plan

    pipeline.capture = diagnostic
    try:
        fixed_run(SKU, output)
    finally:
        pipeline.capture = capture


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=lambda value: Path(value).resolve())
    p.add_argument("--buffered", action="store_true")
    a = p.parse_args()
    if a.output is None:
        print(derive(a.buffered)[1])
    else:
        run(a.output, a.buffered)
