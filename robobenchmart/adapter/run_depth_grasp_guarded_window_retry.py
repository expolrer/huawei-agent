"""Separate earlier-recovery diagnostic when an exact fixed prefix hit its target."""
import argparse
from pathlib import Path

from audit_depth_grasp_late_recovery import POSE_BOUNDARIES, admissible_windows, read_limits
from depth_grasp_contract import save_json
from depth_grasp_recovery_prefix import prefix_steps
from queue_depth_grasp_endpoint_probe import BASE, ROOT, read, sha
from run_depth_grasp_sealed_window import CASES, PILOT, PROTOCOL_SHA, run as fixed_run


CAMPAIGN = ROOT / "dit_sealed10_replay_v01"


def derive(sku):
    plan = PILOT / "protocol.json"
    if sha(plan.read_bytes()) != PROTOCOL_SHA:
        raise ValueError("The original fixed roster changed")
    source = read(plan)["source"]
    candidate, = [r for r in source["rows"] if r["sku"] == sku]
    if prefix_steps(candidate) != CASES[sku]:
        raise ValueError("Invalid original recovery window")
    case = CAMPAIGN / sku
    result, = read(case / "summary.json")
    if result["accepted"] or result.get("rejected_at") != "capture" or result["actor"] != candidate["actor"]:
        raise ValueError("No original capture-stage rejection for this actor")
    trial, = case.glob("level_*_column_*")
    trace = trial / "lane_row_1_trace.json"
    frames = read(trace)["preparation"]
    if not 2 < len(frames) < CASES[sku] or frames[:-1] != candidate["expected_frames"][:len(frames) - 1]:
        raise ValueError("Cannot derive retry from an unmatched or post-prefix failure")
    failure = frames[-1]
    expected = candidate["expected_frames"][len(frames) - 1]
    if (failure["step"] != len(frames) or failure["completed_guard_step"]
            or failure["command_arm"] != expected["command_arm"]
            or failure["command_gripper"] != expected["command_gripper"]
            or not failure["contacts"]
            or any(kind != "robot_target_prepare" or not actor.endswith(candidate["actor"])
                   for kind, _, actor in failure["contacts"])):
        raise ValueError("Not a confirmed in-prefix precontact stop on the intended instance")
    urdf = Path(source["source_urdf"])
    if sha(urdf.read_bytes()) != source["urdf_sha256"]:
        raise ValueError("Different robot limits")
    training = BASE / "training_manifest.json"
    if sha(training.read_bytes()) != source["manifest_sha256"]:
        raise ValueError("The recovery source manifest changed")
    record, = [r for r in read(training)["examples"] if r["sha256"] == candidate["source_sha256"]]
    names = record["joint_names"]
    start = candidate["initial_fingerprint"]["stock"][candidate["actor"]][0]
    windows, reason = admissible_windows({"steps": frames}, start, read_limits(urdf, names),
                                         boundaries=POSE_BOUNDARIES)
    if not windows:
        raise ValueError("No earlier admissible recovery window: " + str(reason))
    selected = windows[0]
    n = selected["prefix_steps"]
    retry = dict(candidate, **{**selected, "expected_frames": frames[:n],
                             "earliest_logged_contact_step": failure["step"]})
    prefix_steps(retry)
    receipt = dict(protocol="separate_precontact_guard_retry_v1", sku=sku, actor=candidate["actor"],
                   original_fixed_prefix=CASES[sku], observed_first_contact=failure["step"],
                   retry_prefix=n, first_failure_trace=str(trace), first_failure_sha256=sha(trace.read_bytes()),
                   unchanged_contact_guard=True, not_a_fixed_window_replacement=True, no_training=True)
    return retry, receipt


def run(sku, output):
    import capture_depth_grasp_recovery as pipeline

    candidate, receipt = derive(sku)
    capture = pipeline.capture

    def diagnostic(make_env, lanes, ref, scene, tucked, out, selected, seed):
        source, = selected
        if (source["actor"] != candidate["actor"] or source["prefix_steps"] != receipt["original_fixed_prefix"]
                or source["expected_frames"][:receipt["retry_prefix"]] != candidate["expected_frames"]):
            raise ValueError("Earlier intervention is not a prefix of the fixed original")
        save_json(out / "guard_retry_scope.json", receipt)
        print("SEPARATE_GUARD_RETRY", receipt, flush=True)
        return capture(make_env, lanes, ref, scene, tucked, out, [candidate], seed)

    pipeline.capture = diagnostic
    try:
        fixed_run(sku, output)
    finally:
        pipeline.capture = capture


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sku", choices=CASES, required=True)
    p.add_argument("--output", type=lambda value: Path(value).resolve())
    a = p.parse_args()
    if a.output is None:
        print(derive(a.sku)[1], flush=True)
    else:
        run(a.sku, a.output)
