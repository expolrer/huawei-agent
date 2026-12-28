"""Bind a grasp-latch intervention to the unmodified prefix of a saved failure."""

from pathlib import Path

from audit_depth_grasp_hold_stability import first_hold_window
from depth_grasp_target_anchor import load


def loss_candidate(folder, trial):
    for row in trial["rows"]:
        if not row.get("reached_grasp") or "lost physical grasp" not in (row.get("error") or ""):
            continue
        if Path(row["trace"]).name != row["trace"]:
            raise ValueError("Invalid grasp-loss trace provenance")
        trace = load(folder/row["trace"])["steps"]
        stats = first_hold_window(trace)
        if not stats or not stats["later_loss_step"] or stats["later_loss_step"] != len(trace):
            raise ValueError("Saved loss could not be bound to the recorded first stable grasp")
        return dict(actor=row["actor"],row=row["row"],**stats)
    return None


def same_unmodified_prefix(original_folder, original, changed_folder, changed, candidate):
    target_row = candidate["row"]
    if original["reset_after_start"] or changed["reset_after_start"] or len(changed["rows"])<target_row:
        return False
    for a,b in zip(original["rows"][:target_row],changed["rows"][:target_row],strict=True):
        if (a["row"],a["actor"])!=(b["row"],b["actor"]) or a["initial_fingerprint"] is None or a["initial_fingerprint"]!=b["initial_fingerprint"]:
            return False
        src,dst=load(original_folder/a["trace"]),load(changed_folder/b["trace"])
        if a["row"] < target_row:
            if (not a["held_clear"] or not b["held_clear"] or src["steps"]!=dst["steps"]
                    or a["future_pose_peaks_m_deg"]!=b["future_pose_peaks_m_deg"]):
                return False
        else:
            n=candidate["last_step"]
            if (a["actor"]!=candidate["actor"] or len(src["steps"])<n or len(dst["steps"])<n
                    or src["steps"][:n]!=dst["steps"][:n]):
                return False
    return True


def validate_grip_override(original_folder, original, changed_steps, candidate):
    """Prove a gripper-only first change and reject reopening during the same pick."""
    pick=original["rows"][candidate["row"]-1]
    if pick["actor"]!=candidate["actor"] or Path(pick["trace"]).name!=pick["trace"]:
        raise ValueError("Grip override did not use the original selected target")
    original_steps=load(original_folder/pick["trace"])["steps"]
    begin=candidate["last_step"]
    if len(changed_steps)<=begin or len(original_steps)<=begin or changed_steps[:begin]!=original_steps[:begin]:
        raise ValueError("Latch needs the exact six-step confirmed-hold witness")
    if any(step["command_gripper"]!=-1. for step in changed_steps[begin:]):
        raise ValueError("Latch allowed reopening before the target exited")
    for a,b in zip(original_steps[begin:],changed_steps[begin:]):
        if b["step"]!=a["step"] or b["command_arm"]!=a["command_arm"]:
            raise ValueError("Latch modified the first intervention arm command")
        if b["command_gripper"]!=a["command_gripper"]:
            return True
    return False
