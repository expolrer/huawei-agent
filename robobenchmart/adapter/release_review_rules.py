"""Independent release-review stopping rules; no simulator imports."""


def stop_decision(*, success, placed, released, verified, drift, terminated,
                  truncated, failed=False):
    if drift:
        return True, 'body_drift'
    if failed:
        return True, 'environment_failure'
    if truncated:
        return True, 'environment_truncation'
    if success and (not verified or (placed and released)):
        return True, 'success_with_release' if verified else 'environment_success'
    if terminated and not (verified and success):
        return True, 'environment_termination'
    return False, 'success_termination_deferred' if terminated and success else 'continue'


def censored_candidate(row, horizon):
    return (row.get('status') != 'exception' and row.get('success') is True
            and row.get('environment_success') is True
            and row.get('body_lock_valid') is True
            and row.get('grounded_target_released') is False
            and 0 < row.get('steps', 0) < horizon)


def derive_evaluator(source):
    """Patch a private copy only, failing closed if pinned source changes."""
    replacements = [
        ('import argparse\n', 'import argparse\nfrom release_review_rules import stop_decision\n'),
        ('        released = placed = False\n        for step in range(args.horizon):',
         '        released = placed = False\n'
         '        first_environment_success_step = None\n'
         '        deferred_success_terminations = 0\n'
         '        terminal_reason = "horizon"\n'
         '        for step in range(args.horizon):'),
        ('            if ((success and (not args.verified_video_mode or (placed and released))) or max_drift > args.max_body_drift\n'
         '                    or bool(as_numpy(terminated).reshape(-1)[0])\n'
         '                    or bool(as_numpy(truncated).reshape(-1)[0])):\n'
         '                break',
         '            if success and first_environment_success_step is None:\n'
         '                first_environment_success_step = step + 1\n'
         '            stop, reason = stop_decision(\n'
         '                success=success, placed=placed, released=released,\n'
         '                verified=args.verified_video_mode, drift=max_drift > args.max_body_drift,\n'
         '                terminated=bool(as_numpy(terminated).reshape(-1)[0]),\n'
         '                truncated=bool(as_numpy(truncated).reshape(-1)[0]),\n'
         '                failed=bool(as_numpy(result_info.get("fail", False)).reshape(-1)[0]))\n'
         '            if reason == "success_termination_deferred":\n'
         '                deferred_success_terminations += 1\n'
         '            if stop:\n'
         '                terminal_reason = reason\n'
         '                break'),
        ('        if args.verified_video_mode:\n            result["steps"] = len(recorded_actions)',
         '        result.update(release_review_version="release_v2", terminal_reason=terminal_reason,\n'
         '                      first_environment_success_step=first_environment_success_step,\n'
         '                      environment_success_ever=first_environment_success_step is not None,\n'
         '                      deferred_success_terminations=deferred_success_terminations,\n'
         '                      maximum_control_steps=args.horizon)\n'
         '        if args.verified_video_mode:\n            result["steps"] = len(recorded_actions)'),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError('Pinned evaluator anchor missing or ambiguous: '+before[:90])
        source = source.replace(before, after)
    compile(source, 'eval_release_v2.py', 'exec')
    return source
