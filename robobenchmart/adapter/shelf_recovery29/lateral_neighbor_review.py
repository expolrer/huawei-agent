"""Image-only lateral neighbor triage, not a collision certificate."""


def lateral_review(column, columns, axis_x, gap_mm, changes):
    """Use only shelf layout, fitted direction and depth evidence, never actor state."""
    from math import isfinite

    if not 1 <= column <= columns or not isfinite(axis_x) or not 0.5 <= abs(axis_x) <= 1:
        return "direction_unknown"
    if not 1 <= column + (1 if axis_x > 0 else -1) <= columns:
        return "edge_check_post_and_rear"
    if len(changes) < 2 or any(n < 0 for n in changes):
        return "insufficient_views"
    # A patch changed in at least two cameras, rather than a single noisy pixel.
    if sum(n >= 4 for n in changes) >= 2:
        return "neighbor_changed"
    if gap_mm is None or not isfinite(gap_mm):
        return "occluded"
    # Same 4 mm positional ambiguity scale as the supported fit, not a contact threshold.
    if gap_mm <= 4.0:
        return "gap_unresolved"
    return "no_lateral_warning"
