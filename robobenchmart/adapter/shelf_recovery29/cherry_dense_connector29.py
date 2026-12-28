"""Bounded joint-space search with an explicit validator for every tree edge."""

import time

import numpy as np

from recovery import Rejected


EDGE_STEP_RAD = .006


def edge_samples(a, b, step=EDGE_STEP_RAD):
    delta = b - a
    count = max(1, int(np.ceil(np.max(np.abs(delta)) / step)))
    result = a + np.arange(1, count + 1)[:, None] / count * delta
    result[-1] = b
    return result


class JointEdgeValidator:
    def __init__(self, state_clear, *, max_queries, seconds):
        self.state_clear = state_clear
        self.max_queries = max_queries
        self.deadline = time.monotonic() + seconds
        self.states = 0
        self.edges = 0
        self.blocked_edges = 0
        self.memo = {}

    def point(self, q):
        key = q.tobytes()
        if key not in self.memo:
            if self.states >= self.max_queries or time.monotonic() >= self.deadline:
                raise Rejected("joint connector exhausted its bounded collision search")
            self.states += 1
            self.memo[key] = self.state_clear(q)
        return self.memo[key]

    def __call__(self, a, b):
        self.edges += 1
        clear = all(self.point(q) for q in edge_samples(a, b))
        self.blocked_edges += not clear
        return clear


class JointTree:
    def __init__(self, root):
        self.nodes = [root]
        self.parents = [-1]

    def nearest(self, q):
        return int(np.argmin(np.linalg.norm(np.asarray(self.nodes) - q, axis=1)))

    def extend(self, target, valid, stride, *, parent=None):
        parent = self.nearest(target) if parent is None else parent
        current = self.nodes[parent]
        extent = float(np.max(abs(target - current)))
        if extent < 1e-9:
            return parent, True
        waypoint = target.copy() if extent <= stride else current + (stride / extent) * (target - current)
        if not valid(current, waypoint):
            return None, False
        self.nodes.append(waypoint)
        self.parents.append(parent)
        return len(self.nodes) - 1, extent <= stride

    def root_path(self, index):
        route = []
        while index != -1:
            route.append(self.nodes[index])
            index = self.parents[index]
        return route[::-1]


def shorten_validated_path(path, valid):
    kept = [path[0]]
    i = 0
    while i < len(path) - 1:
        # Previously certified neighboring edges remain the fallback.
        next_index = i + 1
        for j in range(min(len(path) - 1, i + 14), i + 1, -1):
            try:
                clear = valid(path[i], path[j])
            except Rejected:
                return np.asarray(kept + list(path[i + 1:]))
            if clear:
                next_index = j
                break
        kept.append(path[next_index])
        i = next_index
    return np.asarray(kept)


def bidirectional_joint_path(start, goal, limits, valid, *, seed, max_iterations=350, stride=.16):
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    lo, hi = np.asarray(limits, dtype=float).T
    if (start.shape != goal.shape or start.shape != lo.shape or not np.isfinite([start, goal, lo, hi]).all()
            or np.any(lo >= hi) or np.any(np.minimum(start, goal) < lo) or np.any(np.maximum(start, goal) > hi)):
        raise Rejected("joint connector endpoints do not fit the measured joint limits")
    if not valid.point(start) or not valid.point(goal):
        raise Rejected("joint connector has a colliding start or stand-off")
    if valid(start, goal):
        return np.asarray([start, goal])
    rng = np.random.default_rng(seed)
    start_tree, goal_tree = JointTree(start), JointTree(goal)
    for i in range(max_iterations):
        left, right = (start_tree, goal_tree) if i % 2 == 0 else (goal_tree, start_tree)
        if i % 8 == 0:
            target = right.nodes[0]
        elif i % 4 == 0:
            target = rng.uniform(lo, hi)
        else:
            center = rng.uniform() * (goal - start) + start
            target = np.clip(center + rng.normal(0., .30, size=len(start)), lo, hi)
        found, _ = left.extend(target, valid, stride)
        if found is None:
            continue
        meeting = left.nodes[found]
        near = right.nearest(meeting)
        for _ in range(40):
            other, arrived = right.extend(meeting, valid, stride, parent=near)
            if other is None:
                break
            if arrived:
                a, b = left.root_path(found), right.root_path(other)
                if left is goal_tree:
                    a, b = b, a
                return shorten_validated_path(a + b[-2::-1], valid)
            near = other
    raise Rejected("joint connector found no fully checked join within its iteration budget")
