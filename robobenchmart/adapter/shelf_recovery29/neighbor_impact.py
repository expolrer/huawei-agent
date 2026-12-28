"""Independent collision/tilt evidence, never used for control."""

from contextlib import contextmanager

import numpy as np


@contextmanager
def protect_payload_neighbors(env, target):
    """Stop the simulation if a held or closing object disturbs other stock."""
    body = env.unwrapped
    target_names = {getattr(s, "entity", s).name for s in target._objs}
    stock_names = {getattr(s, "entity", s).name for actor in body.actors["products"].values()
                   for s in actor._objs} - target_names

    def active():
        out = {}
        for contact in body.scene.get_contacts():
            a, b = (getattr(s, "entity", s).name for s in contact.bodies)
            if b in target_names:
                a, b = b, a
            if a not in target_names or b not in stock_names or not contact.points:
                continue
            impulse = max(float(np.linalg.norm(p.impulse)) for p in contact.points)
            depth = max(0., -min(float(p.separation) for p in contact.points))
            if impulse > .0005 or depth > .0001:
                old_impulse, old_depth = out.get(b, (0., 0.))
                out[b] = (max(impulse, old_impulse), max(depth, old_depth))
        return out

    initial = active()
    events = []
    previous = body._after_simulation_step
    ticks = 0

    def inspect():
        nonlocal ticks
        previous()
        ticks += 1
        for name, (impulse, depth) in active().items():
            old = initial.get(name)
            if old is None or impulse > old[0] + .0005 or depth > old[1] + .0001:
                events.append(dict(product=name, substep=ticks, impulse_ns=impulse, depth_m=depth))
                raise RuntimeError(f"payload-stock contact protection: {name}")

    report = dict(initial_product_contacts=initial, events=events)
    body._after_simulation_step = inspect
    try:
        yield report
    finally:
        body._after_simulation_step = previous
        report["guarded_physics_substeps"] = ticks


def inventory_pose(actor):
    m = np.asarray(actor.pose.sp.to_transformation_matrix(), dtype=float)
    return dict(position_world_m=m[:3, 3].tolist(),
                tilt_to_gravity_deg=float(np.rad2deg(np.arccos(np.clip(m[2, 2], -1., 1.)))))


class NeighborImpact:
    def __init__(self, env, target):
        self.env = env.unwrapped
        products = self.env.actors["products"]
        self.target_name = next(name for name, actor in products.items() if actor is target)
        self.products = products
        self.by_entity = {getattr(ob, "entity", ob).name: name for name, actor in products.items()
                          for ob in actor._objs}
        self.before = self.snapshot()
        target_xyz = np.asarray(self.before[self.target_name]["position_world_m"])
        self.closest = sorted((name for name in products if name != self.target_name),
                              key=lambda name: np.linalg.norm(target_xyz - self.before[name]["position_world_m"]))[:3]
        self.contacts = {}
        self.after_impact = None
        self.substeps = 0

    def snapshot(self):
        return {name: inventory_pose(actor) for name, actor in self.products.items()}

    @contextmanager
    def during_disturbance(self):
        previous = self.env._after_simulation_step

        def inspect():
            previous()
            self.substeps += 1
            for contact in self.env.scene.get_contacts():
                a, b = (self.by_entity.get(getattr(o, "entity", o).name) for o in contact.bodies)
                if b == self.target_name:
                    a, b = b, a
                if a != self.target_name or b is None or b == a:
                    continue
                impulse = max((float(np.linalg.norm(point.impulse)) for point in contact.points), default=0.)
                row = self.contacts.setdefault(b, dict(first_physics_substep=self.substeps,
                                                       sampled_contact_substeps=0, max_point_impulse_ns=0.))
                row["sampled_contact_substeps"] += 1
                row["max_point_impulse_ns"] = max(impulse, row["max_point_impulse_ns"])

        self.env._after_simulation_step = inspect
        try:
            yield
        finally:
            self.env._after_simulation_step = previous
            self.after_impact = self.snapshot()

    def receipt(self, *, completed_recovery=False):
        end = self.snapshot()
        if self.after_impact is None:
            raise ValueError("disturbance was not observed")
        names = list(dict.fromkeys([self.target_name, *self.closest, *self.contacts]))
        items = []
        for name in names:
            a, b, c = (states[name] for states in (self.before, self.after_impact, end))
            items.append(dict(name=name, before_disturbance=a, after_disturbance=b,
                              **{"after_recovery" if completed_recovery else "at_attempt_end": c},
                              disturbance_displacement_m=float(np.linalg.norm(np.subtract(
                                  a["position_world_m"], b["position_world_m"]))),
                              subsequent_displacement_m=float(np.linalg.norm(np.subtract(
                                  b["position_world_m"], c["position_world_m"]))),
                              direct_target_contacts_during_disturbance=self.contacts.get(name)))
        return dict(target=self.target_name, disturbance_substeps=self.substeps, items=items,
                    completed_recovery=completed_recovery, used_for_control=False)
