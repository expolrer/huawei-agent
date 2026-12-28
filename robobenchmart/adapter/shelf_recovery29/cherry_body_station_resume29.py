"""Continue the same body-contact corridor checks without rerunning IK or RRT."""

from hashlib import sha256
from pathlib import Path

import numpy as np

import cherry_body_support29 as body
from cherry_dense_connector29 import edge_samples
from cherry_visual_retarget29 import translated_prefix
from dataset_station import as_array
from recovery import Rejected


BASE_BODY_SHA = "e6944db7d158ab918100f9b0aa8472a71978e669b9755aade18b224015a1916d"


def verified_station_path(receipt, station_arm, limits, family_size):
    if (receipt.get("connector_origin") != "dataset_station" or not receipt.get("raised_palm")
            or not receipt.get("geometry_only") or not receipt.get("high_contact_feedback")
            or receipt.get("pose_hypotheses") != family_size
            or receipt.get("arm_commands") != 0 or receipt.get("contact_commands") != 0):
        raise Rejected("station receipt is not for this geometry-only pose family")
    rows = [(p, b) for p in receipt["candidates"] for b in p["branches"]
            if b.get("stage") == "pose_family" and b.get("nominal_touch", {}).get("status") == "body_first_touch"
            and not b.get("first_failed_hypothesis")]
    if len(rows) != 1:
        raise Rejected("expected exactly one partially checked path")
    p, b = rows[0]
    done = b.get("verified_hypotheses")
    if type(done) is not int or not 0 < done < family_size or p.get("finger") != "r_gripper_finger_link":
        raise Rejected("station receipt has no resumable visual prefix")
    nodes = np.asarray(b["nodes_rad"], dtype=float)
    if (nodes.ndim != 2 or nodes.shape[1] != len(station_arm) or not 2 <= len(nodes) <= 400
            or not np.isfinite(nodes).all() or not np.allclose(nodes[0], station_arm, atol=1e-8, rtol=0.)
            or np.any(nodes < limits[:, 0]) or np.any(nodes > limits[:, 1])):
        raise Rejected("station path changed its measured start or joint limits")
    prefix = np.vstack([edge_samples(a, z) for a, z in zip(nodes[:-1], nodes[1:])])
    if len(prefix) != b["samples"] or len(prefix) > 4000:
        raise Rejected("station path no longer has the recorded sample count")
    return p, nodes, prefix, done


def resume_station(checker, pose, family, model, receipt, station_start, feedback, *, progress=None,
                   receipt_digest=None, batch=114):
    from mplib.collision_detection.fcl import CollisionRequest

    if sha256(Path(body.__file__).read_bytes()).hexdigest() != BASE_BODY_SHA:
        raise Rejected("original contact and collision implementation changed")
    start = checker.start.copy()
    indices = checker.indices
    joints = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in indices])
    p, nodes, dense, done = verified_station_path(receipt, station_start[indices], limits, len(family))
    surface = model.support_points(96)
    supports = body.ideal_support_set(pose, surface)
    candidates = body.corrected_raised_stances(body.body_proposals(pose, model, supports, raised_palm=True),
                                             feedback, full_only=True)
    keys = ("aim", "drive", "orientation", "precontact", "height_correction_m")
    matches = [c for c in candidates if c["wrist_down_deg"] == p["wrist_down_deg"]
               and all(np.allclose(c[k], p[k], rtol=0., atol=1e-9) for k in keys)]
    if len(matches) != 1:
        raise Rejected("station receipt belongs to another observed body contact")
    q = station_start.copy()
    q[indices] = nodes[-1]
    drive = np.asarray(p["drive"], dtype=float)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    height = float(model.z[-1])
    report = dict(status="checking_recorded_station_path", carried_prefix=done, verified_hypotheses=done,
                  pose_hypotheses=len(family), source_receipt_sha256=receipt_digest, checked_hypotheses=[],
                  nodes_rad=nodes.tolist(), samples=len(dense), arm_commands=0, contact_commands=0)
    try:
        contact = [q, *translated_prefix(checker, q, checker.scene.plan_from_slot[:3, :3] @ drive * .008,
                                         limits, .000075)]
        report["nominal_touch"] = body.first_body_touch(checker, pose, contact, p["finger"], drive, request,
                                                        height, surface)
        if report["nominal_touch"]["status"] != "body_first_touch":
            raise Rejected("recorded nominal contact no longer matches")
        for i, variant in enumerate(family):
            checker.place(variant, station_start)
            if checker.world.check_collision():
                report["first_failed_hypothesis"] = dict(index=i, status="station_start_collision")
                raise Rejected("visual pose is unsafe at the measured station start")
        for i in range(done, min(done + batch, len(family))):
            variant = family[i]
            checker.place(variant, station_start)
            for tick, sample in enumerate(dense):
                checker.world.set_qpos_all(sample)
                collisions = checker.world.check_collision()
                if collisions:
                    report["first_failed_hypothesis"] = dict(index=i, sample=tick, status="connector_collision",
                                                            pairs=sorted({tuple(sorted((c.link_name1, c.link_name2)))
                                                                          for c in collisions}))
                    raise Rejected("recorded connector collides under a remaining visual hypothesis")
            touch = body.first_body_touch(checker, variant, contact, p["finger"], drive, request, height, surface)
            if touch["status"] != "body_first_touch":
                report["first_failed_hypothesis"] = dict(index=i, **touch)
                raise Rejected("recorded first contact fails under a remaining visual hypothesis")
            report["checked_hypotheses"].append(dict(index=i, contact_sample=touch["sample"],
                                                     min_righting_lever_m=min(w["minimum_righting_lever_m"]
                                                                               for w in touch["witnesses"])))
            report["verified_hypotheses"] = i + 1
            if progress:
                progress(report)
        report["status"] = ("recorded_station_geometry_checked" if report["verified_hypotheses"] == len(family)
                            else "recorded_station_batch_checked")
    except Rejected as exc:
        report.update(status="recorded_station_geometry_rejected", reason=str(exc))
    finally:
        checker.start = start
        checker.place(pose, start)
        if progress:
            progress(report)
    return report
