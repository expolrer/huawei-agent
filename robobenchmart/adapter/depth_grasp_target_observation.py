"""Derive explicit target geometry from the synchronized depth cameras and mask."""

import numpy as np

from depth_grasp_target_anchor import CV_TO_GL, TargetDepthUnavailable, anchor_from_mask


TARGET_OBSERVATION="head_mask_target_in_head_and_wrist_cv_v1"
FEATURES=10
KEYS=("head_depth_raw_mm","head_mask","head_intrinsic_cv","head_cam2world_gl","wrist_cam2world_gl")


def camera_to_world(pose):
    pose=np.asarray(pose,dtype=float)
    if (pose.shape!=(4,4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3],[0.,0.,0.,1.],rtol=0,atol=1e-6)):
        raise ValueError("Missing rigid camera pose")
    axes=pose[:3,:3]*CV_TO_GL
    if not np.allclose(axes.T@axes,np.eye(3),rtol=0,atol=1e-5) or np.linalg.det(axes)<=0.:
        raise ValueError("Camera pose is not a proper rotation")
    return axes,pose[:3,3]


def frame_features(frame,i=0):
    raw,mask,k,head,wrist=(frame[key][i] for key in KEYS)
    wrist_axes,wrist_origin=camera_to_world(wrist)
    try:
        centre,spread,head_axes,head_origin=anchor_from_mask(raw,mask,k,head)
    except TargetDepthUnavailable:
        return np.zeros(FEATURES,dtype=np.float32)
    world=head_origin+head_axes@centre
    target_from_wrist=wrist_axes.T@(world-wrist_origin)
    return np.asarray([*centre,*target_from_wrist,*spread,1.],dtype=np.float32)


def episode_features(data):
    # NPZ fields are loaded once per episode, not on every frame.
    values={key:data[key] for key in KEYS}
    lengths={len(x) for x in values.values()}
    if len(lengths)!=1 or not next(iter(lengths)):
        raise ValueError("Unaligned or empty target observation streams")
    return np.stack([frame_features(values,i) for i in range(next(iter(lengths)))])


def load_episode_features(root, records):
    result={}
    for record in records:
        key=record["file"]
        if key in result:
            raise ValueError("Duplicate target feature episode")
        with np.load(root/key,allow_pickle=False) as data:
            features=episode_features(data)
        if features.shape!=(record["frames"],FEATURES) or not np.isfinite(features).all():
            raise ValueError("Target feature frames do not match the verified action stream")
        result[key]=features
    return result
