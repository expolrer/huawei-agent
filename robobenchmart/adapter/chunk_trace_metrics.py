"""Pure array metrics for full forecasts versus actually executed prefixes."""
import numpy as np


def block_metrics(actions, chunk):
    actions=np.asarray(actions)
    if actions.shape!=(32,8) or not np.isfinite(actions).all() or chunk not in [4,8,16,32]:
        raise ValueError('Expected a finite 32x8 forecast and supported execution chunk')
    opens=np.flatnonzero(actions[:,7]>.5)
    first=int(opens[0]) if len(opens) else None
    return dict(first_open_offset=first,prefix_gripper_max=float(actions[:chunk,7].max()),
                tail_gripper_max=float(actions[chunk:,7].max()) if chunk<32 else None,
                opening_only_in_unexecuted_tail=bool(first is not None and first>=chunk))


def delivered_error(blocks, actual, chunk):
    predicted=np.concatenate([np.asarray(x)[:chunk] for x in blocks],axis=0)
    actual=np.asarray(actual)
    if len(predicted)<len(actual) or actual.ndim!=2 or actual.shape[1]<8:
        raise ValueError('Incomplete forecasts or action recording')
    predicted=predicted[:len(actual)].copy()
    predicted[:,7]=np.clip(predicted[:,7],-1,1)
    return float(np.abs(predicted-actual[:,:8]).max())
