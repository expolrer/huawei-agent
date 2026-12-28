"""Replan the final grasp from before the original open-finger push."""
from pathlib import Path
import sys

ROOT = Path.home() / 'robot/robobenchmart-dexgraspvla'
CODE = Path(__file__).resolve().parent
DATA = ROOT / 'data/unified_transport_v2'
V21_CODE = ROOT / 'versions/unified_transport_v2/grasp_repair_v21'
sys.path.insert(0, str(V21_CODE))
import unified_repair_v21 as repair


def configure():
    repair.CODE = CODE
    repair.OUT = DATA / 'unified_v22'
    replace = repair.queue.change
    repair.RECOLLECT = replace(repair.RECOLLECT,
        '    prefix = close_start - 8', '    prefix = close_start - 36')
    repair.RECOLLECT = replace(repair.RECOLLECT,
        "    goal = sapien.Pose(p=reference.p+away*outward+np.array([0,0,up]),q=reference.q)",
        """    source_case = ROOT/'data/unified_transport_v2/unified_v17/train/slam_210012'
    events = json.loads((source_case/'physical_events.json').read_text())
    current_center = np.asarray(capture.actor.pose.sp.p)
    if np.linalg.norm(current_center-np.asarray(events[prefix-1]['object_xyz']))>.001:
        raise ValueError('Pre-contact target pose does not match original evidence')
    correction = current_center-np.asarray(events[close_start-1]['object_xyz'])
    if not .008 < np.linalg.norm(correction) < .04:
        raise ValueError('Original pre-close push is not established')
    goal = sapien.Pose(p=reference.p+correction+away*outward+np.array([0,0,up]),q=reference.q)""")
    repair.RECOLLECT = replace(repair.RECOLLECT,
        '        target_actor=target_name)',
        "        target_actor=target_name, reference_recentered=True,\n"
        "        original_push_correction_m=correction.tolist())")
    original_write = repair.write_new

    def write_new(name, source):
        if name == 'collect_unified_transport.py':
            source = source.replace('from unified_repair_v21 import trial_main',
                                    'from unified_repair_v22 import trial_main')
        original_write(name, source)

    repair.write_new = write_new


def trial_main():
    configure()
    repair.trial_main()


def main():
    configure()
    if sys.argv[1:] != ['--prepare']:
        prior = DATA/'unified_v21'
        state = repair.queue.load(prior/'status.json')
        if (state['status'] != 'partial_train_not_promoted'
                or not state['all_owned_children_exited']
                or set(state['cases']) != {'slam_210012'}
                or state['cases']['slam_210012'].get('infrastructure_error')):
            raise RuntimeError('V21 did not finish the target-seed trials normally')
        repair.PRIOR = prior
    repair.main()


if __name__ == '__main__':
    main()
