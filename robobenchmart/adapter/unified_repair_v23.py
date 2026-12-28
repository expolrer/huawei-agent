"""Route the final open-gripper approach through exterior shelf clearance."""
from pathlib import Path
import sys

ROOT = Path.home() / 'robot/robobenchmart-dexgraspvla'
CODE = Path(__file__).resolve().parent
DATA = ROOT / 'data/unified_transport_v2'
V22 = DATA / 'unified_v22'
V22_CODE = ROOT / 'versions/unified_transport_v2/precontact_repair_v22'
sys.path.insert(0, str(V22_CODE))
import unified_repair_v22 as prior

repair = prior.repair


def configure():
    prior.configure()
    repair.CODE = CODE
    repair.OUT = DATA/'unified_v23'
    repair.ADJUSTMENTS = ((.004,.001),(.006,.002),(.003,.004),(.002,.006),(.008,.003))
    repair.RECOLLECT = repair.queue.change(repair.RECOLLECT,
        "    execute_phase(capture,planner,goal,'grasp_prefix',40,config)",
        """    front=np.asarray(base.directions_to_shelf[0],dtype=float)
    front[2]=0.
    front/=np.linalg.norm(front)
    pregrasp=sapien.Pose(p=goal.p-.05*front+np.array([0,0,.025]),q=goal.q)
    execute_phase(capture,planner,pregrasp,'grasp_prefix',56,config)
    if np.linalg.norm(capture.actor.pose.sp.p-current_center)>.001:
        raise ValueError('Target moved before final approach')
    execute_phase(capture,planner,goal,'grasp_prefix',56,config)
    if np.linalg.norm(capture.actor.pose.sp.p-current_center)>.001:
        raise ValueError('Open-gripper final approach displaced target')""")
    # Bypass V22's wrapper substitution and select this module's trial entry point.
    def write_new(name, source):
        if name == 'collect_unified_transport.py':
            source = source.replace('from unified_repair_v21 import trial_main',
                                    'from unified_repair_v23 import trial_main')
        compile(source,name,'exec')
        path=CODE/name
        if path.exists():
            if path.read_text()!=source:raise ValueError(f'Different generated source: {path}')
        else:
            with path.open('x') as stream:stream.write(source)
    repair.write_new=write_new


def trial_main():
    configure()
    repair.trial_main()


def main():
    configure()
    for name,digest in repair.queue.load(V22/'plan.json')['code_sha256'].items():
        if repair.queue.sha(V22_CODE/name)!=digest:
            raise ValueError(f'V22 source changed: {name}')
    if sys.argv[1:]!=['--prepare']:
        state=repair.queue.load(V22/'status.json')
        if (state['status']!='partial_train_not_promoted' or not state['all_owned_children_exited']
                or set(state['cases'])!={'slam_210012'} or state['cases']['slam_210012'].get('infrastructure_error')):
            raise RuntimeError('V22 has not normally finished with the remaining seed')
        repair.PRIOR=V22
    repair.main()


if __name__=='__main__':
    main()
