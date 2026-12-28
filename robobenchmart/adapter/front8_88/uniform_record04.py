"""Offline geometry and commands, never supplied to the controller."""
import json
import numpy as np
from scipy.spatial.transform import Rotation


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def errors(ref, actual):
    delta = np.linalg.solve(ref, actual)
    return dict(mm=(1000*np.linalg.norm(delta[:, :3, 3], axis=1)).tolist(),
                deg=np.degrees(Rotation.from_matrix(delta[:, :3, :3]).magnitude()).tolist())


class Recorder:
    def __init__(self, work, robot, hold, transform, target, origin, archive,
                 actions, variation, err, demo_commands, demo_states, root):
        self.work, self.robot, self.hold = work, robot, hold
        self.transform, self.target = transform, target
        self.inverse = np.linalg.inv(origin)
        self.refs = {i: json.loads((root/'uniform36a/00'/f'pose{i}.json').read_bytes())
                     for i in (0, 86)}
        names = self.refs[0]['names']
        assert len(names) == 8 and names == self.refs[86]['names']
        lookup = {link.name: link for link in robot.robot.get_links()}
        self.links = [lookup[n] for n in names]
        self.data = dict(origin=origin.copy(), archive=archive, names=names,
                         improved=actions.copy(), variation=variation, station_err=err,
                         demo_command=demo_commands, demo_state=demo_states)
        self.states, self.commands, self.contacts = [], [], []
        self.audit = {}
        self.sample()
        np.testing.assert_allclose(self.states[0][0][4:13], demo_states[0, [0,1,2,3,4,5,6,7,7]],
                                   atol=1e-5, rtol=0)

    def sample(self):
        i = len(self.states)
        local = lambda link: self.inverse @ self.transform(link.pose)
        q = self.hold.joints_now()
        links = np.stack([local(link) for link in self.links])
        mount = local(self.robot.torso_lift_link)
        base = self.transform(self.robot.base_link.pose).copy()
        self.states.append((q, links, mount, base, local(self.target)))
        if i not in self.refs:
            return
        ref = self.refs[i]
        pose = np.array(ref['links'])
        demo = self.data['demo_state'][i]
        np.testing.assert_allclose(ref['actual'][:7], demo[:7], rtol=0, atol=1e-5)
        self.audit[str(i)] = dict(raw=errors(pose, links),
            compensated=errors(mount @ np.linalg.inv(ref['mount']) @ pose, links),
            arm_deg=np.degrees(q[4:11]-demo[:7]).tolist(),
            jaw_mm=((q[11:13]-demo[7])*1000).tolist(), lift_m=float(q[3]), base_world=base.tolist())

    def tick(self, cap, q, g, attached, source, raw, step):
        i = len(self.commands)
        event = cap.events[i] if i < len(cap.events) else None
        self.commands.append((np.r_[q, g].astype(np.float32), attached, source, raw.copy(), step,
                              bool(event and event['held']), event['clearance_m'] if event else np.nan,
                              int(cap.phase), event is not None))
        if cap.contacts or (event and event['target_neighbor_contact']):
            self.contacts.append(dict(frame=i, contacts=sorted(cap.contacts),
                                      rear=bool(event and event['target_neighbor_contact'])))
        self.sample()

    def finish(self, exc):
        d = self.data
        for key, column in zip(('actual', 'relative_links', 'mount', 'base_world', 'relative_target'),
                               zip(*self.states)):
            d[key] = np.stack(column)
        for key, column in zip(('sent','attached','source','raw','step','held','clearance','phase','valid'),
                               zip(*self.commands)):
            d[key] = np.asarray(column)
        n = len(self.commands)
        info = dict(frames=n, pose=self.audit, collision=self.contacts,
                    stopped=str(exc) if exc else None, state_tolerance=1e-5,
                    command_tolerance=1e-6, indices='pre-state i, sent i, post-state i+1')
        if n:
            m = min(n, len(d['demo_command']))
            k = min(n+1, len(d['demo_state']))
            actual = np.column_stack((d['actual'][:,4:11], d['actual'][:,11:13].mean(axis=1)))
            clear = (d['clearance'] >= .017) & d['held'] & d['attached']
            info.update(first_command=first(abs(d['sent'][:m]-d['demo_command'][:m]).max(1)>1e-6),
                        first_state=first(abs(actual[:k]-d['demo_state'][:k]).max(1)>1e-5),
                        first_correction=first(abs(d['sent']-d['raw']).max(1)>1e-6),
                        first_held=first(d['held']), first_bound_command=first(d['attached']),
                        first_lost=first(np.maximum.accumulate(d['held']) & ~d['held'] & d['valid']),
                        first_clear=first(clear), first_exit6=first(np.cumsum(clear)[5:] -
                            np.r_[0,np.cumsum(clear)][:-6] == 6) if n >= 6 else None)
            if info['first_exit6'] is not None:
                info['first_exit6'] += 5
        with (self.work/'relative04.npz').open('xb') as stream:
            np.savez_compressed(stream, **d)
        with (self.work/'events04.json').open('x') as stream:
            json.dump(info, stream, allow_nan=False)
