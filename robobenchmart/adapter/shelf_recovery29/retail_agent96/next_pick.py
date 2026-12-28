"""Call only the live depth pick; preserve earlier items and audit contacts in the same world."""
from pathlib import Path
import json,sys
from unittest.mock import patch
import numpy as np
from full_shelf_recipe_close96 import entity_names
from dataset_station import as_array

def pick_current(env,shelf,products,slot,out,planner,delivered):
    runs=Path(__file__).resolve().parent.parent
    root=runs.parent
    archived=runs/'nofeed_BlackCoffeeCan96.4fofDLLE'
    sys.path.append(str(archived))
    import no_feed_pick96 as skill
    import collect_depth_grasp_pilot as sim
    skill.planner=planner
    out.mkdir()
    manifest=json.loads((root/'data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work/manifest.json').read_bytes())
    job=next(dict(j) for j in manifest['placement_records'] if j['actor']==slot['actor'])
    if job['sku']!=slot['sku'] or job['row']!=slot['row']:raise RuntimeError('job mismatch')
    for k,sign in [('collision_min_m',-1),('collision_max_m',1)]:
        job[k]=(np.array(slot['nominal_center_shelf_m'])+sign*.5*np.array(slot['size_m'])).tolist()
    basket=entity_names(next(link for link in env.unwrapped.agent.robot.get_links() if link.name=='basket'))
    accepted={n for item in delivered for n in entity_names(item)}
    monitor=sim.Capture.monitor
    def inspect(self):
        monitor(self)
        # Only basket support of inventory already verified inside is expected.
        for key in tuple(self.contacts):
            kind,body,item=key
            if kind=='robot_neighbor' and body in basket and item in accepted:
                self.contacts.remove(key)
    with patch.object(sim.Capture,'monitor',inspect):
        report=skill.pick(env,shelf,products,job,out)
    report['station_after']=as_array(env.unwrapped.agent.robot.get_qpos()).tolist()
    (out/'pick.json').write_text(json.dumps(report,default=lambda x:x.tolist(),indent=2))
    if not report['score']['held_clear']:raise RuntimeError('depth pick did not exit held')
    return report
