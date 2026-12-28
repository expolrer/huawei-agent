"""Attach to a single-environment SAPIEN robot before the first observation."""
from mast_complete import TelescopicMast

def attach_mast(env):
    sim=env.unwrapped
    if hasattr(sim,'retail_mast'):
        return sim.retail_mast
    if len(sim.scene.sub_scenes)!=1:
        raise ValueError('expected a single retail scene')
    links={link.name:link for link in sim.agent.robot.get_links()}
    fixed,moving=links['torso_fixed_link'],links['torso_lift_link']
    mast=TelescopicMast(sim.scene.sub_scenes[0])
    import sapien
    cover=links['bellows_link2']._objs[0].entity.find_component_by_type(sapien.render.RenderBodyComponent)
    if cover is not None:cover.disable()
    def sync():
        return mast.update(fixed.pose.sp.to_transformation_matrix(),moving.pose.sp.to_transformation_matrix())
    previous=sim._after_simulation_step
    def after_physics():
        previous()
        sync()
    sync()
    sim._after_simulation_step=after_physics
    sim.retail_mast=mast
    return mast
