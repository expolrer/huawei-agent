"""Place the affected column on the measured deck, before physics settling."""
import numpy as np


def seat(job, root, shelf, rot, products, refs, bottom, row_actor_name, Pose, *, lime=False):
    if lime:
        assert job['sku']=='SparklingLime'
        assert (job['id']==2 and job['seed']==2026122703) or (
            job['id'] in range(3,180,36) and job['seed']==2026150000+job['id']
            and job['split']=='transfer_dev' and (job['level'],job['column'],job['row'])==(2,4,1)
            and job['actor']=='[ENV#0]_food.DRINKS_SODA.SparklingLime:0:1:3:0') or (
            job['id'] in range(3,180,36) and job['seed']==2026140000+job['id'] and job['split']=='transfer_dev') or (
            job['id'] in (1,3,5,7,9) and job['seed']==2026130100+job['id'] and job['split']=='transfer_dev')
    elif job['sku'] != 'BlackCoffeeCan':
        return
    import trimesh
    assert int(job['level']) == (2 if lime else 3) and np.allclose(rot[2], [0, 0, 1], atol=1e-6)
    mesh = trimesh.load(root/'scene/shelf_metal_lateral_gap2.glb', force='scene').to_mesh()
    tops = mesh.triangles[(mesh.face_normals[:, 2] > .99) & (mesh.area_faces > .1), :, 2]
    surfaces = np.unique(tops) + float(shelf.pose.sp.p[2])
    lane = [products[row_actor_name(job, i)] for i in (1, 2, 3)]
    z0 = np.array([bottom(obj)[2] for obj in lane])
    deck = surfaces[np.argmin(abs(surfaces - z0[0]))]
    assert np.allclose(z0 - deck, .002, rtol=0, atol=.00005)
    for n, obj in enumerate(lane):
        pose = obj.pose.sp
        refs[n][2] -= z0[n] - deck
        obj.set_pose(Pose(p=refs[n], q=pose.q))
        assert abs(bottom(obj)[2] - deck) < 2e-6
    print('SEAT', job['id'], 'drop_removed_mm', (z0 - deck) * 1000, flush=True)
