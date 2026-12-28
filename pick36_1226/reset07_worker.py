"""Development reset only: run by the pinned GPU2 worker before any arm movement."""
def diagnose_reset():
    assert N == 8 and card == 2 and idx == 1 and batch['tag'] == 'reset07_dev'
    group = batch['groups'][0]
    assert len(group) == 8 and all(g['split'] == 'train' for g in group)
    assert group[5]['id'] == 3821 and group[5]['sku'] == 5
    ks = [g['sku'] for g in group]
    before = arr(start)
    for e, g in enumerate(group):
        dy, dx = np.random.default_rng(g['seed']).uniform(-1, 1, 2)*[.006,.002]*g['scale']
        j = g['sku']*3
        before[e,j:j+3,0] += dx
        before[e,j,1] += dy
    dz = batch['reset_z_mm']
    assert dz in (0, 2)
    # Compare the original rest height with the original scene's 2 mm gravity drop.
    # Keep all horizontal offsets, masses, orientations, contacts and 175 steps fixed.
    reset = before.copy()
    reset[:,:,2] += dz*.001
    rt, tgt = setarm(*config(ks))
    setstock(cuda(reset))
    states, joints, velocities, events = [], [], [], []
    for tick in range(175):
        if (run/'stop').exists() or (here/'PAUSE').exists():
            raise InterruptedError('operator')
        sim.step(steps=1)
        states.append(arr(stock()))
        velocities.append(arr(objs.get_velocities()[pick]).reshape(N,108,6))
        joints.append(arr(arm.get_dof_positions()))
        _,_,_,_,cnt,_,_ = cv.get_raw_contact_data(1/240)
        ids = np.flatnonzero(arr(cnt).reshape(-1))
        events.extend([tick, int(se[i]), sn[i]] for i in ids)
    stock_trace = np.stack(states)
    assert stock_trace.shape == (175,8,108,7)
    assert all(np.isfinite(a).all() for a in (stock_trace, joints, velocities))
    path = run/'trace.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, before=before, reset=reset, poses=stock_trace, dofs=names,
                            actual=joints, requested=arr(tgt), velocity=velocities, offsets=offsets)
    angles = tilt(stock_trace)
    disp = np.linalg.norm(stock_trace[:,:,:,:3]-before[None,:,:,:3], axis=-1)
    high = np.flatnonzero(angles[:,5,17] > 1.)
    pos = posecheck(ks, rt, tgt)
    dump(run/'diagnostic.json', dict(dev_only=True, arm_motion=False, accepted=False,
         sha=sha(path), station=pos, robot_contacts=events, dz_mm=dz,
         peak_deg=angles.max(axis=(0,2)).tolist(), final_deg=angles[-1].max(1).tolist(),
         final_mm=(disp[-1].max(1)*1000).tolist(), first_over_1deg=int(high[0]+1) if len(high) else None,
         rear_deg=float(angles[-1,5,17]), rear_peak_deg=float(angles[:,5,17].max())))
    print('RESET_ONLY', dz, float(angles[-1,5,17]), len(events), flush=True)

diagnose_reset()
