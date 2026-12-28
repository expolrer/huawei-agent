ks=batch['ks']
rt,tt=setarm(*config(ks))
setstock(start)
sim.step(steps=150)
xx=observe(ks,True)
print('WARM',xx.shape,xx.dtype,xx[:,1].sum(),xx[:,3].sum(),flush=True)
assert xx.shape==(N,4,144,192) and xx[:,1].sum()>0
np.save(run/'warm.npy',xx)
