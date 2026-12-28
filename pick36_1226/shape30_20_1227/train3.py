"""Fresh 270 samples then 540-only low-LR adaptation. No validation-dependent checkpoint selection."""
from common import *
from collections import Counter,defaultdict
import math
from validate9 import audit_episode
from history9 import *
sys.path.insert(0,str(D.parents[1]))
from keypose9 import fit_geom

def data(rows,device):
    slots=defaultdict(list)
    for r in rows: slots[r['origin']].append(r)
    total=sum(r['frames'] for r in rows)
    vis=torch.empty(total,4,72,96,dtype=torch.int16,device=device)
    history=[];inputs=[];actions=[];masks=[];pos=0
    for dirpath,selected in slots.items():
        pause()
        p=Path(dirpath)
        info=read(p/'results.json')
        assert info['sha']==sha(p/'motion.npz') and info['stage']==scene and info['stream']
        assert info['physics_hz']==240 and info['control_hz']==20
        poses=read(p/'initial.json')
        with np.load(p/'motion.npz',allow_pickle=False) as inp:
            m={k:inp[k] for k in inp.files if k not in ('camera_world','start_stock')}
        n=len(m['action'])
        ix=np.arange(n)[:,None]
        ixh=np.maximum(0,ix-np.array(LAGS))
        future=ix+np.arange(H)
        for r in selected:
            e=r['env']
            assert n==r['frames'] and r['ok'] and not r['events'] and r['digest']==info['sha']
            assert all(info['rows'][e][k]==r[k] for k in ('id','sku','scale','seed'))
            assert m['sku'][e]==r['sku'] and m['seed'][e]==r['seed']
            reason=audit_episode(m,e,poses[e])
            assert not reason,(r['id'],reason)
            q=m['state'][:,e,:8].astype('f')
            force=np.vstack([np.zeros((1,3),'f'),force_signal(m['force'][:-1,e])])
            y=m['action'][:,e,:8].astype('f')[future.clip(max=n-1)]
            y[:,:,:7]-=q[:,None,:7]
            vis[pos:pos+n].copy_(torch.from_numpy(dn.pack(m['obs'][:,e])))
            inputs.append(features(q[ixh],force[ixh]))
            history.append(pos+ixh);actions.append(y);masks.append(future<n)
            pos+=n
        del m
    assert total==pos
    return (vis,)+tuple(torch.from_numpy(np.concatenate(x)).to(device) for x in (history,inputs,actions,masks))

def stats_for(dataset):
    v,ix,q,a,m=dataset
    a=a[m]
    return [x.detach().cpu() for x in (q.mean(0),q.std(0).clamp_min(.001),a.mean(0),a.std(0).clamp_min(.0005))]

def epoch(net,data,stats,alpha,epoch_no,opt,batch=192,limit=None):
    v,ix,qset,aset,mset=data
    device=v.device
    sm,ss,am,sd=stats
    gen=torch.Generator(device=device).manual_seed(2727000+epoch_no)
    idx=torch.randperm(len(v),device=device,generator=gen)
    tot=torch.zeros(2,dtype=torch.float64,device=device)
    net.train()
    for it,k in enumerate(idx.split(batch)):
        if limit is not None and it>=limit:break
        if it%100==0: pause()
        q,a,m=qset[k],aset[k],mset[k]
        h,w=planes(v[ix[k]])
        t=torch.randint(100,(len(k),),device=device,generator=gen)
        eps=torch.randn(a.shape,device=device,generator=gen)
        c=alpha[t,None,None]
        z=torch.where(m[:,:,None],c.sqrt()*((a-am)/sd)+(1-c).sqrt()*eps,eps)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda' or device.type=='cuda'):
            pred=net(z,t,h,w,((q-sm)/ss).clamp(-8,8))
        err=((pred.float()-eps).square().mean(-1)*m).sum();cnt=m.sum()
        tot+=torch.stack([err.detach(),cnt])
        opt.zero_grad(set_to_none=True);(err/cnt).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    loss=(tot[0]/tot[1]).item()
    assert math.isfinite(loss)
    return loss

def train(stage):
    torch.set_num_threads(1)
    torch.manual_seed(9271227)
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    assert stage in ('base','tune')
    base=stage=='base'
    des=read(D/'protocol_v3.json')
    dest=D/stage
    dest.mkdir(exist_ok=True)
    params=des['training'][stage]
    fname=D/(stage+'_data.json')
    rows=read(fname)
    assert Counter(r['sku'] for r in rows)=={k:(30 if base else 20) for k in (SEEN if base else UNSEEN)}
    assert all(r['split']!='test' for r in rows)
    assert len(set(r['seed'] for r in rows))==len(rows)
    assert not {r['seed'] for r in rows}&{r['seed'] for g in des['groups'] for r in g}
    parent=None
    if not base:
        parent=sha(D/'base/final.pt')
        assert read(D/'base/finished.json')['weights']==parent and read(D/'base/finished.json')['contract']['plan']==sha(D/'base_data.json')
    contract=dict(stage=stage,scene=scene,plan=sha(fname),protocol=sha(D/'protocol_v3.json'),parent=parent,adapter=sha(D/'history9.py'),source=sha(WB/'dex_net.py'),train=sha(D/'train3.py'))
    assert contract['adapter']==des['code']['history9.py'] and contract['train']==des['code']['train3.py']
    net=HistDiT().cuda()
    samples=data(rows,'cuda')
    if base:stats=stats_for(samples)
    else:
        ck=torch.load(D/'base/final.pt',map_location='cpu',weights_only=True)
        assert ck['contract']['adapter']==contract['adapter']
        net.load_state_dict(ck['model'])
        stats=ck['stats']
    aux=fit_geom(rows,None if base else ck['geometry'])
    assert len(aux['layers'])==(1 if base else 2)
    alpha=dn.cosine_schedule('cuda')
    ss=[x.cuda() for x in stats]
    opt=torch.optim.AdamW(net.parameters(),lr=params['lr'],weight_decay=.01,fused=True)
    start=1;epochs=params['epochs']
    if (dest/'last.pt').exists():
        ck=torch.load(dest/'last.pt',map_location='cpu',weights_only=True)
        assert ck['contract']==contract
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt'])
        start=ck['epoch']+1
    print('FIT_READY',stage,len(rows),len(samples[0]),start,contract,flush=True)
    for e in range(start,epochs+1):
        pause()
        t=time.monotonic()
        lr=params['lr']*min(1.,e/3)*(.1+.9*(1+math.cos(math.pi*e/epochs))/2)
        for group in opt.param_groups:group['lr']=lr
        loss=epoch(net,samples,ss,alpha,e+(0 if base else 1000),opt)
        meta=dict(epoch=e,train_loss=loss,lr=lr,seconds=round(time.monotonic()-t,2),frames=len(samples[0]))
        ck=dict(model=net.state_dict(),geometry=aux,stats=stats,contract=contract,epoch=e,opt=opt.state_dict())
        dn.atomic_save(ck,dest/'last.pt')
        put(dest/f'epoch{e:03}.json',meta)
        print('EPOCH',stage,e,meta,flush=True)
    assert ck['epoch']==epochs
    dn.atomic_save({k:v for k,v in ck.items() if k!='opt'},dest/'final.pt')
    put(dest/'finished.json',dict(contract=contract,epoch=epochs,weights=sha(dest/'final.pt')))
def smoke():
    torch.set_num_threads(2)
    rows=[r for r in archive() if r['sku'] in SEEN and r['id']<3620]
    net=HistDiT()
    dataset=data(rows,'cpu')
    stats=stats_for(dataset)
    score=epoch(net,dataset,stats,dn.cosine_schedule('cpu'),1,torch.optim.AdamW(net.parameters()),batch=8,limit=2)
    fn=infer_fn(dict(model=net.state_dict(),stats=stats),'cpu')
    r=rows[0];e=r['env']
    with np.load(Path(r['origin'])/'motion.npz') as f:
        z=fn(f['obs'][:5,e:e+1],f['state'][:5,e:e+1],f['force'][:4,e:e+1])
    assert z.shape==(1,16,8)
    print('SMOKE',len(rows),[x.shape for x in dataset],score,z.shape)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:train(sys.argv[1])
