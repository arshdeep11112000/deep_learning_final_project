"""Matched development log-Euclidean conditional diffusion. No output eigenvalue repair."""
from covariance_matrix_diffusion import (np,pd,torch,sys,root as base,inputs,year,folds,seeds,
    holding,standard,score,log,json,threadpool_limits,folder,correlation,fit,i,j)
root=base/'log_v1'
root.mkdir(exist_ok=True)
a,b=np.triu_indices(100)
# Squared vector distance equals half the symmetric Frobenius distance.
scale=np.where(a==b,1/np.sqrt(2),1.)
def spectral(v,d):
    return (v*d[:,None,:])@v.transpose(0,2,1)

def decode(vec):
    m=np.empty((len(vec),100,100))
    m[:,a,b]=m[:,b,a]=vec/scale
    ev,v=np.linalg.eigh(m)
    c=correlation(spectral(v,np.exp(ev)))
    assert np.isfinite(c).all()
    np.testing.assert_allclose(c.diagonal(axis1=1,axis2=2),1,atol=1e-10)
    return c

def encode(c,label):
    ev,v=np.linalg.eigh(c)
    d=ev.clip(1e-8)
    packed=spectral(v,np.log(d))[:,a,b]*scale
    restored=decode(packed)
    err=np.max(abs(restored-c))
    drift=np.linalg.norm(restored-c,axis=(1,2)).max()
    print(label,'min',ev.min(),'floored',sum(ev[:,0]<1e-8),'roundtrip',err,'max Frobenius',drift,flush=True)
    assert err<1e-6
    return packed

def prepare():
    raw,lw=inputs()
    z=np.load(folder('residual')/'base.npz')
    np.testing.assert_array_equal(z['dates'],holding.values)
    sector=correlation(z['c'])
    ev,v=np.linalg.eigh(raw)
    x=raw[:,i,j]
    mean=x.mean(1)
    rank=spectral(v[:,:,-4:],ev[:,-4:])
    rank[:,np.arange(100),np.arange(100)]=1.
    half=correlation(spectral(v,np.sqrt(ev.clip(1e-8))))
    constant=np.eye(100)+(1-np.eye(100))*mean[:,None,None]
    h=encode(raw,'sample')
    bank=np.stack([h,encode(half,'half'),encode(rank,'rank'),encode(constant,'constant'),np.zeros_like(h)],1)
    context=np.stack([mean,x.std(1),ev[:,-1]/100,ev[:,-2]/10,ev[:,-4]/5,ev[:,:25].mean(1)],1)
    initial=year==2002
    context=(context-context[initial].mean(0))/context[initial].std(0).clip(.0001)
    targets={'lw':lw,'sector':sector}
    tensors={key:torch.Tensor(encode(c,key)) for key,c in targets.items()}
    return torch.Tensor(bank),torch.Tensor(context.clip(-5,5)),tensors,targets

@torch.no_grad()
def sample(net,bank,context,mode,seed):
    source=bank[:,0]
    prior=decode((source+.1*net(bank,context)).numpy())
    draws=[]
    if mode=='deterministic':
        draws=[prior]
    else:
        gen=torch.Generator().manual_seed(seed+901)
        times=torch.cos(torch.linspace(torch.pi/2,0,9)).square()
        times[0]=0
        for _ in range(4):
            z=torch.randn(source.shape,generator=gen)
            for start,end in zip(times[:-1],times[1:]):
                pred=net(bank,context,z,start.expand(len(z),1))
                noise=(z-start.sqrt()*pred)/(1-start).sqrt()
                z=end.sqrt()*pred+(1-end).sqrt()*noise
            draws.append(decode((source+.1*z).numpy()))
    c=np.mean(draws,0)
    eig=np.linalg.eigvalsh(np.concatenate(draws))
    assert eig.min()>0
    stats=dict(min_ev=eig.min(),max_cond=(eig[:,-1]/eig[:,0]).max(),
        below_old_floor=int((eig[:,0]<.001).sum()),draws=len(eig),
        draw_sd=np.std(draws,axis=0).mean(),reverse_delta=np.sqrt(((c-prior)**2).mean()))
    return c,prior,stats

def run(stage):
    bank,x,targets,teachers=prepare()
    log('prepared',bank.shape)
    early=stage=='early'
    assert early or stage=='late'
    path=root/'selection.json'
    selected={} if early else json.loads(path.read_text())
    rows=[]
    for task in (targets if early else [selected['task']]):
        for mode in ['deterministic','diffusion']:
            all_c=[];all_prior=[]
            for seed in ([42] if early else seeds):
                mats=[];priors=[]
                for t in (folds if early else range(2013,2019)):
                    steps=[40,160,320] if early else [selected['steps']]
                    forecasts=fit(bank,x,targets[task],mode,t,seed,steps,sampler=sample)
                    for step,(c,prior,stats) in forecasts.items():
                        idx=year==t
                        rows.append(dict(task=task,mode=mode,seed=seed,year=t,steps=step,
                            q=score(c,standard[idx])[0].mean(),prior_q=score(prior,standard[idx])[0].mean(),
                            target_mse=((c[:,i,j]-teachers[task][idx][:,i,j])**2).mean(),**stats))
                        if not early:
                            mats.append(c);priors.append(prior)
                if not early:
                    all_c.append(np.concatenate(mats))
                    all_prior.append(np.concatenate(priors))
                log(task,mode,seed)
            if not early:
                np.save(root/(mode+'.npy'),np.mean(all_c,0))
                if mode=='diffusion':np.save(root/'prior.npy',np.mean(all_prior,0))
    d=pd.DataFrame(rows)
    d.to_csv(root/(stage+'.csv'),index=False)
    grid=d.groupby(['task','mode','steps']).agg(q=('q','mean'),minimum=('min_ev','min'),
        worst=('max_cond','max'),below=('below_old_floor','sum'),n=('draws','sum'),
        shift=('reverse_delta','mean'),prior=('prior_q','mean')).reset_index()
    print(grid.round(7).to_string(index=False))
    if early:
        r=grid.query("mode=='diffusion'").sort_values('q').iloc[0]
        path.write_text(json.dumps(dict(task=r.task,steps=int(r.steps))))
        print(path.read_text())

if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[2])
