"""Conditional diffusion on all off-diagonal elements of the sample correlation correction."""
from covariance_matrix_vae import (np,pd,torch,nn,sys,root,inputs,indices,late,year,score,standard,
    seeds,folds,log,json,threadpool_limits,holding)
from covariance_trial_verify import folder
from covariance_models import correlation
from sklearn.covariance import ledoit_wolf
assert (root/'vae_paired.csv').exists()
i,j=np.triu_indices(100,1)
def prepare():
    raw,lw=inputs()
    z=np.load(folder('residual')/'base.npz')
    np.testing.assert_array_equal(z['dates'],holding.values)
    sector=correlation(z['c'])
    ev,v=np.linalg.eigh(raw)
    assert ev.min()>0
    p=v[:,:,-4:]*np.sqrt(ev[:,None,-4:])
    rank=p@p.transpose(0,2,1)
    half=correlation((v*np.sqrt(ev[:,None,:]))@v.transpose(0,2,1))
    x=raw[:,i,j]
    mean=x.mean(1)
    # Candidate entry filters computed only from the noisy sample.
    mats=[x,half[:,i,j],rank[:,i,j],np.broadcast_to(mean[:,None],x.shape),np.zeros_like(x)]
    bank=np.stack(mats,1)
    context=np.stack([mean,x.std(1),ev[:,-1]/100,ev[:,-2]/10,ev[:,-4]/5,ev[:,:25].mean(1)],1)
    initial=year==2002
    context=(context-context[initial].mean(0))/context[initial].std(0).clip(.0001)
    return torch.Tensor(bank),torch.Tensor(context.clip(-5,5)),{'lw':torch.Tensor(lw[:,i,j]),'sector':torch.Tensor(sector[:,i,j])}

class Denoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.prior=nn.Linear(32,5)
        self.gate=nn.Sequential(nn.Linear(35,16),nn.SiLU(),nn.Linear(16,2))
    def forward(self,bank,context,z=None,a=None):
        h=self.encoder(context)
        w=torch.softmax(self.prior(h),1)
        # Predict x0, a clean residual in units of 0.1 in the chosen coordinates.
        mu=((w[:,None,:]@bank).squeeze(1)-bank[:,0])*10
        if z is None:return mu
        innovation=z-a.sqrt()*mu
        g=self.gate(torch.cat([h,a,innovation.square().mean(1,keepdim=True),
                                (innovation*bank[:,0]).mean(1,keepdim=True)],1))
        # Learned time-dependent bounded residual correction with symmetric
        # elementwise nonlinearity. The high-noise endpoint ignores pure noise.
        gain=torch.sigmoid(g[:,:1])*a.sqrt()
        return mu+gain*(innovation+.5*torch.tanh(g[:,1:])*torch.tanh(innovation))

def project(x):
    c=np.broadcast_to(np.eye(100),(len(x),100,100)).copy()
    c[:,i,j]=x
    c[:,j,i]=x
    ev,v=np.linalg.eigh(c)
    ok=ev[:,0]<.001
    if ok.any():
        b=v[ok]
        c[ok]=correlation((b*ev[ok].clip(.001)[:,None,:])@b.transpose(0,2,1))
    return c,ok.mean()

@torch.no_grad()
def sample(net,bank,context,mode,seed):
    if mode=='deterministic':
        c,freq=project((bank[:,0]+.1*net(bank,context)).numpy())
        return c,freq,0.,0.
    # Eight deterministic DDIM reverse transitions from independent Gaussian
    # endpoints. Off-diagonals are indexed once to enforce exact symmetry.
    gen=torch.Generator().manual_seed(seed+901)
    draws=[];floor=[]
    times=torch.cos(torch.linspace(torch.pi/2,0,9)).square()
    times[0]=0
    for _ in range(4):
        z=torch.randn(bank[:,0].shape,generator=gen)
        for a,b in zip(times[:-1],times[1:]):
            pred=net(bank,context,z,a.expand(len(z),1))
            eps=(z-a.sqrt()*pred)/(1-a).sqrt()
            z=b.sqrt()*pred+(1-b).sqrt()*eps
        c,p=project((bank[:,0]+.1*z).numpy())
        draws.append(c)
        floor.append(p)
    mean=np.mean(draws,0)
    direct,_=project((bank[:,0]+.1*net(bank,context)).numpy())
    return mean,np.mean(floor),np.std(draws,axis=0).mean(),np.sqrt(((mean-direct)**2).mean())

def fit(bank,context,target,mode,t,seed,steps,sampler=sample):
    train,test=indices(t)
    torch.manual_seed(seed)
    net=Denoise()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    rng=torch.Generator().manual_seed(seed+391+t)
    result={}
    for step in range(1,max(steps)+1):
        idx=train[torch.randint(len(train),(16,),generator=rng).numpy()]
        x=bank[idx]
        clean=10*(target[idx]-x[:,0])
        if mode=='diffusion':
            a=torch.cos(torch.rand(len(idx),1)*torch.pi/2).square()
            z=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
            pred=net(x,context[idx],z,a)
        else:pred=net(x,context[idx])
        obj=(pred-clean).square().mean()
        opt.zero_grad()
        obj.backward()
        opt.step()
        if step in steps:
            result[step]=sampler(net,bank[test],context[test],mode,t+seed*10000)
    return result

def run(stage):
    bank,x,targets=prepare()
    log('prepared',bank.shape)
    rows=[]
    if stage=='early':
        for task,target in targets.items():
            for mode in ['deterministic','diffusion']:
                for t in folds:
                    for step,(c,p,sd,delta) in fit(bank,x,target,mode,t,42,[40,160,320]).items():
                        rows.append(dict(task=task,mode=mode,year=t,steps=step,q=score(c,standard[year==t])[0].mean(),
                            projected=p,draw_sd=sd,reverse_delta=delta))
                log(task,mode)
        d=pd.DataFrame(rows)
        d.to_csv(root/'diffusion_early.csv',index=False)
        grid=d.groupby(['task','mode','steps']).mean().reset_index()
        print(grid.round(7).to_string(index=False))
        r=grid.query("mode=='diffusion'").sort_values('q').iloc[0]
        lock=dict(task=r.task,steps=int(r.steps))
        (root/'diffusion_lock.json').write_text(json.dumps(lock))
        print(lock)
        return
    assert stage=='late'
    lock=json.loads((root/'diffusion_lock.json').read_text())
    task=lock['task']
    steps=lock['steps']
    for mode in ['diffusion','deterministic']:
        forecasts=[]
        for seed in seeds:
            mats=[]
            for t in range(2013,2019):
                c,p,sd,delta=fit(bank,x,targets[task],mode,t,seed,[steps])[steps]
                rows.append(dict(task=task,mode=mode,year=t,seed=seed,q=score(c,standard[year==t])[0].mean(),
                            projected=p,draw_sd=sd,reverse_delta=delta,
                            target_mse=((c[:,i,j]-targets[task][year==t].numpy())**2).mean()))
                mats.append(c)
            forecasts.append(np.concatenate(mats))
            log(mode,seed)
        np.save(root/(mode+'.npy'),np.mean(forecasts,0))
    pd.DataFrame(rows).to_csv(root/'diffusion_diagnostics.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[2])
