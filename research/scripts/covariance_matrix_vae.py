"""Direct sample correlation VAE on the matched development panel only."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('outputs/covariance_env').resolve()))
import torch
from torch import nn
from covariance_models import np,pd,cache,history,standard,vol,holding,signals,score,log,threadpool_limits
assert '--matched' in sys.argv and holding[-1]==pd.Timestamp('2018-10-26')
assert (signals<holding).all() and history.shape[1:]==(104,100)
torch.set_num_threads(1)
root=cache/'trials'/'direct_matrix_v1'
root.mkdir(exist_ok=True)
year=holding.year
late=year>=2013
seeds=[42,1,2]
folds=[2008,2011,2012]
def indices(t):
    tr=np.flatnonzero((year<t)&(year>=2002))
    te=np.flatnonzero(year==t)
    assert holding[tr].max()<=signals[te].min()
    return tr,te

def inputs():
    h=history-history.mean(1,keepdims=True)
    h=h/np.linalg.norm(h,axis=1,keepdims=True)
    raw=h.transpose(0,2,1)@h
    lw=np.load(cache/'LW104.npy').astype(float)
    np.testing.assert_allclose(raw.diagonal(axis1=1,axis2=2),1,atol=1e-9)
    for i in range(0,len(raw),31):
        np.testing.assert_allclose(raw[i],np.corrcoef(history[i].T),atol=1e-8)
    return raw,lw

def encode_input(raw,k):
    # Restrict to the first k eigendirections. Signs cancel in the decoded Gram matrix.
    ev,v=np.linalg.eigh(raw)
    ev=ev[:,::-1][:,:k].copy()
    v=v[:,:,::-1][:,:,:k].copy()
    assert ev.min()>0
    scores=v*np.sqrt(ev[:,None,:])
    f=np.stack([np.log(ev),np.log(100*(v**4).sum(1)),np.broadcast_to(ev[:,:1]/50,ev.shape),
                np.broadcast_to(np.arange(k)/24,ev.shape)],2)
    return torch.Tensor(scores),torch.Tensor(f)

class MatrixVAE(nn.Module):
    def __init__(self,variational):
        super().__init__()
        self.stoch=variational
        self.enc=nn.Sequential(nn.Linear(4,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,2))
        self.dec=nn.Sequential(nn.Linear(1,16),nn.SiLU(),nn.Linear(16,1))
        for final in (self.enc[-1],self.dec[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
    def decode(self,z):
        energy=torch.log1p(z.square().sum(1))
        gain=torch.exp(.65*torch.tanh(self.dec(energy.unsqueeze(-1)).squeeze(-1)))
        b=z*gain[:,None,:]
        systematic=b@b.mT
        diag=systematic.diagonal(dim1=1,dim2=2)
        unique=.015+torch.nn.functional.softplus(1-diag-.015,beta=25)
        a=systematic+torch.diag_embed(unique)
        inv=(diag+unique).rsqrt()
        return a*inv[:,:,None]*inv[:,None,:]
    def forward(self,x,f):
        p=self.enc(f)
        mu=x*torch.exp(.7*torch.tanh(p[:,None,:,0]))
        lv=(-8+p[:,:,1]).clamp(-15,-1)
        kl=.5*(mu.square().mean()+(lv.exp()-lv-1).mean())
        z=mu
        if self.training and self.stoch:z=mu+torch.randn_like(mu)*(.5*lv[:,None]).exp()
        return self.decode(z),kl,lv

def train(x,f,target,mode,t,seed,steps):
    tr,te=indices(t)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(391+seed+t)
    net=MatrixVAE(mode=='vae')
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    out={}
    for step in range(1,max(steps)+1):
        idx=tr[torch.randint(len(tr),(16,),generator=gen).numpy()]
        net.train()
        c,kl,_=net(x[idx],f[idx])
        loss=(c-target[idx]).square().mean()
        if mode=='vae':loss=loss+1e-5*kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in steps:
            net.eval()
            with torch.no_grad():
                c,kl,lv=net(x[te],f[te])
                out[step]=(c.numpy().astype(float),kl.item(),(.5*lv).exp().mean().item())
    return out

def run(stage):
    raw,lw=inputs()
    x,f=encode_input(raw,24)
    # Test end-to-end equivariance by recomputing the decomposition in a new order.
    perm=np.random.default_rng(8).permutation(100)
    a,b=encode_input(raw[:4,perm][:,:,perm],24)
    net=MatrixVAE(True).eval()
    with torch.no_grad():
        for p in net.parameters():p.uniform_(-.15,.15)
        torch.testing.assert_close(net(a,b)[0],net(x[:4],f[:4])[0][:,perm][:,:,perm],atol=2e-5,rtol=1e-5)
    log('matrix checks passed')
    targets={'self':torch.Tensor(raw),'lw':torch.Tensor(lw)}
    if stage=='early':
        rows=[]
        for k in [2,4,8,24]:
            for task,target in targets.items():
                for mode in ['vae','ae']:
                    for t in folds:
                        te=year==t
                        for step,(c,kl,sd) in train(x[:,:,:k],f[:,:k],target,mode,t,42,[40,160,320]).items():
                            rows.append(dict(k=k,task=task,mode=mode,year=t,steps=step,
                                q=score(c,standard[te])[0].mean(),mse=((c-target[te].numpy())**2).mean(),kl=kl,sd=sd))
                    log(task,mode,k)
        d=pd.DataFrame(rows)
        d.to_csv(root/'vae_early.csv',index=False)
        grid=d.groupby(['task','mode','k','steps']).q.mean().reset_index()
        print(grid.to_string(index=False))
        # Choose within each target by VAE QLIKE. Match the control's schedule and rank.
        lock={}
        for task in targets:
            a=grid.query("mode=='vae' and task==@task").sort_values('q').iloc[0]
            lock[task]=[int(a.k),int(a.steps),float(a.q)]
        lock['primary']=min(targets,key=lambda task:lock[task][-1])
        (root/'vae_lock.json').write_text(json.dumps(lock,indent=2))
        print(lock)
        return
    assert stage=='late'
    lock=json.loads((root/'vae_lock.json').read_text())
    checks=[]
    for task,target in targets.items():
        k,steps,_=lock[task]
        for mode in ['vae','ae']:
            key=mode+'_'+task
            stack=[]
            for seed in seeds:
                pred=[]
                for t in range(2013,2019):
                    c,kl,sd=train(x[:,:,:k],f[:,:k],target,mode,t,seed,[steps])[steps]
                    pred.append(c)
                    checks.append(dict(model=key,year=t,seed=seed,kl=kl if mode=='vae' else 0,
                        sd=sd if mode=='vae' else 0,reconstruction=((c-target[year==t].numpy())**2).mean(),
                        q=score(c,standard[year==t])[0].mean()))
                stack.append(np.concatenate(pred))
                log(key,seed)
            np.save(root/(key+'.npy'),np.mean(stack,0))
        with torch.no_grad():
            pc=MatrixVAE(False).decode(x[late,:,:k]).numpy()
        np.save(root/('pca_'+task+'.npy'),pc)
    pd.DataFrame(checks).to_csv(root/'vae_diagnostics.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[2])
