"""Development-only tuning shared by the factor and residual comparisons."""
from covariance_objectives import torch,nn,np,pd,cache,holding,signals,standard,log,score,threadpool_limits
from covariance_models import vol
from covariance_multiscale import interval
import sys,hashlib,json,itertools,time
from pathlib import Path
assert '--matched' in sys.argv and holding[-1]==pd.Timestamp('2018-10-26')
out=cache/'trials'
out.mkdir(exist_ok=True)
late=holding.year>=2013
seeds=[42,1,2,7,19]
screen=[2008,2011,2012]
folds=list(range(2006,2013))
steps=[6,12,24,48,96]
def configs():
    # width, latent, training weeks (0 means expanding), learning rate, decay, KL
    return [(32,4,260,.001,.0001,.0001),(16,2,156,.003,.001,.001),
        (64,8,0,.001,.01,.00001),(32,8,260,.005,.001,.01),
        (16,4,0,.003,.01,.0001),(64,2,156,.001,.0001,.01),
        (32,2,0,.01,.0001,.001),(64,16,260,.003,.01,.001),
        (16,8,156,.01,.01,.00001),(64,4,0,.005,.001,.01),
        (16,2,260,.005,.0001,.00001),(32,16,156,.003,.001,.0001)]
def namespace(task,files):
    h=hashlib.sha256(str((cache,torch.__version__)).encode())
    for p in [Path(__file__),*map(Path,files)]:
        with p.open('rb') as fp:
            for block in iter(lambda:fp.read(1024**2),b''):h.update(block)
    folder=out/(task+'_'+h.hexdigest()[:12])
    folder.mkdir(exist_ok=True)
    (folder/'settings.json').write_text(json.dumps(dict(fingerprint=h.hexdigest(),configs=configs(),
        seeds=seeds,screen=screen,folds=folds,epochs=steps),indent=2))
    (out/(task+'.txt')).write_text(folder.name)
    return folder
class Net(nn.Module):
    def __init__(self,dim,size,mode,cfg):
        super().__init__()
        width,k=cfg[:2]
        self.mode=mode
        if mode=='constant':
            self.const=nn.Parameter(torch.zeros(size))
        elif mode=='linear':
            self.linear=nn.Linear(dim,size)
            nn.init.zeros_(self.linear.bias);nn.init.zeros_(self.linear.weight)
        else:
            self.enc=nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,k))
            self.dec=nn.Sequential(nn.Linear(k,width),nn.SiLU(),nn.Linear(width,size))
            nn.init.zeros_(self.dec[-1].bias);nn.init.zeros_(self.dec[-1].weight)
            if mode in ('vae','nokl'):
                self.var=nn.Linear(width,k)
                nn.init.zeros_(self.var.bias);nn.init.zeros_(self.var.weight)
    def forward(self,x,noise,freeze=None,sample=False):
        zero=x.new_zeros(())
        if self.mode=='constant':return self.const.expand(*x.shape[:-1],-1),zero,None
        if self.mode=='linear':return self.linear(x),zero,None
        h=self.enc[:2](x)
        mean=self.enc[2](h)
        z=mean if freeze is None else freeze.expand_as(mean)
        kl=zero
        if hasattr(self,'var'):
            lv=self.var(h).clamp(-10,6)
            kl=.5*(mean.square()+lv.exp()-lv-1).mean()
            if self.training or sample:z=z+torch.randn(z.shape,generator=noise)*(.5*lv).exp()
        elif self.training and self.mode=='noise':
            z=z+torch.randn(z.shape,generator=noise)
        return self.dec(z),kl,mean

def fit(task,mode,j,year,seed,epochs=96,final=False):
    cfg=configs()[j]
    path=task.folder/f'{mode}_{j}_{year}_{seed}_{epochs}.csv'
    ck=path.with_suffix('.pt')
    if path.exists() and ck.exists() and not final:return pd.read_csv(path)
    width,k,window,lr,decay,beta=cfg
    start,end=holding.searchsorted([str(year),str(year+1)])
    first=max(task.first,start-window if window else 0)
    assert holding[start-1]<=signals[start] and start-first>=52
    train=torch.arange(first,start); test=torch.arange(start,end)
    torch.manual_seed(seed)
    noise=torch.Generator().manual_seed(1234+seed)
    order=torch.Generator().manual_seed(4321+seed)
    model=Net(task.x.size(-1),task.size,mode,cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=decay)
    rows=[]; clips=[]; states={}
    for epoch in range(1,epochs+1):
        model.train()
        batches=[slice(first,start)] if len(train)<=task.batch else train[torch.randperm(len(train),generator=order)].split(task.batch)
        for idx in batches:
            change,kl,_=model(task.x[idx],noise)
            loss=task.loss(idx,change).mean()+(beta if mode=='vae' else 0)*kl
            opt.zero_grad()
            loss.backward()
            clips.append(float(nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))>1)
            opt.step()
        if epoch in steps or epoch==epochs:
            model.eval()
            with torch.no_grad():
                a,_,z=model(task.x[train],noise)
                b,kld,t=model(task.x[test],noise)
                rows.append(dict(mode=mode,trial=j,year=year,seed=seed,epoch=epoch,n=len(train),
                    train=task.loss(train,a).mean().item(),valid=task.loss(test,b).mean().item(),
                    clipped=np.mean(clips),kl=kld.item(),dispersion=t.std(0).mean().item() if t is not None else 0.))
                states[epoch]={name:v.clone() for name,v in model.state_dict().items()}
    torch.save(states,ck)
    df=pd.DataFrame(rows);df.to_csv(path,index=False)
    if final:
        with torch.no_grad():
            mat=task.matrix(test,b)
            save=dict(main=mat.numpy(),signals=signals[start:end].values)
            if z is not None:
                frozen=model(task.x[test],noise,freeze=z.mean(0))[0]
                save['frozen']=task.matrix(test,frozen).numpy()
            if mode=='vae':
                save['draws']=torch.stack([task.matrix(test,model(task.x[test],noise,sample=True)[0]) for _ in range(16)]).mean(0).numpy()
            np.testing.assert_allclose(score(save['main'].astype(float),standard[start:end])[0].mean(),rows[-1]['valid'],atol=3e-5)
            np.savez(path.with_suffix('.npz'),**save)
    return df
def tune(task,modes):
    selected={}
    for mode in modes:
        def grid(js,years,ss):
            rows=[]
            for j in js:
                for year,seed in itertools.product(years,ss):
                    rows.append(fit(task,mode,j,year,seed))
                log(mode,j,'folds',len(years),'seeds',len(ss))
            return pd.concat(rows)
        def ranks(df):
            return df.groupby(['trial','epoch']).valid.mean().reset_index().sort_values('valid').drop_duplicates('trial')
        fixed=mode in ('linear','constant') and task.batch>=1024
        init=grid(range(12),screen,seeds[:1] if fixed else seeds[:2])
        init.to_csv(task.folder/f'{mode}_screen.csv',index=False)
        js=ranks(init).trial.iloc[:2].tolist()
        confirm=grid(js,folds,seeds[:1] if fixed else seeds)
        confirm.to_csv(task.folder/f'{mode}_confirm.csv',index=False)
        top=ranks(confirm).iloc[0]
        selected[mode]=[int(top.trial),int(top.epoch)]
        log('confirmed',mode,selected[mode],top.valid)
        (task.folder/f'{mode}_selected.json').write_text(json.dumps(selected[mode]))
    return selected
