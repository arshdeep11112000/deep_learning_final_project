"""Synthetic responses conditional on observed development inputs, isolated from empirical fits."""
from covariance_trial_residual import *
def synthetic(t):
    folder=t.folder
    start=int(holding.searchsorted('2013'))
    n=len(holding)
    g=torch.Generator().manual_seed(719)
    x=torch.randn(n,6,1,generator=g)
    t.x=torch.cat([x,t.x[:,:,1:]],2)
    eps=torch.randn(n,100,1,generator=g)
    rows=[]
    for scenario in ['null','positive']:
        t.folder=folder/('synthetic_'+scenario)
        t.folder.mkdir(exist_ok=True)
        u=(x.abs()-.67)*3 if scenario=='positive' else x*0
        mat=t.matrix(slice(None),u)
        t.y=(torch.linalg.cholesky(mat)@eps)[:,:,0]
        idx=torch.arange(start,n)
        base=t.loss(idx,u[idx]*0).numpy()
        truth=t.loss(idx,u[idx]).numpy()
        for mode in ('ae','vae','linear'):
            preds=[]
            for seed in (seeds[:1] if mode=='linear' else seeds[:2]):
                cfg=configs()[6]
                for year in [2013]:
                    fit(t,mode,6,year,seed)
                    net=Net(t.x.size(-1),1,mode,cfg)
                    net.load_state_dict(torch.load(t.folder/f'{mode}_6_{year}_{seed}_96.pt',weights_only=True)[96])
                    net.eval()
                    with torch.no_grad():preds.append(net(t.x[idx],None)[0])
            gain=base-t.loss(idx,torch.stack(preds).mean(0)).numpy()
            lo,hi=interval(gain)
            rows.append(dict(scenario=scenario,model=mode,gain=gain.mean(),lo=lo,hi=hi,oracle=(base-truth).mean()))
            log(scenario,mode,gain.mean(),lo,hi)
    pd.DataFrame(rows).to_csv(folder/'synthetic.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):synthetic(Residual())
