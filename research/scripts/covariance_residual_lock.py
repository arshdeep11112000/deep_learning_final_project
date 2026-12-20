"""Select comparisons using early validation losses only."""
from covariance_trial_residual import Residual
from covariance_trial_evaluate import *
with threadpool_limits(1):
    t=Residual()
    values={}
    for mode in ('linear','vae','ae'):
        j,e=select(t,mode)
        d=pd.read_csv(t.folder/(mode+('_extended.csv' if mode=='linear' else '_expansion.csv')))
        d=d[(d.trial==j)&(d.epoch==e)]
        assert set(d.year)==set(folds) and len(d)==len(folds)*(1 if mode=='linear' else 5)
        values[mode]=d.groupby('year').valid.mean().mean()
    q=[]
    for year in folds:
        i=torch.tensor(np.flatnonzero(holding.year==year))
        q.append(t.loss(i,torch.zeros(len(i),6,1)).mean().item())
    values['Sector']=float(np.mean(q))
    choice=dict(early=values,neural=min(('vae','ae'),key=values.get),conventional=min(('Sector','linear'),key=values.get))
    print(choice,flush=True)
    (t.folder/'primary.json').write_text(json.dumps(choice,indent=2))
    replay(t,['linear','ae','vae'])
    diagnostics(t)
