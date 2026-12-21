"""Post hoc decomposition of the largest objective change, without fitting or tuning."""
from audit_summary import run,ev,OUT,paired
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

def evaluate():
    m,c=run.load_risk()
    baseline=run.load_alpha(m)['UpdatedML']
    with np.load(OUT/'stage2.npz') as f:
        scores={k:f[k] for k in ['Cross_raw','Cross_ic']}
        np.testing.assert_equal(f['dates'],m['dates'])
    scores['UpdatedML']=baseline
    def holdings(s):
        w=ev.allocate(s,c['LW52'],m['common'],m['groups'],.0025)
        b=ev.account(w,m['returns'],c['LW52'])
        return w,b
    base=holdings(ev.signals({'UpdatedML':baseline})['UpdatedML'])
    rows=[];dates=[]
    for i,seed in enumerate(['ensemble',42,123,2024]):
        s=ev.signals(scores if not i else {k:a[[i-1]] for k,a in scores.items() if k!='UpdatedML'})
        w,b=holdings(s['Cross_ic'])
        for ref,(v,j) in [('UpdatedML',base),('Cross_raw',holdings(s['Cross_raw']))]:
            residual=((w-v)*m['labels']).sum(1)
            # Returns less residual equals cash plus lagged slopes times realized FF5.
            # The cash term cancels in a fully invested long-long difference.
            factor=((w-v)*(m['returns']-m['labels'])).sum(1)
            cost=.001*(j.turn-b.turn).values
            net=(b.net-j.net).values
            np.testing.assert_allclose(residual+factor+cost,net,atol=1e-10)
            delta=paired(net*52e4,0)
            rows.append(dict(seed=seed,ref=ref,residual=residual.mean()*52e4,
                             factor=factor.mean()*52e4,fee_saving=cost.mean()*52e4,
                             first52=net[:52].mean()*52e4,last52=net[52:].mean()*52e4,
                             ex_top3=np.sort(net)[:-3].mean()*52e4,**delta))
            if not i:
                dates.append(pd.DataFrame(dict(date=m['dates'],ref=ref,residual=residual,
                                                factor=factor,fees=cost,net=net)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'cross_effects.csv',index=False)
    pd.concat(dates).to_csv(OUT/'cross_weekly.csv',index=False)
    print(df.round(2).to_string(index=False))
    return df

if __name__=='__main__':
    with threadpool_limits(1):evaluate()

