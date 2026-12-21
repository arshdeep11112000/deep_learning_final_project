"""Isolated final run. Use only after freezing the assignment protocol."""
from transformer_alpha import history_eligibility
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import integrated_data as data
from integrated_data import save_np
OUT=Path('reports/holdout')
OUT.mkdir(exist_ok=True,parents=True)

def prepare():
    # Register locally to avoid changing any development default.
    data.WINDOWS['final']=('2018-11-09','2020-11-20')
    p=data.panel('final')
    pos=p.positions
    assert len(pos)==107 and p.dates[-1]==pd.Timestamp('2020-11-20')
    h=p.returns.values[pos[:,None]+np.arange(-52,0)]
    rets=p.returns.values[pos+1]
    print('rows',len(pos),'missing',np.isnan(rets).sum(),np.isnan(h).sum(),p.key,flush=True)
    groups=pd.get_dummies(p.returns.columns.map(p.sectors),dtype=float).values.T
    assert np.all(groups.sum(0)==1)
    ok=history_eligibility(p.eligible,12)[pos]
    save_np(OUT/'market.npz',dates=p.dates.values,decision=p.returns.index[pos].values,
            groups=groups,eligible=ok,history=h,returns=rets,sd=h.std(1,ddof=1),
            rf=p.factors.RF.values[pos+1],key=p.key,
            tickers=p.returns.columns.to_numpy(str))
    assert np.isfinite(h).all() and np.isfinite(rets).all()
    import integrated_risk as risk
    covs=risk.run(p)
    i,j=np.triu_indices(100)
    save_np(OUT/'risk.npz',key=p.key,dates=p.dates.values,
            **{k:v[:,i,j].astype('f') for k,v in covs.items()})
    pd.read_csv(risk.folder(p)/'fits.csv').to_csv(OUT/'risk_fits.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):
        prepare()
