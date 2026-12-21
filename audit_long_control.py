"""Post hoc turnover check after finding a positive long-period net difference."""
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits
from audit_summary import OUT,ev,paired,book
from audit_smoothing import match,ema

def compare():
    with np.load(OUT/'history.npz') as z:d=dict(z)
    dates=pd.DatetimeIndex(d['dates'])
    assert len(dates)==616 and dates[-1]==pd.Timestamp('2018-10-26')
    r=d['history']
    c=np.asarray([ledoit_wolf(r[i:i+52])[0] for i in range(len(dates))],dtype='f').astype(float)
    s=ev.signals({k:d[k] for k in ('Hybrid','UpdatedML')})
    filters=[.125,.25,.5,.75,1.]
    for weight in filters[:-1]:
        s[str(weight)]=ema(s['UpdatedML'],weight)
    m=dict(groups=d['groups'],returns=r[53:])
    stored=pd.read_csv(OUT/'history_weekly.csv')
    summary=[];logs=[];test=[]
    for policy,common in [('floor',np.maximum(.0001,d['common'])),('fixed',np.full(len(dates),.001))]:
        m['common']=common
        b={k:book(m,c,t) for k,t in s.items() if k!='Adaptive'}
        for name in ['UpdatedML','Hybrid']:
            previous=stored[(stored.policy==policy)&(stored.model==name)]
            np.testing.assert_allclose(b[name].net,previous.net,atol=1e-10)
        keys=['0.125','0.25','0.5','0.75','UpdatedML']
        h=b['Hybrid']
        choices=match(np.column_stack([b[k].turn for k in keys]),h.turn.values)
        s['Adaptive']=np.stack([s[k] for k in keys])[choices,np.arange(len(choices))]
        b['Adaptive']=book(m,c,s['Adaptive'])
        for k,v in b.items():
            ic=ev.rank_ic(s[k],d['labels'])
            logs.append(v.assign(policy=policy,model=k,date=dates,ic=ic,
                         weight=np.array(filters)[choices] if k=='Adaptive' else np.nan))
            gross=52e4*(h.gross-v.gross).values
            savings=52*(v.turn-h.turn).values
            row=dict(policy=policy,model=k,ic=ic.mean(),**ev.metrics(v,d['rf']),
                     gross_bp=gross.mean(),fee_saving=10*savings.mean(),**paired(gross+savings*10,0))
            summary.append(row)
            for cost in [0,5,10,20]:
                test.append(dict(policy=policy,model=k,cost=cost,**paired(gross+savings*cost,0)))
    table=pd.DataFrame(summary)
    table.to_csv(OUT/'long_control.csv',index=False)
    pd.concat(logs).to_csv(OUT/'long_control_weekly.csv',index=False)
    pd.DataFrame(test).to_csv(OUT/'long_costs.csv',index=False)
    print(table[['policy','model','CAGR','Sharpe','Turnover','gross_bp','fee_saving','gain','lo','hi']].round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):compare()

