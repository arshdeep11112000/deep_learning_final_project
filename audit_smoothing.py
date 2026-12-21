"""Stage 4. Can a causal filter reproduce Hybrid's turnover advantage?"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from audit_summary import OUT,book,paired,run,ev

def ema(x,weight):
    # Missing names get no position. On re-entry, initialize at the new score.
    values=x.copy()
    for i in range(1,len(x)):
        prior=np.where(np.isfinite(values[i-1]),values[i-1],x[i])
        values[i]=weight*x[i]+(1-weight)*prior
    return ev.standardize(values)

def match(costs,target):
    """Choose the closest cumulative turnover, updated once per 13 weeks.
    At decision t exclude turnover at t-1 as an extra timing buffer.
    """
    choice=np.full(len(target),2)  # start at 50% weight on today's signal
    for t in range(13,len(target),13):
        gap=costs[1:t-1].mean(0)-target[1:t-1].mean()
        choice[t:t+13]=np.argmin(abs(gap))
    return choice

def evaluate():
    m,c=run.load_risk()
    raw=ev.signals(run.load_alpha(m))
    weights=[.125,.25,.5,.75,1.]
    filters={f'EMA{a:g}':ema(raw['UpdatedML'],a) for a in weights}
    s=dict(Hybrid=raw['Hybrid'],**filters)
    books={k:book(m,c['LW52'],v) for k,v in s.items()}
    costs=np.column_stack([books[k].turn.values for k in filters])
    choice=match(costs,books['Hybrid'].turn.values)
    s['Adaptive']=np.stack(list(filters.values()))[choice,np.arange(len(choice))]
    # Recompute actual weights and drift including transition costs when switching.
    books['Adaptive']=book(m,c['LW52'],s['Adaptive'])
    ic={k:ev.rank_ic(v,m['labels']) for k,v in s.items()}
    weekly=pd.concat([b.assign(model=k,date=m['dates'],ic=ic[k],
                         current_weight=np.array(weights)[choice] if k=='Adaptive' else np.nan)
                         for k,b in books.items()])
    weekly.to_csv(OUT/'smoothing_weekly.csv',index=False)
    h=books['Hybrid']
    table=[]
    for k,b in books.items():
        change=paired(52e4*(h.net-b.net),0)
        table.append(dict(model=k,ic=ic[k].mean(),**ev.metrics(b,m['rf']),
                          hybrid_gross_bp=52e4*(h.gross-b.gross).mean(),
                          hybrid_fee_saving_bp=520*(b.turn-h.turn).mean(),**change))
    result=pd.DataFrame(table)
    result.to_csv(OUT/'smoothing.csv',index=False)
    print(result[['model','ic','Turnover','CAGR','Sharpe','hybrid_gross_bp','hybrid_fee_saving_bp',
                  'gain','lo','hi']].round(4).to_string(index=False))
    return result

if __name__=='__main__':
    with threadpool_limits(1):evaluate()

