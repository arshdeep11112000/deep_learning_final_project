"""Past-only blending and regime tests. Oracle scores are descriptive only."""
from covariance_economics import (np,pd,out,dates,benchmark,models,ids,standard,period,
                                 score,interval,threadpool_limits,forecasts)
from covariance_oracles import signals


def run():
    z = standard[period]
    first = 52
    f = pd.read_csv(out/'features.csv',index_col=0,parse_dates=True)
    assert pd.DatetimeIndex(f.index).equals(signals)
    volatility = f.vol13
    stress = (volatility>volatility.shift().expanding(52).quantile(.75)).values[period]
    states = {'all':np.ones(len(dates),bool),'high':stress,'other':~stress}
    refq,refm = score(benchmark,z)
    d = pd.read_csv(out/'error_predictions.csv')
    ridge = d.query("model=='ridge' and target=='all'").sort_values('date')
    assert pd.DatetimeIndex(ridge.date).equals(dates)
    level = np.clip(1+ridge.pred.values,.5,2.)
    adjusted_q = score(benchmark*level[:,None,None],z)[0]
    rows, panel = [], []
    grid = np.array([0,.1,.25,.5,.75,1.])
    for key,alternative in forecasts():
        q,m = [],[]
        for weight in grid:
            c = benchmark+weight*(alternative-benchmark)
            loss,error = score(c,z)
            q.append(loss)
            m.append(error)
        q,m = np.array(q).T,np.array(m).T
        # Select weights each week from prior realized losses. Exact ties favor the benchmark.
        choice = pd.DataFrame(q).rolling(first).mean().shift().iloc[first:].values.argmin(1)
        t = np.arange(first,len(dates))
        selected = benchmark[t]+grid[choice,None,None]*(alternative[t]-benchmark[t])
        mixed_q = score(selected*level[t,None,None],z[t])[0]
        for name,chosen in [('rolling',choice),('fixed25',np.full(len(t),2)),('alone',np.full(len(t),5))]:
            gains = refq[t]-q[t,chosen]
            errors = refm[t]-m[t,chosen]
            panel.append(pd.DataFrame(dict(date=dates[t],model=key,method=name,high=stress[t],
                         weight=grid[chosen],gain=gains,mse_gain=errors)))
            for state,mask in states.items():
                valid = mask[t]
                delta = gains[valid]
                low,high = interval(delta) if state=='all' else (np.nan,np.nan)
                rows.append(dict(model=key,method=name,regime=state,weeks=len(delta),
                                 weight=grid[chosen][valid].mean(),gain=delta.mean(),low=low,high=high,
                                 mse_gain=errors[valid].mean(),
                                 gain_after_scaling=(adjusted_q[t]-mixed_q)[valid].mean() if name=='rolling' else np.nan))
    table = pd.DataFrame(rows)
    table.to_csv(out/'encompass.csv',index=False)
    pd.concat(panel).to_csv(out/'blend_weekly.csv',index=False)
    print(table.query("method=='rolling' and regime=='all'").round(6).to_string(index=False))
    print(table.query("method=='fixed25'").pivot(index='model',columns='regime',values='gain').round(6))
    regimes = []
    for name,corr in models():
        q,m = score(corr,z[ids])
        pnl = pd.read_csv(out/f'economic_{name}.csv')
        for state,mask in states.items():
            valid = mask[ids]
            row = dict(model=name,regime=state,weeks=valid.sum(),gain=(refq[ids]-q)[valid].mean(),
                       mse_gain=(refm[ids]-m)[valid].mean())
            for book in ['Full','GMV','LongOnly']:
                book_pnl = pnl.loc[pnl.book==book]
                row[book] = np.sqrt(52*book_pnl.square.values[valid].mean())
            regimes.append(row)
    result = pd.DataFrame(regimes)
    result.to_csv(out/'regimes.csv',index=False)
    print(result.query("regime=='high'").round(6).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
