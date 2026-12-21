"""Separate common forecast error from selection using matched feasible controls."""
from covariance_direction import (np,pd,dates,models,inputs,out,sharpe,returns,
    threadpool_limits,interval,log,decomposition,proxies,dot,times)

def load(key):
    f=np.load(out/f'direction_{key}.npz')
    np.testing.assert_array_equal(f['dates'],dates.values)
    return f['weights']

def exposures():
    data,rates,_=inputs()
    for label in ['equal','alpha']:
        w=np.zeros_like(returns)
        for i,(k,tick,g,z,m) in enumerate(data):
            w[i,k]=sharpe(np.eye(len(k)),g,m+rates.calibrated.iat[i]*z*(label=='alpha'))
        yield label,w
    for key in pd.read_csv(out/'strategy_diagnostics.csv').model:
        yield key,load(key)

def run():
    b=proxies()[1]['track']
    weights=dict(exposures())
    rows=[]
    for key,c in models():
        w=weights[key]
        own=decomposition(c,w,b)
        # Preserve each name distribution within sector but randomize the assignment.
        rng=np.random.default_rng(173)
        from covariance_strategy import names,sectors
        sect=np.array([[sectors.get(t,'Unknown') for t in row] for row in names])
        from covariance_alpha import aligned
        valid=np.isfinite(aligned('forward')+aligned('history'))
        groups=[[(np.where((row==s)&ok)[0]) for s in np.unique(row[ok])] for row,ok in zip(sect,valid)]
        sims=np.broadcast_to(w[:,:,None],(*w.shape,64)).copy()
        for i,gs in enumerate(groups):
            for g in gs:
                sims[i,g]=w[i,g[np.argsort(rng.random((len(g),64)),axis=0)]]
        v=(sims*(c@sims)).sum(1)
        r=(returns[:,:,None]*sims).sum(1)
        for label,a in list(weights.items())+[('permuted',None)]:
            if label==key: continue
            row=dict(forecast=key,control=label)
            if a is not None:
                d=decomposition(c,a,b)
                risk=d.r**2
                var=d.v
                normalized=d.total
                row['beta_cross']=d.cross.mean()
                row['extra_cross']=(own.cross-d.cross).mean()
                row['cross_lo'],row['cross_hi']=interval(own.cross-d.cross)
            else:
                risk=(r*r).mean(1)
                var=v.mean(1)
                normalized=(r*r/v).mean(1)-1
            row['control_rms']=np.sqrt(1+normalized.mean())
            row['own_rms']=np.sqrt(1+own.total.mean())
            for name,x in [('gap',own.total-normalized),('forecast_saving',var-own.v),
                           ('actual_saving',risk-own.r**2),('optimism',var-own.v-risk+own.r**2)]:
                if name!='gap': x=x*52*1e4
                row[name]=x.mean()
                row[name+'_lo'],row[name+'_hi']=interval(x)
            rows.append(row)
        log(key)
    result=pd.DataFrame(rows)
    result.to_csv(out/'direction_selection.csv',index=False)
    print(result.query("forecast=='Multi' or control=='alpha'").round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):
        run()
