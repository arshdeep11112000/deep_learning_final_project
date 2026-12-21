"""Forecast-orthogonal market attribution on the original development books."""
from covariance_strategy import (np,pd,dates,cuts,models,inputs,out,sharpe,returns,
    history,period,threadpool_limits,interval,log)
from covariance_models import cache
def dot(a,b):
    return (a*b).sum(1)
def times(c,w):
    return (c@w[:,:,None])[:,:,0]
def books(data,rates,key,c):
    path=out/f'portfolio_Sharpe_{key}.csv'
    old=pd.read_csv(path,parse_dates=['date']).query("spec=='calibrated'").set_index('date')
    assert old.index.equals(dates)
    w=np.zeros_like(returns)
    for i,(k,tick,g,z,m) in enumerate(data):
        w[i,k]=sharpe(c[i][np.ix_(k,k)],g,m+rates.calibrated.iat[i]*z)
    np.testing.assert_allclose(dot(w,returns),old.gross,atol=1e-7)
    np.testing.assert_allclose(dot(w,times(c,w)),old.variance,atol=1e-8)
    np.savez(out/f'direction_{key}.npz',weights=w,dates=dates.values)
    return w

def proxies():
    f=pd.read_parquet(out/'development_factors.parquet').Market
    # Replicate market with trailing 104 weekly returns and ridge toward equal weight.
    eq=np.full_like(returns,.01)
    tracking=eq.copy()
    for i,(x,t) in enumerate(zip(history[period],cuts)):
        y=f.loc[:t].tail(len(x)).values
        x=x-x.mean(0)
        p=x.T@x
        a=np.linalg.solve(p+np.eye(len(p))*np.trace(p)/len(p),
            np.column_stack([x.T@(y-y.mean()-x@eq[i]),np.ones(len(p))]))
        tracking[i]+=a[:,0]-a[:,1]*a[:,0].sum()/a[:,1].sum()
    pc=np.linalg.eigh(np.load(cache/'LW104.npy')[period].astype(float))[1][:,:,-1]
    pc=pc/history[period][:,-52:].std(1,ddof=1)
    return f.loc[dates].values,dict(track=tracking,equal=eq,pc=pc/pc.sum(1)[:,None])

def decomposition(c,w,b):
    v=dot(w,times(c,w))
    r=dot(w,returns)
    u=dot(b,times(c,b))
    beta=dot(w,times(c,b))/u
    f=beta*dot(b,returns)
    e=r-f
    mv=beta**2*u
    rv=v-mv
    assert rv.min()>0
    parts=dict(market=(f*f-mv)/v,residual=(e*e-rv)/v,cross=2*f*e/v,total=r*r/v-1)
    np.testing.assert_allclose(parts['market']+parts['residual']+parts['cross'],parts['total'],atol=1e-10)
    return pd.DataFrame(dict(**parts,v=v,r=r,mv=mv,rv=rv,beta=beta,f=f,e=e),index=dates)

def run():
    data,rates,_=inputs()
    market,bs=proxies()
    rows=[]
    for key,c in models():
        w=books(data,rates,key,c)
        for proxy,b in bs.items():
            d=decomposition(c,w,b)
            d.to_csv(out/f'attribution_{key}_{proxy}.csv')
            row=dict(model=key,proxy=proxy,corr=np.corrcoef(dot(b,returns),market)[0,1],
                forecast_share=(d.mv/d.v).mean(),market_rms=np.sqrt((d.f**2/d.mv).mean()),
                resid_rms=np.sqrt((d.e**2/d.rv).mean()),pooled=np.sqrt((d.r**2).mean()/d.v.mean()),
                pooled_market=(d.f**2-d.mv).mean()/d.v.mean(),pooled_total=(d.r**2-d.v).mean()/d.v.mean())
            for col in ['market','residual','cross','total']:
                row[col]=d[col].mean()
                row[col+'_lo'],row[col+'_hi']=interval(d[col])
            rows.append(row)
        log(key,[(a['proxy'],*[round(a[j],3) for j in ['corr','market','residual','cross','total']]) for a in rows[-3:]])
        pd.DataFrame(rows).to_csv(out/'market_attribution.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):
        run()
