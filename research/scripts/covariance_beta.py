"""Walk-forward predictions of betas implied by multiscale covariance."""
from covariance_multiscale import (np,pd,signals,holding,panel,out,vol,period,interval,
                                   threadpool_limits,log)
from covariance_models import history,outcome
from covariance_horizons import sectors
def dot(x,y):
    return (x*y).sum(-1)
def mv(c,w):
    return (c@w[...,None])[...,0]
def tracking():
    f=pd.read_parquet(out/'total_alpha_v1'/'development_factors.parquet').Market
    assert f.index.max()==holding[-1]
    w=np.full_like(outcome,.01)
    for i,(x,t) in enumerate(zip(history,signals)):
        y=f.loc[:t].tail(len(x))
        if len(y)<len(x):
            assert holding[i].year<=2002
            continue
        x=x-x.mean(0)
        p=x.T@x
        a=np.linalg.solve(p+np.eye(len(p))*np.trace(p)/len(p),
            np.column_stack([x.T@(y.values-y.mean()-x@w[i]),np.ones(len(p))]))
        w[i]+=a[:,0]-a[:,1]*a[:,0].sum()/a[:,1].sum()
    return w,f.loc[holding].values

def run():
    w,ff=tracking()
    raw=np.load(out/'multi.npz')
    np.testing.assert_array_equal(raw['signals'],signals.values)
    c=raw['matrix']*vol[:,:,None]*vol[:,None,:]
    v=dot(w,mv(c,w))
    b=mv(c,w)/v[:,None]
    m=dot(w,outcome)
    h=mv(history,w)
    np.testing.assert_allclose(m[period],pd.read_csv(out/'attribution_Multi_track.csv').eval('f/beta').values)
    sector=np.array([[sectors.get(k,'Unknown') for k in row] for row in panel['names']])
    same=sector[:,:,None]==sector[:,None,:]
    pool=same/same.sum(2,keepdims=True)
    def center(x):
        return x-dot(w,x)[:,None]
    def ols(n):
        a=h[:,-n:]; a=a-a.mean(1,keepdims=True)
        return mv(history[:,-n:].transpose(0,2,1),a)/dot(a,a)[:,None]
    sec=mv(pool,b)
    features={'toward1':1-b,'sector':center(sec-b),'vol':center(np.log(vol)),
        'ols104':ols(104)-b,'ols52':ols(52)-b,'ols13':ols(13)-b,
        'volchange':center(np.log(history[:,-13:].std(1)/vol)),
        'betaCurve':center((b-1)**2),'sector52':center(mv(pool,ols(52))-sec)}
    x=np.stack(list(features.values()),axis=2)
    pred=dict(Multi=b,Unit=np.ones_like(b),OLS104=ols(104),OLS52=ols(52))
    coefs=[]
    for key,k in [('Shrink',1),('Sector',2),('Ridge',x.shape[2])]:
        pred[key]=b.copy()
        for year in range(2013,2019):
            train=(holding.year>=2003)&(holding.year<year)
            test=holding.year==year
            assert holding[train].max()<=signals[test].min()
            # Cross-sectional market hedge loss, equal week/name observations.
            a=(x[train,:,:k]*m[train,None,None]).reshape(-1,k)
            y=(outcome[train]-b[train]*m[train,None]).ravel()
            p=a.T@a
            coef=np.linalg.solve(p+.01*np.diag(np.diag(p)),a.T@y)
            pred[key][test]+=x[test,:,:k]@coef
            coefs.append(dict(model=key,year=year,**dict(zip(features,coef))))
    pd.DataFrame(coefs).to_csv(out/'beta_coefficients.csv',index=False)
    weights=np.load(out/'direction_Multi.npz')['weights']
    rows=[]
    for key,a in pred.items():
        np.testing.assert_allclose(dot(w,a),1,atol=1e-7)
        for label,market in [('track',m),('FF',ff)]:
            r=outcome[period]
            z=market[period,None]
            ref=(r-b[period]*z)
            err=r-a[period]*z
            gain=(ref**2-err**2).mean(1)
            unit=(ref**2).mean()
            lo,hi=interval(gain*100/unit)
            resid_beta=dot(dot(weights,err),z[:,0])/dot(z[:,0],z[:,0])
            rows.append(dict(model=key,proxy=label,gain_pct=gain.mean()*100/unit,lo=lo,hi=hi,
                gain_bp2=gain.mean()*1e8,beta_shift=np.sqrt(((a[period]-b[period])**2).mean()),
                portfolio_residual_beta=resid_beta,portfolio_beta=dot(weights,a[period]).mean()))
    np.savez(out/'beta_predictions.npz',w=w,m=m,ff=ff,v=v,dates=holding.values,**pred)
    tab=pd.DataFrame(rows)
    tab.to_csv(out/'beta_accuracy.csv',index=False)
    print(tab.round(4).to_string(index=False))
    print(pd.DataFrame(coefs).groupby('model').mean().round(3).to_string())
if __name__=='__main__':
    with threadpool_limits(1):
        run()
