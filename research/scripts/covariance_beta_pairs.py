"""Cross-week products of market hedge errors. No claim of latent identification."""
from covariance_beta import (out,np,pd,history,outcome,holding,signals,panel,period,vol,
                             sectors,threadpool_limits,interval,log)
from covariance_study import WEEKLY_PATH
def run():
    f=np.load(out/'beta_predictions.npz')
    a=pd.read_parquet(WEEKLY_PATH)
    assert a.index.max()==holding[-1]
    names=panel['names']
    col=a.columns.get_indexer(names.ravel()).reshape(names.shape)
    assert col.min()>=0
    ii,jj=np.triu_indices(100,1)
    sector=np.array([[sectors.get(k,'Unknown') for k in row] for row in names])
    same=(sector[:,ii]==sector[:,jj]).astype(float)
    b=f['Multi']
    c=np.load(out/'multi.npz')['matrix']
    d=b*np.sqrt(f['v'])[:,None]/vol
    residual=c[:,ii,jj]-d[:,ii]*d[:,jj]
    x=np.stack([np.ones_like(same),same,residual,(b[:,ii]-1)*(b[:,jj]-1)],axis=2)
    rows=[]
    paths=[]
    for horizon in (4,13):
        n=len(b)-horizon+1
        idx=a.index.get_indexer(holding[:n])[:,None]+np.arange(horizon)
        r=a.values[idx[:,:,None],col[:n,None,:]]
        np.testing.assert_allclose(r[:,0],outcome[:n])
        assert np.isfinite(r).all()
        m=(r*f['w'][:n,None,:]).sum(2)
        scale=np.mean((history[:n]@f['w'][:n,:,None])[:,:,0]**2,axis=1)
        u=m*m/scale[:,None]
        # All distinct ordered week pairs. Divide averages only after pooling.
        den=(u.sum(1)**2-(u*u).sum(1))/(horizon*(horizon-1))
        def target(beta):
            err=(r-m[:,:,None]*beta[:n,None,:])*m[:,:,None]/scale[:,None,None]
            s=err.sum(1)
            return (s[:,ii]*s[:,jj]-(err.transpose(0,2,1)@err)[:,ii,jj])/(horizon*(horizon-1))
        test=holding[:n].year>=2013
        def report(label,values,weight=den):
            num=values[test]
            w=weight[test]
            value=num.mean()/w.mean()
            lo,hi=interval((num-value*w)/w.mean(),max(12,2*horizon))
            rows.append(dict(horizon=horizon,n=test.sum(),metric=label,value=value,
                             low=value+lo,high=value+hi))
            paths.append(pd.DataFrame(dict(date=holding[:n][test],horizon=horizon,metric=label,
                                          numerator=num,denominator=w)))
        ref=target(b)
        for key in ['Multi','Shrink','Sector','Ridge']:
            y=ref if key=='Multi' else target(f[key])
            within=(y*same[:n]).sum(1)/same[:n].sum(1)
            between=(y*(1-same[:n])).sum(1)/(1-same[:n]).sum(1)
            report(key+'_within',within)
            report(key+'_between',between)
            report(key+'_spread',within-between)
            if key!='Multi':
                delta=f[key][:n]-b[:n]
                p=delta[:,ii]*delta[:,jj]
                report(key+'_outer_gain',(p*(2*ref-den[:,None]*p)).mean(1))
        # Fit covariance structure after removing a historical mean beta correction.
        # Use only genuine prior forecasts for Ridge; begin scoring a year later.
        for key in ['Multi','Ridge']:
            y=ref if key=='Multi' else target(f[key])
            xx=x[:n].transpose(0,2,1)@x[:n]
            xy=(x[:n].transpose(0,2,1)@y[:,:,None])[:,:,0]
            start=2013 if key=='Multi' else 2014
            test=holding[:n].year>=start
            for count,label in [(2,'sector'),(4,'full')]:
                p=np.zeros_like(y)
                for year in range(start,2019):
                    tr=(holding[horizon-1:].year<year)&(holding[:n].year>=(2003 if key=='Multi' else 2013))
                    valid=holding[:n].year==year
                    assert holding[horizon-1:][tr].max()<=signals[:n][valid].min()
                    g=(xx[tr,:count,:count]*den[tr,None,None]).sum(0)
                    coef=np.linalg.solve(g+.01*np.diag(np.diag(g)),xy[tr,:count].sum(0))
                    p[valid]=x[:n][valid,:,:count]@coef
                report(key+'_'+label+'_gain',(p*(2*y-den[:,None]*p)).mean(1))
        log(horizon)
    pd.concat(paths).to_csv(out/'beta_pair_weekly.csv',index=False)
    tab=pd.DataFrame(rows)
    tab.to_csv(out/'beta_pairs.csv',index=False)
    print(tab[~tab.metric.str.contains('between|Shrink_|Sector_')].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):
        run()
