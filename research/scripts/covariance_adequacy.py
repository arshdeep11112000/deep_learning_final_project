"""Check matched development archives and contrast actual seed ensembles with mean losses."""
from covariance_multiscale import np,pd,holding,signals,period,cache,out,vol,interval,standard,score,threadpool_limits
from pathlib import Path
dest=cache/'objectives'
dates=holding[period]
def run():
    assert len(dates)==304 and dates.max()==pd.Timestamp('2018-10-26')
    panel=pd.read_csv(dest/'weekly.csv',parse_dates=['date'])
    assert not panel.duplicated(['date','model']).any() and panel.minimum.min()>0
    for _,g in panel.groupby('model'):
        assert pd.DatetimeIndex(g.date).equals(dates)
    seeds=pd.read_csv(dest/'seeds.csv')
    inventory=[]
    q=panel.pivot(index='date',columns='model',values='qlike')
    m=panel.pivot(index='date',columns='model',values='offdiag')
    for key,group in seeds.groupby('model'):
        assert set(group.seed)==({1,2,42} if key.startswith('Factor') else {42})
        forecasts=[]
        df=pd.read_csv(dest/(key+'.csv'),parse_dates=['date'])
        for seed in group.seed:
            vals=[]
            for year in [2008,2011,2012,*range(2013,2019)]:
                path=dest/f'{key}_{year}_{seed}.npz'
                mask=holding.year==year
                # Locally produced fit_year archives store the Timestamp as an object.
                with np.load(path,allow_pickle=True) as f:
                    np.testing.assert_array_equal(f['signals'],signals[mask].values)
                    assert pd.Timestamp(f['training_end'].item())==signals[mask][0]
                    c=f['correlation'].astype(float)
                assert c.shape==(sum(mask),100,100) and np.isfinite(c).all()
                np.testing.assert_allclose(c,c.transpose(0,2,1),atol=1e-5)
                np.testing.assert_allclose(c.diagonal(axis1=1,axis2=2),1,atol=1e-5)
                a,b=score(c,standard[mask])
                saved=df[(df.seed==seed)&(df.date.dt.year==year)]
                assert pd.DatetimeIndex(saved.date).equals(holding[mask])
                np.testing.assert_allclose(a,saved.loss,atol=1e-7)
                np.testing.assert_allclose(b,saved.mse,atol=1e-7)
                inventory.append(dict(model=key,year=year,seed=seed,weeks=len(c)))
                if year>=2013:vals.append(c)
            if len(group)>1: forecasts.append(np.concatenate(vals))
        if forecasts:
            a,b=score(np.mean(forecasts,axis=0),standard[period])
            q[key+'_ensemble']=a+2*np.log(vol[period]).mean(1)
            m[key+'_ensemble']=b
            avg=df[df.date.dt.year>=2013].groupby('date')[['loss','mse']].mean()
            q[key+'_meanloss']=avg.loss+2*np.log(vol[period]).mean(1)
            m[key+'_meanloss']=avg.mse
    pd.DataFrame(inventory).to_csv(dest/'audit_inventory.csv',index=False)
    books=pd.read_csv(out/'beta_books.csv',index_col=0,parse_dates=True)
    for key in ('Multi','Sector'):
        v=books[(books.spec=='calibrated')&(books.model==key)]
        assert v.index.equals(dates)
        q[key]=v.qlike
        m[key]=v.mse
    pairs=[]
    for key in q.columns:
        if key.startswith('FactorVAE'):
            refs=[key.replace('VAE','AE'),'FactorScale','Multi','Sector','LW52','Constant','Zero']
        elif key.endswith(('_direct','_hybrid','_reconstruction')):
            refs=['Multi','Constant']
        else:continue
        for ref in refs:
            row=dict(candidate=key,reference=ref,qlike=q[key].mean(),mse=m[key].mean())
            for name,t in [('q',q),('m',m)]:
                gain=t[ref]-t[key]
                row[name]=gain.mean()
                for length in [8,12,26]:
                    row[name+str(length)+'lo'],row[name+str(length)+'hi']=interval(gain.values,length)
                row[name+'_positive_years']=sum(gain.groupby(dates.year).mean()>0)
                row[name+'_worst_omit_year']=min(gain[dates.year!=yr].mean() for yr in dates.year.unique())
            pairs.append(row)
    result=pd.DataFrame(pairs)
    result.to_csv(dest/'audit_pairs.csv',index=False)
    print(len(inventory),'fits',len(seeds),'model-seeds')
    print(result[result.candidate.str.startswith('FactorVAE_direct') & result.reference.str.match('Factor|Multi|Sector')][['candidate','reference','qlike','q','q12lo','q12hi','q_positive_years','m','m12lo','m12hi']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):
        run()
