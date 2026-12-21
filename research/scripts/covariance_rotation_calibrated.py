"""Sensitivity only. Refit the four learners with the same previously selected HAR scale in training."""
from covariance_rotate import (np,pd,root,bank,cache,holding,signals,standard,vol,score,late,
        threadpool_limits,fit,modes,seeds,yr,json,log,tr,gap)
from covariance_trial_statistics import weights
from sklearn.linear_model import LinearRegression

def scale():
    h=cache/'headroom'
    matrix=np.load(h/'multi.npz')['matrix']
    risk=(standard*np.linalg.solve(matrix,standard[:,:,None])[:,:,0]).mean(1)
    prior=pd.Series(risk,index=signals).shift()
    x=np.column_stack([prior.rolling(n).mean() for n in [1,4,13]])
    k=np.ones(len(yr))
    for year in range(2004,2019):
        train=(yr>=2002)&(yr<year)
        test=yr==year
        assert holding[train].max()<=signals[test].min()
        k[test]=LinearRegression().fit(x[train],risk[train]).predict(x[test]).clip(.5,2)
    ref=pd.read_csv(h/'volatility.csv',index_col=0,parse_dates=True)
    np.testing.assert_allclose(k[yr>=2008],ref.loc[holding[yr>=2008],'HAR'],atol=1e-10)
    return k

def run():
    lock=json.loads((root/'lock.json').read_text())
    f=np.load(root/'data.npz')
    np.testing.assert_array_equal(f['dates'],holding.values)
    k=scale()
    x,y=f['x'],f['y']/np.sqrt(k[:,None])
    a=f['load'][late]
    c=np.load(bank)['c'][late]
    base=c*k[late,None,None]
    vec=np.linalg.eigh(np.load(cache/'LW104.npy')[late].astype(float))[1]
    obs=(tr(vec)@standard[late,:,None])[:,:,0]**2
    losses={};rows=[]
    for m in ['Sector']+modes:
        if m=='Sector':
            mat=base
        else:
            n=lock[m]['steps']
            pred=[]
            for seed in seeds:
                pred.append(np.concatenate([fit(m,seed,t,x,y,[n])[n] for t in range(2013,2019)]))
            r=1+lock[m]['strength']*(np.mean(pred,axis=0,dtype=float)-1)
            np.save(root/('har_'+m+'.npy'),r)
            mat=base+((a*(r-1)[:,None,:])@tr(a))*k[late,None,None]
            np.testing.assert_allclose(score(mat,standard[late])[0]-score(base,standard[late])[0],
                                       gap(y[late],r),atol=1e-10)
        q,p=score(mat,standard[late])
        pred=(vec*(mat@vec)).sum(1)
        ratios=[np.sqrt(pred[:,g].mean()/obs[:,g].mean()) for g in [slice(25),slice(25,99),slice(99,None)]]
        z=np.sqrt((q-np.linalg.slogdet(mat)[1]/100).mean())
        losses[m]=q+2*np.log(vol[late]).mean(1)
        rows.append(dict(model=m,q=losses[m].mean(),pair=p.mean(),std=z,low=ratios[0],middle=ratios[1],top=ratios[2]))
        log(rows[-1])
    pd.DataFrame(losses,index=holding[late]).to_csv(root/'har_weekly.csv')
    for length in [8,12,26]:
        w=weights(late.sum(),length)
        for row in rows:
            for ref in ['Sector','linear']:
                v=w@(losses[ref]-losses[row['model']])
                if length==12:row['gain_'+ref]=v[0]
                row['lo'+str(length)+ref],row['hi'+str(length)+ref]=np.quantile(v[1:],[.025,.975])
    pd.DataFrame(rows).to_csv(root/'har_refit.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()
