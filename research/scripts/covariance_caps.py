"""Matched constraint changes on fixed forecast dates. Run with --matched."""
from covariance_strategy import (np,pd,sys,out,period,dates,inputs,models,sharpe,returns,
       interval,log,threadpool_limits,multi)
from covariance_horizons import names
folder=out/'constraints'
folder.mkdir(exist_ok=True)
limits={'original':(.02,.25),'no_sector':(.02,1.),'no_stock':(1.,.25),
        'uncapped':(1.,1.),'five':(.05,.25)}
def candidates():
    f=np.load(out.parent/'beta_predictions.npz')
    np.testing.assert_array_equal(f['dates'][period],dates.values)
    b=f['Multi'][period]; a=f['Sector'][period]
    yield 'Sector',multi+f['v'][period,None,None]*(a[:,:,None]*a[:,None,:]-b[:,:,None]*b[:,None,:])
    yield from models()

def evaluate(label,key,c,data,rates):
    cap,sc=limits[label]
    rows=[]
    for spec in ['calibrated','zero','fixed']:
        ws=np.zeros_like(returns)
        sector=np.zeros(len(dates))
        for i,(k,tick,g,z,m) in enumerate(data):
            x=c[i][np.ix_(k,k)]
            mu=m+z*rates[spec].iat[i]
            w=sharpe(x,g,mu,cap,sc)
            ws[i,k]=w
            sector[i]=(g@w).max()
        gross=(returns*ws).sum(1)
        var=(ws*(c@ws[:,:,None])[:,:,0]).sum(1)
        assert var.min()>0
        idx=pd.Index(np.unique(names))
        dense=np.zeros((len(dates),len(idx)))
        dense[np.arange(len(dates))[:,None],idx.get_indexer(names.ravel()).reshape(names.shape)]=ws
        prior=np.zeros_like(dense)
        prior[np.arange(len(dates))[:,None],idx.get_indexer(names.ravel()).reshape(names.shape)]=ws*(1+returns)/(1+gross[:,None])
        turn=np.r_[abs(dense[0]).sum(),abs(dense[1:]-prior[:-1]).sum(1)]
        d=pd.DataFrame(dict(date=dates,model=key,spec=spec,setting=label,turn=turn,net=gross-.001*turn,
                  gross=gross,variance=var,peak=ws.max(1),sector=sector,effective=1/(ws**2).sum(1)))
        if label=='original':
            if key=='Sector':
                old=pd.read_csv(out/'beta_books.csv',index_col=0,parse_dates=True).query("model=='Sector'")
            else:
                old=pd.read_csv(out/f'portfolio_Sharpe_{key}.csv',index_col='date',parse_dates=True)
            old=old[old.spec==spec]
            assert old.index.equals(dates)
            np.testing.assert_allclose(d.net,old.net,atol=1e-7)
        rows.append(d)
    return pd.concat(rows)

def run(label):
    data,rates,rf=inputs()
    for key,c in candidates():
        dest=folder/f'{label}_{key}.csv'
        if dest.exists():
            continue
        d=evaluate(label,key,c,data,rates)
        d.to_csv(dest,index=False)
        a=d[d.spec=='calibrated']
        log(label,key,*np.round([a.net.mean()*52,a.net.std()*np.sqrt(52),a.turn.mean(),a.effective.median()],4))
if __name__=='__main__':
    with threadpool_limits(1):
        for label in sys.argv[1:]:
            if label in limits:
                run(label)
