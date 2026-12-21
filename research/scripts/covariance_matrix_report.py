"""Dense matrix diagnostics, matched strategies and paired development intervals."""
from covariance_matrix_vae import (np,pd,cache,standard,late,vol,root as base,inputs,holding,score,
    sys,threadpool_limits,json,log)
from covariance_trial_statistics import weights
import covariance_trial_trade as trade
dates=holding[late]
assert dates.equals(trade.dates)
s=vol[late]
y=standard[late]
def report(stage):
    root=base/'log_v1' if stage=='log' else base
    raw,lw=inputs()
    raw,lw=raw[late],lw[late]
    sector=np.load(trade.res/'base.npz')['c'][late]
    har=pd.read_csv(cache/'headroom'/'volatility.csv',index_col=0,parse_dates=True).loc[dates,'HAR'].values
    eye=np.broadcast_to(np.eye(100),lw.shape)
    mats={'ZeroCorr':eye,'Constant':eye+(1-eye)*(lw.sum((1,2))-100)[:,None,None]/9900,
          'Sample':raw,'LW104':lw,'Sector':sector,'SectorHAR':sector*har[:,None,None]}
    if stage=='vae':
        pairs={'vae_self':'ae_self','vae_lw':'ae_lw'}
        extra=['pca_self','pca_lw']
        primary='vae_'+json.loads((root/'vae_lock.json').read_text())['primary']
    else:
        assert stage in ('diffusion','log')
        pairs={'diffusion':'deterministic'}
        extra=['vae_lw','prior'] if stage=='log' else ['vae_lw']
        if stage=='log':
            from covariance_models import correlation
            mats['SectorCorr']=correlation(sector)
        primary='diffusion'
    for name in [*pairs,*pairs.values(),*extra]:
        source=base if name=='vae_lw' else root
        mats[name]=np.load(source/(name+'.npy')).astype(float)
    vec=np.linalg.eigh(lw)[1]
    obs=(vec.transpose(0,2,1)@y[:,:,None])[:,:,0]**2
    metrics=[];weeks=[]
    for name,c in mats.items():
        assert c.shape==lw.shape
        np.testing.assert_allclose(c,c.transpose(0,2,1),atol=1e-6)
        if name not in ['Sector','SectorHAR']:
            np.testing.assert_allclose(c.diagonal(axis1=1,axis2=2),1,atol=1e-6)
        ev=np.linalg.eigvalsh(c)
        assert ev.min()>0
        q,m=score(c,y)
        z=np.sqrt((q-np.log(ev).mean(1)).mean())
        q+=2*np.log(s).mean(1)
        a=(vec*(c@vec)).sum(1)
        ratios=[np.sqrt(a[:,g].mean()/obs[:,g].mean()) for g in (slice(25),slice(25,99),slice(99,None))]
        inv=np.linalg.inv(c)/s[:,:,None]/s[:,None,:]
        err=(inv@trade.returns[:,:,None])[:,:,0]/inv.diagonal(axis1=1,axis2=2)
        hedge=(err**2).mean(1)
        metrics.append(dict(model=name,q=q.mean(),pair=m.mean(),std=z,low=ratios[0],mid=ratios[1],top=ratios[2],
            hedge_bp=np.sqrt(hedge.mean())*1e4,min_ev=ev.min(),median_cond=np.median(ev[:,-1]/ev[:,0]),
            self_mse=((c-raw)**2).mean(),lw_mse=((c-lw)**2).mean()))
        weeks.append(pd.DataFrame(dict(model=name,date=dates,q=q,pair=m,hedge=hedge)))
    tab=pd.DataFrame(metrics)
    print(tab.round(6).to_string(index=False),flush=True)
    tab.to_csv(root/(stage+'_matrix.csv'),index=False)
    old=trade.dest
    trade.dest=root/'books_total_v1'
    trade.dest.mkdir(exist_ok=True)
    data,rates,rf=trade.inputs()
    results=[]
    for name,c in mats.items():
        if name in ['SectorHAR']:continue
        if name in ['Sector','Constant','ZeroCorr']:
            path=old/f'book_{name}_avg.csv'
        elif stage=='log' and name in ['Sample','LW104','vae_lw']:
            path=base/'books_total_v1'/f'book_{name}_avg.csv'
        else:
            trade.trade(name,c,data,rates)
            path=trade.dest/f'book_{name}_avg.csv'
        frame=pd.read_csv(path,parse_dates=['date'])
        for spec,d in frame.groupby('spec'):
            assert dates.equals(pd.DatetimeIndex(d.date))
            np.testing.assert_allclose(d.net,d.gross-.001*d.turn,atol=1e-10)
            ex=d.net.values-rf.values
            results.append(dict(spec=spec,model=name,net=d.net.mean()*52,vol=d.net.std()*np.sqrt(52),
                sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(52),turn=d.turn.mean(),
                risk=np.sqrt((d.gross**2/d.variance).mean())))
            block=next(b for b in weeks if b.model.iat[0]==name)
            block[spec]=d.net.values
    trade.dest=old
    tab=pd.DataFrame(results)
    print(tab.query("spec=='calibrated'").round(6).to_string(index=False))
    tab.to_csv(root/(stage+'_performance.csv'),index=False)
    d=pd.concat(weeks)
    d.to_csv(root/(stage+'_weekly.csv'),index=False)
    rows=[]
    for length in [8,12,26]:
        w=weights(len(dates),length)
        for metric in ['q','pair','hedge','calibrated','zero','vol']:
            p=d.pivot(index='date',columns='model',values='calibrated' if metric=='vol' else metric)
            for name,control in pairs.items():
                for ref in mats:
                    if name==ref or p[ref].isna().any():continue
                    diff=p[ref]-p[name]
                    if metric in ('calibrated','zero'):diff*=-52e4
                    if metric=='hedge':diff*=100/p[ref].mean()
                    v=w@diff.values
                    if metric=='vol':
                        def risk(x):
                            return 1e4*np.sqrt(52*(w@(x*x)-(w@x)**2)*len(x)/(len(x)-1))
                        v=risk(p[name].values)-risk(p[ref].values)
                    lo,l90,h90,hi=np.quantile(v[1:],[.025,.05,.95,.975])
                    rows.append(dict(model=name,ref=ref,metric=metric,block=length,gain=v[0],lo=lo,hi=hi,
                        lo90=l90,hi90=h90,p=(1+np.sum(abs(v[1:]-v[0])>=abs(v[0])))/len(v),
                        wins=(diff.groupby(dates.year).mean()>0).sum() if metric!='vol' else np.nan,
                        primary=(name==primary and ref==control and metric in ['q','calibrated'])))
    table=pd.DataFrame(rows)
    for _,g in table[table.primary].groupby('block'):
        g=g.sort_values('p')
        table.loc[g.index,'holm']=np.minimum(1,np.maximum.accumulate(g.p.values*[2,1]))
    table.to_csv(root/(stage+'_paired.csv'),index=False)
    print(table.query("primary and block==12").round(6).to_string(index=False))
    log('report complete',stage)
if __name__=='__main__':
    with threadpool_limits(1):report(sys.argv[2])
