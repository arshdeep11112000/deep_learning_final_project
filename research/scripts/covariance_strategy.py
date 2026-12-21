"""Matched development comparison with the partner maximum-Sharpe objective."""
from covariance_alpha import np,pd,dates,cuts,names,returns,aligned,interval,log,threadpool_limits,bt
from covariance_horizons import sectors,sd,multi,clarabel,sparse,period,panel,solve
from covariance_models import cache,history,score
from sklearn.covariance import ledoit_wolf
import sys

from covariance_alpha import alpha_dir
# Keep all alpha-dependent strategy files separate from the legacy price-only books.
out=alpha_dir

def inputs():
    f=pd.read_parquet(alpha_dir/'development_factors.parquet')
    assert f.index.max()==dates[-1] and cuts.equals(dates-pd.Timedelta(days=7))
    market=(f.Market-f.RF).rolling(156).mean().loc[cuts].values
    assert min(market)>0
    x=aligned('forward')
    x[~np.isfinite(aligned('history'))]=np.nan
    z=(x-np.nanmean(x,axis=1)[:,None])/np.nanstd(x,axis=1)[:,None]
    target=aligned('target')
    slopes=pd.Series([np.polyfit(a[v],b[v],1)[0] for a,b in zip(z,target)
                      for v in [np.isfinite(a+b)]],index=dates)
    check=pd.read_csv(alpha_dir/'alpha_check.csv',index_col=0,parse_dates=True)
    assert check.index.equals(dates) and np.all(dates[:-1]<=cuts[1:])
    np.testing.assert_allclose(slopes*1e4,check.bp_per_sd)
    rates=pd.DataFrame(dict(zero=0.,fixed=.0025,calibrated=slopes.expanding(52).mean().shift().fillna(0)))
    rates.to_csv(alpha_dir/'strategy_rates.csv')
    yield_data=[]
    for i,row in enumerate(z):
        k=np.flatnonzero(np.isfinite(row))
        tick=names[i,k]
        groups=pd.get_dummies([sectors.get(t,'Unknown') for t in tick],dtype=float).values.T
        yield_data.append((k,tick,groups,row[k],market[i]))
    return yield_data,rates,f.RF.loc[dates]

def sharpe(c,g,mu,cap=.02,sector_cap=.25):
    # Auxiliary scale keeps name-cap rows sparse.
    n=len(c)
    eye=np.eye(n)
    rows=[mu/mu.mean(),np.ones(n),-eye]
    scale=[0,-1]+[0]*n
    if cap<1:
        rows.append(eye)
        scale.extend([-cap]*n)
    if sector_cap<1:
        rows.append(g)
        scale.extend([-sector_cap]*len(g))
    A=sparse.csc_matrix(np.column_stack([np.vstack(rows),scale]))
    b=np.zeros(A.shape[0]); b[0]=1
    cfg=clarabel.DefaultSettings()
    cfg.verbose=False
    cfg.max_threads=1
    cfg.tol_gap_rel=cfg.tol_gap_abs=1e-10
    r=clarabel.DefaultSolver(sparse.triu(np.pad((c+eye*1e-12)*1e4,((0,1),(0,1))),format='csc'),np.zeros(n+1),A,b,
        [clarabel.ZeroConeT(2),clarabel.NonnegativeConeT(len(b)-2)],cfg).solve()
    assert str(r.status) in ('Solved','AlmostSolved'),r.status
    w=np.maximum(r.x[:n],0); w/=w.sum()
    w[w<=1e-8]=0
    assert max(w)<cap+1e-6 and max(g@w)<sector_cap+1e-6 and abs(w.sum()-1)<1e-5 and w@mu>0
    return w

def run(model,covs,data,rates,method='Sharpe'):
    records=[]
    for spec in rates:
        prior=pd.Series(dtype=float)
        for i,(k,tick,g,z,m) in enumerate(data):
            c=covs[i][np.ix_(k,k)]
            a=z*rates[spec].iat[i]
            if method=='Sharpe':
                w=sharpe(c,g,m+a)
                if spec=='fixed' and i in (0,155,303):
                    ref,status=bt.allocate_return(pd.Series(z,index=tick),
                        pd.DataFrame(c,index=tick,columns=tick),sectors,'max_sharpe',m,0)
                    np.testing.assert_allclose(ref.reindex(tick,fill_value=0),w,atol=5e-5)
                if spec=='zero' and model=='Multi' and i%100==0:
                    np.testing.assert_allclose(w,solve(c,np.zeros(len(k)),0,g),atol=5e-5)
            else:
                w=solve(c,prior.reindex(tick,fill_value=0).values,4,g,a)
            t=pd.Series(w,index=tick)
            turn=t.sub(prior,fill_value=0).abs().sum()
            r=returns[i,k]
            gross=w@r
            prior=t*(1+r)/(1+gross)
            records.append(dict(model=model,method=method,spec=spec,date=dates[i],turn=turn,
                net=gross-.001*turn,gross=gross,variance=w@c@w,tilt=w@z))
        log(method,model,spec)
    d=pd.DataFrame(records)
    d.to_csv(out/f'portfolio_{method}_{model}.csv',index=False)
    return d

def summarize(d,rf,compare=False):
    rows=[]
    for start in [0,52]:
        part=d[d.date>=dates[start]]
        for (method,model,spec),v in part.groupby(['method','model','spec']):
            refmodel,refspec=('Multi',spec) if compare else (model,'zero')
            ref=part[(part.method==method)&(part.model==refmodel)&(part.spec==refspec)].set_index('date')
            v=v.set_index('date')
            assert v.index.equals(dates[start:]) and ref.index.equals(v.index)
            excess=v.net-rf.loc[v.index]
            diff=(v.net-ref.net)*52e4
            utility=diff-2.5*52e4*(v.gross**2-ref.gross**2)
            lo,hi=interval(diff)
            ulo,uhi=interval(utility)
            rows.append(dict(weeks=len(v),method=method,model=model,spec=spec,net=52*v.net.mean(),
                vol=v.net.std()*np.sqrt(52),sharpe=np.sqrt(52)*excess.mean()/excess.std(),
                turn=v.turn.mean(),fee_bp=v.turn.mean()*520,standardized=np.sqrt((v.gross**2/v.variance).mean()),
                delta=diff.mean(),low=lo,high=hi,utility=utility.mean(),ulo=ulo,uhi=uhi))
    ans=pd.DataFrame(rows)
    ans.to_csv(out/('strategy_models.csv' if compare else 'strategy_specs.csv'),index=False)
    return ans

def models():
    from covariance_oracles import forecasts
    yield 'Multi',multi
    yield 'LW52raw',np.array([ledoit_wolf(x[-52:])[0] for x in history[period]])
    for key,c in forecasts():
        if key in ['Scale','LW104','FactorAE_direct','FactorVAE_direct']:
            yield key,c*sd[:,:,None]*sd[:,None,:]
    lw=np.load(cache/'LW104.npy')[period].astype(float)
    avg=(lw.sum((1,2))-100)/9900
    for key,r in [('Constant',avg),('ZeroCorr',np.zeros(len(avg)))]:
        yield key,(np.eye(100)+(1-np.eye(100))*r[:,None,None])*sd[:,:,None]*sd[:,None,:]

def compare(data,rates,rf):
    frames=[]
    for key,c in models():
        for method in ['Sharpe','H4']:
            if key=='Multi':
                d=pd.read_csv(out/f'portfolio_{method}_Multi.csv',parse_dates=['date'])
            else:
                d=run(key,c,data,rates,method)
            frames.append(d)
        tab=summarize(pd.concat(frames),rf,True)
        print(tab[(tab.weeks==304)&(tab.model==key)][['method','model','spec','net','vol','turn','standardized','delta','low','high']].round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):
        data,rates,rf=inputs()
        if '--models' not in sys.argv:
            frames=[run('Multi',multi,data,rates,method) for method in ['Sharpe','H4']]
            print(summarize(pd.concat(frames),rf).round(4).to_string(index=False))
        else:
            compare(data,rates,rf)
