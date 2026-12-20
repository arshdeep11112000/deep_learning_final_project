"""Paired week-block inference. Positive net and QLIKE gains favor the neural model."""
from covariance_trial_trade import dest,primary,res,np,pd,dates,out,threadpool_limits
def weights(n,length):
    idx=((np.random.default_rng(441).integers(n,size=(4000,(n+length-1)//length,1))+np.arange(length))%n).reshape(4000,-1)[:,:n]
    return np.vstack([np.ones(n),*[np.bincount(row,minlength=n) for row in idx]])/n
def run():
    n=len(dates)
    from covariance_alpha import alpha_dir
    rf=pd.read_parquet(alpha_dir/'development_factors.parquet').RF.loc[dates].values
    frames=[pd.read_csv(p,parse_dates=['date'],dtype={'seed':str}) for p in sorted(dest.glob('book_*.csv'))]
    stats=[];books={}
    for (spec,key,seed),d in pd.concat(frames).groupby(['spec','model','seed']):
        assert pd.DatetimeIndex(d.date).equals(dates)
        np.testing.assert_allclose(d.net,d.gross-.001*d.turn,atol=1e-12)
        x=d.net.values
        growth=np.r_[1,(1+x).cumprod()]
        drawdown=np.min(growth/np.maximum.accumulate(growth)-1)
        cagr=growth[-1]**(52/n)-1
        ex=x-rf
        stats.append(dict(spec=spec,model=key,seed=seed,annual_net=x.mean()*52,gross=d.gross.mean()*52,
             vol=x.std(ddof=1)*np.sqrt(52),cagr=cagr,sharpe=np.sqrt(52)*ex.mean()/ex.std(ddof=1),
             sortino=np.sqrt(52)*ex.mean()/np.sqrt(np.mean(np.minimum(ex,0)**2)),
             drawdown=drawdown,calmar=-cagr/drawdown,win=(x>0).mean(),turn=d.turn.mean(),
             fees_bp=d.turn.mean()*520,std_risk=np.sqrt(np.mean(d.gross**2/d.variance))))
        books[spec,key,seed]=d.reset_index(drop=True)
    result=pd.DataFrame(stats)
    result.to_csv(dest/'performance.csv',index=False)
    print(result.query("spec=='calibrated' and seed=='avg'").round(5).to_string(index=False))
    q=pd.read_csv(res/'weekly.csv',parse_dates=['date']).pivot(index='date',columns='model',values='q')
    assert q.index.equals(dates)
    neural=primary['neural'];base=primary['conventional']
    chosen='residual_'+neural
    comparator='Sector' if base=='Sector' else 'residual_'+base
    rows=[]
    for length in (8,12,26):
        w=weights(n,length)
        def add(spec,key,ref,metric,vals,yearvals,margin=0):
            obs=vals[0];errors=vals[1:]-obs
            low,lo90,hi90,high=np.quantile(vals[1:],[.025,.05,.95,.975])
            rows.append(dict(spec=spec,model=key,ref=ref,metric=metric,block=length,
              value=obs,lo95=low,hi95=high,lo90=lo90,hi90=hi90,
              equivalent=(lo90>-margin and hi90<margin) if margin else None,
              p=(1+(abs(errors)>=abs(obs)).sum())/len(vals),
              omit_min=min(yearvals),omit_max=max(yearvals)))
        def omit(x):
            return [x[dates.year!=yr].mean() for yr in dates.year.unique()]
        gain=(q[base]-q[neural]).values
        add('matrix',chosen,comparator,'qlike',w@gain,omit(gain))
        def risk(x):
            return 1e4*np.sqrt(np.maximum(0,w@(x*x)-(w@x)**2)*52*n/(n-1))
        for spec in ['calibrated','zero']:
            for family in ('old','factor','residual'):
                for key in [family+'_vae',family+'_ae']:
                    for ref in dict.fromkeys(['Sector',family+'_ae',comparator,'Multi','LW52raw']):
                        if key==ref:continue
                        a,b=[books[spec,k,'avg'] for k in (key,ref)]
                        for col in ('net','gross'):
                            diff=52e4*(a[col]-b[col]).values
                            add(spec,key,ref,col,w@diff,omit(diff),25 if col=='net' else 0)
                        av,bv=a.net.values,b.net.values
                        yrs=[1e4*np.sqrt(52)*(av[dates.year!=y].std(ddof=1)-bv[dates.year!=y].std(ddof=1)) for y in dates.year.unique()]
                        add(spec,key,ref,'vol',risk(av)-risk(bv),yrs,10)
    tab=pd.DataFrame(rows)
    sel=tab[(tab.model==chosen)&(tab.ref==comparator)&((tab.metric=='qlike')|((tab.spec=='calibrated')&(tab.metric=='net')))]
    for length,group in sel.groupby('block'):
        assert len(group)==2
        group=group.sort_values('p')
        tab.loc[group.index,'holm']=np.minimum(1,np.maximum.accumulate(group.p.values*[2,1]))
    tab.to_csv(dest/'inference.csv',index=False)
    print(tab[tab.holm.notna()].round(6).to_string(index=False))
    print(tab.query("model==@chosen and ref==@comparator and metric=='vol' and block==12").round(4).to_string(index=False))
    seeds=[]
    for family in ('old','factor','residual'):
        for seed in (['1','2','42'] if family=='old' else ['1','2','42','7','19']):
            a,b=[books['calibrated',family+'_'+k,seed] for k in ['vae','ae']]
            for key,ref,d in [('ae','Sector',b),('vae','Sector',a),('vae','ae',a)]:
                control=b if ref=='ae' else books['calibrated','Sector','avg']
                seeds.append(dict(family=family,seed=seed,model=key,ref=ref,net_bp=(d.net-control.net).mean()*52e4))
    pd.DataFrame(seeds).to_csv(dest/'seeds.csv',index=False)
    # Development-only sensitivity to shorter evaluation and alpha warm-up.
    idx=((np.random.default_rng(441).integers(n,size=(4000,9,1))+np.arange(12))%n).reshape(4000,-1)[:,:104]
    checks=[]
    for key,ref in [(chosen,comparator),('old_vae','Sector'),('factor_vae','factor_ae')]:
        a,b=[books['calibrated',k,'avg'] for k in (key,ref)]
        diff=(a.net-b.net).values*52e4
        x=diff[52:]
        lo,hi=np.quantile(weights(len(x),12)[1:]@x,[.05,.95])
        simulated=diff[idx].mean(1)
        checks.append(dict(model=key,ref=ref,post_warmup_net_bp=x.mean(),lo90=lo,hi90=hi,
            projected_104_week_halfwidth_bp=np.diff(np.quantile(simulated,[.05,.95]))[0]/2))
    pd.DataFrame(checks).to_csv(dest/'precision.csv',index=False)
    print(pd.DataFrame(checks).round(3).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
