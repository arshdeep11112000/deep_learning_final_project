"""Descriptive development review. No new fits or strategy choices."""
from covariance_trial_trade import (np,pd,inputs,sharpe,sd,res,dest,out,dates,returns,
                                     threadpool_limits,old_mats,forecasts,names)
from covariance_alpha import aligned,alpha_dir,price_only_for_audit
from covariance_multiscale import period
from covariance_trial_verify import folder

def run():
    data,rates,rf=inputs()
    px=pd.read_parquet(alpha_dir/'development_alpha_returns.parquet')
    assert px.index.max()==dates[-1]
    gaps=np.full_like(returns,np.nan)
    scores=aligned('forward')
    scores[~np.isfinite(aligned('history'))]=np.nan
    target=aligned('target')
    for i,(k,tick,*_) in enumerate(data):
        gaps[i,k]=returns[i,k]-px.loc[dates[i],tick].values
    eligible=np.isfinite(scores)
    np.testing.assert_allclose(gaps[eligible],0,atol=1e-12)
    old=price_only_for_audit()
    old_gap=np.stack([returns[i]-old.loc[date,tick].values for i,(date,tick) in enumerate(zip(dates,names))])
    ii,jj=np.where((np.abs(old_gap)>.08)&eligible)
    events=pd.DataFrame(dict(date=dates[ii],ticker=names[ii,jj],
        alpha_input=returns[ii,jj]-gaps[ii,jj],total_return=returns[ii,jj],
        previous_input=returns[ii,jj]-old_gap[ii,jj],corrected_label=target[ii,jj]))
    print(events)
    events.to_csv(dest/'review_actions.csv',index=False)
    z=(scores-np.nanmean(scores,axis=1)[:,None])/np.nanstd(scores,axis=1)[:,None]
    for y in (target,):
        slope=np.array([np.polyfit(a[v],b[v],1)[0]*1e4 for a,b in zip(z,y) for v in [np.isfinite(a+b)]])
        print('mean slope bp and rank IC',slope.mean(),pd.DataFrame(scores).corrwith(pd.DataFrame(y),axis=1,method='spearman').mean())
    gaps=gaps[eligible]
    print('eligible observations, missing, abs gap >1 bp, mean weekly gap bp',
          len(gaps),np.isnan(gaps).sum(),(abs(gaps)>.0001).sum(),np.nanmean(gaps)*10000)
    base=np.load(res/'base.npz')['c'][period]
    mats={'Sector':base}
    for mode in ('ae','vae','linear'):
        mats['residual_'+mode]=np.mean([a for _,a in forecasts(res,mode)],axis=0)
    for mode in ('ae','vae'):
        mats['old_'+mode]=np.mean([a for _,a in old_mats(mode)],axis=0)
        mats['factor_'+mode]=np.mean([a for _,a in forecasts(folder('factor'),mode)],axis=0)
    weights={};books={}
    for key,a in mats.items():
        path=dest/f'book_{key}_avg.csv'
        d=pd.read_csv(path,parse_dates=['date']).query("spec=='calibrated'").set_index('date')
        assert dates.equals(d.index)
        w=np.zeros_like(returns)
        for i,(k,tick,g,x,m) in enumerate(data):
            s=sd[i,k]
            w[i,k]=sharpe(a[i][np.ix_(k,k)]*np.outer(s,s),g,m+rates.calibrated.iat[i]*x)
        np.testing.assert_allclose((returns*w).sum(1),d.gross,atol=1e-7)
        weights[key]=w
        books[key]=d
    rows=[]
    for key,ref in [('residual_vae','residual_linear'),('residual_vae','Sector'),('residual_vae','residual_ae'),
                    ('old_vae','Sector'),('old_vae','old_ae'),('factor_vae','factor_ae')]:
        active=np.abs(weights[key]-weights[ref]).sum(1)/2
        a=books[key];b=books[ref]
        change=np.sqrt(((mats[key]-mats[ref])**2).sum((1,2))/9900)
        rows.append(dict(model=key,reference=ref,avg_active_pct=active.mean()*100,
           median_active_pct=np.median(active)*100,p95_active_pct=np.quantile(active,.95)*100,
           annual_tracking_bp=(a.net-b.net).std()*np.sqrt(52)*10000,
           gross_corr=a.gross.corr(b.gross),matrix_rms=change.mean(),
           net_gap_bp=(a.net-b.net).mean()*52e4))
    tab=pd.DataFrame(rows)
    tab.to_csv(dest/'review_overlap.csv',index=False)
    print(tab.round(7).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
