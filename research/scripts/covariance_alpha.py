"""Use partner baseline's updated one-week residual ensemble on development dates."""
import sys
from pathlib import Path
project=Path(__file__).resolve().parents[1]
team=project/'partner-baseline' if (project/'partner-baseline/backtest.py').is_file() else project.parent
sys.path.insert(0,str(team))
import backtest as bt
from covariance_horizons import (np,pd,dates,cuts,names,returns,book,report,interval,
                                 log,threadpool_limits,out)
alpha_dir=out/'total_alpha_v1'
alpha_dir.mkdir(exist_ok=True)

def price_only_for_audit(raw=None,calendar=None):
    """Reconstruct the superseded series for discrepancies only, never for model fitting."""
    if raw is None:
        bt.END=dates[-1]
        raw,calendar,*_=bt.read_inputs(project/'data')
    close=raw.pivot(index='date',columns='ticker',values='adj_close').reindex(calendar)
    prices=close.ffill(limit=5).resample('W-FRI').last()
    return prices.pct_change(fill_method=None).iloc[1:]

def prepare():
    bt.END=dates[-1]
    cache=bt.ArrayCache(alpha_dir/'alpha_cache')
    raw,calendar,prices,r,factors,_=bt.read_inputs(Path('data'))
    assert cuts.equals(dates-pd.Timedelta(days=7)) and r.index.max()==dates[-1]
    reference=pd.read_parquet('outputs/covariance_study/weekly_total.parquet')
    np.testing.assert_allclose(r,reference.loc[r.index,r.columns],atol=1e-12,rtol=0)
    log('total returns verified',r.shape)
    coeff=bt.cached_ff5(cache,r,factors,52)
    x,y,target,history,members=bt.inputs_for_mode(raw,calendar,prices,r,factors,coeff,'top100',False)
    assert members.columns.equals(r.columns)
    log('prepared',x.shape)
    scores=bt.forecast(cache,x,y,r,cuts,8)
    scores.to_parquet(alpha_dir/'development_forward.parquet')
    factors.to_parquet(alpha_dir/'development_factors.parquet')
    target.loc[cuts].to_parquet(alpha_dir/'development_target.parquet')
    history.loc[cuts].to_parquet(alpha_dir/'development_history.parquet')
    r.to_parquet(alpha_dir/'development_alpha_returns.parquet')
    test(check_only=True)

def aligned(label):
    frame=pd.read_parquet(alpha_dir/('development_'+label+'.parquet'))
    assert frame.index.equals(cuts)
    return np.stack([row.reindex(tick).values for (_,row),tick in zip(frame.iterrows(),names)])

def test(check_only=False):
    scores=aligned('forward')
    scores[~np.isfinite(aligned('history'))]=np.nan
    target=aligned('target')
    n=np.isfinite(scores).sum(1)
    ic=pd.DataFrame(scores).corrwith(pd.DataFrame(target),axis=1,method='spearman')
    print('eligible',n.min(),n.mean(),n.max(),'IC',ic.mean(),interval(ic))
    assert n.min()>=50 and ic.notna().all()
    z=(scores-np.nanmean(scores,axis=1,keepdims=True))/np.nanstd(scores,axis=1,keepdims=True)
    slopes=np.array([np.polyfit(a[v],b[v],1)[0] for a,b in zip(z,target)
                     for v in [np.isfinite(a+b)]])*1e4
    print('residual bp per score SD',slopes.mean(),interval(slopes))
    pd.DataFrame(dict(count=n,rank_ic=ic.values,bp_per_sd=slopes),index=dates).to_csv(alpha_dir/'alpha_check.csv')
    if check_only:return
    books={}
    for h in [0,1,4,13,26,None]:
        books[h]=book(h,True,scores)
        log('alpha',h)
    report(books,'total_alpha_v1/alpha_horizons',True)
if __name__=='__main__':
    with threadpool_limits(1):
        if '--prepare' in sys.argv:
            prepare()
        else:
            test()
