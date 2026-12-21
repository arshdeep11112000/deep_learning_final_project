"""Check distributions, alpha labels and timing against the matched development panel."""
from covariance_alpha import bt,np,pd,aligned,price_only_for_audit,alpha_dir,dates,cuts,names,returns,threadpool_limits
from pathlib import Path
import sys

def run():
    bt.END=dates[-1]
    raw,calendar,prices,r,factors,_=bt.read_inputs(Path('data'))
    ref=pd.read_parquet('outputs/covariance_study/weekly_total.parquet')
    np.testing.assert_allclose(r,ref.loc[r.index,r.columns],atol=1e-12,rtol=0)
    old=price_only_for_audit(raw,calendar)
    assert dates.max()==pd.Timestamp('2018-10-26') and dates.equals(cuts+pd.Timedelta(days=7))
    def panel(frame):
        return np.stack([frame.loc[d,tick].values for d,tick in zip(dates,names)])
    prev=panel(old)
    new=panel(r)
    np.testing.assert_allclose(new,returns,rtol=0,atol=1e-12)
    rows=[]
    for i,j in zip(*np.where(abs(new-prev)>.08)):
        ticker=names[i,j]
        event=raw[(raw.ticker==ticker)&(raw.date>cuts[i])&(raw.date<=dates[i])]
        # Independently recompute a one-share position with ex-date reinvestment.
        value=1.
        for row in event.sort_values('date').itertuples():
            value+=value*row.dividends/row.adj_close
        total=(1+prev[i,j])*value-1
        np.testing.assert_allclose(total,new[i,j],rtol=0,atol=1e-12)
        rows.append(dict(ticker=ticker,date=dates[i],distribution=event.dividends.sum(),
                         original=prev[i,j],new=new[i,j],independent=total))
    events=pd.DataFrame(rows)
    print(events)
    events.to_csv(alpha_dir/'reinvestment.csv',index=False)
    if '--inputs' in sys.argv:return
    np.testing.assert_allclose(r,pd.read_parquet(alpha_dir/'development_alpha_returns.parquet'),atol=1e-12)
    pd.testing.assert_frame_equal(factors,pd.read_parquet(alpha_dir/'development_factors.parquet'),check_freq=False)
    y=aligned('target')
    pred=aligned('forward')
    pred[~np.isfinite(aligned('history'))]=np.nan
    valid=np.isfinite(pred)
    # OLS independently from the rolling coefficients, including the intercept
    # in the fit but retaining alpha in the forecast target.
    fac=factors[bt.FACTORS]
    ex=r.sub(factors.RF,axis=0)
    errors=[]
    for i,t in enumerate(dates):
        tick=names[i,valid[i]]
        window=ex.loc[:cuts[i],tick].tail(52)
        assert window.index[-1]==cuts[i] and len(window)==52 and not window.isna().any().any()
        x=np.column_stack((np.ones(52),fac.loc[window.index].values))
        beta=np.linalg.lstsq(x,window.to_numpy(),rcond=None)[0][1:]
        residual=ex.loc[t,tick].to_numpy()-fac.loc[t].to_numpy()@beta
        errors.extend(residual-y[i,valid[i]])
    np.testing.assert_allclose(errors,0,atol=1e-9)
    print('eligible',valid.sum(),'max label error',max(abs(np.array(errors))))
    print('alpha differences > 1bp before, after',sum(abs(prev[valid]-returns[valid])>1e-4),
          sum(abs(new[valid]-returns[valid])>1e-4))
if __name__=='__main__':
    with threadpool_limits(1):run()
