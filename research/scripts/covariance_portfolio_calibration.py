"""Historical scalar corrections for fixed portfolio forecasts. Never refit weights."""
from covariance_strategy import np,pd,dates,cuts,interval,out
def lag(x,n=None):
    y=x.expanding(52) if n is None else x.rolling(n)
    return y.mean().shift()
def evaluate(key,proxy='track'):
    d=pd.read_csv(out/f'attribution_{key}_{proxy}.csv',index_col=0,parse_dates=True)
    assert dates.equals(d.index) and (dates[:-1]<=cuts[1:]).all()
    ratio=d.r**2/d.v
    pred={'raw':d.v,'market':d.rv+d.mv*lag(d.f**2/d.mv),
          'direct':d.v*lag(ratio),'rolling52':d.v*lag(ratio,52),
          'pooled':d.v*lag(d.r**2)/lag(d.v)}
    # Estimate a 2x2 second moment matrix of standardized factor and remainder.
    # Forecast both legs and their cross moment at current predicted scales.
    separate=pred['market']-d.rv+d.rv*lag(d.e**2/d.rv)
    pred['legs']=separate
    pred['joint']=separate+2*np.sqrt(d.mv*d.rv)*lag(d.e*d.f/np.sqrt(d.mv*d.rv))
    har=pd.read_csv(out.parent/'volatility.csv',index_col=0,parse_dates=True).loc[dates,'Selected']
    pred['globalHAR']=har*d.v
    pred['directHAR']=har*d.v*lag(ratio/har)
    frame=pd.DataFrame(pred).iloc[52:]
    assert np.isfinite(frame).all().all() and frame.min().min()>0
    truth=d.r.iloc[52:]**2
    scores=np.log(frame)+frame.rdiv(truth,axis=0)
    frame['realized_sq']=truth
    frame.to_csv(out/f'risk_paths_{key}_{proxy}.csv')
    rows=[]
    for method in scores:
        x=truth/frame[method]
        row=dict(model=key,proxy=proxy,method=method,rms=np.sqrt(x.mean()),
                 pooled=np.sqrt(truth.mean()/frame[method].mean()),
                 realized=np.sqrt(52*truth.mean()),forecast=np.sqrt(52*frame[method].mean()),
                 mean_scale=np.sqrt(frame[method]/frame.raw).mean())
        row['rms_lo'],row['rms_hi']=np.sqrt(interval(x))
        for ref in ['raw','direct','market']:
            diff=scores[ref]-scores[method]
            row[ref]=diff.mean()
            row[ref+'_lo'],row[ref+'_hi']=interval(diff)
        rows.append(row)
    return rows
if __name__=='__main__':
    rows=[]
    for key in pd.read_csv(out/'strategy_diagnostics.csv').model:
        for proxy in ['track','equal','pc']:
            rows.extend(evaluate(key,proxy))
    result=pd.DataFrame(rows)
    result.to_csv(out/'portfolio_calibration.csv',index=False)
    print(result.query("proxy=='track' and (model=='Multi' or method=='direct')").round(4).to_string(index=False))
