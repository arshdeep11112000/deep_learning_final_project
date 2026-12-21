"""Weekly point-in-time dollar-volume universe. Run from project root."""
from pathlib import Path
import sys, os, ast, json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[env]='1'
from collections import Counter
from typing import Dict,Tuple,List
from itertools import takewhile
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from equity_speed import (ArrayCache, cached_ff5, FF5_COLUMNS, COEFFICIENTS,
                          _forecast_date)
from threadpoolctl import threadpool_limits,threadpool_info

out=ROOT/'outputs/rolling_dollar_ic'
out.mkdir(exist_ok=True,parents=True)
cache=ArrayCache(out/'cache')
data=ROOT/'data'
end=pd.Timestamp('2018-10-26')
assert end < pd.Timestamp('2018-11-01')
# Import only these three definitions from the development notebook, never its runs.
scope=globals().copy()
required={'compute_technical_features','MLAlphaPredictor','zscore_cross_section'}
for cell in json.loads((ROOT/'alpha_target_diagnostics.ipynb').read_text(encoding='utf8'))['cells']:
    if cell['cell_type']!='code': continue
    for node in ast.parse(''.join(cell['source'])).body:
        if getattr(node,'name',None) in required:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'development','exec'),scope)
class SingleWorker(scope['MLAlphaPredictor']):
    def __init__(self):
        super().__init__()
        for m in self.models.values(): m.set_params(n_jobs=1)

def panels():
    with (data/'FamaFrench_5_Factors_daily_returns.csv').open() as fh:
        cols=next(fh).strip().split(',')
        rows=[line.strip().split(',') for line in takewhile(lambda s:s[:8]<='20181026',fh)
              if line[:8]>='19980101']
    daily=pd.DataFrame(rows,columns=cols)
    daily.index=pd.to_datetime(daily.pop('Date'),format='%Y%m%d')
    daily=daily.astype(float)/100
    assert daily.index.is_monotonic_increasing and daily.index.max()==end
    raw=pd.read_parquet(data/'sp500_prices_with_metadata.parquet',
        columns=['date','ticker','adj_close','volume','close_unadj'],
        filters=[('date','>=',daily.index[0].to_pydatetime()),('date','<=',end.to_pydatetime())])
    raw=raw[raw.date.isin(daily.index)]
    raw['dv']=(raw.close_unadj*raw.volume).where((raw.volume>0)&(raw.close_unadj>0)&(raw.adj_close>0))
    dollar=raw.pivot(index='date',columns='ticker',values='dv').reindex(daily.index)
    px=raw.pivot(index='date',columns='ticker',values='adj_close').reindex(daily.index)
    prices=px.ffill(limit=5).resample('W-FRI').last()
    # The last completed week of the liquidity window is t-1.
    def trailing(a):
        return a.resample('W-FRI').sum().rolling(52).sum().shift(1)
    count=trailing(dollar.notna())
    possible=trailing(pd.Series(1,index=daily.index))
    adv=(trailing(dollar)/count).where(count.ge(.8*possible,axis=0))
    members=adv.rank(axis=1,method='first',ascending=False).le(100)
    members=members.loc['1999':]
    assert members.sum(axis=1).eq(100).all()
    tickers=members.columns[members.any()]
    members=members[tickers]
    members.to_parquet(out/'membership.parquet')
    print('Universe:',len(tickers),'unique stocks,',members.sum(axis=1).min(),'per week',flush=True)
    prices=prices[tickers]
    r=prices.pct_change(fill_method=None).iloc[1:]
    ff=((daily+1).resample('W-FRI').prod()-1).loc[r.index]
    coef=cached_ff5(cache,r,ff,52)
    b={f:coef[k].shift(-1) for f,k in zip(FF5_COLUMNS,COEFFICIENTS[1:])}
    resid=r.shift(-1).sub(ff.RF.shift(-1),axis=0)-sum(b[f].mul(ff[f].shift(-1),axis=0) for f in FF5_COLUMNS)
    hist=coef['alpha_estimates'].shift(-1)
    def norm(panel):
        a=panel.loc[members.index].where(members)
        return a.sub(a.mean(axis=1),axis=0).div(a.std(axis=1,ddof=0),axis=0)
    features=scope['compute_technical_features'](prices,r)
    features.update({k:coef[k] for k in COEFFICIENTS[1:]})
    x=np.stack([norm(a).values for a in features.values()],axis=2)
    assert x.shape[-1]==21
    # Keep time-t membership for both labels, including stocks that leave at t+1.
    ys=[norm(hist).values,norm(hist.shift(-1)).values]
    dates=members.index[104:-1]
    assert (dates.min()+pd.Timedelta(weeks=1)).year==2001 and dates[-1]+pd.Timedelta(weeks=1)==end
    assert ((members.index[1:]-members.index[:-1]).days==7).all()
    hist=hist.loc[dates].where(members.loc[dates])
    resid=resid.loc[dates].where(members.loc[dates])
    hist.to_parquet(out/'history.parquet')
    resid.to_parquet(out/'realized.parquet')
    print(len(dates),dates[0],dates[-1],flush=True)
    return x,ys,hist,resid

def main():
    x,ys,hist,resid=panels()
    valid=np.isfinite(x).all(axis=2)
    dates=hist.index
    threads=tuple((p['prefix'],p['version'],p['num_threads']) for p in threadpool_info())
    def fit(job):
        j,k=job
        i=j+104
        sl=slice(i-104,i)
        y=ys[k][sl]
        keep=valid[sl]&np.isfinite(y)
        test=valid[i]
        args=(x[sl][keep],y[keep],x[i,test],hist.columns[test].tolist())
        assert len(args[1])>=80 and test.sum()>50
        return _forecast_date(cache,dates[j],args,SingleWorker,threads,Counter(),{})
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for a in range(0,len(dates),26):
            idx=dates[a:a+26]
            forecasts=list(pool.map(fit,[(a+j,k) for j in range(len(idx)) for k in range(2)]))
            part=pd.concat({name:pd.DataFrame(forecasts[k::2],index=idx)
                            for k,name in enumerate(['Original','Corrected'])},axis=1)
            part.to_parquet(out/f'forecast_{a:04}.parquet')
            print(a+len(idx),'weeks complete',round(perf_counter()-start,1),'s',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
