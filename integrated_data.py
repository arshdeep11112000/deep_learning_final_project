"""One causal data clock for all four contributions. Run from the repository root."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
import numpy as np
import pandas as pd
from signals import compute_technical_features, BETAS, FACTORS

WINDOWS = {'development': ('2016-11-04','2018-10-26')}
SEEDS = (42, 123, 2024)
DATA = next((p for p in [Path(os.getenv('EQUITY_DATA','data')),Path('.'),Path('../data')]
             if (p/'sp500_prices_with_metadata.parquet').is_file()), Path('data'))

def digest(*items):
    h=hashlib.sha256()
    for item in items:
        if isinstance(item,Path):
            with item.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024**2),b''):h.update(chunk)
        elif isinstance(item,np.ndarray):h.update(item.tobytes())
        else:h.update(repr(item).encode())
    return h.hexdigest()[:16]

def save_np(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as file:np.savez_compressed(file,**arrays)
    tmp.replace(path)

@dataclass
class Panel:
    prices: pd.DataFrame
    returns: pd.DataFrame
    factors: pd.DataFrame
    sectors: dict
    x: np.ndarray
    y: np.ndarray
    eligible: np.ndarray
    positions: np.ndarray
    features: list
    key: str
    daily: pd.DataFrame
    daily_factors: pd.DataFrame
    @property
    def dates(self):return self.returns.index[self.positions+1]

def panel(window='development'):
    import backtest as bt
    first,end=map(pd.Timestamp,WINDOWS[window])
    bt.END=end
    raw,calendar,prices,r,factors,sectors=bt.read_inputs(DATA)
    # Formation uses only volume in the original 2002 formation period.
    volume=raw[raw.date.dt.year==2002].groupby('ticker').volume.agg(['mean','count'])
    tick=volume.query('count>=200 and mean>0').sort_values('mean',ascending=False,kind='stable').index[:100]
    assert len(tick)==100 and r.index[-1]==end
    prices=prices[tick]
    r=r[tick]
    # Same reinvestment as weekly returns. Used for the multiscale teacher only.
    def wide(field):
        return raw.loc[raw.ticker.isin(tick)].pivot(index='date',columns='ticker',values=field).reindex(index=calendar,columns=tick)
    daily=bt.total_prices(wide('adj_close'),wide('dividends')).pct_change(fill_method=None)
    ff=bt.daily_factor_panel(DATA)
    assert ff.index.equals(calendar)
    # Rolling FF5 stores slopes on t from regressions through t-1.
    coef=bt.cached_ff5(bt.ArrayCache(Path('outputs/integration/ff5')),r,factors,52)
    feats={name:df.reindex_like(r).shift() for name,df in compute_technical_features(prices,r).items()}
    feats.update({k:coef[k] for k in BETAS})
    assert len(feats)==21
    def norm(df):
        df=df.replace([np.inf,-np.inf],np.nan)
        return df.sub(df.mean(axis=1),axis=0).div(df.std(axis=1,ddof=0).replace(0,np.nan),axis=0)
    x=np.stack([norm(df).values for df in feats.values()],axis=2)
    # A label at t is observed only at t+1. The intercept remains in the outcome.
    target=r.shift(-1).sub(factors.RF.shift(-1),axis=0)
    for name,k in zip(FACTORS,BETAS):target-=coef[k].mul(factors[name].shift(-1),axis=0)
    pos=np.flatnonzero((r.index>=first)&(r.index<=end))-1
    assert (r.index[pos+1]-r.index[pos]==pd.Timedelta(days=7)).all()
    eligible=np.isfinite(x).all(2)
    # Verify signal timing independently of the optimized rolling regression.
    for t in pos[::13]:
        sample=r.iloc[t-52:t].dropna(axis=1)
        fit=factors.loc[sample.index]
        beta=np.linalg.lstsq(np.column_stack([np.ones(52),fit[FACTORS]]),
                             sample.sub(fit.RF,axis=0).values,rcond=None)[0][1:]
        expected=r.iloc[t+1][sample.columns]-factors.RF.iloc[t+1]-factors[FACTORS].iloc[t+1].values@beta
        np.testing.assert_allclose(expected,target.iloc[t][sample.columns],atol=1e-10)
    x=np.clip(np.nan_to_num(x),-5,5).astype('f')
    y=(100*target.values).astype('f')
    key=digest(window,list(tick),x,y,r.values,factors.values,sectors)
    return Panel(prices,r,factors,sectors,x,y,eligible,pos,list(feats),key,daily,ff)

if __name__=='__main__':
    import sys
    p=panel(sys.argv[1] if len(sys.argv)>1 else 'development')
    print(p.key,p.x.shape,len(p.dates),p.dates[[0,-1]])
    print('weekly missing observations',p.returns.loc[p.dates].isna().sum().sum())
    print('history gaps',sum(p.returns.iloc[t-104:t].isna().any().sum() for t in p.positions))
    print('sector counts',pd.Series(p.returns.columns.map(p.sectors)).value_counts())

