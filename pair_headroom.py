"""Development-only diagnostic. Run from the original study root with its data and caches."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"research/scripts"))
from covariance_study import daily_panels, PANEL_PATH, END
from integrated_eval import interval, block_weights

OUT = ROOT/"reports/pair_followup"
CACHE = PANEL_PATH.parent/"5477befc7de6"


def loss(c, r):
    # Add the same volatility term to every loss in original weekly decimal units.
    L = np.linalg.cholesky(c)
    z = np.linalg.solve(L, r[...,None])[...,0]
    return (2*np.log(L.diagonal(axis1=1,axis2=2))+z*z).mean(1)


def run():
    panel = np.load(PANEL_PATH)
    dates = pd.DatetimeIndex(panel["holding"][-304:])
    signals = pd.DatetimeIndex(panel["signals"][-304:])
    stocks = panel["names"][-304:]
    returns = panel["outcome"][-304:]
    assert dates[-1] == END and dates[0] == pd.Timestamp("2013-01-04")
    fits = [np.load(CACHE/"Pair"/f"{y}.npz") for y in range(2013,2019)]
    def concat(k):
        return np.concatenate([a[k] for a in fits])
    np.testing.assert_array_equal(concat("names"),stocks)
    np.testing.assert_array_equal(concat("signal"),signals.values)
    base = concat("correlation").astype(float)
    vol = concat("volatility")
    scale = vol[:,:,None]*vol[:,None,:]
    raw = pd.read_csv(CACHE/"weekly.csv",parse_dates=["date"])
    raw = raw[raw.date.isin(dates)&raw.model.isin(["Pair","PairAE","LW104","Constant","Zero"])]
    assert len(raw)==304*5
    raw.to_csv(OUT/"development_weekly.csv",index=False)
    wk = raw.pivot(index="date",columns="model",values="qlike")
    np.testing.assert_allclose(loss(base*scale,returns),wk.Pair,atol=1e-5)
    print("Original 304 weeks verified",flush=True)
    total = daily_panels()[0]
    daily = total.pct_change(fill_method=None)
    col = daily.columns.get_indexer(stocks.ravel()).reshape(stocks.shape)
    assert col.min()>=0 and daily.index.max()<=END
    np.testing.assert_allclose(total.resample("W-FRI").last().pct_change(fill_method=None).loc[dates].values[
        np.arange(len(dates))[:,None], col],returns,atol=1e-9)
    # Keep 75% of the same original forecast. Only move the 60-day window.
    # No daily input from the future enters the optimizer or training data.
    q = pd.DataFrame(dict(VAE=wk.Pair),index=dates)
    for label,anchor,offset in [("past",signals,-60),("overlap",signals,0),("delayed",dates,0)]:
        starts = daily.index.searchsorted(anchor,side="right")+offset
        ids = np.flatnonzero((starts>=0)&(starts+60<=len(daily)))
        days = starts[ids,None]+np.arange(60)
        x = daily.values[days[:,:,None],col[ids,None,:]]
        ok = np.isfinite(x).all((1,2)) & (x.std(1)>0).all(1)
        x,ids,days = x[ok],ids[ok],days[ok]
        if label=="delayed":
            assert (daily.index[days[:,0]]>dates[ids]).all()
        if label=="past":
            assert (daily.index[days[:,-1]]<=signals[ids]).all()
        c = np.stack([np.corrcoef(a.T) for a in x])
        q.loc[dates[ids],label] = loss((.75*base[ids]+.25*c)*scale[ids],returns[ids])
    q = q.dropna()
    q.to_csv(OUT/"hindsight_losses.csv")
    gains=[]
    for ref,candidate in [("past","overlap"),("past","delayed"),("VAE","past"),
                          ("VAE","overlap"),("VAE","delayed")]:
        gains.append(dict(ref=ref,update=candidate,weeks=len(q),
                     **interval((q[ref]-q[candidate]).values,block_weights(len(q),12))))
    results = pd.DataFrame(gains)
    results.to_csv(OUT/"hindsight_gains.csv",index=False)
    print(q.mean(),results.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
