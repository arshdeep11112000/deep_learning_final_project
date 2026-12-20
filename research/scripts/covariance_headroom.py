"""Exploratory matched development tests. Run with --matched."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from covariance_models import cache, holding, signals, outcome, vol, standard, correlation


def hedge_losses(matrix, returns):
    # One dollar of each stock in turn, hedged with the other stocks.
    precision = np.linalg.inv(matrix)
    weights = precision / precision.diagonal(axis1=1, axis2=2)[:, :, None]
    pnl = (weights @ returns[..., None])[..., 0]
    # A restricted hedge with just one instrument, the equal-weight rest of the universe.
    diagonal = matrix.diagonal(axis1=1, axis2=2)
    sums = matrix.sum(2)
    ratio = (sums-diagonal)/(sums.sum(1, keepdims=True)-2*sums+diagonal)
    simple = returns-ratio*(returns.sum(1, keepdims=True)-returns)
    return pd.DataFrame(dict(full=(pnl**2).mean(1), simple=(simple**2).mean(1),
                             gross=np.abs(weights).sum(2).mean(1)))


def run():
    folder = cache/'objectives'
    start = holding.searchsorted('2013')
    dates = holding[start:]
    rng = np.random.default_rng(441)
    blocks = (rng.integers(len(dates),size=(4000,38,1))+np.arange(8))%len(dates)
    forecasts = {'Scale':np.load(folder/'FactorScale.npz')['correlation'],
                 'Long':np.load(cache/'Long.npy')[start:]}
    for name in ['FactorVAE_direct','FactorAE_direct','FactorVAE_hybrid','Spectrum_direct']:
        frames = []
        for year in range(2013,2019):
            f = np.load(folder/f'{name}_{year}_42.npz')
            np.testing.assert_array_equal(f['signals'],signals[holding.year==year])
            frames.append(f['correlation'])
        forecasts[name] = np.concatenate(frames)
    scale = vol[start:]
    losses = {}
    for name, corr in forecasts.items():
        losses[name] = hedge_losses(corr*scale[:,None,:]*scale[:,:,None],outcome[start:])
        for key in ['full','simple']:
            x = losses[name][key].values
            ref = losses['Scale'][key].values
            changes = 100*(np.sqrt(x[blocks].mean((1,2))/ref[blocks].mean((1,2)))-1)
            print(name,key,round(100*np.sqrt(52*x.mean()),3),
                  round(100*(np.sqrt(x.mean()/ref.mean())-1),3),np.quantile(changes,[.025,.975]).round(3),
                  'full gross',round(losses[name].gross.mean(),2))
    pd.concat(losses,axis=1).set_axis(dates).to_csv(folder/'hedge_probe.csv')
    inputs = np.load(cache/'variants.npz')
    loads = inputs['Long'][start-52:]
    noise = inputs['Long_noise'][start-52:]
    systematic = loads @ loads.transpose(0,2,1)
    z = standard[start-52:]
    grid = {}
    for g in np.arange(1,16)/10:
        matrix = correlation(noise+g*systematic)
        if g == .6:
            np.testing.assert_allclose(matrix[52:], forecasts['Scale'])
        grid[g] = (np.linalg.slogdet(matrix)[1]+(z*np.linalg.solve(matrix,z[...,None])[...,0]).sum(1))/100
    scores = pd.DataFrame(grid,index=holding[start-52:])
    past = scores.rolling(52).mean().shift(1).loc[dates].idxmin(axis=1)
    later = scores.loc[dates]
    oracle = later.groupby(dates.year).mean().idxmin(axis=1)
    print('annual hindsight',oracle.to_dict())
    for label, choice in [('rolling',past),('annual',oracle.loc[dates.year])]:
        diff = later[.6].values-later.values[np.arange(len(dates)),later.columns.get_indexer(choice)]
        print(label,'gain',diff.mean(), 'positive years',pd.Series(diff).groupby(dates.year).mean().to_dict())
    scores.to_csv(folder/'scale_probe.csv')


if __name__=='__main__':
    assert '--matched' in sys.argv
    with threadpool_limits(1):
        run()
