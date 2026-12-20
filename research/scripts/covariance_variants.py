"""FF5 alternatives on the matched total-return panel."""
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits
from covariance_study import weekly_factors, log
from covariance_models import (OUT, WEEKLY_PATH, cache, correlation, evaluate, panel,
                               signals, holding, outcome)


def longer_betas(weekly, factors, names):
    from equity_speed import FF5_COLUMNS
    excess = weekly.sub(factors.RF, axis=0)
    x = factors[FF5_COLUMNS].values
    design = np.column_stack([np.ones(len(x)), x])
    residual = np.full_like(excess.values, np.nan)
    exposures = []
    for t in range(52, len(x)):
        past = slice(max(0,t-104), t)
        sample = excess.values[past]
        # Stocks with the same missing weeks share a single least-squares solve.
        valid = np.isfinite(sample)
        # Match the original 26-observation minimum for newly listed stocks.
        eligible = np.flatnonzero(valid.sum(0) >= 26)
        masks, groups = np.unique(valid[:,eligible].T, axis=0, return_inverse=True)
        beta = np.full((5,weekly.shape[1]),np.nan)
        for k, mask in enumerate(masks):
            idx = eligible[groups.ravel()==k]
            beta[:,idx] = np.linalg.lstsq(design[past][mask],sample[mask][:,idx],rcond=None)[0][1:]
        residual[t] = excess.values[t] - x[t] @ beta
        if weekly.index[t] >= holding[0]:
            exposures.append(beta[:,names[len(exposures)]].T)
    dates = weekly.index.get_indexer(signals)[:,None] + np.arange(-103,1)
    history = residual[dates[:,:,None], names[:,None,:]]
    assert np.isfinite(history).all()
    scale = history[:,-52:].std(1,ddof=1)
    corr = np.array([correlation(ledoit_wolf(r/r.std(0))[0]) for r in history])
    error = residual[weekly.index.get_indexer(holding)[:,None],names]
    return np.array(exposures), corr*scale[:,:,None]*scale[:,None,:], error


def run():
    weekly = pd.read_parquet(WEEKLY_PATH).iloc[1:]
    ff = weekly_factors(weekly.index)
    from equity_speed import FF5_COLUMNS
    names = weekly.columns.get_indexer(panel['names'].ravel()).reshape(panel['names'].shape)
    original = np.load(cache/'factor_inputs.npz')
    noise, loads = original['noise'], original['loadings']
    factors = original['factors']
    centered = factors-factors.mean(1,keepdims=True)
    chol = np.linalg.cholesky(centered.transpose(0,2,1) @ centered / 103)
    residual = np.load(OUT.parent/'residual'/'residual_panel.npz')
    assert np.array_equal(panel['names'],residual['names'])
    beta, long_noise, error = longer_betas(weekly,ff,names)
    realized = ff.loc[holding,FF5_COLUMNS].values
    excess = outcome-ff.loc[holding,'RF'].values[:,None]
    np.testing.assert_allclose(excess-error,(beta @ realized[...,None])[...,0],atol=1e-9)
    long_loads = beta @ chol
    # Cross block between standardized factor shocks and prequential residuals.
    innovations = np.linalg.solve(chol,centered.transpose(0,2,1))
    cross = residual['history'].transpose(0,2,1) @ innovations.transpose(0,2,1) / 103
    # Shrink estimated canonical correlations by half and bound the joint covariance away from singularity.
    root = np.linalg.cholesky(noise)
    u,s,v = np.linalg.svd(np.linalg.solve(root,cross),full_matrices=False)
    cross = root @ (u*np.minimum(.5*s,.95)[:,None,:]) @ v
    conditional = noise-cross @ cross.transpose(0,2,1)
    np.linalg.cholesky(conditional)
    rows = []
    for name, loading, specific, err in [
        ('FF5',loads,noise,residual['outcome']),
        ('Long',long_loads,long_noise,error),
        ('Cross',loads+cross,conditional,residual['outcome'])]:
        matrix = correlation(specific+loading @ loading.transpose(0,2,1))
        if name == 'FF5':
            np.testing.assert_allclose(matrix,np.load(cache/'FF5.npy'),atol=1e-6)
        else:
            np.save(cache/f'{name}.npy',matrix.astype('float32'))
        frame = evaluate(name,matrix)
        frame['cross'] = (2*(excess-err)*err).mean(1)
        frame['energy'] = (excess**2).mean(1)
        rows.append(frame)
    np.savez(cache/'variants.npz',Long=long_loads, Long_noise=long_noise,
             Cross=loads+cross, Cross_noise=conditional)
    data = pd.concat(rows)
    data.to_csv(cache/'variants.csv',index=False)
    for dates in [data.date.dt.year.isin([2008,2011,2012]),data.date.dt.year>=2013]:
        summary = data[dates].groupby('model')[['qlike','offdiag','condition','cross','energy']].mean()
        summary['cross_fraction'] = summary.cross/summary.energy
        print(summary.to_string())


if __name__ == '__main__':
    assert '--matched' in sys.argv
    with threadpool_limits(1):
        run()
