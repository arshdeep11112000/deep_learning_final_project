"""Build matched development forecasts for systematic plus full residual risk."""
from covariance_study import (weekly_factors, OUT, PANEL_PATH, WEEKLY_PATH, log,
                              pd, np, threadpool_limits, sys)


def prepare():
    returns = pd.read_parquet(WEEKLY_PATH)
    ff = weekly_factors(returns.index)
    from equity_speed import FF5_COLUMNS

    residual = np.load(OUT.parent/'residual'/'residual_panel.npz')
    names = residual['names']
    dates = returns.index.get_indexer(residual['signals'])
    columns = returns.columns.get_indexer(names.ravel()).reshape(names.shape)
    assert dates.min() >= 103 and columns.min() >= 0
    assert np.array_equal(returns.index[dates+1].values, residual['holding'])
    weeks = dates[:,None] + np.arange(-103,1)
    history = returns.values[weeks[:,:,None], columns[:,None,:]]
    outcome = returns.values[dates[:,None]+1,columns]
    assert np.isfinite(history).all() and np.isfinite(outcome).all()
    np.savez(PANEL_PATH, history=history, outcome=outcome, names=names,
             signals=residual['signals'], holding=residual['holding'])
    from covariance_models import cache, baselines, correlation, evaluate, vol, holding
    baselines()
    factors = ff[FF5_COLUMNS].values[weeks]
    excess = history - ff.RF.values[weeks][:,:,None]
    exposures = []
    for f, r in zip(factors,excess):
        design = np.column_stack([np.ones(52), f[-52:]])
        exposures.append(np.linalg.lstsq(design,r[-52:],rcond=None)[0][1:].T)
    beta = np.array(exposures)
    systematic = (beta @ ff[FF5_COLUMNS].values[dates+1,:,None])[...,0]
    errors = residual['outcome']
    np.testing.assert_allclose(outcome-ff.RF.values[dates+1,None],systematic+errors,atol=1e-9)
    # Realized cross term is for diagnostics only. It never enters a forecast.
    cross = 2*(systematic*errors).mean(1)
    variance = ((systematic+errors)**2).mean(1)
    diagnostics = pd.DataFrame(dict(date=holding,cross=cross,variance=variance))
    n = systematic.shape[1]
    diagnostics['pair_cross'] = (2*systematic.sum(1)*errors.sum(1)-n*cross)/(n*(n-1))
    diagnostics['pair_product'] = ((systematic+errors).sum(1)**2-n*variance)/(n*(n-1))
    diagnostics['standardized_cross'] = (2*systematic*errors/vol**2).mean(1)
    diagnostics['standardized_variance'] = (((systematic+errors)/vol)**2).mean(1)
    diagnostics.to_csv(cache/'cross.csv',index=False)
    later = holding.year>=2013
    log('cross fraction of realized second moment',cross[later].mean()/variance[later].mean())
    import hashlib
    version = hashlib.sha256((OUT.parent/'residual'/'residual_panel.npz').read_bytes()).hexdigest()[:12]
    resid_corr = np.load(OUT.parent/'residual'/version/'LW104.npy')
    scale = residual['history'][:,-52:].std(1,ddof=1)
    noise = resid_corr * scale[:,:,None] * scale[:,None,:]
    centered = factors - factors.mean(1,keepdims=True)
    covariance = centered.transpose(0,2,1) @ centered / 103
    loadings = beta @ np.linalg.cholesky(covariance)
    forecast = correlation(noise + loadings @ loadings.transpose(0,2,1))
    np.save(cache/'FF5.npy',forecast.astype('float32'))
    np.savez(cache/'factor_inputs.npz',noise=noise,loadings=loadings,factors=factors)
    results = evaluate('FF5',forecast)
    for name in ('LW104','LW52','Zero','Constant'):
        if name.startswith('LW'):
            matrix = np.load(cache/f'{name}.npy')
        else:
            eye = np.eye(100)
            matrix = np.broadcast_to(eye,forecast.shape)
            if name=='Constant':
                i,j = np.triu_indices(100,1)
                avg = np.load(cache/'LW104.npy')[:,i,j].mean(1)
                matrix = matrix + (1-eye)*avg[:,None,None]
        results = pd.concat([results,evaluate(name,matrix)])
    results.to_csv(cache/'reference.csv',index=False)
    print(results[results.date.dt.year>=2013].groupby('model')[['qlike','offdiag','condition']].mean())
    annual = diagnostics[later].groupby(holding[later].year).mean(numeric_only=True)
    print('Annual cross fractions',annual.cross/annual.variance)
    rng = np.random.default_rng(441)
    blocks = (rng.integers(later.sum(),size=(4000,38,1))+np.arange(8))%later.sum()
    for numerator, denominator in [('cross','variance'),('pair_cross','pair_product'),
                                   ('standardized_cross','standardized_variance')]:
        x = diagnostics.loc[later,numerator].values
        y = diagnostics.loc[later,denominator].values
        ratios = x[blocks].mean((1,2))/y[blocks].mean((1,2))
        log(numerator,x.mean()/y.mean(),np.quantile(ratios,[.025,.975]))


if __name__ == '__main__':
    assert '--matched' in sys.argv
    with threadpool_limits(1):
        prepare()
