"""Score annual matched neural forecasts against their matched baselines."""
import sys
from functools import partial
from covariance_replay import summarize
from covariance_models import cache, holding, signals, threadpool_limits, np, pd, correlation, history, score, standard, vol

folder = cache/'objectives'
first = holding.searchsorted('2013')


def load_annual(name):
    annual = []
    for year in range(2013,2019):
        forecast = np.load(folder/f'{name}_{year}_42.npz')
        np.testing.assert_array_equal(forecast['signals'],signals[holding.year==year])
        annual.append(forecast['correlation'])
    return np.concatenate(annual)


def load_baseline(name):
    return np.load(cache/f'{name}.npy')[first:]


def scalar_control(name):
    calibration = np.flatnonzero(holding.year.isin([2008,2011,2012]))
    if name == 'FixedShrink':
        centered = history-history.mean(1,keepdims=True)
        sample = correlation(centered.transpose(0,2,1) @ centered)
        grid = np.arange(1,11)/10
        def forecast(weight, idx):
            return (1-weight)*sample[idx]+weight*np.eye(100)
    else:
        inputs = np.load(cache/'variants.npz')
        loads, noise = inputs['Long'], inputs['Long_noise']
        systematic = loads @ loads.transpose(0,2,1)
        grid = np.arange(1,16)/10
        def forecast(weight, idx):
            return correlation(noise[idx]+weight*systematic[idx])
    losses = [score(forecast(w,calibration),standard[calibration])[0].mean() for w in grid]
    chosen = grid[np.argmin(losses)]
    print(name,chosen)
    matrix = forecast(chosen,slice(first,None))
    np.savez(folder/f'{name}.npz',weight=chosen,correlation=matrix,signals=signals[first:])
    return matrix


def verify():
    weekly = pd.read_csv(folder/'weekly.csv',parse_dates=['date'])
    assert weekly.groupby('model').date.nunique().eq(304).all()
    assert not weekly.duplicated(['date','model']).any()
    assert weekly.minimum.min()>0
    rows = []
    for name, group in weekly.groupby('model'):
        path = folder/f'{name}.csv'
        if not path.exists():
            continue
        saved = pd.read_csv(path,parse_dates=['date'])
        for seed, sample in saved[saved.date.dt.year>=2013].groupby('seed'):
            assert pd.DatetimeIndex(sample.date).equals(holding[first:])
            q = sample.loss.values+2*np.log(vol[first:]).mean(1)
            if seed==42:
                np.testing.assert_allclose(q,group.qlike.values,atol=1e-8)
                np.testing.assert_allclose(sample.mse.values,group.offdiag.values,atol=1e-8)
            rows.append(dict(model=name,seed=seed,qlike=q.mean(),offdiag=sample.mse.mean()))
    table = pd.DataFrame(rows)
    table.to_csv(folder/'seeds.csv',index=False)
    print(table[table.model.str.startswith('Factor')].to_string(index=False))


if __name__ == '__main__':
    assert '--matched' in sys.argv
    if '--verify' in sys.argv:
        verify()
        sys.exit()
    methods = {name:partial(load_baseline,name) for name in ('FF5','Long','Cross')}
    for name in ('FixedShrink','FactorScale'):
        methods[name] = partial(scalar_control,name)
    for family in ['Pair','PairAE','VAE','AE','FactorVAE','FactorAE','Spectrum']:
        objectives = ['direct','hybrid']
        if family in ['Pair','PairAE','VAE','AE']:
            objectives.append('reconstruction')
        for objective in objectives:
            name = family+'_'+objective
            methods[name] = partial(load_annual,name)
    with threadpool_limits(1):
        summarize(methods,folder)
        verify()
