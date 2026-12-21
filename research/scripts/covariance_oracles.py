"""Development-only hindsight proxies. Never pass these matrices to training."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from covariance_models import cache, holding, signals, vol, panel, standard, correlation, score
from covariance_study import daily_panels, END, log

out = cache/'headroom'
out.mkdir(exist_ok=True)
folder = cache/'objectives'
period = slice(holding.searchsorted('2013'),None)
dates = holding[period]
names = panel['names'][period]
scale = vol[period]
base = np.load(folder/'FactorScale.npz')['correlation']
assert dates[-1] == END and '--matched' in sys.argv


def forecasts():
    yield 'Scale',base
    for key in ('Long','LW104'):
        yield key,np.load(cache/f'{key}.npy')[period].astype(float)
    for key in ['FactorVAE_direct','FactorAE_direct','FactorVAE_hybrid','Spectrum_direct']:
        frames = []
        for year in range(2013,2019):
            f = np.load(folder/f'{key}_{year}_42.npz')
            np.testing.assert_array_equal(f['signals'],signals[holding.year==year])
            frames.append(f['correlation'])
        yield key,np.concatenate(frames).astype(float)


def run():
    total = daily_panels()[0]
    daily = total.pct_change(fill_method=None)
    np.testing.assert_allclose(total.resample('W-FRI').last().pct_change(fill_method=None).loc[dates].values[
        np.arange(len(dates))[:,None],daily.columns.get_indexer(names.ravel()).reshape(names.shape)],
        panel['outcome'][period],atol=1e-10)
    ff = pd.read_csv('data/FamaFrench_5_Factors_daily_returns.csv')
    ff.index = pd.to_datetime(ff.pop('Date').astype(str))
    ff = ff.loc[daily.index]/100
    f = ff[['Mkt-RF','SMB','HML','RMW','CMA']].values
    r = daily.values-ff.RF.values[:,None]
    columns = daily.columns.get_indexer(names.ravel()).reshape(names.shape)
    inputs = np.load(cache/'variants.npz')
    loading = inputs['Long'][period]
    noise = inputs['Long_noise'][period]
    syscov = loading @ loading.transpose(0,2,1)
    hist = np.load(cache/'factor_inputs.npz')['factors'][period]
    centered = hist-hist.mean(1,keepdims=True)
    root = np.linalg.cholesky(centered.transpose(0,2,1) @ centered/103)
    beta = loading @ np.linalg.inv(root)
    np.testing.assert_allclose(correlation(noise+.6*syscov),base)
    eig, vec = np.linalg.eigh(base)
    rows = []
    for h in (5,20,60):
        for mode in ('overlap','skip','past'):
            start = daily.index.searchsorted(dates if mode=='skip' else signals[period],side='right')
            if mode=='past':
                start -= h
            ids = np.flatnonzero(start+h<=len(daily))
            days = start[ids,None]+np.arange(h)
            x = r[days[:,:,None],columns[ids,None,:]]
            valid = np.isfinite(x).all((1,2))
            ids, days, x = ids[valid],days[valid],x[valid]
            systematic = f[days] @ beta[ids].transpose(0,2,1)
            errors = x-systematic
            # Daily second moments in weekly units, shrunk by dimension pseudo-observations.
            fac = .6*(5*syscov[ids]+5*systematic.transpose(0,2,1)@systematic)/(h+5)
            resid = (100*noise[ids]+5*errors.transpose(0,2,1)@errors)/(100+h)
            projected = (daily.values[days[:,:,None],columns[ids,None,:]] /
                         scale[ids,None,:]) @ vec[ids]
            spectrum = (5*eig[ids]+5*(projected**2).sum(1))/(5+h)
            matrices = dict(Scale=base[ids],Factor=correlation(noise[ids]+fac),
                            Residual=correlation(.6*syscov[ids]+resid),
                            Combined=correlation(fac+resid),
                            Eigen=correlation((vec[ids]*spectrum[:,None,:])@vec[ids].transpose(0,2,1)))
            if mode!='past' or h==20:
                np.savez(out/f'oracle_{mode}_{h}.npz',ids=ids,
                         **{k:v.astype('float32') for k,v in matrices.items() if k!='Scale'})
            for key,matrix in matrices.items():
                loss,mse = score(matrix,standard[period][ids])
                rows.append(pd.DataFrame(dict(date=dates[ids],mode=mode,h=h,model=key,
                         qlike=loss+2*np.log(scale[ids]).mean(1),mse=mse,
                         last_day=daily.index[days[:,-1]],first_day=daily.index[days[:,0]])))
            log(h,mode,len(ids))
    results = pd.concat(rows)
    results.to_csv(out/'oracles.csv',index=False)
    for metric in ('qlike','mse'):
        table = results.pivot(index=['h','mode','date'],columns='model',values=metric)
        gains = table.rsub(table.Scale,axis=0)
        print(metric,gains.groupby(level=[0,1]).mean().round(5).to_string())


if __name__=='__main__':
    with threadpool_limits(1):
        run()
