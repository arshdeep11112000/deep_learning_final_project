"""Choose historical blend on 2002-2012 only. Keep oracles out of tuning."""
from covariance_oracles import (np, pd, out, base, cache, period, panel, holding, dates, signals,
                               vol, daily_panels, standard, score, correlation, threadpool_limits, log)


def interval(diff, length=12):
    rng = np.random.default_rng(441)
    n = len(diff)
    starts = rng.integers(n,size=(4000,(n+length-1)//length))
    blocks = ((starts[...,None]+np.arange(length))%n).reshape(4000,-1)[:,:n]
    return np.quantile(np.asarray(diff)[blocks].mean(1),[.025,.975])


def historical():
    daily = daily_panels()[0].pct_change(fill_method=None)
    ff = pd.read_csv('data/FamaFrench_5_Factors_daily_returns.csv')
    ff.index = pd.to_datetime(ff.pop('Date').astype(str))
    ff = ff.loc[daily.index]/100
    f = ff[['Mkt-RF','SMB','HML','RMW','CMA']].values
    r = daily.values-ff.RF.values[:,None]
    tickers = panel['names']
    columns = daily.columns.get_indexer(tickers.ravel()).reshape(tickers.shape)
    assert columns.min()>=0
    inputs = np.load(cache/'variants.npz')
    loadings, noise = inputs['Long'],inputs['Long_noise']
    systematic = loadings @ loadings.transpose(0,2,1)
    slow = correlation(noise+.6*systematic)
    np.testing.assert_allclose(slow[period],base)
    hist = np.load(cache/'factor_inputs.npz')['factors']
    centered = hist-hist.mean(1,keepdims=True)
    beta = loadings @ np.linalg.inv(np.linalg.cholesky(centered.transpose(0,2,1) @ centered/103))
    end = daily.index.searchsorted(signals,side='right')
    for h in (5,20,60):
        days = end[:,None]+np.arange(-h,0)
        assert (daily.index[days[:,-1]]<=signals).all()
        x = r[days[:,:,None],columns[:,None,:]]
        valid = np.isfinite(x).all((1,2))
        predicted = f[days] @ beta.transpose(0,2,1)
        errors = x-predicted
        fac = .6*(5*systematic+5*predicted.transpose(0,2,1)@predicted)/(h+5)
        resid = (100*noise+5*errors.transpose(0,2,1)@errors)/(100+h)
        fast = correlation(fac+resid)
        fast[~valid] = slow[~valid]
        log('days',h,'fallback weeks',sum(~valid))
        yield h, slow, fast


def run():
    rows = []
    train = (holding.year>=2002)&(holding.year<2013)
    for h, slow, fast in historical():
        for weight in [0,.05,.1,.25,.5,1.]:
            candidate = slow[train]+weight*(fast[train]-slow[train])
            q,m = score(candidate,standard[train])
            rows.append(dict(days=h,weight=weight,loss=q.mean(),mse=m.mean()))
        np.save(out/f'historical_{h}.npy',fast.astype('float32'))
    grid = pd.DataFrame(rows)
    grid.to_csv(out/'selection.csv',index=False)
    print(grid.pivot(index='days',columns='weight',values='loss'))
    chosen = grid.loc[grid.loss.idxmin()]
    h,w = int(chosen.days),chosen.weight
    fast = np.load(out/f'historical_{h}.npy')
    blended = slow+w*(fast-slow)
    np.savez(out/'multi.npz',matrix=blended,days=h,weight=w,signals=signals.values)
    log('selected',h,w)
    for key,c in [('Scale',slow),('Multi',blended)]:
        q,m = score(c[period],standard[period])
        q += 2*np.log(vol[period]).mean(1)
        print(key,q.mean(),m.mean())
        if key=='Scale':
            refq,refm = q,m
        else:
            for diff in (refq-q,refm-m):
                print('gain',diff.mean(),interval(diff))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
