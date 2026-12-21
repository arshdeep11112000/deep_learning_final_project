"""Annual forward tests of predictable errors in the multiscale forecast."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from covariance_multiscale import (np,pd,standard,holding,signals,cache,panel,out,
                                   threadpool_limits,interval,period)


def test():
    multi = np.load(out/'multi.npz')['matrix']
    fast = np.load(out/'historical_60.npy').astype(float)
    hist = panel['history']
    market = hist.mean(2)
    recent = market[:,-13:].std(1)
    features = pd.DataFrame(index=signals)
    features['vol13'] = recent
    features['vol_ratio'] = recent/market.std(1)
    features['dispersion'] = hist[:,-4:].std(2).mean(1)
    features['drawdown'] = (1+market[:,-13:]).cumprod(1)[:,-1]/np.maximum(1,(1+market[:,-13:]).cumprod(1).max(1))-1
    i,j = np.triu_indices(100,1)
    features['correlation'] = multi[:,i,j].mean(1)
    features['spread'] = multi[:,i,j].std(1)
    features['fast_gap'] = (fast[:,i,j]-multi[:,i,j]).mean(1)
    factors = np.load(cache/'factor_inputs.npz')['factors']
    for k in range(5):
        features[f'factor{k}'] = factors[:,-13:,k].std(1)/factors[:,:,k].std(1)
    eig,vec = np.linalg.eigh(multi)
    features['top5'] = eig[:,-5:].sum(1)/100
    projected = (vec.transpose(0,2,1)@standard[:,:,None])[:,:,0]
    risk = projected**2/eig
    targets = pd.DataFrame({'all':risk.mean(1)-1,'small25':risk[:,:25].mean(1)-1,
                            'largest':risk[:,-1]-1,
                            'pairs':(standard[:,i]*standard[:,j]-multi[:,i,j]).mean(1)},index=signals)
    # Negative QLIKE derivative toward the fast estimate. Positive favors more recent data.
    p = np.linalg.inv(multi)
    z = (p@standard[:,:,None])[:,:,0]
    targets['faster'] = ((z[:,:,None]*z[:,None,:]-p)*(fast-multi)).sum((1,2))/100
    # Hold features fixed for two checks that isolate common scale.
    common = (standard**2).mean(1)
    for lag in (1,13):
        features = features.join(targets.shift(1).rolling(lag).mean().add_suffix(f'_{lag}'))
    targets['marginal'] = common-1
    targets['relative'] = risk.mean(1)/common-1
    assert np.isfinite(features.iloc[13:]).all().all()
    rows = []
    for year in range(2013,2019):
        train = (holding.year>=2002)&(holding.year<year)
        valid = holding.year==year
        assert holding[train].max()<=signals[valid].min()
        for col in targets:
            y = targets.loc[train,col]
            actual = targets.loc[valid,col].values
            for name,model in [('ridge',make_pipeline(StandardScaler(),Ridge(alpha=100))),
                               ('tree',DecisionTreeRegressor(max_depth=2,min_samples_leaf=52,random_state=42))]:
                pred = model.fit(features.loc[train],y).predict(features.loc[valid])
                rows.append(pd.DataFrame(dict(date=holding[valid],target=col,model=name,
                             actual=actual,pred=pred,constant=y.mean())))
    frame = pd.concat(rows)
    frame.to_csv(out/'error_predictions.csv',index=False)
    for model in ['ridge','tree']:
        forecast = frame[(frame.model==model)&(frame.target=='all')]
        level = (1+forecast.actual).values
        for key in ['constant','pred']:
            multiplier = (1+forecast[key].values).clip(.5,2)
            change = level-np.log(multiplier)-level/multiplier
            print(model,key,change.mean(),interval(change))
            if key=='constant':
                fixed = change
            else:
                print('over constant', (change-fixed).mean(),interval(change-fixed))
    features.to_csv(out/'features.csv')
    rows = []
    for (target,model),a in frame.groupby(['target','model']):
        naive = (a.actual-a.constant)**2
        gain = naive-(a.actual-a.pred)**2
        low,high = interval(gain/naive.mean())
        rows.append(dict(target=target,model=model,bias=a.actual.mean(),r2=gain.mean()/naive.mean(),
                         low=low,high=high,correlation=a.actual.corr(a.pred)))
    summary = pd.DataFrame(rows)
    print(summary.round(5).to_string(index=False))
    summary.to_csv(out/'predictability.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):
        test()
