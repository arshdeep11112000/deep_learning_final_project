"""Compare 20-day proxy windows on common weeks. Positive changes favor the proxy."""
from covariance_oracles import out, base, dates, period, standard, np, pd, threadpool_limits


def check():
    results = pd.read_csv(out/'oracles.csv',parse_dates=['date','first_day','last_day'])
    assert results.last_day.max() <= dates[-1]
    skip = results['mode']=='skip'
    assert (results.loc[skip,'first_day']>results.loc[skip,'date']).all()
    common = results[results.h==20].pivot(index='date',columns=['mode','model'],values='qlike').dropna()
    idx = dates.get_indexer(common.index)
    n = len(idx)
    assert n==300 and (idx>=0).all()
    x = standard[period][idx]
    blocks = (np.random.default_rng(441).integers(n,size=(4000,25,1))+np.arange(12))%n

    def losses(matrix):
        distance = (x*np.linalg.solve(matrix,x[:,:,None])[:,:,0]).sum(1)
        qlike = (np.linalg.slogdet(matrix)[1]+distance)/100
        i,j = np.triu_indices(100,1)
        mse = ((matrix[:,i,j]-x[:,i]*x[:,j])**2).mean(1)
        return np.stack([qlike,mse])

    reference = losses(base[idx])
    rows = []
    for mode in ['past','skip','overlap']:
        data = np.load(out/f'oracle_{mode}_20.npz')
        np.testing.assert_array_equal(data['ids'][:n],idx)
        for key in ['Factor','Residual','Eigen','Combined']:
            delta = data[key][:n]-base[idx]
            for weight in [.05,.1,.25,.5,1]:
                gain = reference-losses(base[idx]+weight*delta)
                if weight==1:
                    np.testing.assert_allclose(gain[0],common[mode].Scale-common[mode][key],atol=1e-5)
                for metric,diff in zip(['qlike','mse'],gain):
                    low,high = np.quantile(diff[blocks].mean((1,2)),[.025,.975])
                    rows.append(dict(mode=mode,model=key,weight=weight,metric=metric,
                                     gain=diff.mean(),low=low,high=high,every_sixth=diff[::6].mean()))
    table = pd.DataFrame(rows)
    table.to_csv(out/'weight_check.csv',index=False)
    print(table.query("metric=='qlike'").pivot(index=['mode','model'],columns='weight',values='gain').round(5))
    print(table.query("model=='Residual' and weight==0.5").round(6))


if __name__=='__main__':
    with threadpool_limits(1):
        check()
