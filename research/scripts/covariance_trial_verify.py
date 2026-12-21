"""Independent dense residual trial checks and hedge diagnostics."""
import json
from covariance_multiscale import np,pd,holding,signals,cache,vol,period,standard,interval,score,threadpool_limits
from covariance_models import outcome
root=cache/'trials'
def folder(name):
    d=root/(root/f'{name}.txt').read_text().strip()
    assert d.is_dir() and not (d/'INVALID.md').exists()
    return d

def forecasts(d,mode):
    trial,epoch=json.loads((d/f'{mode}_selected.json').read_text())
    seeds=[42] if mode in ['linear','constant'] else [42,1,2,7,19]
    for seed in seeds:
        mats=[]
        for yr in range(2013,2019):
            with np.load(d/f'{mode}_{trial}_{yr}_{seed}_{epoch}.npz') as f:
                np.testing.assert_array_equal(f['signals'],signals[holding.year==yr].values)
                mats.append(f['main'])
        yield seed,np.concatenate(mats).astype(float)

def verify():
    d=folder('residual')
    base=np.load(d/'base.npz')['c'][period]
    gains=pd.read_csv(d/'weekly.csv',parse_dates=['date']).pivot(index='date',columns='model',values='q')
    assert pd.DatetimeIndex(gains.index).equals(holding[period])
    s=vol[period]
    y=outcome[period]
    def metrics(mat):
        np.testing.assert_allclose(mat.diagonal(axis1=1,axis2=2),base.diagonal(axis1=1,axis2=2),atol=1e-6)
        q,m=score(mat,standard[period])
        inv=np.linalg.inv(mat)/s[:,:,None]/s[:,None,:]
        err=(inv@y[:,:,None])[:,:,0]/inv.diagonal(axis1=1,axis2=2)
        return q+2*np.log(s).mean(1),m,(err**2).mean(1)
    q0,m0,r0=metrics(base)
    np.testing.assert_allclose(q0,gains.Sector,atol=1e-9)
    records=[]
    for mode in ('ae','vae','linear'):
        a=list(forecasts(d,mode))
        avg=np.mean([x for seed,x in a],axis=0)
        np.testing.assert_allclose(avg,np.load(d/f'{mode}.npy'),atol=1e-7)
        for seed,mat in a+[('ensemble',avg)]:
            q,m,r=metrics(mat)
            if seed=='ensemble':np.testing.assert_allclose(q,gains[mode],atol=1e-8)
            row=dict(model=mode,seed=seed,hedge_rms_bp=1e4*np.sqrt(r.mean()),baseline_rms_bp=1e4*np.sqrt(r0.mean()))
            for label,x in [('q',q0-q),('pair',m0-m),('hedge_gain_pct',100*(r0-r)/r0.mean())]:
                row[label]=x.mean()
                row[label+'_lo'],row[label+'_hi']=interval(x)
            records.append(row)
    tab=pd.DataFrame(records)
    tab.to_csv(d/'seed_checks.csv',index=False)
    print(tab[tab.seed=='ensemble'].round(6).to_string(index=False))
    print(tab.groupby('model').q.agg(['min','max']))
if __name__=='__main__':
    with threadpool_limits(1):verify()
