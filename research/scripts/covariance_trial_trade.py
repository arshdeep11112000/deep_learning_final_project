"""Fixed development portfolio comparison using previously cached residual alpha."""
from covariance_strategy import (np,pd,sys,inputs,sharpe,dates,cuts,returns,sd,out,cache,log,threadpool_limits)
from covariance_horizons import names
from covariance_trial_verify import folder,forecasts
import json
res=folder('residual')
dest=res/'trading_total_v1'
dest.mkdir(exist_ok=True)
primary=json.loads((res/'primary.json').read_text())
assert (res/'seed_checks.csv').exists()
idx=pd.Index(np.unique(names)).get_indexer(names.ravel()).reshape(names.shape)
def trade(key,corr,data,rates,seed='avg'):
    path=dest/f'book_{key}_{seed}.csv'
    if path.exists():return
    cov=corr*sd[:,:,None]*sd[:,None,:]
    rows=[]
    for spec in (['calibrated','zero'] if seed=='avg' else ['calibrated']):
        old=np.zeros(idx.max()+1)
        for i,(k,tick,groups,x,m) in enumerate(data):
            matrix=cov[i][np.ix_(k,k)]
            w=sharpe(matrix,groups,m+rates[spec].iat[i]*x)
            dense=np.zeros_like(old)
            dense[idx[i,k]]=w
            realized=returns[i,k]
            gross=w@realized
            turn=np.abs(dense-old).sum()
            old.fill(0)
            old[idx[i,k]]=w*(1+realized)/(1+gross)
            rows.append(dict(date=dates[i],spec=spec,model=key,seed=seed,gross=gross,
                         net=gross-.001*turn,turn=turn,variance=w@matrix@w))
    frame=pd.DataFrame(rows)
    assert np.isfinite(frame.net).all()
    frame.to_csv(path,index=False)
    log(key,seed,round(frame[frame.spec=='calibrated'].net.mean()*52,6))

def old_mats(mode):
    label='FactorVAE_direct' if mode=='vae' else 'FactorAE_direct'
    for seed in (42,1,2):
        blocks=[]
        for year in range(2013,2019):
            with np.load(cache/'objectives'/f'{label}_{year}_{seed}.npz') as f:
                np.testing.assert_array_equal(f['signals'],cuts[dates.year==year])
                blocks.append(f['correlation'])
        yield seed,np.concatenate(blocks).astype(float)
def run(stage):
    data,rates,rf=inputs()
    assert dates.max()==pd.Timestamp('2018-10-26') and len(dates)==304
    if stage=='baseline':
        from covariance_caps import candidates
        for key,cov in candidates():
            if key in ('Sector','Multi','LW52raw','ZeroCorr','Constant'):
                trade(key,cov/(sd[:,:,None]*sd[:,None,:]),data,rates)
        return
    assert stage in ('old','factor','residual')
    for mode in (['vae','ae','linear'] if stage=='residual' else ['vae','ae']):
        key=stage+'_'+mode
        mats=list(old_mats(mode) if stage=='old' else forecasts(folder(stage),mode))
        avg=np.mean([c for _,c in mats],axis=0)
        if stage!='old':np.testing.assert_allclose(avg,np.load(folder(stage)/f'{mode}.npy'),atol=1e-7)
        trade(key,avg,data,rates)
        if len(mats)>1:
            for seed,c in mats:
                trade(key,c,data,rates,seed)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[2])
