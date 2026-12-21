"""Stage 5. Frozen specifications, four-week blocks aligned backwards from November 2016."""
from pathlib import Path
import time
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from integrated_data import panel,digest,save_np,SEEDS
import integrated_run as run
from audit_summary import OUT

def positions(p):
    idx=np.arange(p.positions[0]-512,p.positions[0])
    assert p.returns.index[idx[0]+1]==pd.Timestamp('2007-01-12')
    assert p.returns.index[idx[-1]+1]==pd.Timestamp('2016-10-28')
    return idx

def folder(p):
    import integrated_alpha as alpha
    return Path('outputs/adequacy/history')/digest(alpha.destination(p).name,positions(p),Path(__file__))

def train(shard,count):
    """One atomic cache per model fit. Disjoint block sharding is resumable."""
    import integrated_alpha as alpha
    p=panel()
    dest=folder(p)
    idx=positions(p)
    start=time.monotonic()
    for k in range(shard*4,len(idx),4*count):
        tasks=[('UpdatedML',42,np.array([t])) for t in idx[k:k+4]]
        tasks.extend(('Hybrid',seed,idx[k:k+4]) for seed in SEEDS)
        for model,seed,ids in tasks:
            path=dest/f'{model}_{seed}_{ids[0]}.npz'
            if path.exists():continue
            scores,info=alpha.fit_block(p,model,seed,ids)
            assert pd.Timestamp(info['train_end'])+pd.Timedelta(weeks=1)<p.returns.index[ids[0]]
            if model=='Hybrid':
                assert pd.Timestamp(info['val_end'])+pd.Timedelta(weeks=1)<p.returns.index[ids[0]]
            save_np(path,ids=ids,scores=scores,epoch=info.get('best_epoch',0))
        print('shard',shard,'block',k//4,'of 128',round(time.monotonic()-start,2),flush=True)

def pack():
    p=panel()
    dest=folder(p)
    idx=positions(p)
    m,_=run.load_risk()
    raw=run.load_alpha(m)
    np.testing.assert_equal(m['key'],p.key)
    np.testing.assert_array_equal(m['tickers'],p.returns.columns.values)
    allidx=np.r_[idx,p.positions]
    def get(model,seed,step):
        data=[]
        for i in range(0,len(idx),step):
            with np.load(dest/f'{model}_{seed}_{idx[i]}.npz') as z:
                np.testing.assert_equal(z['ids'],idx[i:i+step])
                data.append(z['scores'])
        return np.concatenate(data)
    new={'UpdatedML':get('UpdatedML',42,1)[None],
         'Hybrid':np.stack([get('Hybrid',s,4) for s in SEEDS])}
    scores={k:np.concatenate([a,raw[k]],axis=1) for k,a in new.items()}
    mask=np.isfinite(scores['UpdatedML'][0])
    assert (np.isfinite(scores['Hybrid'])==mask[None]).all() and mask.sum(1).min()>=50
    # Include 53 older observations. At holding date i the history ends two rows earlier.
    r=p.returns.values[allidx[0]-52:allidx[-1]+2]
    assert len(r)==len(allidx)+53 and np.isfinite(r).all()
    common=(p.factors.Market-p.factors.RF).rolling(156).mean().shift().values[allidx]
    np.testing.assert_allclose(common[-104:],m['common'])
    save_np(OUT/'history.npz',dates=p.returns.index[allidx+1].values,common=common,
            history=r,rf=p.factors.RF.values[allidx+1],labels=p.y[allidx]/100,
            groups=m['groups'],key=p.key,seeds=np.asarray(SEEDS),**scores)

if __name__=='__main__':
    with threadpool_limits(1):
        if sys.argv[1]=='pack':pack()
        else:train(int(sys.argv[1]),int(sys.argv[2]))

