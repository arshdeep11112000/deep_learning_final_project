"""Nonlinear non-neural benchmark on the same residual directions."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from covariance_models import holding,signals,cache,log
assert '--matched' in sys.argv and holding.max()==pd.Timestamp('2018-10-26')
root=cache/'trials'/'rotation_v1'
yr=holding.year
data=np.load(root/'data.npz')
x,y=data['x'],data['y']
np.testing.assert_array_equal(data['dates'],holding.values)

def run(early):
    years=range(2006,2013) if early else range(2013,2019)
    ix=np.isin(yr,years)
    path=root/'tree_lock.json'
    spec=None if early else json.loads(path.read_text())
    configs=[(4,20),(4,80),(12,20),(12,80)] if early else [(spec['leaves'],spec['steps'])]
    rows=[]
    for leaves,steps in configs:
        out=[]
        for year in years:
            train=(yr>=2004)&(yr<year)
            assert holding[train].max()<=signals[yr==year].min()
            # Gamma deviance is proportional to QLIKE up to target-only constants.
            model=HistGradientBoostingRegressor(loss='gamma',max_iter=steps,max_leaf_nodes=leaves,
                  min_samples_leaf=250,learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=42)
            model.fit(x[train].reshape(-1,x.shape[-1]),np.maximum(1e-12,y[train].ravel()**2))
            pred=model.predict(x[yr==year].reshape(-1,x.shape[-1]))
            out.append(np.exp(np.clip(np.log(pred),-1.25,1.25)).reshape(-1,99))
        raw=np.concatenate(out)
        for strength in ([.125,.25,.5,1.] if early else [spec['strength']]):
            s=1+strength*(raw-1)
            d=(np.log(s)+y[ix]**2*(1/s-1)).sum(1)/100
            rows.append(dict(model='tree',steps=steps,leaves=leaves,strength=strength,loss_delta=d.mean()))
        log(rows[-1])
    if early:
        spec=min(rows,key=lambda r:r['loss_delta'])
        path.write_text(json.dumps(spec,indent=2))
        pd.DataFrame(rows).to_csv(root/'tree_early.csv',index=False)
        print(spec)
    else:np.save(root/'tree.npy',s)
if __name__=='__main__':
    assert sys.argv[2] in ('early','late')
    with threadpool_limits(1):run(sys.argv[2]=='early')
