"""Follow up two promising Stage 3 observations on unsampled blocks and other starts.

The six selected origins and their results remain visible. This is development
sensitivity evidence and never a second independent holdout.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from audit_summary import OUT,ev,run,paired
import audit_grid as grid

def train(p,name,case):
    for seed in grid.SEEDS:
        cfg=grid.tf.ExperimentConfig(seed=seed,**grid.VARIANTS[case])
        for k in range(0,104,4):
            path=grid.folder(p)/name/case/str(seed)/f'{k}.npz'
            if path.exists():continue
            ids=p.positions[k:k+4]
            tr,va=grid.tf.split_dates(ids[0],cfg)
            pred,at,best,_=grid.fit(p,name,cfg,tr,va,ids)
            grid.save_np(path,te=ids,pred=pred,epoch=at,val=best)
            print(name,case,seed,k,flush=True)

def report(p):
    m,_=run.load_risk()
    raw=run.load_alpha(m)
    idx=np.arange(104)//4*4
    selected=np.isin(idx,grid.blocks('weak'))
    rows=[];archive={}
    for name,case in [('Hybrid','weak'),('Cross','lr_high')]:
        seeds=[]
        for seed in grid.SEEDS:
            values=[]
            for k in range(0,104,4):
                path=grid.folder(p)/name/case/str(seed)/f'{k}.npz'
                with np.load(path) as z:
                    np.testing.assert_equal(z['te'],p.positions[k:k+4])
                    values.append(z['pred'])
            seeds.append(np.concatenate(values))
        forecasts=np.stack(seeds)
        np.testing.assert_equal(np.isfinite(forecasts),np.isfinite(raw[name]))
        archive[name]=forecasts
        for j,seed in enumerate([*grid.SEEDS,'ensemble']):
            ix=[j] if j<3 else [0,1,2]
            s=ev.signals({'raw':raw[name][ix],'candidate':forecasts[ix]})
            delta=ev.rank_ic(s['candidate'],m['labels'])-ev.rank_ic(s['raw'],m['labels'])
            rows.append(dict(name=name,case=case,seed=seed,screen=delta[selected].mean(),
                             remaining=delta[~selected].mean(),**paired(delta,0)))
    grid.save_np(OUT/'followup.npz',dates=m['dates'],key=p.key,**archive)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'followup.csv',index=False)
    print(table.round(5).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):
        p=grid.panel()
        train(p,'Cross','lr_high')
        train(p,'Hybrid','weak')
        report(p)

