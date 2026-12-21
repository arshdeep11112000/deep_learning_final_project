"""Forecast engines on one data clock. Every completed refit is independently reusable."""
import sys,time,json
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import sklearn,xgboost
from threadpoolctl import threadpool_limits
import transformer_alpha as tf
import gnn_alpha as graph
from integrated_data import panel,SEEDS,save_np,digest
from models import MLAlphaPredictor

torch.set_num_threads(1)
ARCH={'MLP':'mlp','Cross':'cross_sectional','Temporal':'temporal','Hybrid':'hybrid'}
GRAPHS=dict(zip(['GAT','SectorGAT','CorrGAT','SelfGAT','RandomGAT','GCN'],graph.GRAPH_ARCHITECTURES.values()))
MODELS=['UpdatedML','MatchedML',*ARCH,*GRAPHS]
CFG=tf.ExperimentConfig
START=time.monotonic()
def log(*args):print(round(time.monotonic()-START,1),*args,flush=True)

def zscore(a):
    return (a-np.nanmean(a,axis=-1,keepdims=True))/np.nanstd(a,axis=-1,keepdims=True)

def destination(p):
    # Changes to training code, data, package versions or configuration invalidate cached fits.
    key=digest(p.key,CFG(),torch.__version__,sklearn.__version__,xgboost.__version__,
               *map(Path,['integrated_alpha.py','models.py','transformer_alpha.py','gnn_alpha.py']))
    return Path('outputs/integration/alpha')/key

def fit_block(p,name,seed,ids):
    cfg=CFG(seed=seed)
    t=int(ids[0])
    train,val=tf.split_dates(t,cfg)
    decision=p.returns.index[t]
    ok=tf.history_eligibility(p.eligible,cfg.history_weeks)
    x,y=p.x,p.y
    mask=ok & np.isfinite(y)
    train=train[mask[train].sum(1)>=2]
    val=val[mask[val].sum(1)>=2]
    assert train[-1]+1<val[0] and val[-1]+1<t
    logrow={'name':name,'seed':seed,'decision':str(decision.date()),'train_end':str(p.returns.index[train[-1]].date()),
            'val_end':str(p.returns.index[val[-1]].date()),'n_train':len(train)}
    if name=='UpdatedML':
        # Preserve the team's 104-week standardized label, chronological Elastic Net
        # validation and weekly retraining. Skip the label that realizes at execution.
        train=np.arange(t-105,t-1)
        valid=mask[train]
        X=x[train][valid].astype(float)
        Y=zscore(np.where(valid,y[train].astype(float),np.nan))[valid]
        groups=np.broadcast_to(train[:,None],valid.shape)[valid]
        ensemble=MLAlphaPredictor()
        models=list(ensemble.models.values())
        for key,m in ensemble.models.items():ensemble.fit_model(key,m,X,Y,groups)
        logrow.update(train_end=str(p.returns.index[train[-1]].date()),val_end='internal',n_train=len(train))
    elif name=='MatchedML':
        models=tf.fit_baseline(x,y,ok,train,cfg)
    elif name in ARCH:
        model,stats=tf.fit_network(x,y,p.eligible,train,val,cfg,architecture=ARCH[name])
        logrow.update(stats)
    else:
        kind,edges=GRAPHS[name]
        # No validation or prediction-period outcomes enter the adjacency.
        residual=np.where(mask[train],y[train],np.nan)
        adj=graph.build_adjacency(edges,p.returns.columns,p.sectors,residual,k=5,min_obs=52,
                                  rng=np.random.default_rng([seed,t]))
        assert np.array_equal(adj,adj.T)
        model,stats=graph.fit_snapshot_model(
            lambda:graph.make_graph_model(kind,x.shape[-1],cfg,adj),x,y,p.eligible,train,val,cfg)
        logrow.update(stats,edges=int(adj.sum()//2))
    if name.endswith('ML'):
        test=x[ids].reshape(-1,x.shape[-1])
        forecasts=np.stack([m.predict(test).reshape(len(ids),-1) for m in models])
        scores=forecasts.mean(0)
    else:
        with torch.no_grad():
            scores=tf.predict_batch(model,torch.from_numpy(x),torch.from_numpy(ok),ids).numpy().astype(float)
    scores=np.where(ok[ids],scores,np.nan)
    assert np.isfinite(scores[ok[ids]]).all()
    return scores,logrow

def produce(p,name,seed):
    folder=destination(p)/name/str(seed)
    step=1 if name=='UpdatedML' else CFG().refit_every
    done=0
    for k in range(0,len(p.positions),step):
        ids=p.positions[k:k+step]
        dest=folder/f'{k:03}.npz'
        if not dest.exists():
            start=time.monotonic()
            scores,stats=fit_block(p,name,seed,ids)
            stats['seconds']=time.monotonic()-start
            save_np(dest,scores=scores,ids=ids,stats=json.dumps(stats))
            done+=1
            if k%(step*5)==0:log(name,seed,k,round(stats['seconds'],1),'seconds per fit')
    log(name,seed,'complete',done,'new fits')

def collect(p,name,seed):
    folder=destination(p)/name/str(seed)
    scores=[];logs=[];positions=[]
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as z:
            scores.append(z['scores'])
            logs.append(json.loads(z['stats'].item()))
            positions.extend(z['ids'])
    np.testing.assert_array_equal(positions,p.positions)
    return np.concatenate(scores),logs

if __name__=='__main__':
    with threadpool_limits(1):
        p=panel()
        log('development',p.dates[[0,-1]],destination(p))
        for seed in SEEDS:
            for name in sys.argv[1:] or MODELS:
                if name=='UpdatedML' and seed!=42:continue
                assert name in MODELS
                produce(p,name,seed)

