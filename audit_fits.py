"""Training instruments for the supplementary alpha study. No changes to original fits."""
from pathlib import Path
from copy import deepcopy
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import integrated_alpha as alpha
import integrated_eval as ev
from integrated_alpha import tf,graph
from integrated_data import panel,save_np,digest,SEEDS

OUT=Path('reports/adequacy')
OUT.mkdir(exist_ok=True,parents=True)
CACHE=Path('outputs/adequacy')
NAMES=['MLP','Cross','Temporal','Hybrid','GAT','GCN']
def network(p,name,cfg,tr,ok):
    d=p.x.shape[2]
    if name in ['Temporal','Hybrid']:
        return tf.TemporalStockModel(d,cfg,hybrid=name=='Hybrid')
    if name in ['MLP','Cross']:
        return tf.StockSetModel(d,cfg,attention=name=='Cross')
    # Follow-up: same GCN with only the diagonal. GCN adds self-loops internally.
    kind,edges=('gcn',()) if name=='SelfGCN' else alpha.GRAPHS[name]
    adj=graph.build_adjacency(edges,p.returns.columns,p.sectors,
                              np.where(ok[tr],p.y[tr],np.nan),k=5,min_obs=52)
    return graph.make_graph_model(kind,d,cfg,adj)

def objective(pred,y,mask,mode):
    count=mask.sum(1).clamp_min(1)
    def center(x):
        v=x.masked_fill(~mask,0)
        return (v-(v.sum(1)/count)[:,None]).masked_fill(~mask,0)
    if mode=='ic':
        return 1-nn.functional.cosine_similarity(center(pred),center(y),dim=1,eps=1e-6).mean()
    if mode=='z':
        u=center(y)
        y=u/((u.square().sum(1)/count).sqrt().clamp_min(1e-6))[:,None]
    else:
        assert mode=='raw'
    return ((pred-y).square().masked_fill(~mask,0).sum(1)/count).mean()

def fit(p,name,cfg,tr,val,te,mode='raw',target=None,trace=False,memo=False):
    torch.manual_seed(cfg.seed)
    rng=np.random.default_rng(cfg.seed)
    ok=tf.history_eligibility(p.eligible,12)
    y=p.y if target is None else target
    x=torch.from_numpy(p.x)
    mask=torch.from_numpy(ok & np.isfinite(y))
    valid=torch.from_numpy(ok)
    labels=torch.from_numpy(np.nan_to_num(y).astype('f'))
    assert tr[-1]+1<val[0] and val[-1]+1<te[0]
    model=network(p,name,cfg,tr,ok)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    def loss(i):
        return objective(tf.predict_batch(model,x,valid,i),labels[i],mask[i],mode)
    @torch.no_grad()
    def measure(ids):
        return sum(float(loss(ids[j:j+8]))*len(ids[j:j+8]) for j in range(0,len(ids),8))/len(ids)
    best=float('inf')
    rows=[]
    for epoch in range(cfg.epochs):
        model.train()
        ids=rng.permutation(tr)
        for j in range(0,len(ids),8):
            opt.zero_grad()
            v=loss(ids[j:j+8])
            assert torch.isfinite(v)
            v.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        if memo:
            if epoch%10==0 or epoch+1==cfg.epochs:
                rows.append((epoch+1,measure(tr),np.nan))
            continue
        score=measure(val)
        if trace:rows.append((epoch+1,measure(tr),score))
        if score<best-1e-6:
            best,at,state=score,epoch,deepcopy(model.state_dict())
        if epoch-at>=cfg.patience:break
    if memo:return rows
    model.load_state_dict(state)
    with torch.no_grad():
        pred=tf.predict_batch(model,x,valid,te).numpy().astype(float)
    return np.where(ok[te],pred,np.nan),at+1,best,rows

