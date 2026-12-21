"""Risk models refit on the common 100-stock panel. No dependence on alpha scores."""
from pathlib import Path
import json
import time
import torch
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits
from integrated_data import panel, SEEDS, digest, save_np, FACTORS
from matrix_layers import MatrixVAE,Denoise,encode_input,correlation,spectral,encode,sample

torch.set_num_threads(1)
START=time.monotonic()
def log(*args):print(round(time.monotonic()-START,1),*args,flush=True)
def folder(p):
    key=digest(p.key,p.daily.values,p.daily_factors.values,SEEDS,Path('integrated_risk.py'),Path('matrix_layers.py'))
    return Path('outputs/integration/risk')/key

def lw_corr(x):
    return correlation(ledoit_wolf(x/x.std(0))[0])

def factor_teacher(p,positions):
    """Long rolling FF5 exposures plus a shorter daily component.

    For each weekly observation, estimate exposures from *prior* weeks. The
    residual block is full Ledoit–Wolf, so stocks can share non-factor risk.
    """
    f=p.factors[FACTORS].values
    excess=p.returns.sub(p.factors.RF,axis=0).values
    b=np.full((len(f),5,100),np.nan)
    for t in range(104,len(f)):
        z=excess[t-104:t]
        ok=np.isfinite(z).all(0)
        b[t][:,ok]=np.linalg.lstsq(np.c_[np.ones(104),f[t-104:t]],z[:,ok],rcond=None)[0][1:]
    err=excess-np.einsum('tf,tfn->tn',f,b)
    daily=p.daily.sub(p.daily_factors.RF,axis=0).values
    daily_f=p.daily_factors[FACTORS].values
    groups=pd.get_dummies(p.returns.columns.map(p.sectors),dtype=float).values
    same=groups@groups.T
    pool=same/same.sum(1,keepdims=True)
    market=p.factors.Market.values
    dates=p.returns.index
    out=[];kept=[];patterns=[];responses=[];fallback=0
    for t in positions:
        # All 104 weekly observations end strictly before execution at t.
        w=slice(t-104,t)
        hist=p.returns.values[w]
        e=err[w]
        if not (np.isfinite(e).all() and np.isfinite(b[t]).all()):continue
        beta=b[t].T
        noise=lw_corr(e)*np.outer(e[-52:].std(0,ddof=1),e[-52:].std(0,ddof=1))
        systematic=beta@np.cov(f[w].T)@beta.T
        slow=correlation(noise+.6*systematic)
        j=p.daily.index.searchsorted(dates[t-1],side='right')
        recent=daily[j-60:j]
        if np.isfinite(recent).all():
            pred=daily_f[j-60:j]@beta.T
            residual=recent-pred
            fast=correlation((100*noise+5*residual.T@residual)/160+
                             .6*(5*systematic+5*pred.T@pred)/65)
        else:
            fast=slow
            fallback+=1
        multi=.75*slow+.25*fast
        sd=hist[-52:].std(0,ddof=1)
        c=multi*np.outer(sd,sd)
        # Estimate a tracking exposure, then shrink implied betas toward
        # one and the sector mean. Use the previous calendar years only.
        x=hist-hist.mean(0)
        gram=x.T@x
        m=market[w]
        initial=np.full(100,.01)
        u=np.linalg.solve(gram+np.eye(100)*np.trace(gram)/100,
                          np.c_[x.T@(m-m.mean()-x@initial),np.ones(100)])
        weights=initial+u[:,0]-u[:,1]*u[:,0].sum()/u[:,1].sum()
        var=weights@c@weights
        base=c@weights/var
        gap=pool@base-base
        design=np.c_[1-base,gap-weights@gap]
        # At year changes, the most recent response must already be observable.
        if not kept or dates[kept[-1]].year!=dates[t].year:
            ix=[i for i,k in enumerate(kept) if k+1<t]
            coef=np.zeros(2)
            if len(ix)>=52:
                a=np.concatenate([patterns[i] for i in ix])
                y=np.concatenate([responses[i] for i in ix])
                prod=a.T@a
                coef=np.linalg.solve(prod+.01*np.diag(np.diag(prod)),a.T@y)
        updated=base+design@coef
        adjusted=c+var*(np.outer(updated,updated)-np.outer(base,base))
        out.append(adjusted)
        kept.append(t)
        # Store only for later refits. Realized outcome is never used for this forecast.
        realized=p.returns.values[t+1]
        track=weights@realized
        patterns.append(design*track)
        responses.append(realized-base*track)
    log('valid teacher weeks',len(kept),'daily fallback',fallback)
    return np.asarray(kept),np.asarray(out),fallback

def prepare(p):
    dest=folder(p)/'history.npz'
    if not dest.exists():
        positions=np.arange(p.returns.index.searchsorted('2005-01-01'),p.positions[-1]+1)
        pos,sector,fallback=factor_teacher(p,positions)
        assert np.isin(p.positions,pos).all()
        h=p.returns.values[pos[:,None]+np.arange(-104,0)]
        raw=np.array([np.corrcoef(x.T) for x in h])
        lw=np.array([lw_corr(x) for x in h])
        np.linalg.cholesky(sector)
        save_np(dest,pos=pos,sector=sector,raw=raw,lw=lw,fallback=fallback)
    with np.load(dest) as z:return z['pos'],z['sector'],z['raw'],z['lw']

def diffusion_inputs(raw,sector,initial):
    # All filters are functions of the same sample correlation.
    ev,v=np.linalg.eigh(raw)
    i,j=np.triu_indices(100,1)
    pair=raw[:,i,j]
    mean=pair.mean(1)
    rank=spectral(v[:,:,-4:],ev[:,-4:])
    rank[:,np.arange(100),np.arange(100)]=1.
    half=correlation(spectral(v,np.sqrt(ev.clip(1e-8))))
    constant=np.eye(100)+(1-np.eye(100))*mean[:,None,None]
    h=encode(raw,'sample')
    bank=np.stack([h,encode(half,'half'),encode(rank,'rank'),encode(constant,'constant'),np.zeros_like(h)],1)
    ctx=np.stack([mean,pair.std(1),ev[:,-1]/100,ev[:,-2]/10,ev[:,-4]/5,ev[:,:25].mean(1)],1)
    ctx=(ctx-ctx[initial].mean(0))/ctx[initial].std(0).clip(.0001)
    return torch.Tensor(bank),torch.Tensor(ctx.clip(-5,5)),torch.Tensor(encode(correlation(sector),'sector'))

def fit(mode,seed,year,tr,te,inputs,target):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(391+seed+year)
    auto=mode in ('VAE','AE')
    net=MatrixVAE(mode=='VAE') if auto else Denoise()
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if auto else .004)
    x,f=inputs
    for _ in range(160):
        k=tr[torch.randint(len(tr),(16,),generator=rng).numpy()]
        if auto:
            c,kl,_=net(x[k],f[k])
            loss=(c-target[k]).square().mean()
            if mode=='VAE':loss=loss+1e-5*kl
        else:
            clean=10*(target[k]-x[k,0])
            if mode=='Diffusion':
                a=torch.cos(torch.rand(len(k),1)*torch.pi/2).square()
                z=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
                pred=net(x[k],f[k],z,a)
            else:pred=net(x[k],f[k])
            loss=(pred-clean).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        if auto:
            c,kl,lv=net(x[te],f[te])
            return c.numpy(),dict(posterior_sd=float((lv*.5).exp().mean()) if mode=='VAE' else 0.)
        sampler={'Direct':'deterministic','Diffusion':'diffusion'}[mode]
        mat,_,stats=sample(net,x[te],f[te],sampler,year+seed*10000)
        if mode=='Direct':
            assert stats['draw_sd']==stats['reverse_delta']==0
        return mat,stats

def run(p):
    pos,sector,raw,lw=prepare(p)
    loc=np.searchsorted(pos,p.positions)
    np.testing.assert_equal(pos[loc],p.positions)
    dates=p.returns.index[pos]
    h=p.returns.values[p.positions[:,None]+np.arange(-104,0)]
    sd=h[:,-52:].std(1,ddof=1)
    scale=sd[:,:,None]*sd[:,None,:]
    eye=np.broadcast_to(np.eye(100),scale.shape)
    mean=(lw[loc].sum((1,2))-100)/9900
    covs={'LW52':np.array([ledoit_wolf(x[-52:])[0] for x in h]),
          'LW104':lw[loc]*scale,'Sector':sector[loc],'Zero':eye*scale,
          'Constant':(eye+(1-eye)*mean[:,None,None])*scale}
    all_stats=[]
    for mode in ('AE','VAE','Direct','Diffusion'):
        if mode=='AE':
            features=encode_input(raw,4)
            target=torch.Tensor(lw)
        if mode=='Direct':
            x,f,target=diffusion_inputs(raw,sector,np.arange(len(pos))<52)
            features=x,f
        mats=[]
        for yr in sorted(set(dates[loc].year)):
            te=loc[dates[loc].year==yr]
            tr=np.flatnonzero(dates.year<yr)
            assert pos[tr[-1]]<pos[te[0]] and len(tr)>=52
            ensemble=[]
            for seed in SEEDS:
                path=folder(p)/f'{mode}_{yr}_{seed}.npz'
                if not path.exists():
                    c,stats=fit(mode,seed,yr,tr,te,features,target)
                    save_np(path,c=c,stats=json.dumps(stats),te=te)
                with np.load(path) as z:
                    np.testing.assert_equal(z['te'],te)
                    ensemble.append(z['c'])
                    all_stats.append(dict(model=mode,year=yr,seed=seed,**json.loads(z['stats'].item())))
            mats.append(np.mean(ensemble,axis=0,dtype=float))
            log(mode,yr)
        covs[mode]=np.concatenate(mats)*scale
    for c in covs.values():
        assert np.isfinite(c).all()
        np.linalg.cholesky(c)
    pd.DataFrame(all_stats).to_csv(folder(p)/'fits.csv',index=False)
    save_np(folder(p)/'matrices.npz',positions=p.positions,**covs)
    log('complete',folder(p))
    return covs

if __name__=='__main__':
    with threadpool_limits(1):run(panel())

