"""Portfolio, statistical and covariance diagnostics shared with the submission notebook."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
import clarabel

PRIMARY = ('Combined/LW52','UpdatedML/VAE','UpdatedML/Diffusion','Combined/VAE','Combined/Diffusion')
BASE='UpdatedML/LW52'

def standardize(x):
    """Each signal gets unit dispersion on its decision-date information set."""
    return (x-np.nanmean(x,axis=-1,keepdims=True))/np.nanstd(x,axis=-1,keepdims=True)

def signals(raw):
    # Treat seeds as model uncertainty, not extra weeks. Average before allocation.
    s={key:standardize(np.mean([standardize(a) for a in val],axis=0)) for key,val in raw.items()}
    sets={'Attention':['Cross','Temporal','Hybrid'],
          'Neural':['Cross','Temporal','Hybrid','GAT'],
          'Combined':['UpdatedML','Cross','Temporal','Hybrid','GAT'],
          'ML_GAT':['UpdatedML','GAT'],'ML_Cross':['UpdatedML','Cross'],
          'NoTemporal':['UpdatedML','Cross','Hybrid','GAT'],
          'NoHybrid':['UpdatedML','Cross','Temporal','GAT'],
          'NoCross':['UpdatedML','Temporal','Hybrid','GAT'],
          'NoGAT':['UpdatedML','Cross','Temporal','Hybrid']}
    for label,keys in sets.items():
        if all(k in s for k in keys):s[label]=standardize(np.mean([s[k] for k in keys],axis=0))
    return s

def weights(c,g,mu):
    """Maximize Sharpe by minimizing variance at unit expected excess return.

    y = w * scale. Optimize over y and scale jointly, then normalize to w.
    Scale the equality and quadratic objective to improve conditioning.
    """
    n=len(mu)
    assert mu.mean()>0
    eye=np.eye(n)
    a=np.vstack([mu/mu.mean(),np.ones(n),-eye,eye,g])
    slope=np.r_[0.,-1.,np.zeros(n),np.full(n,-.02),np.full(len(g),-.25)]
    A=sp.csc_matrix(np.c_[a,slope])
    rhs=np.zeros(len(a));rhs[0]=1.
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_threads=1
    settings.tol_gap_rel=settings.tol_gap_abs=1e-10
    P=sp.triu(np.pad((c+eye*1e-12)*1e4,((0,1),(0,1))),format='csc')
    sol=clarabel.DefaultSolver(P,np.zeros(n+1),A,rhs,
        [clarabel.ZeroConeT(2),clarabel.NonnegativeConeT(len(a)-2)],settings).solve()
    if str(sol.status) not in ('Solved','AlmostSolved'):raise RuntimeError(str(sol.status))
    w=np.maximum(sol.x[:n],0)
    w/=w.sum()
    assert w.max()<=.020001 and (g@w).max()<=.250001 and w@mu>0
    return w

def allocate(score,cov,market,groups,tilt):
    result=np.zeros_like(score,dtype=float)
    for t,row in enumerate(score):
        k=np.isfinite(row)
        mu=market[t]+tilt*row[k]
        result[t,k]=weights(cov[t][np.ix_(k,k)],groups[:,k],mu)
    return result

def account(w,ret,cov,cost=10):
    """Two-sided turnover includes initial buys, changes of membership and drift."""
    assert np.isfinite(ret).all()
    np.testing.assert_allclose(w.sum(1),1,atol=1e-7)
    gross=(w*ret).sum(1)
    drift=w*(1+ret)/(1+gross[:,None])
    previous=np.vstack([np.zeros(w.shape[1]),drift[:-1]])
    turn=np.abs(w-previous).sum(1)
    var=np.einsum('ti,tij,tj->t',w,cov,w)
    return pd.DataFrame(dict(net=gross-turn*cost/1e4,gross=gross,turn=turn,variance=var))

def metrics(book,rf):
    r=book.net.to_numpy()
    x=r-rf
    growth=np.r_[1.,np.cumprod(1+r)]
    drawdown=(growth/np.maximum.accumulate(growth)-1).min()
    cagr=growth[-1]**(52/len(r))-1
    downside=np.sqrt(np.mean(np.minimum(x,0)**2))
    sigma=x.std(ddof=1)
    return dict(CAGR=cagr,Sharpe=x.mean()/sigma*np.sqrt(52) if sigma else np.nan,
        Sortino=x.mean()/downside*np.sqrt(52) if downside else np.nan,
        MaxDD=drawdown,Calmar=cagr/-drawdown if drawdown else np.nan,
        WinRate=(r>0).mean(),Turnover=book.turn.mean(),Net=r.mean()*52,
        Vol=r.std(ddof=1)*np.sqrt(52),FeesBP=(book.gross-book.net).mean()*52e4,
        RiskRMS=np.sqrt((book.gross**2/book.variance).mean()))

def block_weights(n,length=12,B=4000):
    """Sample whole weeks synchronously. Circular blocks preserve local dependence."""
    rng=np.random.default_rng(441)
    start=rng.integers(n,size=(B,(n+length-1)//length,1))
    ids=((start+np.arange(length))%n).reshape(B,-1)[:,:n]
    return np.array([np.bincount(row,minlength=n) for row in ids])/n

def interval(delta,w):
    est=delta.mean()
    boot=w@np.asarray(delta)
    lo,hi=np.quantile(boot,[.025,.975])
    p=(1+np.sum(np.abs(boot-est)>=abs(est)))/(len(boot)+1)
    return dict(gain=est,lo=lo,hi=hi,p=p)

def holm(p):
    order=np.argsort(p)
    result=np.empty_like(p,dtype=float)
    result[order]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return result

def comparisons(net):
    rows=[]
    contrasts=[(k,BASE) for k in net if k!=BASE]
    for k,ref in [('Cross','MLP'),('Hybrid','Temporal'),('Temporal','MLP'),('Hybrid','Cross'),
                  ('GAT','SelfGAT'),('GAT','RandomGAT'),('GAT','SectorGAT'),('GAT','CorrGAT'),
                  ('GAT','GCN'),('Combined','Neural'),('Combined','NoGAT'),('Combined','NoHybrid'),
                  ('Combined','NoCross'),('Combined','NoTemporal'),('UpdatedML','MatchedML')]:
        contrasts.append((k+'/LW52',ref+'/LW52'))
    for alpha in ['UpdatedML','Combined']:
        for k,ref in [('VAE','AE'),('Diffusion','Direct'),('Diffusion','Sector'),
                      ('VAE','Sector'),('Diffusion','LW52'),('VAE','LW52')]:
            contrasts.append((alpha+'/'+k,alpha+'/'+ref))
    for length in [8,12,26]:
        w=block_weights(len(net),length)
        for key,ref in dict.fromkeys(contrasts):
            if key not in net or ref not in net:continue
            d=(net[key]-net[ref]).values*52e4
            rows.append(dict(model=key,ref=ref,block=length,**interval(d,w)))
        for risk in ['VAE','Diffusion']:
            # Difference-in-differences. Do the risk effects change with the alpha model?
            keys=['Combined/'+risk,'Combined/LW52','UpdatedML/'+risk,BASE]
            if all(k in net for k in keys):
                delta=net[keys].values@np.array([1,-1,-1,1])*52e4
                rows.append(dict(model='Interaction/'+risk,ref='additive',block=length,**interval(delta,w)))
    tab=pd.DataFrame(rows)
    for _,g in tab[(tab.ref==BASE)&tab.model.isin(PRIMARY)].groupby('block'):
        if len(g)==len(PRIMARY):tab.loc[g.index,'holm']=holm(g.p.values)
    return tab

def rank_ic(s,y):
    return np.array([np.corrcoef(rankdata(a[v]),rankdata(b[v]))[0,1]
                     for a,b in zip(s,y) for v in [np.isfinite(a+b)]])

def implementation_effects(books,positions,market):
    """Separate gross selection, incremental costs, holding changes and Sharpe.

    Dollar fees are positive costs. Resample paired return paths before computing
    ratios, since averaging weekly 'Sharpe differences' has no financial meaning.
    """
    n=len(market['dates'])
    blocks=block_weights(n)
    def sharpe(x):
        mean=blocks@x
        var=(blocks@(x*x)-mean**2)*n/(n-1)
        return np.sqrt(52)*mean/np.sqrt(var)
    rows=[]
    for key,b in books.items():
        alpha,risk=key.split('/')
        refs=[BASE]
        if alpha=='Combined' and risk!='LW52':refs.append('Combined/LW52')
        if risk in ('VAE','Diffusion'):
            refs.extend([alpha+('/AE' if risk=='VAE' else '/Direct'),alpha+'/Sector'])
        for ref in refs:
            if ref==key:continue
            r=books[ref]
            gross=(b.gross-r.gross).to_numpy()
            net=(b.net-r.net).to_numpy()
            fee=(gross-net).mean()*52e4
            x=b.net.to_numpy()-market['rf']
            y=r.net.to_numpy()-market['rf']
            ds=np.sqrt(52)*(x.mean()/x.std(ddof=1)-y.mean()/y.std(ddof=1))
            lo,hi=np.quantile(sharpe(x)-sharpe(y),[.025,.975])
            rows.append(dict(model=key,ref=ref,gross_bp=gross.mean()*52e4,fees_bp=fee,
                net_bp=net.mean()*52e4,tracking_error=gross.std(ddof=1)*np.sqrt(52),
                active_share=.5*np.abs(positions[key]-positions[ref]).sum(1).mean(),
                sharpe_change=ds,sharpe_lo=lo,sharpe_hi=hi))
    return pd.DataFrame(rows)

def matrix_diagnostics(covs,r,sd):
    """QLIKE on actual covariance, off-diagonals in common standardized units."""
    basis=np.linalg.eigh(covs['LW104']/sd[:,:,None]/sd[:,None,:])[1]
    y=r/sd
    obs=(basis.transpose(0,2,1)@y[:,:,None])[:,:,0]**2
    i,j=np.triu_indices(100,1)
    metrics=[];weekly=[]
    for name,c in covs.items():
        a=c/sd[:,:,None]/sd[:,None,:]
        np.testing.assert_allclose(c,c.transpose(0,2,1),atol=1e-10)
        root=np.linalg.cholesky(c)
        z=np.linalg.solve(root,r[:,:,None])[:,:,0]
        q=(2*np.log(root.diagonal(axis1=1,axis2=2))+z**2).mean(1)
        mse=((a[:,i,j]-y[:,i]*y[:,j])**2).mean(1)
        pred=(basis*(a@basis)).sum(1)
        ratios=[np.sqrt(pred[:,g].mean()/obs[:,g].mean()) for g in [slice(25),slice(25,99),slice(99,None)]]
        metrics.append(dict(model=name,QLIKE=q.mean(),pair=mse.mean(),standardized=np.sqrt(np.mean(z**2)),
                            low=ratios[0],middle=ratios[1],top=ratios[2]))
        weekly.append(pd.DataFrame(dict(model=name,q=q,pair=mse)))
    d=pd.concat(weekly).reset_index(names='week')
    rows=[]
    for col in ['q','pair']:
        values=d.pivot(index='week',columns='model',values=col)
        for m,control in [('VAE','AE'),('Diffusion','Direct')]:
            for ref in [control,'Sector','LW52']:
                rows.append(dict(metric=col,model=m,ref=ref,
                                 **interval((values[ref]-values[m]).values,block_weights(len(r)))))
    return pd.DataFrame(metrics),pd.DataFrame(rows),d

