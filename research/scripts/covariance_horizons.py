"""Weekly trading with alternative durations of risk savings."""
from covariance_turnover import (np,pd,signals,holding,panel,out,vol,threadpool_limits,
                                 interval,log,period,clarabel,sparse)
from pathlib import Path
dates=holding[period]
cuts=signals[period]
names=panel['names'][period]
returns=panel['outcome'][period]
sd=vol[period]
multi=np.load(out/'multi.npz')['matrix'][period]*sd[:,:,None]*sd[:,None,:]
sectors=pd.read_csv('data/sp500_metadata.csv').set_index('ticker').sector.dropna().to_dict()
assert dates[-1]==pd.Timestamp('2018-10-26') and len(dates)==304
def solve(cov,old,h,groups=None,alpha=0):
    n=len(old)
    I=sparse.eye(n,format='csc')
    Z=sparse.csc_matrix((n,n))
    # H=0 is unpenalized GMV. None minimizes turnover with a diversification tie break.
    P=I*.1 if h is None else cov*(5e4*(h or 1))
    p=sparse.triu(sparse.block_diag([P,Z]),format='csc')
    q=np.r_[np.zeros(n)-1e4*alpha,np.full(n,10. if h!=0 else 0.)]
    A=[np.r_[np.ones(n),np.zeros(n)][None,:],sparse.hstack([-I,Z]),
       sparse.hstack([I,-I]),sparse.hstack([-I,-I])]
    b=np.r_[1.,np.zeros(n),old,-old]
    if groups is not None:
        A.extend([sparse.hstack([I,Z]),sparse.hstack([groups,sparse.csc_matrix(groups.shape)])])
        b=np.r_[b,np.full(n,.02),np.full(len(groups),.25)]
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_threads=1
    settings.tol_gap_rel=settings.tol_gap_abs=1e-10
    sol=clarabel.DefaultSolver(p,q,sparse.vstack(A,format='csc'),b,
        [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(b)-1)],settings).solve()
    assert str(sol.status) in ('Solved','AlmostSolved'),sol.status
    w=np.array(sol.x[:n])
    assert min(w)>-1e-6 and abs(w.sum()-1)<1e-6
    if groups is not None:
        assert max(w)<.020001 and max(groups@w)<.250001
    return w

def book(h,capped=False,scores=None,covs=multi):
    prior=pd.Series(dtype=float)
    rows=[]
    for i,date in enumerate(dates):
        keep=np.ones(100,bool) if scores is None else np.isfinite(scores[i])
        tick=names[i,keep]
        old=prior.reindex(tick,fill_value=0).values
        groups=pd.get_dummies([sectors.get(k,'Unknown') for k in tick],dtype=float).values.T if capped else None
        alpha=0
        if scores is not None and h is not None:
            x=scores[i,keep]
            alpha=.0025*(x-x.mean())/x.std()
        w=solve(covs[i][np.ix_(keep,keep)],old,h,groups,alpha)
        clipped=np.minimum(old,.02) if capped else old
        retained=np.minimum(groups@clipped,.25).sum() if capped else clipped.sum()
        floor=2*(1-retained) if i else 1.
        target=pd.Series(w,index=tick)
        turn=target.sub(prior,fill_value=0).abs().sum()
        assert turn>=floor-1e-6 and (h is not None or turn<=floor+1e-5),(turn,floor)
        r=returns[i,keep]
        gross=w@r
        prior=target*(1+r)/(1+gross)
        rows.append(dict(date=date,gross=gross,turn=turn,minimum=floor,net=gross-.001*turn,
                         peak=max(w),effective=1/(w@w),predicted=w@np.broadcast_to(alpha,w.shape)))
    return pd.DataFrame(rows).set_index('date')

def report(books,label,alpha=False):
    ref=books[0]
    rows=[]
    for key,d in books.items():
        extra=(d.turn-d.minimum).iloc[1:]
        gain=2.5*(ref.gross**2-d.gross**2)+.001*(ref.turn-d.turn)
        if alpha: gain+=d.gross-ref.gross
        gain*=52e4
        lo,hi=interval(gain)
        rows.append(dict(H=str(key),rms=np.sqrt(52*(d.gross**2).mean()),turn=d.turn.mean(),
            active=(extra>.0001).sum(),forced=d.minimum.iloc[1:].sum()/d.turn.iloc[1:].sum(),
            peak=d.peak.max(),effective=d.effective.median(),gain=gain.mean(),low=lo,high=hi,
            net=d.net.mean()*52,pred=d.predicted.mean()*52))
    result=pd.DataFrame(rows)
    print(result.round(5).to_string(index=False))
    pd.concat({str(k):v for k,v in books.items()}).to_csv(out/(label+'_weekly.csv'))
    result.to_csv(out/(label+'.csv'),index=False)
if __name__=='__main__':
    import sys
    capped='--caps' in sys.argv
    with threadpool_limits(1):
        books={}
        for h in [0,1,4,13,26,None]:
            books[h]=book(h,capped)
            log('completed',h)
        report(books,'capped' if capped else 'horizons')
