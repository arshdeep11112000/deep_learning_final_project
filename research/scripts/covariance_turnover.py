"""Turnover experiments with actual holding drift and 10 bp one-way costs."""
import clarabel
from scipy import sparse
from covariance_multiscale import (np,pd,signals,holding,panel,out,vol,threadpool_limits,
                                   interval,log,period,base)


def matrices():
    raw = np.load(out/'multi.npz')['matrix']
    tickers = panel['names']
    smooth = raw.copy()
    for t in range(1,len(raw)):
        lookup = pd.Index(tickers[t-1]).get_indexer(tickers[t])
        keep = np.flatnonzero(lookup>=0)
        prior = np.eye(100)
        prior[np.ix_(keep,keep)] = smooth[t-1][np.ix_(lookup[keep],lookup[keep])]
        smooth[t] = .5*(prior+raw[t])
    return {'Scale':base,'Multi':raw[period],'Smooth':smooth[period]}


def minimize_risk(cov,old,long_only,cost):
    n = len(old)
    if not long_only and not cost:
        weights = np.linalg.solve(cov,np.ones(n))
        return weights/weights.sum()
    # Auxiliary variables bound absolute trades. Annual risk aversion 5 in weekly units.
    ident = sparse.eye(n)
    scale = 1e4
    p = sparse.block_diag([cov*scale,sparse.csc_matrix((n,n))],format='csc')
    q = np.r_[np.zeros(n),np.full(n,cost*scale/5)]
    a = [np.r_[np.ones(n),np.zeros(n)][None,:],sparse.hstack([ident,-ident]),
         sparse.hstack([-ident,-ident])]
    b = np.r_[1,old,-old]
    if long_only:
        a.append(sparse.hstack([-ident,sparse.csc_matrix((n,n))]))
        b = np.r_[b,np.zeros(n)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    cones = [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(b)-1)]
    result = clarabel.DefaultSolver(sparse.triu(p,format='csc'),q,sparse.vstack(a,format='csc'),
                                    b,cones,settings).solve()
    assert str(result.status) in ('Solved','AlmostSolved')
    weights = np.array(result.x[:n])
    assert abs(weights.sum()-1)<1e-5 and (not long_only or min(weights)>-1e-6)
    return weights


def run(audit=False):
    models = matrices()
    rows = []
    for book in ['GMV','LongOnly']:
        for key in ['Scale','Multi','Smooth','Penalty','Both']:
            if audit and key!='Penalty':
                continue
            prior = pd.Series(dtype=float)
            corr = models[{'Penalty':'Multi','Both':'Smooth'}.get(key,key)]
            for i,t in enumerate(range(period.start,len(holding))):
                names = panel['names'][t]
                old = prior.reindex(names,fill_value=0).values
                cov = corr[i]*np.outer(vol[t],vol[t])
                w = minimize_risk(cov,old,book=='LongOnly',.001 if key in ['Penalty','Both'] else 0)
                target = pd.Series(w,index=names)
                turnover = target.sub(prior,fill_value=0).abs().sum()
                forced = prior.loc[~prior.index.isin(names)]
                minimum_trade = forced.abs().sum()+abs(forced.sum()) if i else 1.
                realized = panel['outcome'][t]
                gross = w@realized
                prior = target*(1+realized)/(1+gross)
                rows.append(dict(book=book,model=key,date=holding[t],gross=gross,turn=turnover,
                                 net=gross-.001*turnover,gross_exposure=abs(w).sum(),
                                 minimum_trade=minimum_trade,peak_weight=w.max(),
                                 effective_names=1/(w@w)))
            log(book,key)
    data = pd.DataFrame(rows)
    if audit:
        data.to_csv(out/'penalty_audit.csv',index=False)
        for book,frame in data.groupby('book'):
            sample = frame.iloc[1:]
            extra = sample.turn-sample.minimum_trade
            print(book,'trading weeks',sum(sample.turn>.0001),'above minimum',sum(extra>.0001),
                  'total',sample.turn.sum(),'minimum',sample.minimum_trade.sum(),
                  'max weight',sample.peak_weight.max(),'median effective names',sample.effective_names.median())
        return
    data.to_csv(out/'turnover_weekly.csv',index=False)
    summary = []
    for book,frame in data.groupby('book'):
        ref = frame[frame.model=='Multi']
        for key,sample in frame.groupby('model'):
            gain = 52*10000*(2.5*(ref.gross.values**2-sample.gross.values**2)
                              +.001*(ref.turn.values-sample.turn.values))
            low,high = interval(gain)
            summary.append(dict(book=book,model=key,rms=np.sqrt(52*np.mean(sample.gross**2)),
                                turnover=sample.turn.mean(),net_value=gain.mean(),low=low,high=high,
                                exposure=sample.gross_exposure.mean()))
    result = pd.DataFrame(summary)
    result.to_csv(out/'turnover.csv',index=False)
    print(result.round(5).to_string(index=False))


if __name__=='__main__':
    import sys
    with threadpool_limits(1):
        run('--audit' in sys.argv)
