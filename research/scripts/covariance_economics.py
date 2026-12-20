"""Economic probes. Hindsight portfolios only measure sensitivity to future information."""
import clarabel
from scipy import sparse
from covariance_oracles import (np,pd,base,out,dates,scale,names,period,forecasts,
                                panel,cache,score,standard,threadpool_limits,log)
from covariance_multiscale import interval

multi = np.load(out/'multi.npz')
h = int(multi['days'])
w = float(multi['weight'])
benchmark = multi['matrix'][period]
oracles = {label:np.load(out/f'oracle_{mode}_{h}.npz')
           for label,mode in [('Overlap','overlap'),('Delayed','skip')]}
ids = np.intersect1d(*(f['ids'] for f in oracles.values()))
assert np.array_equal(ids,np.arange(len(ids)))
observed = panel['outcome'][period]


def models():
    yield 'Multi',benchmark[ids]
    for key,matrix in forecasts():
        yield key,matrix[ids]
    for label,f in oracles.items():
        for key in ['Combined','Factor','Residual','Eigen']:
            alt = f[key][np.searchsorted(f['ids'],ids)]
            yield label+key,base[ids]+w*(alt-base[ids])


def constrained(cov, gross):
    n = len(cov)
    ident = sparse.eye(n,format='csc')
    one = np.ones((1,n))
    variables = ident if gross==1 else sparse.hstack([ident,-ident],format='csc')
    size = variables.shape[1]
    a = [one@variables,-sparse.eye(size)]
    b = [1]+[0]*size
    if gross>1:
        a.append(np.ones((1,size)))
        b.append(gross)
    p = sparse.triu(variables.T@(sparse.csc_matrix(cov/np.mean(cov.diagonal()))@variables),format='csc')
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    solver = clarabel.DefaultSolver(p,np.zeros(size),sparse.vstack(a,format='csc'),np.array(b,dtype=float),
        [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(b)-1)],settings)
    solution = solver.solve()
    assert str(solution.status) in ('Solved','AlmostSolved')
    weights = variables @ solution.x
    assert abs(weights.sum()-1)<1e-6 and abs(weights).sum()<gross+1e-5
    return weights


def exposures():
    rng = np.random.default_rng(176)
    sectors = pd.read_csv('data/sp500_metadata.csv').set_index('ticker').sector.fillna('Unknown')
    universe = pd.Index(np.unique(names))
    groups = pd.get_dummies(sectors.reindex(universe).fillna('Unknown'),dtype=float).values
    persistent = rng.normal(size=(len(universe),32))
    loading = np.load(cache/'variants.npz')['Long'][period]
    draws = []
    for i in ids:
        stocks = universe.get_indexer(names[i])
        g = groups[stocks]
        x = rng.normal(size=(100,32))
        persistent = .95*persistent+np.sqrt(1-.95**2)*rng.normal(size=persistent.shape)
        sparse_alpha = x*(np.abs(x)>=np.sort(np.abs(x),axis=0)[-10])
        probes = dict(Random=x,Neutral=x-g@np.linalg.pinv(g)@x,
                      Sector=g@rng.normal(size=(g.shape[1],32)),
                      Factor=loading[i]@rng.normal(size=(5,32)),Sparse=sparse_alpha,
                      Persistent=persistent[stocks])
        draws.append({k:v/np.sqrt((v*v).mean(0)) for k,v in probes.items()})
    return draws


def allocations(cov,alpha):
    p = np.linalg.inv(cov)
    full = p/p.diagonal()[None,:]
    n = len(p)
    sums = cov.sum(0)
    ratio = (sums-cov.diagonal())/(sums.sum()-2*sums+cov.diagonal())
    yield 'Full',full
    yield 'Basket',np.eye(n)-(1-np.eye(n))*ratio
    yield 'GMV',(p.sum(1)/p.sum())[:,None]
    yield 'LongOnly',constrained(cov,1)[:,None]
    yield 'Gross150',constrained(cov,1.5)[:,None]
    for k,a in alpha.items():
        raw = p@a
        yield k,raw/(a*raw).sum(0)


def run():
    draws = exposures()
    for name,matrices in models():
        path = out/f'economic_{name}.csv'
        if path.exists():
            continue
        rows = []
        prev = {}
        for i,c in zip(ids,matrices):
            cov = c*scale[i,:,None]*scale[i,None,:]
            old = pd.Index(names[max(i-1,0)])
            mapping = old.get_indexer(names[i])
            keep = np.flatnonzero(mapping>=0)
            gone = ~old.isin(names[i])
            for book,weights in allocations(cov,draws[i]):
                pnl = observed[i] @ weights
                gross = abs(weights).sum(0)
                # Constant dollar reset, including exits. Track hedge trades per surviving target.
                if i and book in ('Full','Basket'):
                    current = weights[:,keep].copy()
                    current[keep] -= prev[book][np.ix_(mapping[keep],mapping[keep])]
                    turnover = abs(current).sum(0)+abs(prev[book][gone][:,mapping[keep]]).sum(0)
                elif i:
                    current = weights.copy()
                    current[keep] -= prev[book][mapping[keep]]
                    turnover = abs(current).sum(0)+abs(prev[book][gone]).sum(0)
                else:
                    turnover = gross
                prev[book] = weights
                rows.append(dict(date=dates[i],model=name,book=book,square=np.mean(pnl**2),
                                 pnl=pnl.mean(),gross=gross.mean(),turn=turnover.mean(),
                                 downside=np.minimum(pnl,0).dot(np.minimum(pnl,0))/len(pnl),
                                 worst=pnl.min()))
        frame = pd.DataFrame(rows)
        frame.to_csv(path,index=False)
        log(name,(frame.groupby('book').square.mean().loc[['Full','GMV','LongOnly']]*52).pow(.5).round(5).tolist())


if __name__=='__main__':
    with threadpool_limits(1):
        run()
