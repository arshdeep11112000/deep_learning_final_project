"""Submission pipeline. Rebuild from source or replay from the portable development bundle."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import integrated_eval as ev
from integrated_data import panel, SEEDS, save_np, digest

DEST=Path('reports/integration')
RISK_NAMES=['LW52','LW104','Sector','VAE','AE','Diffusion','Direct','Constant','Zero']

def pack_risk(p,dest):
    """Store one triangle of each symmetric risk forecast, never a holdout observation."""
    import integrated_risk as risk
    store=risk.folder(p)
    if not (store/'matrices.npz').exists():risk.run(p)
    with np.load(store/'matrices.npz') as z:
        np.testing.assert_equal(z['positions'],p.positions)
        i,j=np.triu_indices(100)
        tri={name:z[name][:,i,j].astype('f') for name in RISK_NAMES}
    h=p.returns.values[p.positions[:,None]+np.arange(-52,0)]
    sd=h.std(1,ddof=1)
    group=pd.get_dummies(p.returns.columns.map(p.sectors),dtype=float)
    m=(p.factors.Market-p.factors.RF).rolling(156).mean().shift().values[p.positions]
    assert m.min()>0 and group.sum(1).eq(1).all()
    save_np(dest/'risk.npz',dates=p.dates.values,key=p.key,**tri)
    save_np(dest/'market.npz',dates=p.dates.values,decision=p.returns.index[p.positions].values,
            available=p.returns.index[p.positions-1].values,tickers=p.returns.columns.to_numpy(str),
            sectors=group.columns.to_numpy(str),groups=group.values.T,common=m,sd=sd,
            returns=p.returns.values[p.positions+1],rf=p.factors.RF.values[p.positions+1],
            market=p.factors.Market.values[p.positions+1],labels=p.y[p.positions]/100,
            features=np.asarray(p.features),key=p.key)
    pd.read_csv(store/'fits.csv').to_csv(dest/'risk_fits.csv',index=False)

def pack_alpha(p,dest,models,seeds):
    import integrated_alpha as alpha
    data={};logs=[]
    for name in models:
        scores=[]
        for seed in ([42] if name=='UpdatedML' else seeds):
            x,history=alpha.collect(p,name,seed)
            scores.append(x)
            logs.extend(history)
        data[name]=np.stack(scores)
    save_np(dest/'predictions.npz',dates=p.dates.values,key=p.key,seeds=np.array(seeds),**data)
    pd.DataFrame(logs).to_csv(dest/'training.csv',index=False)

def load_risk(dest=DEST):
    with np.load(dest/'market.npz') as f:market=dict(f)
    dates=pd.DatetimeIndex(market['dates'])
    assert len(dates)==104 and dates[0]==pd.Timestamp('2016-11-04') and dates[-1]==pd.Timestamp('2018-10-26')
    np.testing.assert_equal(dates.values,pd.date_range(dates[0],periods=104,freq='W-FRI').values)
    np.testing.assert_equal(market['decision'],market['dates']-np.timedelta64(7,'D'))
    np.testing.assert_equal(market['available'],market['decision']-np.timedelta64(7,'D'))
    assert len(set(market['tickers']))==100 and np.isfinite(market['returns']).all()
    matrices={}
    i,j=np.triu_indices(100)
    with np.load(dest/'risk.npz') as f:
        assert f['key']==market['key']
        np.testing.assert_equal(f['dates'],market['dates'])
        for name in RISK_NAMES:
            a=np.empty((len(dates),100,100))
            a[:,i,j]=a[:,j,i]=f[name]
            np.linalg.cholesky(a)
            matrices[name]=a
    return market,matrices

def load_alpha(market,dest=DEST):
    with np.load(dest/'predictions.npz') as f:
        assert f['key']==market['key']
        np.testing.assert_equal(f['dates'],market['dates'])
        np.testing.assert_equal(f['seeds'],SEEDS)
        raw={key:f[key] for key in f.files if key not in ['dates','key','seeds']}
    mask=np.isfinite(next(iter(raw.values()))[0])
    assert mask.sum(1).min()>=50
    for name,values in raw.items():
        assert values.shape==(1 if name=='UpdatedML' else len(SEEDS),104,100)
        assert (np.isfinite(values)==mask[None]).all()
    return raw

def simulate(market,covs,alpha,cache,tilt=.0025):
    """Cache allocations separately from realized returns so fee tests need no retraining."""
    if cache is not None:cache.mkdir(exist_ok=True,parents=True)
    solver=digest(Path('integrated_eval.py'),market['common'],market['groups'],tilt)
    books={};positions={}
    for label,signal in alpha.items():
        # Full risk grid for the baseline and the pre-specified alpha combination.
        for name in (covs if label in ('UpdatedML','Combined') else ['LW52']):
            c=covs[name]
            key=label+'/'+name
            path=cache/(digest(solver,signal,c)+'.npz') if cache is not None else None
            if path is not None and path.exists():
                with np.load(path) as z:w=z['w']
            else:
                w=ev.allocate(signal,c,market['common'],market['groups'],tilt)
                if path is not None:save_np(path,w=w)
            assert w.max()<=.020001 and (w@market['groups'].T).max()<=.250001
            assert not w[~np.isfinite(signal)].any()
            positions[key]=w
            books[key]=ev.account(w,market['returns'],c)
    return books,positions

def summarize(market,books):
    stats=pd.DataFrame({key:ev.metrics(b,market['rf']) for key,b in books.items()}).T
    stats.index.name='model'
    net=pd.DataFrame({key:b.net.values for key,b in books.items()},index=market['dates'])
    return stats,net

def evaluate(dest=DEST,seed_checks=True):
    market,covs=load_risk(dest)
    raw=load_alpha(market,dest)
    scores=ev.signals(raw)
    out=Path('outputs/integration/portfolio')
    books,positions=simulate(market,covs,scores,out)
    stats,net=summarize(market,books)
    stats.to_csv(dest/'metrics.csv')
    ev.implementation_effects(books,positions,market).to_csv(dest/'effects.csv',index=False)
    ev.comparisons(net).to_csv(dest/'contrasts.csv',index=False)
    pd.concat([book.assign(model=name,date=market['dates']) for name,book in books.items()]).to_csv(dest/'weekly.csv',index=False)
    pairs=ev.block_weights(len(net))
    ic={label:ev.rank_ic(v,market['labels']) for label,v in scores.items()}
    icdf=pd.DataFrame(ic,index=net.index)
    icdf.to_csv(dest/'weekly_ic.csv')
    diagnostics=[]
    for k,v in ic.items():
        diagnostics.append(dict(model=k,**ev.interval(v,pairs),delta=v.mean()-ic['UpdatedML'].mean()))
    pd.DataFrame(diagnostics).to_csv(dest/'ic.csv',index=False)
    # Same forecasts under alternative costs and a smaller common tilt.
    alt={k:v for k,v in scores.items() if k in ['UpdatedML','Combined','GAT','Cross','Temporal','Hybrid']}
    small,_=simulate(market,covs,alt,out,tilt=.0003)
    rows=[]
    for scale,library in [(25,books),(3,small)]:
        for model,b in library.items():
            for fee in (0,5,10,20):
                delta=(b.gross-library[ev.BASE].gross)-(b.turn-library[ev.BASE].turn)*fee/1e4
                rows.append(dict(tilt=scale,cost=fee,model=model,**ev.interval(delta.values*52e4,pairs)))
    pd.DataFrame(rows).to_csv(dest/'sensitivity.csv',index=False)
    if seed_checks:
        rows=[]
        for idx,seed in enumerate(SEEDS):
            s=ev.signals({k:v[[idx%len(v)]] for k,v in raw.items()})
            subset={k:v for k,v in s.items() if k in ('Combined','Cross','GAT','Temporal','Hybrid','Neural','MLP','MatchedML')}
            single,_=simulate(market,{'LW52':covs['LW52']},subset,out)
            for k,b in single.items():
                rows.append(dict(seed=seed,model=k,delta_bp=52e4*(b.net-books[ev.BASE].net).mean(),
                                 **ev.metrics(b,market['rf'])))
        pd.DataFrame(rows).to_csv(dest/'seeds.csv',index=False)
    print(stats.loc[[k for k in [ev.BASE,*ev.PRIMARY] if k in stats.index]].round(5),flush=True)

def risk_report(dest=DEST):
    market,covs=load_risk(dest)
    metrics,pairs,d=ev.matrix_diagnostics(covs,market['returns'],market['sd'])
    metrics.to_csv(dest/'risk_metrics.csv',index=False)
    pairs.to_csv(dest/'risk_paired.csv',index=False)
    d.to_csv(dest/'risk_weekly.csv',index=False)
    print(metrics.round(5).to_string(index=False),flush=True)

def rebuild():
    import integrated_alpha as alpha
    p=panel()
    pack_risk(p,DEST)
    for seed in SEEDS:
        for name in alpha.MODELS:
            if name!='UpdatedML' or seed==42:alpha.produce(p,name,seed)
    pack_alpha(p,DEST,alpha.MODELS,SEEDS)
    risk_report()
    evaluate()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['risk','full','replay','pack'])
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.stage=='risk':
            pack_risk(panel(),DEST)
            risk_report()
        elif args.stage=='pack':
            import integrated_alpha as alpha
            pack_alpha(panel(),DEST,alpha.MODELS,SEEDS)
        elif args.stage=='full':rebuild()
        else:
            risk_report()
            evaluate()

