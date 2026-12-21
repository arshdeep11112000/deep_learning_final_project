"""Post hoc development control for confounding between architecture and refit frequency."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from integrated_data import panel,save_np,digest
import integrated_run as run
import integrated_eval as ev

def generate(p):
    """Re-estimate UpdatedML at block starts. Stocks still receive fresh features weekly."""
    import integrated_alpha as alpha
    dest=alpha.destination(p)/('cadence-'+digest(Path('integrated_cadence.py')))
    rows=[]
    for k in range(0,len(p.positions),4):
        path=dest/f'{k:03}.npz'
        ids=p.positions[k:k+4]
        if not path.exists():
            block,_=alpha.fit_block(p,'UpdatedML',42,ids)
            save_np(path,scores=block,ids=ids)
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            rows.append(z['scores'])
        alpha.log('cadence',k+4)
    save_np(run.DEST/'cadence.npz',key=p.key,dates=p.dates.values,scores=np.concatenate(rows))

def evaluate(market,covs,raw):
    with np.load(run.DEST/'cadence.npz') as z:
        assert z['key']==market['key']
        np.testing.assert_array_equal(z['dates'],market['dates'])
        slow=z['scores']
    base=raw['UpdatedML'][0]
    np.testing.assert_array_equal(np.isfinite(slow),np.isfinite(base))
    np.testing.assert_allclose(slow[::4],base[::4],atol=1e-7,rtol=1e-6)
    scores=ev.signals(dict(UpdatedML=raw['UpdatedML'],Hybrid=raw['Hybrid'],FourWeekML=slow[None]))
    books,_=run.simulate(market,{'LW52':covs['LW52']},scores,None)
    metrics,net=run.summarize(market,books)
    pairs=ev.block_weights(len(net))
    rows=[]
    for model,ref in [('FourWeekML','UpdatedML'),('Hybrid','UpdatedML'),('Hybrid','FourWeekML')]:
        a,b=model+'/LW52',ref+'/LW52'
        fees=metrics.loc[a,'FeesBP']-metrics.loc[b,'FeesBP']
        change=ev.interval((net[a]-net[b]).values*52e4,pairs)
        rows.append(dict(model=model,ref=ref,gross_bp=change['gain']+fees,
                         fees_bp=fees,**change))
    return metrics,pd.DataFrame(rows)

if __name__=='__main__':
    with threadpool_limits(1):
        generate(panel())
        m,c=run.load_risk()
        metrics,deltas=evaluate(m,c,run.load_alpha(m))
        metrics.to_csv(run.DEST/'cadence_metrics.csv')
        deltas.to_csv(run.DEST/'cadence_effects.csv',index=False)
        print(metrics.to_string(),deltas.to_string(),sep='\n')

