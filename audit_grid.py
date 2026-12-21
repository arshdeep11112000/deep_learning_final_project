"""Stages 2 and 3. Same architecture, dates, masks, seeds and refit clock."""
from audit_fits import *
import integrated_run as run
import sys
from threadpoolctl import threadpool_limits

ANCHORS=['Cross','Hybrid','GAT']
VARIANTS={'z':{},'ic':{},'short':dict(lookback=78),'long':dict(lookback=208),
          'lr_low':dict(learning_rate=.0003),'lr_high':dict(learning_rate=.003),
          'weak':dict(dropout=.05,weight_decay=.0001),
          'strong':dict(dropout=.30,weight_decay=.01)}

def blocks(case):
    # Fixed, evenly spread origin subset for one-factor sensitivity checks.
    return list(range(0,104,4)) if case in ('z','ic') else [0,20,40,60,80,100]

def settings(case):
    return SEEDS if case in ('z','ic') else [42]

def folder(p):
    return CACHE/digest(alpha.destination(p).name,Path('audit_fits.py'),VARIANTS,Path(__file__))

def train(p,name,case):
    start=time.monotonic()
    for seed in settings(case):
        cfg=tf.ExperimentConfig(seed=seed,**VARIANTS[case])
        for k in blocks(case):
            path=folder(p)/name/case/str(seed)/f'{k}.npz'
            if path.exists():continue
            te=p.positions[k:k+4]
            tr,va=tf.split_dates(te[0],cfg)
            assert len(tr)>=cfg.min_train_weeks
            pred,at,best,_=fit(p,name,cfg,tr,va,te,case if case in ('ic','z') else 'raw')
            save_np(path,te=te,pred=pred,epoch=at,val=best)
            print(name,case,seed,k,at,round(time.monotonic()-start,1),flush=True)

def pack(p,stage):
    m,_=run.load_risk()
    raw=run.load_alpha(m)
    cases=['z','ic'] if stage==2 else list(VARIANTS)[2:]
    origins=blocks(cases[0])
    idx=np.concatenate([np.arange(k,k+4) for k in origins])
    tab=[];saved={}
    log=pd.read_csv(run.DEST/'training.csv')
    for name in ANCHORS:
        for case in ['raw',*cases]:
            starts=[]
            for i,seed in enumerate(settings(cases[0])):
                series=[]
                for k in origins:
                    if case=='raw':
                        pred=raw[name][i,k:k+4]
                        r=log[(log.name==name)&(log.seed==seed)].iloc[k//4]
                        at,best=r.best_epoch,r.validation_mse_pct
                    else:
                        with np.load(folder(p)/name/case/str(seed)/f'{k}.npz') as a:
                            np.testing.assert_equal(a['te'],p.positions[k:k+4])
                            pred=a['pred']
                            at,best=int(a['epoch']),float(a['val'])
                    assert np.array_equal(np.isfinite(pred),np.isfinite(raw[name][i,k:k+4]))
                    tab.append(dict(name=name,case=case,seed=seed,k=k,epoch=at,val=best))
                    series.append(pred)
                starts.append(np.concatenate(series))
            saved[name+'_'+case]=np.stack(starts)
    save_np(OUT/f'stage{stage}.npz',dates=m['dates'][idx],idx=idx,key=p.key,**saved)
    pd.DataFrame(tab).to_csv(OUT/f'stage{stage}_training.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):
        p=panel()
        if sys.argv[1]=='pack':pack(p,int(sys.argv[2]))
        else:
            for case in sys.argv[2:]:train(p,sys.argv[1],case)

