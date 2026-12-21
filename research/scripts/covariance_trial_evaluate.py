"""Replay frozen pre-2013 choices and evaluate seed averages on development only."""
from covariance_trials import *
def predict(t,mode,j,epoch,ss,tag):
    dated={}
    for seed in ss:
        years=[]
        for year in range(2013,2019):
            p=t.folder/f'{mode}_{j}_{year}_{seed}_{epoch}.npz'
            if not p.exists():fit(t,mode,j,year,seed,epoch,True)
            with np.load(p) as f:
                np.testing.assert_array_equal(f['signals'],signals[holding.year==year].values)
                years.append({k:f[k] for k in f.files if k!='signals'})
        for k in years[0]:
            dated.setdefault(k,[]).append(np.concatenate([y[k] for y in years]))
        log(tag,seed)
    return {tag if k=='main' else tag+'_'+k:np.mean(x,axis=0,dtype=np.float64) for k,x in dated.items()}

def select(t,mode):
    return json.loads((t.folder/(mode+'_selected.json')).read_text())

def replay(t,modes):
    for mode in modes:
        source='vae' if mode in ('noise','nokl','matched') else mode
        expansion=t.folder/f'{source}_expansion.json'
        if expansion.exists():
            import covariance_trials
            covariance_trials.configs=lambda:json.loads(expansion.read_text())['configs']
        j,epochs=select(t,source)
        ss=seeds[:1] if mode in ('constant','linear') and t.batch>=1024 else seeds
        mats=predict(t,'ae' if mode=='matched' else mode,j,epochs,ss,mode)
        for tag,c in mats.items():
            np.save(t.folder/(tag+'.npy'),c.astype('float32'))
        print(mode,j,epochs,score(mats[mode],standard[late])[0].mean())

def diagnostics(t):
    mats={p.stem:np.load(p).astype(float) for p in sorted(t.folder.glob('*.npy'))}
    h=cache/'headroom'
    f=np.load(h/'beta_predictions.npz')
    w=f['w'][late]; a=f['Sector'][late]; b=f['Multi'][late]; v=f['v'][late]
    s=vol[late]
    multi=np.load(h/'multi.npz')['matrix'][late]
    sector=multi+v[:,None,None]*(a[:,:,None]*a[:,None,:]-b[:,:,None]*b[:,None,:])/s[:,:,None]/s[:,None,:]
    lw=np.load(cache/'LW104.npy')[late].astype(float)
    vec=np.linalg.eigh(lw)[1]
    obs=(vec.transpose(0,2,1)@standard[late,:,None])[:,:,0]**2
    zero=np.broadcast_to(np.eye(100),multi.shape)
    mats.update(Sector=sector,Multi=multi,Zero=zero,Constant=zero+(1-zero)*(lw.sum((1,2))-100)[:,None,None]/9900,
                FactorScale=np.load(cache/'objectives'/'FactorScale.npz')['correlation'])
    rows=[];weekly=[]
    for tag,c in mats.items():
        q,m=score(c,standard[late])
        ev=np.linalg.eigvalsh(c)
        assert ev.min()>0
        pred=(vec*(c@vec)).sum(1)
        ratios=[np.sqrt(pred[:,g].mean()/obs[:,g].mean()) for g in (slice(25),slice(25,99),slice(99,None))]
        z=np.sqrt((q-np.log(ev).mean(1)).mean())
        q+=2*np.log(s).mean(1)
        base=tag.split('_')[0]
        rows.append(dict(model=tag,q=q.mean(),m=m.mean(),std=z,low=ratios[0],middle=ratios[1],top=ratios[2],
            change=np.sqrt(((c-mats[base])**2).sum()/(len(c)*9900)),minimum=ev.min(),
            cond=np.median(ev[:,-1]/ev[:,0]),top5=ev[:,-5:].sum(1).mean()/100))
        weekly.append(pd.DataFrame(dict(date=holding[late],model=tag,q=q,m=m)))
    result=pd.DataFrame(rows)
    result.to_csv(t.folder/'summary.csv',index=False)
    print(result.round(6).to_string(index=False))
    d=pd.concat(weekly);d.to_csv(t.folder/'weekly.csv',index=False)
    pairs=[]
    weights={}
    n=len(holding[late])
    for length in (8,12,26):
        idx=((np.random.default_rng(441).integers(n,size=(4000,(n+length-1)//length,1))+np.arange(length))%n).reshape(4000,-1)[:,:n]
        weights[length]=np.array([np.bincount(j,minlength=n) for j in idx])/n
    for name in ('q','m'):
        p=d.pivot(index='date',columns='model',values=name)
        for ref,key in itertools.permutations(p.columns,2):
            diff=p[ref]-p[key]
            row=dict(metric=name,reference=ref,candidate=key,gain=diff.mean(),
                wins=sum(diff.groupby(diff.index.year).mean()>0),
                min_omit=min(diff[diff.index.year!=yr].mean() for yr in diff.index.year.unique()))
            for length in (8,12,26):
                row['lo'+str(length)],row['hi'+str(length)]=np.quantile(weights[length]@diff.values,[.025,.975])
            pairs.append(row)
    tab=pd.DataFrame(pairs);tab.to_csv(t.folder/'pairs.csv',index=False)
    print(tab.query("metric=='q' and candidate=='vae'").round(6).to_string(index=False))
if __name__=='__main__':
    if sys.argv[2]=='factor':
        from covariance_trial_factor import Factor as Task
    else:
        from covariance_trial_residual import Residual as Task
    with threadpool_limits(1):
        t=Task()
        if 'report' in sys.argv:diagnostics(t)
        else:replay(t,sys.argv[3:])
