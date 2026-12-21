"""Portable summaries. All comparisons use matched dates and float decimal returns."""
import numpy as np
import pandas as pd
from pathlib import Path
import integrated_eval as ev
import integrated_run as run

OUT=Path('reports/adequacy')

def learning():
    import matplotlib.pyplot as plt
    frames=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('*_curve.csv'))])
    checks=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('*_checks.csv'))])
    tab=checks.pivot(index='name',columns='test',values='ic')
    tab['tiny_r2']=checks.groupby('name').tiny_r2.first()
    fig,axes=plt.subplots(2,len(tab),figsize=(14,5),sharey='row',layout='constrained')
    for col,name in enumerate(tab.index):
        for row,task in enumerate(['real','planted']):
            ax=axes[row,col]
            d=frames[(frames.name==name)&(frames.test==task)]
            for color,k in zip(['#087c80','#c84e20'],['train','validation']):
                ax.plot(d.epoch,d[k],color=color,label=k)
            epoch=checks[(checks.name==name)&(checks.test==task)].epoch.iloc[0]
            ax.axvline(epoch,color='#444',ls=':',lw=1)
            if col==0:ax.set_ylabel(task.capitalize()+' MSE')
            if not row:ax.set_title(name)
            else:ax.set_xlabel('Epoch')
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('First rolling split   /   Dotted line marks minimum validation loss')
    fig.savefig(OUT/'learning.png',dpi=130)
    plt.close(fig)
    tab.to_csv(OUT/'learning.csv')
    print(tab.round(4).to_string())

def paired(x,ref,length=12):
    d=np.asarray(x)-np.asarray(ref)
    w=ev.block_weights(len(d),length)
    a,b=np.quantile(w@d,[.05,.95])
    return dict(**ev.interval(d,w),low90=a,high90=b)

def book(m,c,s):
    w=ev.allocate(s,c,m['common'],m['groups'],.0025)
    return ev.account(w,m['returns'],c)

def grid(stage):
    """Stage 3 uses isolated 4-week slices, so do not annualize their trading costs."""
    m,c=run.load_risk()
    logs=pd.read_csv(OUT/f'stage{stage}_training.csv')
    with np.load(OUT/f'stage{stage}.npz') as f:
        i=f['idx']
        assert f['key']==m['key']
        np.testing.assert_equal(f['dates'],m['dates'][i])
        arrays={k:f[k] for k in f.files if '_' in k}
    scores=ev.signals(arrays)
    ic={k:ev.rank_ic(v,m['labels'][i]) for k,v in scores.items()}
    weekly=pd.DataFrame(ic,index=pd.DatetimeIndex(m['dates'][i]))
    weekly.to_csv(OUT/f'stage{stage}_ic.csv')
    rows=[]
    if stage==2:
        books={k:book(m,c['LW52'],v) for k,v in scores.items()}
        base=book(m,c['LW52'],ev.signals(run.load_alpha(m))['UpdatedML'])
        pd.concat([b.assign(name=k,date=m['dates']) for k,b in books.items()]).to_csv(
            OUT/'stage2_weekly.csv',index=False)
    for k,t in scores.items():
        name,case=k.split('_',1)
        r=name+'_raw'
        l=logs[(logs.name==name)&(logs.case==case)]
        a=arrays[k]
        row=dict(name=name,case=case,ic=ic[k].mean(),delta_ic=(ic[k]-ic[r]).mean(),
                 median_epoch=l.epoch.median(),validation=l.val.mean())
        if stage==2:
            corr=[np.nanmean(ev.standardize(a[u])*ev.standardize(a[v]))
                  for u,v in [(0,1),(0,2),(1,2)]]
            row['seed_corr']=np.mean(corr)
            row.update(ev.metrics(books[k],m['rf']))
            row['vs_ml_bp']=(books[k].net-base.net).mean()*52e4
            for col,diff in [('ic',ic[k]-ic[r]),('bp',52e4*(books[k].net-books[r].net))]:
                row.update({col+'_'+label:value for label,value in paired(diff,0).items()})
        else:
            changes=(ic[k]-ic[r]).reshape(-1,4).mean(1)
            row.update(block_wins=int((changes>0).sum()),min_delta=changes.min(),max_delta=changes.max())
        rows.append(row)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/f'stage{stage}.csv',index=False)
    if stage==2:
        print(tab[['name','case','ic','ic_lo','ic_hi','median_epoch','seed_corr','Turnover',
                   'bp_gain','bp_lo','bp_hi','vs_ml_bp']].round(4).to_string(index=False))
    else:
        print(tab.round(4).to_string(index=False))
    return tab

def history():
    from sklearn.covariance import ledoit_wolf
    with np.load(OUT/'history.npz') as f:
        data=dict(f)
    dates=pd.DatetimeIndex(data['dates'])
    assert dates.equals(pd.date_range('2007-01-12','2018-10-26',freq='W-FRI'))
    base,original=run.load_risk()
    raw=run.load_alpha(base)
    assert data['key']==base['key']
    r=data['history']
    cov=np.array([ledoit_wolf(r[i:i+52])[0] for i in range(len(dates))]).astype('f').astype(float)
    np.testing.assert_allclose(cov[-104:],original['LW52'],atol=1e-9)
    np.testing.assert_allclose(r[-104:],base['returns'])
    s=ev.signals({k:data[k] for k in ['UpdatedML','Hybrid']})
    for k in s:
        np.testing.assert_allclose(s[k][-104:],ev.signals(raw)[k])
    ic={k:ev.rank_ic(v,data['labels']) for k,v in s.items()}
    rows=[];annual=[];weekly=[]
    for policy,common in [('floor',np.maximum(data['common'],.0001)),('fixed',np.full(len(dates),.001))]:
        m=dict(common=common,groups=data['groups'],returns=r[53:])
        weights={k:ev.allocate(x,cov,common,m['groups'],.0025) for k,x in s.items()}
        # Each standalone window pays an opening trade. Pooled returns stay continuous.
        for label,idx in [('earlier',slice(None,512)),('original',slice(512,None)),('pooled',slice(None))]:
            b={k:ev.account(w[idx],m['returns'][idx],cov[idx]) for k,w in weights.items()}
            h,u=b['Hybrid'],b['UpdatedML']
            if label=='pooled':
                for k,v in b.items():
                    weekly.append(v.assign(date=dates,model=k,policy=policy,ic=ic[k]))
                for year in dates.year.unique():
                    y=dates.year==year
                    annual.append(dict(policy=policy,year=year,weeks=y.sum(),
                        net_bp=52e4*(h.net-u.net)[y].mean(),ic=(ic['Hybrid']-ic['UpdatedML'])[y].mean()))
            for length in [8,12,26]:
                delta=paired(h.net*52e4,u.net*52e4,length)
                change=paired(ic['Hybrid'][idx],ic['UpdatedML'][idx],length)
                row=dict(policy=policy,period=label,block=length,weeks=len(h),
                         floor_weeks=(data['common'][idx]<.0001).sum() if policy=='floor' else 0,
                         **delta,**{'ic_'+k:v for k,v in change.items()},
                         net_equiv=delta['low90']>-100 and delta['high90']<100,
                         ic_equiv=change['low90']>-.01 and change['high90']<.01,
                         gross_bp=52e4*(h.gross-u.gross).mean(),fee_saving=520*(u.turn-h.turn).mean())
                for k,v in b.items():
                    row[k+'_ic']=ic[k][idx].mean()
                    row.update({k+'_'+a:y for a,y in ev.metrics(v,data['rf'][idx]).items()})
                rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'history.csv',index=False)
    pd.concat(weekly).to_csv(OUT/'history_weekly.csv',index=False)
    pd.DataFrame(annual).to_csv(OUT/'history_years.csv',index=False)
    print(table.query('block==12').iloc[:,:24].round(4).to_string(index=False))
    return table



