"""Matched dense checks, conditional block inference, and optional trading replay."""
from covariance_rotate import (np,pd,root,modes,late,bank,holding,vol,standard,score,cache,
    threadpool_limits,json,gap,sys,tr,seeds,log)
from covariance_trial_statistics import weights
from covariance_models import outcome
dates=holding[late]
s=vol[late]
y=standard[late]
lock=json.loads((root/'lock.json').read_text())
tree=json.loads((root/'tree_lock.json').read_text())
all_models=modes+['tree']
if tree['loss_delta']<min(0,lock['linear']['loss_delta']):
    lock['control']='tree'
print('Early choices',lock['primary'],lock['control'])
def forecasts():
    data=np.load(root/'data.npz')
    a=data['load'][late]
    base=np.load(bank)['c'][late]
    yield 'Sector',base
    for name in all_models:
        r=np.load(root/(name+'.npy'))
        mat=base+(a*(r-1)[:,None,:])@tr(a)
        np.testing.assert_allclose(score(mat,y)[0]-score(base,y)[0],gap(data['y'][late],r),atol=1e-10)
        yield name,mat
        adj=np.sqrt(base.diagonal(axis1=1,axis2=2)/mat.diagonal(axis1=1,axis2=2))
        fixed=mat*adj[:,:,None]*adj[:,None,:]
        np.testing.assert_allclose(fixed.diagonal(axis1=1,axis2=2),base.diagonal(axis1=1,axis2=2))
        yield name+'_fixed',fixed
    lw=np.load(cache/'LW104.npy')[late].astype(float)
    eye=np.broadcast_to(np.eye(100),lw.shape)
    yield 'Zero',eye
    yield 'Constant',eye+(1-eye)*(lw.sum((1,2))-100)[:,None,None]/9900
    yield 'Multi',np.load(cache/'headroom'/'multi.npz')['matrix'][late]

def report():
    lw=np.load(cache/'LW104.npy')[late].astype(float)
    vec=np.linalg.eigh(lw)[1]
    obs=(tr(vec)@y[:,:,None])[:,:,0]**2
    rows=[];weekly=[]
    for name,c in forecasts():
        q,m=score(c,y)
        ev=np.linalg.eigvalsh(c)
        assert ev.min()>0
        pred=(vec*(c@vec)).sum(1)
        ratios=[np.sqrt(pred[:,g].mean()/obs[:,g].mean()) for g in (slice(25),slice(25,99),slice(99,None))]
        z=np.sqrt((q-np.log(ev).mean(1)).mean())
        q+=2*np.log(s).mean(1)
        inv=np.linalg.inv(c)/s[:,:,None]/s[:,None,:]
        err=(inv@outcome[late,:,None])[:,:,0]/inv.diagonal(axis1=1,axis2=2)
        risk=(err**2).mean(1)
        rows.append(dict(model=name,q=q.mean(),m=m.mean(),std=z,low=ratios[0],middle=ratios[1],top=ratios[2],
            hedge_bp=np.sqrt(risk.mean())*1e4,minimum=ev.min(),cond=np.median(ev[:,-1]/ev[:,0])))
        weekly.append(pd.DataFrame(dict(date=dates,model=name,q=q,m=m,risk=risk)))
    tab=pd.DataFrame(rows)
    tab.to_csv(root/'summary.csv',index=False)
    print(tab.round(6).to_string(index=False))
    d=pd.concat(weekly)
    d.to_csv(root/'weekly.csv',index=False)
    pred=[]
    target=np.load(root/'data.npz')['y'][late]
    for mode in modes:
        ss=np.load(root/(mode+'_late.npz'))['forecasts'][:,0]
        for seed,raw in zip(seeds,ss):
            pred.append(dict(model=mode,seed=seed,gain=-gap(target,1+lock[mode]['strength']*(raw-1)).mean()))
    pd.DataFrame(pred).to_csv(root/'seeds.csv',index=False)
    inference(d,['q','m','risk'])

def inference(d,metrics):
    pairs=[]
    for length in (8,12,26):
        w=weights(len(dates),length)
        for metric in metrics:
            p=d.pivot(index='date',columns='model',values=metric)
            assert p.index.equals(dates) and not p.isna().any().any()
            for name in all_models+[m+'_fixed' for m in all_models]:
                if name not in p:continue
                for ref in ['Sector','linear','linear_fixed','tree','tree_fixed','mlp','mixture','Multi','LW52raw']:
                    if ref not in p or ref==name:continue
                    diff=p[ref]-p[name]
                    if metric=='risk':diff=100*diff/p[ref].mean()
                    if metric=='net':diff*=-52e4
                    vals=w@diff.values
                    if metric=='vol':
                        def risk(x):
                            return np.sqrt(52*(w@(x*x)-(w@x)**2)*len(x)/(len(x)-1))*1e4
                        vals=risk(p[name].values)-risk(p[ref].values)
                    low,l90,h90,hi=np.quantile(vals[1:],[.025,.05,.95,.975])
                    pairs.append(dict(model=name,ref=ref,metric=metric,block=length,
                        gain=vals[0],lo=low,hi=hi,lo90=l90,hi90=h90,
                        p=(1+np.sum(abs(vals[1:]-vals[0])>=abs(vals[0])))/len(vals),
                        win_years=(diff.groupby(dates.year).mean()>0).sum() if metric!='vol' else np.nan,
                        min_omit=min(diff[dates.year!=yr].mean() for yr in dates.year.unique()) if metric!='vol' else np.nan))
    table=pd.DataFrame(pairs)
    for length in (8,12,26):
        g=table[(table.block==length)&(table.metric==metrics[0])&(table.ref==lock['control'])&
                table.model.isin(modes[1:])].sort_values('p')
        assert len(g)==3
        table.loc[g.index,'holm']=np.minimum(1,np.maximum.accumulate(g.p.values*[3,2,1]))
    table.to_csv(root/('pairs_'+metrics[0]+'.csv'),index=False)
    print(table[(table.block==12)&(table.metric==metrics[0])&table.ref.isin(['Sector','linear'])].round(6).to_string(index=False))

def trade():
    import covariance_trial_trade as t
    dest=root/'trading_total_v1'
    dest.mkdir(exist_ok=True)
    old=t.dest
    t.dest=dest
    data,rates,rf=t.inputs()
    rows=[];weekly=[]
    for name,mat in forecasts():
        if name in all_models:t.trade(name,mat,data,rates)
    for name in all_models+['Sector','Multi','LW52raw','Constant','ZeroCorr']:
        d=pd.read_csv((dest if name in all_models else old)/f'book_{name}_avg.csv',parse_dates=['date'])
        d=d.query("spec=='calibrated'").set_index('date')
        assert d.index.equals(dates)
        np.testing.assert_allclose(d.net,d.gross-.001*d.turn)
        rows.append(dict(model=name,net=d.net.mean()*52,vol=d.net.std()*np.sqrt(52),
            sharpe=(d.net-rf).mean()/(d.net-rf).std()*np.sqrt(52),turn=d.turn.mean(),
            std=np.sqrt((d.gross**2/d.variance).mean())))
        weekly.append(d.assign(vol=d.net).reset_index())
    t.dest=old
    tab=pd.DataFrame(rows)
    print(tab.round(6).to_string(index=False))
    tab.to_csv(dest/'summary.csv',index=False)
    inference(pd.concat(weekly),['net','vol'])
if __name__=='__main__':
    with threadpool_limits(1):
        if 'trade' in sys.argv:trade()
        else:report()
