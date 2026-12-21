"""Replace only the market loading, retaining forecast residual covariance."""
from covariance_strategy import (np,pd,inputs,dates,interval,threadpool_limits,sharpe,returns,
    sd,multi,cache,period,out,score,log)
from covariance_beta import mv,dot
from covariance_direction import decomposition
def run():
    f=np.load(out.parent/'beta_predictions.npz')
    np.testing.assert_array_equal(f['dates'][period],dates.values)
    b=f['Multi'][period]; w=f['w'][period]; v=f['v'][period]
    data,rates,rf=inputs()
    vec=np.linalg.eigh(np.load(cache/'LW104.npy')[period].astype(float))[1]
    obs=(vec.transpose(0,2,1)@(returns/sd)[:,:,None])[:,:,0]**2
    tables=[]
    rows=[]
    for label in ['Multi','Shrink','Sector','Ridge']:
        a=f[label][period]
        c=multi+v[:,None,None]*(a[:,:,None]*a[:,None,:]-b[:,:,None]*b[:,None,:])
        np.testing.assert_allclose(mv(c,w),v[:,None]*a,atol=1e-10)
        z=c/sd[:,:,None]/sd[:,None,:]
        eig=np.linalg.eigvalsh(z)
        assert eig.min()>0
        pred=(vec*(z@vec)).sum(1)
        ratios=[np.sqrt(pred[:,s].mean()/obs[:,s].mean()) for s in [slice(25),slice(25,99),slice(99,None)]]
        q,mse=score(z,returns/sd)
        risk=np.sqrt((q-np.log(eig).mean(1)).mean())
        q+=2*np.log(sd).mean(1)
        for spec in ('calibrated','zero','fixed'):
            old=pd.Series(dtype=float)
            port=np.zeros_like(a)
            turns=[]
            for i,(k,tick,g,x,m) in enumerate(data):
                port[i,k]=sharpe(c[i][np.ix_(k,k)],g,m+rates[spec].iat[i]*x)
                target=pd.Series(port[i,k],index=tick)
                turns.append(target.sub(old,fill_value=0).abs().sum())
                r=returns[i,k]
                old=target*(1+r)/(1+target.values@r)
            d=decomposition(c,port,w)
            d['turn']=turns
            d['net']=d.r-.001*d.turn
            d['qlike']=q
            d['mse']=mse
            d['loss']=np.log(d.v)+d.r**2/d.v
            d['spec']=spec
            d['model']=label
            if label=='Multi':
                prev=pd.read_csv(out/'portfolio_Sharpe_Multi.csv')
                np.testing.assert_allclose(d.net,prev.loc[prev.spec==spec,'net'],atol=1e-7)
            ref=d if label=='Multi' else next(t for t in tables if t.spec.iloc[0]==spec)
            tables.append(d)
            row=dict(model=label,spec=spec,net=d.net.mean()*52,vol=d.net.std()*np.sqrt(52),
                 turn=d.turn.mean(),port_rms=np.sqrt(1+d.total.mean()),cross=d.cross.mean(),
                 missing_beta=dot(d.e.values,f['m'][period])/dot(f['m'][period],f['m'][period]),
                 qlike=q.mean(),pair=mse.mean(),matrix_rms=risk,small=ratios[0],middle=ratios[1],top=ratios[2],
                 minimum=eig.min(),condition=np.median(eig[:,-1]/eig[:,0]),top5=np.mean(eig[:,-5:].sum(1)/eig.sum(1)))
            for key,gain in [('matrix_gain',ref.qlike-d.qlike),('pair_gain',ref.mse-d.mse),
                             ('risk_gain',2.5*52e4*(ref.r**2-d.r**2)),('net_gain',52e4*(d.net-ref.net)),
                             ('port_gain',ref.loss-d.loss)]:
                row[key]=gain.mean()
                row[key+'_lo'],row[key+'_hi']=interval(gain)
            rows.append(row)
        log(label)
    pd.concat(tables).to_csv(out/'beta_books.csv')
    t=pd.DataFrame(rows)
    t.to_csv(out/'beta_portfolio.csv',index=False)
    print(t.query("spec=='calibrated'").round(5).T.to_string())
    print(t[['model','spec','vol','port_rms','missing_beta','net_gain','risk_gain']].round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):
        run()
