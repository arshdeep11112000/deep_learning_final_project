"""Matrix and portfolio calibration for matched development weeks."""
from covariance_strategy import (np,pd,out,period,cache,models,sd,returns,dates,score,
                                 interval,threadpool_limits)

def diagnostics():
    vec=np.linalg.eigh(np.load(cache/'LW104.npy')[period].astype(float))[1]
    x=returns/sd
    realized=np.einsum('tij,ti->tj',vec,x)**2
    rows=[]
    for key,c in models():
        a=c/sd[:,:,None]/sd[:,None,:]
        ev=np.linalg.eigvalsh(a)
        assert ev.min()>0
        q,m=score(a,x)
        risk=q-np.log(ev).mean(1)
        q+=2*np.log(sd).mean(1)
        if key=='Multi':
            ref=q
        pred=(vec*(a@vec)).sum(1)
        ratios=[np.sqrt(pred[:,s].mean()/realized[:,s].mean()) for s in
                (slice(25),slice(25,99),slice(99,None))]
        lo,hi=interval(q-ref)
        rows.append(dict(model=key,qlike=q.mean(),diff=(q-ref).mean(),low=lo,high=hi,mse=m.mean(),
            standardized=np.sqrt(risk.mean()),small=ratios[0],middle=ratios[1],top=ratios[2],
            minimum=ev.min(),condition=np.median(ev[:,-1]/ev[:,0]),top5=np.mean(ev[:,-5:].sum(1)/ev.sum(1))))
    result=pd.DataFrame(rows)
    print(result.round(4).to_string(index=False))
    result.to_csv(out/'strategy_diagnostics.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):
        diagnostics()
