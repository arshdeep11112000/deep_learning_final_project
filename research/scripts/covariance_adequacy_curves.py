"""Audit existing factor schedule on earlier development blocks only. No checkpoint selection."""
from covariance_systematic import Systematic,inputs
from covariance_objectives import (torch,nn,np,pd,threadpool_limits,dest,holding,signals,qlike,outcomes,log)
import sys

def run():
    assert '--matched' in sys.argv
    data=inputs()
    rows=[]
    for year in (2008,2011,2012):
        start,end=holding.searchsorted([str(year),str(year+1)])
        assert start>=260 and holding[start-1]<=signals[start]
        train=torch.arange(start-260,start)
        valid=torch.arange(start,end)
        for seed in (42,1,2):
            for label in ('FactorAE','FactorVAE'):
                torch.manual_seed(seed)
                net=Systematic(label=='FactorVAE')
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
                def pred(i):
                    return net(*(a[i] for a in data))
                for epoch in range(49):
                    if epoch in (0,3,6,12,24,48):
                        net.eval()
                        with torch.no_grad():
                            fit,_=pred(train)
                            v,kl=pred(valid)
                            if epoch==12:
                                saved=np.load(dest/f'{label}_direct_{year}_{seed}.npz')
                                np.testing.assert_array_equal(saved['signals'],signals[start:end])
                                np.testing.assert_allclose(saved['correlation'],v.numpy(),atol=1e-5)
                            rows.append(dict(year=year,seed=seed,model=label,epoch=epoch,
                                 train=qlike(fit,outcomes[train]).item(),
                                 valid=qlike(v,outcomes[valid]).item(),kl=kl.item()))
                    if epoch==48:break
                    net.train()
                    for batch in torch.randperm(260).split(52):
                        i=train[batch]
                        mat,kl=pred(i)
                        loss=qlike(mat,outcomes[i])+.0001*kl
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                log(year,seed,label)
                pd.DataFrame(rows).to_csv(dest/'audit_curves.csv',index=False)
    print(pd.DataFrame(rows).groupby(['model','epoch'])[['train','valid','kl']].mean())
if __name__=='__main__':
    with threadpool_limits(1):
        run()
