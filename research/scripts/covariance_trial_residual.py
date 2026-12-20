"""Learn bounded low-rank corrections to the full market-residual block."""
from covariance_trials import *
from covariance_models import panel,history,outcome
h=cache/'headroom'
def prepare():
    names=panel['names']
    sectors=pd.read_csv('data/sp500_metadata.csv').set_index('ticker').sector.dropna().to_dict()
    sec=np.array([[sectors.get(k,'Unknown') for k in row] for row in names])
    same=sec[:,:,None]==sec[:,None,:]
    f=np.load(h/'beta_predictions.npz')
    np.testing.assert_array_equal(f['dates'],holding.values)
    b=f['Multi'];w=f['w'];m=f['m'];v=f['v']
    gap=((same/same.sum(2,keepdims=True))@b[:,:,None])[:,:,0]-b
    x=np.stack([1-b,gap-(gap*w).sum(1)[:,None]],2)
    a=b.copy()
    # Regenerate the missing early beta corrections using only previously completed weeks.
    for year in range(2004,2019):
        tr=(holding.year>=2003)&(holding.year<year)
        test=holding.year==year
        assert holding[tr].max()<=signals[test].min()
        design=(x[tr]*m[tr,None,None]).reshape(-1,2)
        y=(outcome[tr]-b[tr]*m[tr,None]).ravel()
        p=design.T@design
        a[test]+=x[test]@np.linalg.solve(p+.01*np.diag(np.diag(p)),design.T@y)
    np.testing.assert_allclose(a[late],f['Sector'][late])
    raw=np.load(h/'multi.npz')['matrix']
    risk=np.sqrt(v)[:,None]/vol
    r=raw-(b*risk)[:,:,None]*(b*risk)[:,None,:]
    c=r+(a*risk)[:,:,None]*(a*risk)[:,None,:]
    ev,vec=np.linalg.eigh(r)
    assert ev.min()>-1e-7
    ids=[-1,-2,-3,-4,1,2]
    u=vec[:,:,ids]
    vals=ev[:,ids]
    l=u*np.sqrt(vals)[:,None,:]
    hist=(history-(history@w[:,:,None])*a[:,None,:])/vol[:,None,:]
    feat=[np.log(vals),np.sqrt((u**4).sum(1)),(u*(same@u)).sum(1),
          (u**2*np.log(vol[:,:,None])).sum(1)]
    for n in [13,52,104]:
        s=hist[:,-n:]
        s=s-s.mean(1,keepdims=True)
        sd=s.std(1).clip(1e-6)
        feat.extend([np.log(((s@u)**2).mean(1)/vals+1e-5),
                     np.log((((s/sd[:,None,:])@u)**2).mean(1)+1e-5),
                     (u**2*np.log(sd[:,:,None])).sum(1)])
    features=np.stack(feat,2)
    # Fixed scaling determined before the first validation year.
    initial=(holding.year==2004)
    features=(features-features[initial].mean((0,1)))/features[initial].std((0,1)).clip(.01)
    assert np.isfinite(features).all()
    return c,l,features.clip(-5,5),a
class Residual:
    first=int(holding.searchsorted('2004'))
    size=1
    batch=1024
    def __init__(self):
        self.folder=namespace('residual',[__file__,h/'beta_predictions.npz',h/'multi.npz','data/sp500_metadata.csv'])
        bank=self.folder/'base.npz'
        if not bank.exists():
            c,l,x,a=prepare()
            np.savez(bank,c=c,l=l,x=x,beta=a,dates=holding.values)
        z=np.load(bank)
        c,l,x=z['c'],z['l'],z['x']
        np.testing.assert_array_equal(z['dates'],holding.values)
        self.x=torch.tensor(x,dtype=torch.float32)
        self.y=torch.tensor(standard,dtype=torch.float32)
        self.c=torch.tensor(c,dtype=torch.float32)
        self.l=torch.tensor(l,dtype=torch.float32)
        self.p=torch.tensor(np.linalg.inv(c),dtype=torch.float32)
        self.ld=torch.tensor(np.linalg.slogdet(c)[1],dtype=torch.float32)
        self.diag=self.c.diagonal(dim1=-2,dim2=-1)
        self.pl=self.p@self.l
        torch.testing.assert_close(self.l.mT@self.pl,torch.eye(6).expand(len(c),6,6),atol=1e-5,rtol=1e-5)
        zero=torch.zeros(len(c),6,1)
        torch.testing.assert_close(self.matrix(slice(None),zero),self.c,atol=0,rtol=0)
        exact0=score(c,standard)[0]
        loss0=self.loss(slice(None),zero).numpy()
        np.testing.assert_allclose(loss0,exact0,atol=2e-5,rtol=2e-5)
        log('identity verified',len(c),'max QLIKE discrepancy',abs(loss0-exact0).max())
        i=torch.linspace(self.first,len(c)-1,32).long()
        u=(torch.randn(len(i),6,1,generator=torch.Generator().manual_seed(510))*.5).requires_grad_()
        mat=self.matrix(i,u).double()
        torch.testing.assert_close(mat.diagonal(dim1=1,dim2=2),self.diag[i].double(),atol=1e-6,rtol=1e-6)
        exact=(torch.linalg.slogdet(mat).logabsdet+(self.y[i].double()*torch.linalg.solve(mat,self.y[i].double())).sum(1))/100
        q=self.loss(i,u)
        torch.testing.assert_close(q,exact.float(),atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(torch.autograd.grad(q.sum(),u)[0],torch.autograd.grad(exact.sum(),u)[0],atol=1e-5,rtol=.002)
    def matrix(self,i,u):
        delta=torch.expm1(2*torch.tanh(u.squeeze(-1)))
        a=self.c[i]+(self.l[i]*delta[:,None,:])@self.l[i].mT
        # Keep the adjusted benchmark's marginal variances in standardized units.
        s=(self.diag[i]/a.diagonal(dim1=1,dim2=2)).sqrt()
        return a*s[:,:,None]*s[:,None,:]
    def loss(self,i,u):
        logscale=2*torch.tanh(u.squeeze(-1))
        # d is the inverse squared diagonal rescaling, used in both QLIKE terms.
        d=1+(self.l[i].square()@torch.expm1(logscale).unsqueeze(-1)).squeeze(-1)/self.diag[i]
        y=(self.y[i]*d.sqrt()).unsqueeze(-1)
        z=(self.pl[i].mT@y).squeeze(-1)
        return (self.ld[i]+logscale.sum(1)-d.log().sum(1)+(y.mT@self.p[i]@y).flatten()+
                (torch.expm1(-logscale)*z.square()).sum(1))/100
if __name__=='__main__':
    with threadpool_limits(1):
        t=Residual()
        log('ready',t.folder)
        if 'pilot' in sys.argv:
            print(fit(t,'vae',0,2008,42));log('pilot')
        else:tune(t,sys.argv[2:])
