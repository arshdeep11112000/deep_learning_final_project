from covariance_trials import *
from covariance_systematic import inputs,normalize
class Factor:
    first=0
    size=15
    batch=1024
    def __init__(self):
        self.folder=namespace('factor',[__file__,'scripts/covariance_systematic.py',cache/'factor_inputs.npz',cache/'variants.npz'])
        self.x,self.l,self.n=inputs()
        self.i,self.j=torch.tril_indices(5,5)
        self.y=torch.tensor(standard,dtype=torch.float32)
        self.p=torch.linalg.inv(self.n.double()).float()
        self.diag=self.n.diagonal(dim1=-2,dim2=-1)
        self.pl=self.p@self.l
        self.g=self.l.mT@self.pl
        self.ld=torch.linalg.slogdet(self.n.double()).logabsdet.float()
        self.eye=torch.eye(5)
        # Compare low-rank loss and gradient with dense float64 calculation.
        idx=torch.arange(12)
        u=(torch.randn(12,15)*.1).requires_grad_()
        q=self.loss(idx,u)
        c=self.matrix(idx,u).double()
        exact=(torch.linalg.slogdet(c).logabsdet+(self.y[idx].double()*torch.linalg.solve(c,self.y[idx].double())).sum(1))/100
        torch.testing.assert_close(q,exact.float(),atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(torch.autograd.grad(q.sum(),u)[0],torch.autograd.grad(exact.sum(),u)[0],atol=2e-5,rtol=.002)
    def transform(self,u):
        t=u.new_zeros(len(u),5,5)
        t[:,self.i,self.j]=u
        return t.tril(-1)+torch.diag_embed(t.diagonal(dim1=-2,dim2=-1).clamp(-3,3).exp())
    def matrix(self,i,u):
        l=self.l[i]@self.transform(u)
        return normalize(self.n[i]+l@l.mT)
    def loss(self,i,u):
        t=self.transform(u)
        d=self.diag[i]+(self.l[i]@t).square().sum(2)
        y=(self.y[i]*d.sqrt()).unsqueeze(-1)
        root=torch.linalg.cholesky(self.eye+t.mT@self.g[i]@t)
        z=torch.linalg.solve_triangular(root,t.mT@(self.pl[i].mT@y),upper=False)
        return (self.ld[i]+2*root.diagonal(dim1=1,dim2=2).log().sum(1)-d.log().sum(1)+
                (y.mT@self.p[i]@y).flatten()-z.square().sum((1,2)))/100
if __name__=='__main__':
    with threadpool_limits(1):
        t=Factor()
        log('ready',t.folder)
        if 'pilot' in sys.argv:
            for mode in ('vae','ae','linear','constant'):
                print(fit(t,mode,0,2008,42).tail(1))
                log(mode)
        else:
            tune(t,sys.argv[2:])
